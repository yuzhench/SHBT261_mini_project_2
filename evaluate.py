from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from typing import Union

from dataset import VOC_CLASSES, NUM_CLASSES, IGNORE_INDEX


Array = Union[np.ndarray, torch.Tensor]


def _to_numpy(x: Array) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.cpu().numpy()
    return np.asarray(x)


def pixel_accuracy(pred: np.ndarray, gt: np.ndarray) -> float:
    valid = gt != IGNORE_INDEX
    if valid.sum() == 0:
        return 0.0
    return float((pred[valid] == gt[valid]).sum()) / float(valid.sum())


def iou_per_class(pred, gt, num_classes=NUM_CLASSES):
    valid = gt != IGNORE_INDEX
    pred_v = pred[valid]
    gt_v = gt[valid]

    iou = np.zeros(num_classes, dtype=np.float64)
    present = np.zeros(num_classes, dtype=bool)

    for c in range(num_classes):
        pred_c = pred_v == c
        gt_c = gt_v == c
        if not gt_c.any() and not pred_c.any():
            continue
        present[c] = True
        intersection = (pred_c & gt_c).sum()
        union = (pred_c | gt_c).sum()
        iou[c] = intersection / (union + 1e-6)

    return iou, present


def dice_per_class(pred, gt, num_classes=NUM_CLASSES):
    valid = gt != IGNORE_INDEX
    pred_v = pred[valid]
    gt_v = gt[valid]

    dice = np.zeros(num_classes, dtype=np.float64)
    present = np.zeros(num_classes, dtype=bool)

    for c in range(num_classes):
        pred_c = pred_v == c
        gt_c = gt_v == c
        if not gt_c.any() and not pred_c.any():
            continue
        present[c] = True
        intersection = (pred_c & gt_c).sum()
        dice[c] = (2.0 * intersection) / (pred_c.sum() + gt_c.sum() + 1e-6)

    return dice, present


def accuracy_per_class(pred, gt, num_classes=NUM_CLASSES):
    valid = gt != IGNORE_INDEX
    pred_v = pred[valid]
    gt_v = gt[valid]

    acc = np.zeros(num_classes, dtype=np.float64)
    present = np.zeros(num_classes, dtype=bool)

    for c in range(num_classes):
        gt_c = gt_v == c
        if not gt_c.any():
            continue
        present[c] = True
        acc[c] = (pred_v[gt_c] == c).sum() / (gt_c.sum() + 1e-6)

    return acc, present


def hd95_per_class(pred, gt, num_classes=NUM_CLASSES):
    valid_mask = gt != IGNORE_INDEX
    pred_clean = pred.copy()
    gt_clean = gt.copy()
    pred_clean[~valid_mask] = 0
    gt_clean[~valid_mask] = 0

    hd95 = np.full(num_classes, np.inf, dtype=np.float64)
    present = np.zeros(num_classes, dtype=bool)

    for c in range(num_classes):
        pred_bin = (pred_clean == c).astype(np.uint8)
        gt_bin = (gt_clean == c).astype(np.uint8)

        if not gt_bin.any() or not pred_bin.any():
            continue
        present[c] = True

        # invert the mask so EDT gives distance FROM each foreground pixel to the boundary
        dist_pred_to_gt = distance_transform_edt(1 - gt_bin)[pred_bin == 1]
        dist_gt_to_pred = distance_transform_edt(1 - pred_bin)[gt_bin == 1]

        all_distances = np.concatenate([dist_pred_to_gt, dist_gt_to_pred])
        hd95[c] = float(np.percentile(all_distances, 95))

    return hd95, present


class SegmentationEvaluator:
    def __init__(self, num_classes: int = NUM_CLASSES):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        C = self.num_classes
        self._cm = np.zeros((C, C), dtype=np.int64)  # cm[gt, pred]
        self._hd95_sum = np.zeros(C)
        self._hd95_count = np.zeros(C, dtype=int)

    def update(self, pred: Array, gt: Array, compute_hd95: bool = True):
        pred = _to_numpy(pred).astype(np.int64)
        gt = _to_numpy(gt).astype(np.int64)

        valid = gt != IGNORE_INDEX
        gt_v = gt[valid]
        pred_v = pred[valid]

        # confusion matrix via bincount over flattened (gt, pred) pairs
        idx = gt_v * self.num_classes + pred_v
        bc = np.bincount(idx, minlength=self.num_classes ** 2)
        self._cm += bc.reshape(self.num_classes, self.num_classes)

        if compute_hd95:
            hd95, present_h = hd95_per_class(pred, gt, self.num_classes)
            finite = np.isfinite(hd95)
            self._hd95_sum += np.where(finite, hd95, 0.0)
            self._hd95_count += (present_h & finite).astype(int)

    def compute(self) -> dict:
        cm = self._cm.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        gt_total = cm.sum(axis=1)

        denom_iou = tp + fp + fn
        per_iou = np.where(denom_iou > 0, tp / (denom_iou + 1e-9), 0.0)

        denom_dice = 2 * tp + fp + fn
        per_dice = np.where(denom_dice > 0, 2 * tp / (denom_dice + 1e-9), 0.0)

        per_acc = np.where(gt_total > 0, tp / (gt_total + 1e-9), 0.0)

        total_valid_pixels = cm.sum()
        pixel_acc = float(tp.sum() / (total_valid_pixels + 1e-9))

        present_classes = denom_iou > 0
        miou = per_iou[present_classes].mean() if present_classes.any() else 0.0
        mdice = per_dice[present_classes].mean() if present_classes.any() else 0.0

        per_hd95 = np.where(
            self._hd95_count > 0,
            self._hd95_sum / (self._hd95_count + 1e-9),
            np.inf,
        )
        valid_hd95 = per_hd95[self._hd95_count > 0]
        mean_hd95 = (
            valid_hd95[np.isfinite(valid_hd95)].mean()
            if len(valid_hd95) > 0 else np.inf
        )

        return {
            "pixel_accuracy": pixel_acc,
            "mIoU": float(miou),
            "mean_dice": float(mdice),
            "mean_hd95": float(mean_hd95),
            "per_class_iou": per_iou.tolist(),
            "per_class_dice": per_dice.tolist(),
            "per_class_accuracy": per_acc.tolist(),
            "per_class_hd95": per_hd95.tolist(),
            "class_names": VOC_CLASSES,
        }

    def print_results(self, results: dict | None = None):
        if results is None:
            results = self.compute()

        print("\n" + "=" * 60)
        print(f"  Pixel Accuracy : {results['pixel_accuracy']:.4f}")
        print(f"  mIoU           : {results['mIoU']:.4f}")
        print(f"  Mean Dice      : {results['mean_dice']:.4f}")
        print(f"  Mean HD95      : {results['mean_hd95']:.2f} px")
        print("=" * 60)
        print(f"  {'Class':<16} {'IoU':>6} {'Dice':>6} {'Acc':>6} {'HD95':>8}")
        print("-" * 60)
        for i, name in enumerate(results["class_names"]):
            iou = results["per_class_iou"][i]
            dice = results["per_class_dice"][i]
            acc = results["per_class_accuracy"][i]
            hd95 = results["per_class_hd95"][i]
            hd95_str = f"{hd95:>8.2f}" if np.isfinite(hd95) else "     inf"
            print(f"  {name:<16} {iou:>6.4f} {dice:>6.4f} {acc:>6.4f} {hd95_str}")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    np.random.seed(42)
    evaluator = SegmentationEvaluator()

    for _ in range(5):
        gt = np.random.randint(0, 21, (256, 256))
        pred = gt.copy()
        noise_mask = np.random.rand(256, 256) < 0.2
        pred[noise_mask] = np.random.randint(0, 21, noise_mask.sum())
        gt[np.random.rand(256, 256) < 0.05] = 255
        evaluator.update(pred, gt, compute_hd95=True)

    results = evaluator.compute()
    evaluator.print_results(results)
