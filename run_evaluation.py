from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from dataset import VOC_CLASSES, NUM_CLASSES, IGNORE_INDEX
from evaluate import SegmentationEvaluator


VOC_ROOT = "./data/VOCtrainval_06-Nov-2007"
IMAGE_DIR = os.path.join(VOC_ROOT, "VOCdevkit/VOC2007/JPEGImages")
MASK_DIR = os.path.join(VOC_ROOT, "VOCdevkit/VOC2007/SegmentationClass")
VAL_TXT = os.path.join(VOC_ROOT, "VOCdevkit/VOC2007/ImageSets/Segmentation/val.txt")

IMAGE_SIZE = 256
RESULTS_DIR = "./results"
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
PREDS_DIR = os.path.join(RESULTS_DIR, "preds")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DETECTION_DIR = "./detections"


def load_val_data():
    # returns: (image_ids, raw_imgs [HWC uint8], norm_imgs [CHW float], gts [HW int64])
    with open(VAL_TXT) as f:
        image_ids = [l.strip() for l in f if l.strip()]

    raw_imgs, norm_imgs, gts = [], [], []
    for img_id in image_ids:
        img = Image.open(os.path.join(IMAGE_DIR, f"{img_id}.jpg")).convert("RGB")
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        img_np = np.array(img, dtype=np.uint8)
        raw_imgs.append(img_np)

        norm = (img_np.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        norm_imgs.append(torch.from_numpy(norm.transpose(2, 0, 1)).float())

        mask = Image.open(os.path.join(MASK_DIR, f"{img_id}.png"))
        mask = mask.resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
        gts.append(np.array(mask, dtype=np.int64))

    print(f"Loaded {len(image_ids)} val samples.")
    return image_ids, raw_imgs, norm_imgs, gts


@torch.no_grad()
def predict_torch_model(model, norm_imgs, device, desc: str = "") -> list[np.ndarray]:
    model.eval().to(device)
    preds = []
    for img_tensor in tqdm(norm_imgs, desc=desc, unit="img"):
        logits = model(img_tensor.unsqueeze(0).to(device))
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int64)
        preds.append(pred)
    return preds


def predict_sam2(pipeline, detections_dict, image_ids, raw_imgs, desc: str = "") -> list[np.ndarray]:
    from sam2_pipeline import Detection
    preds = []
    for img_id, img in tqdm(list(zip(image_ids, raw_imgs)), desc=desc, unit="img"):
        raw_dets = detections_dict.get(img_id, [])
        dets = [Detection(box=d["box"], class_id=d["class_id"],
                          score=d["score"], label=d.get("label", ""))
                for d in raw_dets]
        seg = pipeline.predict(img, dets)
        preds.append(seg.astype(np.int64))
    return preds


def evaluate_and_save(
    model_name: str,
    preds: list[np.ndarray],
    gts: list[np.ndarray],
    image_ids: list[str],
    compute_hd95: bool = True,
) -> dict:
    evaluator = SegmentationEvaluator()
    for p, g in tqdm(list(zip(preds, gts)),
                     desc=f"{model_name} metrics", unit="img"):
        evaluator.update(p, g, compute_hd95=compute_hd95)

    results = evaluator.compute()
    results["model"] = model_name

    os.makedirs(METRICS_DIR, exist_ok=True)
    with open(os.path.join(METRICS_DIR, f"{model_name}.json"), "w") as f:
        json.dump(results, f, indent=2)

    # uint8 is enough since class ids are 0..20
    pred_dir = os.path.join(PREDS_DIR, model_name)
    os.makedirs(pred_dir, exist_ok=True)
    for img_id, p in zip(image_ids, preds):
        np.save(os.path.join(pred_dir, f"{img_id}.npy"), p.astype(np.uint8))

    evaluator.print_results(results)
    return results


def load_unet(backbone: str, ckpt_path: str):
    from models.unet import UNet
    model = UNet(backbone=backbone, num_classes=NUM_CLASSES, pretrained=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    print(f"Loaded U-Net ({backbone}) from {ckpt_path}  miou_ckpt={ckpt.get('miou', '?')}")
    return model


def load_segformer(backbone: str, ckpt_path: str):
    from models.segformer import SegFormer
    model = SegFormer(backbone=backbone, num_classes=NUM_CLASSES, pretrained=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    print(f"Loaded SegFormer ({backbone}) from {ckpt_path}  miou_ckpt={ckpt.get('miou', '?')}")
    return model


def write_summary(all_results: dict[str, dict]):
    os.makedirs(METRICS_DIR, exist_ok=True)

    summary_json = {
        m: {k: v for k, v in r.items() if k in
            ("mIoU", "mean_dice", "mean_hd95", "pixel_accuracy",
             "per_class_iou", "per_class_dice",
             "per_class_accuracy", "per_class_hd95")}
        for m, r in all_results.items()
    }
    with open(os.path.join(METRICS_DIR, "summary.json"), "w") as f:
        json.dump(summary_json, f, indent=2)

    lines = [
        "# Evaluation Summary — Pascal VOC 2007 (val)",
        "",
        "| Model | mIoU | Mean Dice | Mean HD95 (px) | Pixel Acc |",
        "|---|---|---|---|---|",
    ]
    for m, r in all_results.items():
        lines.append(
            f"| {m} | {r['mIoU']:.4f} | {r['mean_dice']:.4f} "
            f"| {r['mean_hd95']:.2f} | {r['pixel_accuracy']:.4f} |"
        )
    lines.append("")
    lines.append("## Per-class IoU")
    lines.append("")
    header = "| Class | " + " | ".join(all_results.keys()) + " |"
    sep = "|---|" + "|".join(["---"] * len(all_results)) + "|"
    lines += [header, sep]
    for i, cname in enumerate(VOC_CLASSES):
        row = [cname]
        for r in all_results.values():
            row.append(f"{r['per_class_iou'][i]:.3f}")
        lines.append("| " + " | ".join(row) + " |")

    with open(os.path.join(METRICS_DIR, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"\nSummary → {METRICS_DIR}/summary.{{json,md}}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--models", nargs="+",
        default=[
            "unet_resnet18", "unet_resnet50",
            "segformer_mit-b0", "segformer_mit-b2",
            "sam2_yolov8", "sam2_faster_rcnn",
            "sam2_grounding_dino", "sam2_owlv2",
        ],
    )
    p.add_argument("--no_hd95", action="store_true", help="skip HD95 (slow)")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(PREDS_DIR, exist_ok=True)

    image_ids, raw_imgs, norm_imgs, gts = load_val_data()

    all_results: dict[str, dict] = {}

    torch_specs = {
        "unet_resnet18":    ("unet",      "resnet18", "checkpoints/unet_resnet18/best.pth"),
        "unet_resnet50":    ("unet",      "resnet50", "checkpoints/unet_resnet50/best.pth"),
        "segformer_mit-b0": ("segformer", "mit-b0",   "checkpoints/segformer_mit-b0/best.pth"),
        "segformer_mit-b2": ("segformer", "mit-b2",   "checkpoints/segformer_mit-b2/best.pth"),
    }

    for name in args.models:
        if name not in torch_specs:
            continue
        kind, backbone, ckpt = torch_specs[name]
        if not os.path.exists(ckpt):
            print(f"[skip] {name}: checkpoint not found at {ckpt}")
            continue
        if kind == "unet":
            model = load_unet(backbone, ckpt)
        else:
            model = load_segformer(backbone, ckpt)
        preds = predict_torch_model(model, norm_imgs, device, desc=f"predict {name}")
        all_results[name] = evaluate_and_save(
            name, preds, gts, image_ids, compute_hd95=not args.no_hd95,
        )
        del model
        torch.cuda.empty_cache()

    sam2_specs = {
        "sam2_yolov8":         "yolov8",
        "sam2_faster_rcnn":    "faster_rcnn",
        "sam2_grounding_dino": "grounding_dino",
        "sam2_owlv2":          "owlv2",
    }

    # load SAM2 once, run for every detector variant
    wanted_sam2 = [n for n in args.models if n in sam2_specs]
    if wanted_sam2:
        from sam2_pipeline import SAM2Pipeline
        sam2 = SAM2Pipeline(checkpoint="checkpoints/sam2/sam2.1_hiera_base_plus.pt")

        for name in wanted_sam2:
            det_name = sam2_specs[name]
            det_json = os.path.join(DETECTION_DIR, det_name, "detections.json")
            if not os.path.exists(det_json):
                print(f"[skip] {name}: detections not found at {det_json}")
                continue
            with open(det_json) as f:
                detections_dict = json.load(f)
            preds = predict_sam2(
                sam2, detections_dict, image_ids, raw_imgs,
                desc=f"predict {name}",
            )
            all_results[name] = evaluate_and_save(
                name, preds, gts, image_ids, compute_hd95=not args.no_hd95,
            )

    if all_results:
        write_summary(all_results)

    print("\nAll done.")


if __name__ == "__main__":
    main()
