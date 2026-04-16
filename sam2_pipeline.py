from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from dataset import VOC_CLASSES, NUM_CLASSES


@dataclass
class Detection:
    box: List[float]   # [x1, y1, x2, y2] in pixel coords
    class_id: int      # VOC class id, 1-20 (0 = background, never returned)
    score: float
    label: str = ""

    def __post_init__(self):
        if not self.label and 0 <= self.class_id < NUM_CLASSES:
            self.label = VOC_CLASSES[self.class_id]

    @property
    def box_np(self) -> np.ndarray:
        return np.array(self.box, dtype=np.float32)


CHECKPOINT_TO_CFG = {
    "sam2.1_hiera_tiny.pt":      "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2.1_hiera_small.pt":     "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_base_plus.pt": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_large.pt":     "configs/sam2.1/sam2.1_hiera_l.yaml",
}


class SAM2Pipeline:
    def __init__(
        self,
        checkpoint: str = "checkpoints/sam2/sam2.1_hiera_base_plus.pt",
        model_cfg: Optional[str] = None,
        device: Optional[str] = None,
        score_threshold: float = 0.0,   # no re-filtering; trust the detector's own threshold
    ):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.score_threshold = score_threshold

        if model_cfg is None:
            ckpt_name = os.path.basename(checkpoint)
            assert ckpt_name in CHECKPOINT_TO_CFG, (
                f"Cannot infer config for '{ckpt_name}'. Known: {list(CHECKPOINT_TO_CFG)}"
            )
            model_cfg = CHECKPOINT_TO_CFG[ckpt_name]

        print(f"Loading SAM2: {os.path.basename(checkpoint)}  cfg={model_cfg}")
        sam2_model = build_sam2(model_cfg, checkpoint, device=self.device)
        self.predictor = SAM2ImagePredictor(sam2_model)
        print("SAM2 loaded.")

    def predict(self, image_np: np.ndarray, detections: List[Detection]) -> np.ndarray:
        h, w = image_np.shape[:2]
        seg_map = np.zeros((h, w), dtype=np.int64)

        detections = [d for d in detections if d.score >= self.score_threshold]
        if not detections:
            return seg_map

        # paint lowest-score first so highest-score wins in overlap regions
        detections = sorted(detections, key=lambda d: d.score)

        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16):
            self.predictor.set_image(image_np)

            for det in detections:
                box = det.box_np
                masks, scores, _ = self.predictor.predict(
                    box=box,
                    multimask_output=False,
                )
                binary_mask = masks[0].astype(bool)   # [H, W]
                seg_map[binary_mask] = det.class_id

        return seg_map

    def predict_dataset(
        self,
        detector,
        image_dir: str,
        image_ids: List[str],
        image_size: int = 256,
    ) -> List[np.ndarray]:
        predictions = []
        for i, img_id in enumerate(image_ids):
            img_path = os.path.join(image_dir, f"{img_id}.jpg")
            image_pil = Image.open(img_path).convert("RGB")
            image_pil = image_pil.resize((image_size, image_size), Image.BILINEAR)
            image_np = np.array(image_pil, dtype=np.uint8)

            detections = detector.detect(image_np)
            seg_map = self.predict(image_np, detections)
            predictions.append(seg_map)

            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1}/{len(image_ids)} images")

        return predictions


def load_val_image_ids(voc_root: str) -> List[str]:
    split_file = os.path.join(
        voc_root, "VOCdevkit", "VOC2007",
        "ImageSets", "Segmentation", "val.txt"
    )
    with open(split_file) as f:
        return [line.strip() for line in f if line.strip()]


def seg_map_to_tensor(seg_map: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(seg_map).long()


if __name__ == "__main__":
    CHECKPOINT = "checkpoints/sam2/sam2.1_hiera_base_plus.pt"

    if not os.path.exists(CHECKPOINT):
        print(f"Checkpoint not found: {CHECKPOINT}")
        exit(1)

    pipeline = SAM2Pipeline(checkpoint=CHECKPOINT)

    dummy_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    fake_dets = [
        Detection(box=[20, 20, 120, 200], class_id=15, score=0.9),  # person
        Detection(box=[130, 50, 230, 180], class_id=8,  score=0.8), # cat
    ]

    seg_map = pipeline.predict(dummy_image, fake_dets)
    print(f"Output seg_map shape: {seg_map.shape}")
    print(f"Unique classes: {np.unique(seg_map).tolist()}")
