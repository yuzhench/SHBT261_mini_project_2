from __future__ import annotations
from typing import List

import numpy as np
import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.transforms.functional import to_tensor

from sam2_pipeline import Detection
from detectors.utils import COCO_TO_VOC_ID


class FasterRCNNDetector:
    def __init__(
        self,
        score_threshold: float = 0.3,
        device: str | None = None,
    ):
        self.score_threshold = score_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print("Loading Faster R-CNN (ResNet50-FPN-V2)...")
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(self.device)
        self.model.eval()

        # torchvision's category list already has "__background__" at index 0,
        # so labels from the model are 1-indexed — use coco_names[label] directly
        self.coco_names = weights.meta["categories"]

    def detect(self, image_np: np.ndarray) -> List[Detection]:
        img_tensor = to_tensor(image_np).to(self.device)

        with torch.no_grad():
            output = self.model([img_tensor])[0]

        boxes = output["boxes"].cpu().numpy()      # [N, 4] xyxy
        labels = output["labels"].cpu().numpy()    # [N]  1-indexed
        scores = output["scores"].cpu().numpy()    # [N]

        detections = []
        for box, label, score in zip(boxes, labels, scores):
            if score < self.score_threshold:
                continue
            if label == 0 or label >= len(self.coco_names):
                continue

            coco_name = self.coco_names[label].lower()
            voc_id = COCO_TO_VOC_ID.get(coco_name)
            if voc_id is None:
                continue

            detections.append(Detection(
                box=box.tolist(),
                class_id=voc_id,
                score=float(score),
            ))

        return detections
