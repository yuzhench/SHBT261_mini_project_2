from __future__ import annotations
from typing import List

import numpy as np
import torch

from sam2_pipeline import Detection
from detectors.utils import COCO_TO_VOC_ID


class YOLOv8Detector:
    def __init__(
        self,
        model_name: str = "yolov8m.pt",
        score_threshold: float = 0.3,
        device: str | None = None,
    ):
        from ultralytics import YOLO

        self.score_threshold = score_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading YOLOv8: {model_name}")
        self.model = YOLO(model_name)
        self.model.to(self.device)

        # {coco_id: coco_name}
        self.coco_id_to_name = self.model.names

    def detect(self, image_np: np.ndarray) -> List[Detection]:
        results = self.model(
            image_np,
            conf=self.score_threshold,
            verbose=False,
        )[0]

        detections = []
        for box in results.boxes:
            coco_name = self.coco_id_to_name[int(box.cls)]
            voc_id = COCO_TO_VOC_ID.get(coco_name.lower())
            if voc_id is None:
                continue  # COCO class not in VOC

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(Detection(
                box=[x1, y1, x2, y2],
                class_id=voc_id,
                score=float(box.conf),
            ))

        return detections
