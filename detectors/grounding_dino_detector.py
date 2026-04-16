from __future__ import annotations
from typing import List

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from sam2_pipeline import Detection
from detectors.utils import VOC_TEXT_PROMPTS, GDINO_PROMPT, voc_label_to_id


class GroundingDINODetector:
    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        score_threshold: float = 0.3,
        device: str | None = None,
    ):
        self.score_threshold = score_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.text_prompt = GDINO_PROMPT

        print(f"Loading Grounding DINO: {model_id}")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self.model = self.model.to(self.device)
        self.model.eval()

    def detect(self, image_np: np.ndarray) -> List[Detection]:
        image_pil = Image.fromarray(image_np)

        inputs = self.processor(
            images=image_pil,
            text=self.text_prompt,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # post-process converts normalized [cx cy w h] → absolute xyxy
        h, w = image_np.shape[:2]
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.score_threshold,
            text_threshold=self.score_threshold,
            target_sizes=[(h, w)],
        )[0]

        detections = []
        # transformers 5.x uses "text_labels" (strings); older versions use "labels" (ints)
        label_key = "text_labels" if "text_labels" in results else "labels"
        for box, score, label in zip(
            results["boxes"].cpu().numpy(),
            results["scores"].cpu().numpy(),
            results[label_key],
        ):
            voc_id = voc_label_to_id(label)
            if voc_id == 0:
                continue

            detections.append(Detection(
                box=box.tolist(),
                class_id=voc_id,
                score=float(score),
                label=label,
            ))

        return detections
