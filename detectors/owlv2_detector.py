from __future__ import annotations
from typing import List

import numpy as np
import torch
from PIL import Image
from transformers import Owlv2Processor, Owlv2ForObjectDetection

from sam2_pipeline import Detection
from detectors.utils import VOC_TEXT_PROMPTS, voc_label_to_id


class OWLv2Detector:
    def __init__(
        self,
        model_id: str = "google/owlv2-base-patch16-ensemble",
        score_threshold: float = 0.1,   # OWLv2 confidence scores tend to be low
        device: str | None = None,
    ):
        self.score_threshold = score_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # OWLv2 expects a list of text-query lists (one per image)
        self.text_queries = [VOC_TEXT_PROMPTS]

        print(f"Loading OWLv2: {model_id}")
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def detect(self, image_np: np.ndarray) -> List[Detection]:
        image_pil = Image.fromarray(image_np)
        h, w = image_np.shape[:2]

        inputs = self.processor(
            text=self.text_queries,
            images=image_pil,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=torch.tensor([[h, w]], device=self.device),
            threshold=self.score_threshold,
            text_labels=self.text_queries,
        )[0]

        detections = []
        label_key = "text_labels" if "text_labels" in results else "labels"
        for box, score, label in zip(
            results["boxes"].cpu().numpy(),
            results["scores"].cpu().numpy(),
            results[label_key],
        ):
            if isinstance(label, str):
                class_name = label
            else:
                class_name = VOC_TEXT_PROMPTS[int(label)]
            voc_id = voc_label_to_id(class_name)
            if voc_id == 0:
                continue

            detections.append(Detection(
                box=box.tolist(),
                class_id=voc_id,
                score=float(score),
                label=class_name,
            ))

        return detections
