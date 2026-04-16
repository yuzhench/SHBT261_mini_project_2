import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from dataset import VOC_CLASSES, NUM_CLASSES
from sam2_pipeline import Detection


VOC_ROOT = "./data/VOCtrainval_06-Nov-2007"
IMAGE_DIR = os.path.join(VOC_ROOT, "VOCdevkit/VOC2007/JPEGImages")
VAL_TXT = os.path.join(VOC_ROOT, "VOCdevkit/VOC2007/ImageSets/Segmentation/val.txt")
OUT_ROOT = "./detections"
IMAGE_SIZE = 256

ALL_DETECTORS = ["yolov8", "faster_rcnn", "grounding_dino", "owlv2"]

np.random.seed(42)
CLASS_COLORS = {
    i: tuple(int(c) for c in np.random.randint(50, 230, 3))
    for i in range(NUM_CLASSES)
}


def load_val_ids() -> list[str]:
    with open(VAL_TXT) as f:
        return [l.strip() for l in f if l.strip()]


def load_image(img_id: str) -> np.ndarray:
    path = os.path.join(IMAGE_DIR, f"{img_id}.jpg")
    img = Image.open(path).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def draw_bboxes(image_np: np.ndarray, detections: list[Detection]) -> np.ndarray:
    img_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.box]
        color = CLASS_COLORS[det.class_id]
        label = f"{det.label} {det.score:.2f}"
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img_bgr, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img_bgr, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def dets_to_json(dets: list[Detection]) -> list[dict]:
    return [{"box": d.box, "class_id": d.class_id,
             "score": round(d.score, 4), "label": d.label}
            for d in dets]


def load_existing_results(json_path: str) -> dict[str, list]:
    if os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)
    return {}


def append_result(json_path: str, img_id: str, dets: list[Detection]):
    # incremental save — safe to Ctrl+C between images without losing work
    data = load_existing_results(json_path)
    data[img_id] = dets_to_json(dets)
    with open(json_path, "w") as f:
        json.dump(data, f)


def load_detector(name: str):
    print(f"\n{'='*60}")
    print(f"  Loading detector: {name.upper()}")
    print(f"{'='*60}")

    if name == "yolov8":
        from detectors.yolov8_detector import YOLOv8Detector
        return YOLOv8Detector(model_name="yolov8m.pt", score_threshold=0.3)
    elif name == "faster_rcnn":
        from detectors.faster_rcnn_detector import FasterRCNNDetector
        return FasterRCNNDetector(score_threshold=0.3)
    elif name == "grounding_dino":
        from detectors.grounding_dino_detector import GroundingDINODetector
        return GroundingDINODetector(score_threshold=0.3)
    elif name == "owlv2":
        from detectors.owlv2_detector import OWLv2Detector
        return OWLv2Detector(score_threshold=0.1)
    else:
        raise ValueError(f"Unknown detector: {name}")


def run_detector(name: str, img_ids: list[str]):
    out_dir = os.path.join(OUT_ROOT, name)
    viz_dir = os.path.join(out_dir, "viz")
    json_path = os.path.join(out_dir, "detections.json")
    os.makedirs(viz_dir, exist_ok=True)

    # resume: skip images that are already in the JSON
    existing = load_existing_results(json_path)
    done_ids = set(existing.keys())
    remaining = [i for i in img_ids if i not in done_ids]

    if done_ids:
        print(f"\n  Resume mode: {len(done_ids)}/{len(img_ids)} images already done")
        print(f"  Remaining  : {len(remaining)} images")
    else:
        print(f"\n  Starting fresh: {len(img_ids)} images")

    if not remaining:
        print("  All images already processed. Nothing to do.")
        return

    detector = load_detector(name)
    total_new_dets = 0

    pbar = tqdm(
        remaining,
        desc=f"{name:<16}",
        unit="img",
        total=len(remaining),
        bar_format="{l_bar}{bar:25}{r_bar}",
        file=sys.stdout,
    )

    for img_id in pbar:
        img_np = load_image(img_id)
        dets = detector.detect(img_np)
        total_new_dets += len(dets)

        append_result(json_path, img_id, dets)

        viz = draw_bboxes(img_np, dets)
        Image.fromarray(viz).save(os.path.join(viz_dir, f"{img_id}.jpg"))

        pbar.set_postfix({
            "img": img_id,
            "dets": len(dets),
            "total_new": total_new_dets,
        })

    all_results = load_existing_results(json_path)
    grand_total = sum(len(v) for v in all_results.values())
    print(f"\n  {name}: {grand_total} total detections across {len(all_results)} images "
          f"(avg {grand_total/len(all_results):.1f}/img)")
    print(f"  JSON → {json_path}")
    print(f"  Viz  → {viz_dir}/")

    del detector
    try:
        import torch, gc
        torch.cuda.empty_cache()
        gc.collect()
    except Exception:
        pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--detectors", nargs="+", default=ALL_DETECTORS, choices=ALL_DETECTORS)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    img_ids = load_val_ids()
    os.makedirs(OUT_ROOT, exist_ok=True)

    print(f"Val images : {len(img_ids)}")
    print(f"Detectors  : {args.detectors}")

    for name in args.detectors:
        run_detector(name, img_ids)

    print(f"\n{'='*60}")
    print(f"  Done. Results in {OUT_ROOT}/")
    print(f"{'='*60}")
