from dataset import VOC_CLASSES


VOC_NAME_TO_ID = {name: i for i, name in enumerate(VOC_CLASSES)}

# COCO name → VOC class id. None / missing = drop (not in VOC).
COCO_TO_VOC_ID = {
    "airplane"     : 1,   # aeroplane
    "bicycle"      : 2,
    "bird"         : 3,
    "boat"         : 4,
    "bottle"       : 5,
    "bus"          : 6,
    "car"          : 7,
    "cat"          : 8,
    "chair"        : 9,
    "cow"          : 10,
    "dining table" : 11,  # diningTable
    "dog"          : 12,
    "horse"        : 13,
    "motorcycle"   : 14,  # motorbike
    "person"       : 15,
    "potted plant" : 16,  # pottedPlant
    "sheep"        : 17,
    "couch"        : 18,  # sofa
    "train"        : 19,
    "tv"           : 20,  # tvMonitor
}

# 20 VOC class names (no background) — used as text prompts for open-vocab detectors
VOC_TEXT_PROMPTS = VOC_CLASSES[1:]

# Grounding DINO wants "class1 . class2 . class3 ." as one string
GDINO_PROMPT = " . ".join(VOC_TEXT_PROMPTS) + " ."


def voc_label_to_id(label: str) -> int:
    label = label.lower().strip()

    for i, name in enumerate(VOC_CLASSES):
        if label == name.lower():
            return i

    if label in COCO_TO_VOC_ID:
        return COCO_TO_VOC_ID[label]

    # partial-match fallback for e.g. "airplane flying" → "aeroplane"
    for i, name in enumerate(VOC_CLASSES):
        if label in name.lower() or name.lower() in label:
            return i

    return 0  # background / unknown
