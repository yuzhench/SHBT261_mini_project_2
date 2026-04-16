import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


BACKBONE_IDS = {
    "mit-b0": "nvidia/mit-b0",
    "mit-b2": "nvidia/mit-b2",
}


class SegFormer(nn.Module):
    def __init__(self, backbone: str = "mit-b0",
                 num_classes: int = 21, pretrained: bool = True):
        super().__init__()
        assert backbone in BACKBONE_IDS, f"backbone must be one of {list(BACKBONE_IDS)}"

        model_id = BACKBONE_IDS[backbone]
        # ignore_mismatched_sizes lets us swap the 150-class head for our 21-class one
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_id,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        ) if pretrained else SegformerForSemanticSegmentation(
            SegformerForSemanticSegmentation.config_class.from_pretrained(
                model_id, num_labels=num_classes
            )
        )
        self.backbone = backbone
        self.num_classes = num_classes

    def forward(self, x):
        h, w = x.shape[2], x.shape[3]
        outputs = self.model(pixel_values=x)
        logits = outputs.logits  # comes out at H/4 × W/4
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return logits

    def encoder_parameters(self):
        return self.model.segformer.parameters()

    def decoder_parameters(self):
        return self.model.decode_head.parameters()


if __name__ == "__main__":
    for backbone in ["mit-b0", "mit-b2"]:
        model = SegFormer(backbone=backbone, num_classes=21, pretrained=False)
        x = torch.randn(2, 3, 256, 256)
        out = model(x)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{backbone}: output={out.shape}  params={params:.1f}M")
