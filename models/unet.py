import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNetEncoder(nn.Module):
    # channels per stage: [stem, layer1, layer2, layer3, layer4]
    CHANNELS = {
        "resnet18":  [64,  64,  128,  256,  512],
        "resnet50":  [64, 256,  512, 1024, 2048],
    }

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True):
        super().__init__()
        assert backbone in self.CHANNELS, f"backbone must be one of {list(self.CHANNELS)}"
        self.out_channels = self.CHANNELS[backbone]

        weights = "IMAGENET1K_V1" if pretrained else None
        if backbone == "resnet18":
            base = models.resnet18(weights=weights)
        else:
            base = models.resnet50(weights=weights)

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

    def forward(self, x):
        s0 = self.stem(x)     # /4
        s1 = self.layer1(s0)  # /4
        s2 = self.layer2(s1)  # /8
        s3 = self.layer3(s2)  # /16
        s4 = self.layer4(s3)  # /32
        return s0, s1, s2, s3, s4


class UNet(nn.Module):
    def __init__(self, backbone: str = "resnet18",
                 num_classes: int = 21, pretrained: bool = True):
        super().__init__()
        self.encoder = ResNetEncoder(backbone, pretrained=pretrained)
        ch = self.encoder.out_channels

        # UpBlock(bottleneck_ch, skip_ch, out_ch)
        self.up4 = UpBlock(ch[4], ch[3], 256)
        self.up3 = UpBlock(256,   ch[2], 128)
        self.up2 = UpBlock(128,   ch[1],  64)
        self.up1 = UpBlock(64,    ch[0],  64)

        self.head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1),
        )

    def forward(self, x):
        h, w = x.shape[2], x.shape[3]
        s0, s1, s2, s3, s4 = self.encoder(x)

        x = self.up4(s4, s3)   # /16
        x = self.up3(x,  s2)   # /8
        x = self.up2(x,  s1)   # /4
        x = self.up1(x,  s0)   # /4

        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        x = self.head(x)
        return x

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True


if __name__ == "__main__":
    for backbone in ["resnet18", "resnet50"]:
        model = UNet(backbone=backbone, num_classes=21, pretrained=False)
        x = torch.randn(2, 3, 256, 256)
        out = model(x)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{backbone}: output={out.shape}  params={params:.1f}M")
