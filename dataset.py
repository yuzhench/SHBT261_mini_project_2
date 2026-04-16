import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import VOCSegmentation
from torchvision import transforms
from PIL import Image


VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningTable", "dog", "horse", "motorbike", "person",
    "pottedPlant", "sheep", "sofa", "train", "tvMonitor",
]
NUM_CLASSES = len(VOC_CLASSES)
IGNORE_INDEX = 255  # boundary pixels


class SegmentationTransform:
    def __init__(self, image_size=256, augment=False):
        self.image_size = image_size
        self.augment = augment
        self.img_normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __call__(self, image, mask):
        image = transforms.functional.resize(
            image, (self.image_size, self.image_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        )
        mask = transforms.functional.resize(
            mask, (self.image_size, self.image_size),
            interpolation=transforms.InterpolationMode.NEAREST,
        )

        if self.augment:
            if torch.rand(1) > 0.5:
                image = transforms.functional.hflip(image)
                mask = transforms.functional.hflip(mask)

            # pad then random crop back — keeps spatial alignment with mask
            pad = self.image_size // 8
            image = transforms.functional.pad(image, pad)
            mask = transforms.functional.pad(mask, pad, fill=IGNORE_INDEX)
            i, j, h, w = transforms.RandomCrop.get_params(
                image, output_size=(self.image_size, self.image_size)
            )
            image = transforms.functional.crop(image, i, j, h, w)
            mask = transforms.functional.crop(mask, i, j, h, w)

            image = transforms.functional.adjust_brightness(image, 0.8 + torch.rand(1).item() * 0.4)
            image = transforms.functional.adjust_contrast(image, 0.8 + torch.rand(1).item() * 0.4)
            image = transforms.functional.adjust_saturation(image, 0.8 + torch.rand(1).item() * 0.4)

        image = transforms.functional.to_tensor(image)
        image = self.img_normalize(image)

        # NOTE: PILToTensor-equivalent so class labels stay integer (don't use to_tensor here)
        mask = torch.from_numpy(np.array(mask, dtype=np.int64))
        return image, mask


class VOCSegDataset(torch.utils.data.Dataset):
    def __init__(self, root: str, split: str = "train",
                 augment: bool = False, image_size: int = 256):
        assert split in ("train", "val")
        self.base = VOCSegmentation(
            root=root,
            year="2007",
            image_set=split,
            download=False,
        )
        self.transform = SegmentationTransform(image_size=image_size, augment=augment)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        image, mask = self.base[idx]
        image, mask = self.transform(image, mask)
        return image, mask


def get_dataloaders(
    root: str,
    image_size: int = 256,
    batch_size_train: int = 16,
    batch_size_val: int = 16,
    num_workers: int = 4,
    augment_train: bool = True,
):
    train_dataset = VOCSegDataset(root, split="train", augment=augment_train, image_size=image_size)
    val_dataset = VOCSegDataset(root, split="val", augment=False, image_size=image_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size_val,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(f"Train samples : {len(train_dataset)}")
    print(f"Val   samples : {len(val_dataset)}")
    return train_loader, val_loader


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    ROOT = "./data/VOCtrainval_06-Nov-2007"
    train_loader, val_loader = get_dataloaders(ROOT, batch_size_train=4, batch_size_val=4)

    images, masks = next(iter(train_loader))
    print(f"Image batch : {images.shape}  dtype={images.dtype}")
    print(f"Mask  batch : {masks.shape}   dtype={masks.dtype}")
    print(f"Unique mask values: {masks.unique().tolist()}")

    img = images[0].permute(1, 2, 0).numpy()
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)

    mask = masks[0].numpy()
    mask_vis = mask.copy()
    mask_vis[mask_vis == 255] = 0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    ax1.imshow(img); ax1.set_title("Image"); ax1.axis("off")
    ax2.imshow(mask_vis, cmap="tab20", vmin=0, vmax=20); ax2.set_title("Mask"); ax2.axis("off")
    plt.tight_layout()
    plt.savefig("results/dataset_sample.png", dpi=100)
    print("Saved results/dataset_sample.png")
