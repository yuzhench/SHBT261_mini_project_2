import argparse
import os
import time
import json

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_dataloaders, NUM_CLASSES, IGNORE_INDEX
from models.segformer import SegFormer
from train_unet import compute_iou_per_class, compute_pixel_accuracy


def train_one_epoch(model, loader, optimizer, scaler, device):
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast():
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    total_loss = 0.0
    iou_sum = torch.zeros(NUM_CLASSES).to(device)
    present_sum = torch.zeros(NUM_CLASSES, dtype=torch.long).to(device)
    pixel_acc_sum = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with autocast():
            logits = model(images)
            loss = criterion(logits, masks)

        preds = logits.argmax(dim=1)
        iou, present = compute_iou_per_class(preds, masks, NUM_CLASSES)
        iou_sum += iou
        present_sum += present.long()
        pixel_acc_sum += compute_pixel_accuracy(preds, masks)
        total_loss += loss.item()

    n = len(loader)
    mean_iou = iou_sum / (present_sum.float() + 1e-6)
    mean_iou = mean_iou[present_sum > 0].mean().item()
    pixel_acc = pixel_acc_sum / n
    val_loss = total_loss / n
    return val_loss, mean_iou, pixel_acc


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone",    default="mit-b0", choices=["mit-b0", "mit-b2"])
    p.add_argument("--data_root",   default="./data/VOCtrainval_06-Nov-2007")
    p.add_argument("--image_size",  type=int, default=256)
    p.add_argument("--batch_size",  type=int, default=None)
    p.add_argument("--epochs",      type=int, default=50)
    p.add_argument("--lr",          type=float, default=6e-5,
                   help="decoder LR (encoder gets 0.1x)")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_dir",    default="./checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.batch_size is None:
        args.batch_size = 16 if args.backbone == "mit-b0" else 8

    run_name = f"segformer_{args.backbone}"
    save_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"Run: {run_name}  |  batch={args.batch_size}")

    train_loader, val_loader = get_dataloaders(
        root=args.data_root,
        image_size=args.image_size,
        batch_size_train=args.batch_size,
        batch_size_val=args.batch_size,
        num_workers=args.num_workers,
        augment_train=True,
    )

    model = SegFormer(backbone=args.backbone, num_classes=NUM_CLASSES, pretrained=True).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters: {params:.1f}M")

    # encoder 0.1x lr (fine-tune), decoder full lr (fresh head)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder_parameters(), "lr": args.lr * 0.1, "weight_decay": 0.01},
        {"params": model.decoder_parameters(), "lr": args.lr,       "weight_decay": 0.01},
    ])
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    scaler = GradScaler()

    best_miou = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device)
        val_loss, miou, pix_acc = validate(model, val_loader, device)
        scheduler.step()
        elapsed = time.time() - t0

        log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "mIoU": round(miou, 4),
            "pixel_acc": round(pix_acc, 4),
            "time_s": round(elapsed, 1),
        }
        history.append(log)
        print(f"[{epoch:03d}/{args.epochs}] "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"mIoU={miou:.4f}  acc={pix_acc:.4f}  ({elapsed:.0f}s)")

        if miou > best_miou:
            best_miou = miou
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "miou": miou,
                "args": vars(args),
            }, os.path.join(save_dir, "best.pth"))
            print(f"  → saved best checkpoint (mIoU={miou:.4f})")

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "args": vars(args),
        }, os.path.join(save_dir, "last.pth"))

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nDone. Best mIoU: {best_miou:.4f}")
    print(f"Checkpoints saved to: {save_dir}")


if __name__ == "__main__":
    main()
