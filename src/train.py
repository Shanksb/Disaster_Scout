"""Step 6: Train and evaluate the U-Net change-detection model.

Run this in Google Colab (with a free T4 GPU) using:
    python src/train.py --epochs 15 --batch-size 8 --encoder resnet34

Core PyTorch training concepts:
1. DataLoader       -> feeds small batches of tiles (and shuffles train order).
2. Training step    -> forward pass -> compute loss -> backward() -> optimizer.step().
3. Validation step  -> model.eval() + torch.no_grad() (grade on UNSEEN tiles).
4. IoU metric       -> intersection / union per class (honest even with class imbalance!).
5. Checkpointing    -> save weights ONLY when validation mean IoU hits a new best.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import DisasterChangeDataset
from model import CombinedSegmentationLoss, build_model

CLASS_NAMES = ["Background", "Flooded area", "Building damage", "Blocked road"]
CLASS_COLORS = np.array(
    [
        [20, 24, 30],     # 0: Background
        [30, 144, 255],   # 1: Flooded area
        [235, 64, 52],    # 2: Building damage
        [245, 185, 42],   # 3: Blocked road
    ],
    dtype=np.uint8,
)


def compute_iou_stats(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Return per-class (intersection, union) pixel counts for a batch."""
    inter = np.zeros(num_classes, dtype=np.int64)
    union = np.zeros(num_classes, dtype=np.int64)
    for c in range(num_classes):
        p = preds == c
        t = targets == c
        inter[c] = int((p & t).sum().item())
        union[c] = int((p | t).sum().item())
    return inter, union


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()          # 1. Clear old gradients
        logits = model(images)         # 2. Forward pass (predict scores)
        loss = criterion(logits, masks)# 3. Measure mistake
        loss.backward()                # 4. Backpropagation (who caused the mistake?)
        optimizer.step()               # 5. Nudge weights to do better

        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    num_classes: int = 4,
) -> tuple[float, np.ndarray, float]:
    model.eval()
    running_loss = 0.0
    total_inter = np.zeros(num_classes, dtype=np.int64)
    total_union = np.zeros(num_classes, dtype=np.int64)

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        running_loss += loss.item() * images.size(0)

        preds = logits.argmax(dim=1)
        inter, union = compute_iou_stats(preds, masks, num_classes=num_classes)
        total_inter += inter
        total_union += union

    val_loss = running_loss / len(loader.dataset)
    ious = np.where(total_union > 0, total_inter / np.maximum(total_union, 1), np.nan)
    mean_iou = float(np.nanmean(ious))
    return val_loss, ious, mean_iou


def save_training_curves(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=4)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", marker="o", markersize=4)
    ax1.set_title("Loss (lower is better)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CE + Dice Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["val_miou"], label="Mean IoU", color="black", linewidth=2.2)
    ious_arr = np.array(history["val_class_ious"])  # (epochs, 4)
    for c, name in enumerate(CLASS_NAMES):
        ax2.plot(epochs, ious_arr[:, c], label=name, linestyle="--", alpha=0.85)
    ax2.set_title("Validation IoU (higher is better, max 1.0)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("IoU")
    ax2.set_ylim(0, 1.05)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle("Step 6: Training & Validation Progress", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_val_predictions(
    model: torch.nn.Module,
    dataset: DisasterChangeDataset,
    device: torch.device,
    out_dir: Path,
    num_samples: int = 3,
) -> None:
    model.eval()
    n = min(num_samples, len(dataset))
    fig, axes = plt.subplots(n, 5, figsize=(16, 3.3 * n), constrained_layout=True)
    if n == 1:
        axes = axes[np.newaxis, :]

    export_payload = None
    for row in range(n):
        image_t, mask_t = dataset[row]
        logits = model(image_t.unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred = probs.max(dim=0)

        before = (image_t[:3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        after = (image_t[3:6].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        true_np = mask_t.numpy().astype(np.uint8)
        pred_np = pred.cpu().numpy().astype(np.uint8)
        conf_np = conf.cpu().numpy().astype(np.float32)
        error_np = (pred_np != true_np).astype(np.uint8)

        if row == 0:
            export_payload = {
                "before": before,
                "after": after,
                "true_mask": true_np,
                "pred_mask": pred_np,
                "confidence": conf_np,
                "probs": probs.cpu().numpy().astype(np.float32),
            }

        axes[row, 0].imshow(before)
        axes[row, 1].imshow(after)
        axes[row, 2].imshow(CLASS_COLORS[true_np])
        axes[row, 3].imshow(CLASS_COLORS[pred_np])
        im = axes[row, 4].imshow(conf_np, cmap="viridis", vmin=0.25, vmax=1.0)
        # Overlay prediction mistakes in bright red outline so failures pop out!
        if error_np.any() and not error_np.all():
            axes[row, 4].contour(error_np, levels=[0.5], colors="red", linewidths=0.8)

        for col in range(5):
            axes[row, col].axis("off")

        if row == 0:
            axes[0, 0].set_title("Before")
            axes[0, 1].set_title("After")
            axes[0, 2].set_title("Ground Truth")
            axes[0, 3].set_title("Prediction")
            axes[0, 4].set_title("Confidence (red = error)")

    fig.colorbar(im, ax=axes[:, 4], fraction=0.025, pad=0.02, label="Max probability")
    fig.suptitle("Step 6: Validation Predictions, Confidence & Failure Zones", fontsize=12)
    plt.savefig(out_dir / "step6_val_predictions.png", dpi=150)
    plt.close(fig)

    # Save one compact prediction bundle (~200 KB) so Step 7 can run locally in VS Code!
    if export_payload is not None:
        np.savez_compressed(out_dir / "sample_prediction.npz", **export_payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net disaster change detection model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/dataset"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device} | Encoder: {args.encoder}")

    train_ds = DisasterChangeDataset(args.data_dir / "train", augment=True)
    val_ds = DisasterChangeDataset(args.data_dir / "val", augment=False)
    print(f"Dataset size -> train: {len(train_ds)} tiles | val: {len(val_ds)} tiles")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(encoder_name=args.encoder, encoder_weights="imagenet").to(device)
    criterion = CombinedSegmentationLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_miou = -1.0
    best_path = args.save_dir / "best_model.pth"
    history = {"train_loss": [], "val_loss": [], "val_miou": [], "val_class_ious": []}

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, class_ious, val_miou = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_miou"].append(val_miou)
        history["val_class_ious"].append(class_ious.tolist())

        iou_str = " | ".join(f"{name[:4]}={iou:.2f}" for name, iou in zip(CLASS_NAMES, class_ious))
        marker = ""
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(
                {
                    "epoch": epoch,
                    "encoder_name": args.encoder,
                    "val_miou": best_miou,
                    "class_names": CLASS_NAMES,
                    "state_dict": model.state_dict(),
                },
                best_path,
            )
            marker = "  <-- saved best!"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.3f} | val_loss={val_loss:.3f} | "
            f"mIoU={val_miou:.3f} ({iou_str}){marker}"
        )

    # Reload best weights to generate final charts and export sample prediction bundle.
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])

    save_training_curves(history, args.out_dir / "step6_training_curves.png")
    save_val_predictions(model, val_ds, device, args.out_dir, num_samples=3)

    print(f"\nDone! Best Val mIoU: {best_miou:.3f} (epoch {checkpoint['epoch']})")
    print(f"Saved weights:      {best_path}")
    print(f"Saved charts:       {args.out_dir / 'step6_training_curves.png'}")
    print(f"                    {args.out_dir / 'step6_val_predictions.png'}")
    print(f"Saved Step 7 pack:  {args.out_dir / 'sample_prediction.npz'}")


if __name__ == "__main__":
    main()
