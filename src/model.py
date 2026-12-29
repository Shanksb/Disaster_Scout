"""Step 5: Define the PyTorch change-detection segmentation model and loss function.

Key concepts:
1. U-Net architecture (via `segmentation-models-pytorch`):
   - Encoder (backbone like ResNet34 or EfficientNet-B0): shrinks the image to
     understand *what* is in the scene (roads, water, rubble, roofs).
   - Decoder: expands back to full resolution (H x W) to label *every pixel*.
   - Skip connections: copy sharp edges from early encoder layers into the decoder
     so building outlines and road debris stay crisp.
2. Transfer learning (`encoder_weights="imagenet"`):
   - Starts from a backbone already trained to recognize edges, textures, and shapes.
   - `in_channels=6` lets it read BOTH before (3 ch) and after (3 ch) stacked together.
3. Logits -> Probabilities -> Predicted Class:
   - Model outputs raw scores ("logits") of shape (Batch, 4, H, W).
   - `torch.softmax(logits, dim=1)` turns scores into probabilities summing to 1.0
     (we'll reuse the max probability in Step 7 for confidence overlays!).
   - `logits.argmax(dim=1)` picks the winning class ID (0, 1, 2, or 3) per pixel.
4. Combined Loss (Cross-Entropy + Dice):
   - Cross-Entropy teaches each pixel which class is right.
   - Dice Loss measures overlap per class, so rare classes like Blocked Road (0.85%)
     still get a strong learning signal instead of being ignored!
"""

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


def build_model(
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 6,
    num_classes: int = 4,
) -> nn.Module:
    """Create a U-Net segmentation model for paired before/after images."""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
    )
    return model


class CombinedSegmentationLoss(nn.Module):
    """Equal blend of Cross-Entropy Loss and multiclass Dice Loss."""

    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss()
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce(logits, targets) + self.dice_weight * self.dice(logits, targets)


def sanity_check(encoder_name: str = "resnet34") -> None:
    """Quick shape test using random fake tensors (run this in Colab to verify setup)."""
    model = build_model(encoder_name=encoder_name, encoder_weights=None)
    model.eval()

    # Fake batch of 2 paired 256x256 tiles: (Batch=2, Channels=6, Height=256, Width=256)
    fake_images = torch.randn(2, 6, 256, 256)
    fake_masks = torch.randint(0, 4, (2, 256, 256))

    with torch.no_grad():
        logits = model(fake_images)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        loss = CombinedSegmentationLoss()(logits, fake_masks)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: U-Net ({encoder_name}) | Parameters: {n_params:.1f}M")
    print(f"Input shape:      {tuple(fake_images.shape)}  (B, 6=before+after RGB, H, W)")
    print(f"Logits shape:     {tuple(logits.shape)}  (B, 4 classes, H, W)")
    print(f"Predicted mask:   {tuple(preds.shape)}     (B, H, W) values in {preds.unique().tolist()}")
    print(f"Sample max prob:  {probs.max(dim=1).values.mean().item():.3f} (low before training, climbs toward ~0.9+)")
    print(f"Initial loss:     {loss.item():.3f}")


if __name__ == "__main__":
    sanity_check()
