"""Step 4a: Generate a small paired change-detection dataset with exact pixel masks.

Folder layout (same layout we'll reuse later for real xBD / SpaceNet tiles!):
    data/dataset/
        train/
            before/tile_000.png ...
            after/tile_000.png  ...
            masks/tile_000.png  ...  (integer class IDs: 0, 1, 2, 3)
        val/
            before/tile_000.png ...
            after/tile_000.png  ...
            masks/tile_000.png  ...

Class IDs:
    0 = Background / Unchanged
    1 = Flooded area
    2 = Building / Structural damage
    3 = Blocked road / Debris
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Human-readable names and RGB colors ONLY for plotting masks (models see IDs 0..3!).
CLASS_NAMES = {
    0: "Background",
    1: "Flooded area",
    2: "Building damage",
    3: "Blocked road",
}
CLASS_COLORS = np.array(
    [
        [20, 24, 30],     # 0: dark gray (unchanged)
        [30, 144, 255],   # 1: bright blue (flood)
        [235, 64, 52],    # 2: red (building damage)
        [245, 185, 42],   # 3: amber (blocked road)
    ],
    dtype=np.uint8,
)


def make_random_tile(
    rng: np.random.Generator, size: int = 256
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one (before_rgb, after_rgb, mask_ids) training example."""
    # Ground base with slight random color variation (grass/soil).
    base_color = rng.integers([60, 88, 50], [105, 130, 82])
    before = np.empty((size, size, 3), dtype=np.uint8)
    before[:, :] = base_color
    before = np.clip(
        before.astype(np.int16) + rng.integers(-12, 13, size=(size, size, 3)), 0, 255
    ).astype(np.uint8)

    # Random river along the bottom strip.
    river_y = int(rng.integers(int(size * 0.72), int(size * 0.88)))
    pts = np.array(
        [
            [0, river_y],
            [size // 3, river_y + int(rng.integers(-16, 17))],
            [(2 * size) // 3, river_y + int(rng.integers(-16, 17))],
            [size, river_y + int(rng.integers(-12, 13))],
            [size, size],
            [0, size],
        ]
    )
    river_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(river_mask, [pts], 1)
    before[river_mask == 1] = rng.integers([30, 72, 112], [52, 98, 145])

    # Random horizontal + vertical road.
    h_road_y = int(rng.integers(int(size * 0.35), int(size * 0.62)))
    v_road_x = int(rng.integers(int(size * 0.25), int(size * 0.75)))
    road_w = 22
    road_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.rectangle(road_mask, (0, h_road_y), (size, h_road_y + road_w), 1, -1)
    cv2.rectangle(road_mask, (v_road_x, 0), (v_road_x + road_w, river_y + 10), 1, -1)
    before[road_mask == 1] = rng.integers([82, 82, 86], [108, 108, 114])

    # Dashed centerlines on roads.
    for x in range(4, size, 22):
        cv2.line(before, (x, h_road_y + road_w // 2), (x + 10, h_road_y + road_w // 2), (218, 215, 200), 1)
    for y in range(4, river_y, 22):
        cv2.line(before, (v_road_x + road_w // 2, y), (v_road_x + road_w // 2, y + 10), (218, 215, 200), 1)

    # Random buildings (avoiding roads and river).
    buildings = []
    for _ in range(18):
        bw = int(rng.integers(22, 44))
        bh = int(rng.integers(22, 44))
        bx = int(rng.integers(8, size - bw - 8))
        by = int(rng.integers(8, river_y - bh - 8))
        if road_mask[by : by + bh, bx : bx + bw].any():
            continue
        if any(
            not (bx + bw + 6 < ox or bx > ox + ow + 6 or by + bh + 6 < oy or by > oy + oh + 6)
            for ox, oy, ow, oh in buildings
        ):
            continue
        buildings.append((bx, by, bw, bh))
        roof_palette = [
            (185, 88, 72),
            (205, 198, 185),
            (158, 164, 174),
            (196, 140, 86),
            (172, 96, 78),
        ]
        color = roof_palette[int(rng.integers(0, len(roof_palette)))]
        cv2.rectangle(before, (bx, by), (bx + bw, by + bh), color, -1)
        cv2.rectangle(before, (bx, by), (bx + bw, by + bh), (52, 52, 56), 1)

    # --- Build AFTER image + ground-truth mask (integer class IDs 0..3) ---
    after = before.copy()
    mask = np.zeros((size, size), dtype=np.uint8)

    # Class 1: Flood expansion above the river (present in ~80% of tiles).
    if rng.random() < 0.8:
        rise = int(rng.integers(22, 65))
        flood_poly = pts.copy()
        flood_poly[:4, 1] = np.clip(flood_poly[:4, 1] - rise, 0, size - 1)
        flood_zone = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(flood_zone, [flood_poly], 1)
        # Only NEW water (not the original river!) counts as flooded change.
        new_flood = (flood_zone == 1) & (river_mask == 0)
        muddy = np.array(rng.integers([58, 90, 104], [86, 114, 128]), dtype=np.float32)
        after[new_flood] = np.clip(
            0.75 * muddy + 0.25 * after[new_flood].astype(np.float32), 0, 255
        ).astype(np.uint8)
        mask[new_flood] = 1

    # Class 2: Building / structural damage (1 to 3 randomly chosen buildings).
    if buildings and rng.random() < 0.85:
        n_dmg = int(rng.integers(1, min(3, len(buildings)) + 1))
        chosen = rng.choice(len(buildings), size=n_dmg, replace=False)
        for idx in chosen:
            bx, by, bw, bh = buildings[int(idx)]
            rubble = rng.integers(80, 160, size=(bh, bw, 3), dtype=np.uint8)
            after[by : by + bh, bx : bx + bw] = rubble
            cv2.line(after, (bx + 2, by + 2), (bx + bw - 2, by + bh - 2), (48, 44, 40), 2)
            mask[by : by + bh, bx : bx + bw] = 2

    # Class 3: Blocked road / debris (present in ~75% of tiles).
    if rng.random() < 0.75:
        cx = int(rng.integers(32, size - 32))
        cy = h_road_y + road_w // 2
        rx = int(rng.integers(14, 24))
        ry = int(rng.integers(9, 14))
        debris_mask = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(debris_mask, (cx, cy), (rx, ry), int(rng.integers(-20, 21)), 0, 360, 1, -1)
        debris_color = rng.integers([105, 86, 64], [142, 118, 92])
        after[debris_mask == 1] = debris_color
        # Add rough pebble noise to debris.
        pebble = rng.integers(-18, 19, size=(size, size, 3))
        after[debris_mask == 1] = np.clip(
            after[debris_mask == 1].astype(np.int16) + pebble[debris_mask == 1], 0, 255
        ).astype(np.uint8)
        mask[debris_mask == 1] = 3

    # Mild random lighting/tint difference (simulates real satellite days after alignment).
    gain = rng.uniform(0.88, 1.12, size=(1, 1, 3))
    bias = rng.uniform(-12, 14, size=(1, 1, 3))
    after = np.clip(after.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

    return before, after, mask


def save_split(out_root: Path, split: str, count: int, seed: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    for sub in ("before", "after", "masks"):
        (out_root / split / sub).mkdir(parents=True, exist_ok=True)

    preview_samples = []
    pixel_counts = np.zeros(4, dtype=np.int64)

    for i in range(count):
        before, after, mask = make_random_tile(rng)
        name = f"tile_{i:03d}.png"
        cv2.imwrite(str(out_root / split / "before" / name), cv2.cvtColor(before, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out_root / split / "after" / name), cv2.cvtColor(after, cv2.COLOR_RGB2BGR))
        # Save mask as a single-channel PNG of raw integers (0, 1, 2, 3) — NO colors!
        cv2.imwrite(str(out_root / split / "masks" / name), mask)

        for cls_id in range(4):
            pixel_counts[cls_id] += int((mask == cls_id).sum())
        if i < 3:
            preview_samples.append((before, after, mask))

    total = pixel_counts.sum()
    print(f"\n[{split}] Generated {count} paired tiles:")
    for cls_id, name in CLASS_NAMES.items():
        pct = 100.0 * pixel_counts[cls_id] / total
        print(f"  Class {cls_id} ({name:15s}): {pct:5.2f}% of pixels")

    return preview_samples


def main() -> None:
    dataset_root = Path("data/dataset")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = save_split(dataset_root, "train", count=64, seed=101)
    save_split(dataset_root, "val", count=16, seed=202)

    # Save a visual preview of 3 examples: Before | After | Colorized Mask.
    fig, axes = plt.subplots(3, 3, figsize=(10, 9.5))
    for row, (before, after, mask) in enumerate(train_samples):
        axes[row, 0].imshow(before)
        axes[row, 1].imshow(after)
        axes[row, 2].imshow(CLASS_COLORS[mask])
        for col in range(3):
            axes[row, col].axis("off")

    axes[0, 0].set_title("Before (RGB)", fontsize=11)
    axes[0, 1].set_title("After (RGB)", fontsize=11)
    axes[0, 2].set_title("Mask (0=bg, 1=flood, 2=bldg, 3=road)", fontsize=11)

    fig.suptitle("Step 4: Sample Paired Tiles & Ground-Truth Segmentation Masks", fontsize=12)
    plt.tight_layout()
    preview_path = out_dir / "step4_dataset_sample.png"
    plt.savefig(preview_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved preview chart to: {preview_path}")


if __name__ == "__main__":
    main()
