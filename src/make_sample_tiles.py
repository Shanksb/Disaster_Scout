"""Create a small synthetic before/after satellite tile pair for learning.

Why synthetic first?
- Instant to generate (no multi-GB download yet).
- We KNOW the exact ground truth: which pixels shifted, which got flooded,
  which buildings were damaged, and which road got blocked.
- In Step 4, we'll swap in real disaster datasets (xBD / SpaceNet / Copernicus).
"""

from pathlib import Path

import cv2
import numpy as np


def make_scene(height: int = 512, width: int = 512, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build a top-down toy town scene and return (before_rgb, after_rgb)."""
    rng = np.random.default_rng(seed)

    # Start with earthy green/brown ground texture (shape: H x W x 3, RGB order).
    before = np.zeros((height, width, 3), dtype=np.uint8)
    before[:, :] = [78, 112, 68]
    noise = rng.integers(-10, 11, size=(height, width, 3))
    before = np.clip(before.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add a river along the bottom-left / bottom edge.
    river_pts = np.array([[0, 390], [180, 410], [340, 370], [512, 420], [512, 512], [0, 512]])
    cv2.fillPoly(before, [river_pts], color=(38, 86, 130))

    # Add two main roads (horizontal and vertical).
    cv2.rectangle(before, (0, 220), (width, 256), (92, 92, 96), -1)
    cv2.rectangle(before, (240, 0), (276, 405), (92, 92, 96), -1)
    # Dashed lane markings help visual inspection and alignment later.
    for x in range(10, width, 32):
        cv2.line(before, (x, 238), (x + 14, 238), (220, 218, 200), 2)
    for y in range(10, 390, 32):
        cv2.line(before, (258, y), (258, y + 14), (220, 218, 200), 2)

    # Add simple rectangular buildings with different roof colors.
    buildings = [
        ((50, 60, 110, 115), (185, 88, 72)),
        ((130, 80, 195, 130), (205, 198, 185)),
        ((60, 145, 140, 195), (156, 162, 170)),
        ((310, 55, 390, 120), (190, 100, 78)),
        ((415, 70, 470, 150), (210, 204, 192)),
        ((315, 150, 395, 200), (170, 174, 180)),
        ((70, 285, 145, 345), (196, 140, 86)),
        ((165, 290, 215, 355), (205, 198, 185)),
        ((310, 280, 385, 335), (175, 92, 74)),
        ((410, 290, 475, 355), (180, 184, 190)),
    ]
    for (x1, y1, x2, y2), color in buildings:
        cv2.rectangle(before, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(before, (x1, y1), (x2, y2), (55, 55, 58), 2)

    # Add a few green tree clusters (great texture for testing alignment).
    trees = [(30, 30), (215, 45), (490, 35), (35, 315), (200, 180), (445, 195), (295, 355)]
    for cx, cy in trees:
        cv2.circle(before, (cx, cy), 14, (45, 92, 42), -1)
        cv2.circle(before, (cx - 4, cy - 3), 8, (60, 112, 52), -1)

    # --- Now create the "AFTER disaster" image ---
    after = before.copy()

    # 1. Flooded zone expanding north from the river.
    flood_pts = np.array([[0, 310], [160, 325], [240, 355], [340, 315], [512, 330], [512, 512], [0, 512]])
    flood_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(flood_mask, [flood_pts], 1)
    # Blend muddy floodwater over the ground so it looks natural.
    muddy_water = np.array([72, 102, 116], dtype=np.float32)
    after[flood_mask == 1] = np.clip(
        0.72 * muddy_water + 0.28 * after[flood_mask == 1].astype(np.float32), 0, 255
    ).astype(np.uint8)

    # 2. Structural damage / rubble on two buildings.
    for x1, y1, x2, y2 in [(310, 55, 390, 120), (60, 145, 140, 195)]:
        rubble = rng.integers(85, 155, size=(y2 - y1, x2 - x1, 3), dtype=np.uint8)
        after[y1:y2, x1:x2] = rubble
        cv2.line(after, (x1 + 5, y1 + 5), (x2 - 5, y2 - 5), (50, 46, 42), 3)

    # 3. Blocked road (landslide/debris across the horizontal road).
    cv2.ellipse(after, (360, 238), (38, 22), 12, 0, 360, (124, 102, 78), -1)
    cv2.ellipse(after, (348, 232), (16, 10), -18, 0, 360, (104, 86, 68), -1)

    # 4. Simulate atmospheric haze + darker/cooler lighting on the "after" satellite pass.
    #    This makes naive pixel subtraction fail unless we normalize lighting first!
    after_float = after.astype(np.float32)
    after_float[:, :, 0] = after_float[:, :, 0] * 0.72 + 12  # dimmer Red
    after_float[:, :, 1] = after_float[:, :, 1] * 0.78 + 20  # slightly cooler Green
    after_float[:, :, 2] = after_float[:, :, 2] * 0.85 + 34  # bluish haze
    after = np.clip(after_float, 0, 255).astype(np.uint8)

    # 5. Simulate a slight satellite registration shift: 10 px right, 6 px down.
    #    (We will automatically detect and fix this in Step 3!)
    shift_matrix = np.float32([[1, 0, 10], [0, 1, 6]])
    after = cv2.warpAffine(after, shift_matrix, (width, height), borderMode=cv2.BORDER_REFLECT)

    return before, after


def main() -> None:
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    before_rgb, after_rgb = make_scene()

    # OpenCV saves images in BGR channel order, so convert RGB -> BGR before saving.
    cv2.imwrite(str(out_dir / "sample_before.png"), cv2.cvtColor(before_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "sample_after.png"), cv2.cvtColor(after_rgb, cv2.COLOR_RGB2BGR))

    print("Saved sample tiles to:")
    print(f"  - {out_dir / 'sample_before.png'}  shape={before_rgb.shape}  dtype={before_rgb.dtype}")
    print(f"  - {out_dir / 'sample_after.png'}   shape={after_rgb.shape}  dtype={after_rgb.dtype}")


if __name__ == "__main__":
    main()
