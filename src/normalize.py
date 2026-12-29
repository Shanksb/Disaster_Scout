"""Step 2: Inspect satellite tiles and normalize lighting/haze differences.

Concepts covered:
1. Images as NumPy arrays: shape (height, width, channels), RGB vs OpenCV's BGR.
2. Why raw subtraction (after - before) is tricked by clouds/lighting/exposure.
3. Method A: Per-channel mean/std color matching (fast, matches global brightness/tint).
4. Method B: CLAHE (boosts local contrast gently when haze washes out detail).
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_rgb(path: Path) -> np.ndarray:
    """Load an image from disk and return it as an RGB uint8 NumPy array."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def print_image_stats(name: str, img: np.ndarray) -> None:
    """Print basic shape, range, and average R/G/B brightness."""
    mean_rgb = img.mean(axis=(0, 1))
    std_rgb = img.std(axis=(0, 1))
    print(
        f"{name:18s} | shape={img.shape} | min={img.min():3d} max={img.max():3d} | "
        f"mean RGB=({mean_rgb[0]:5.1f}, {mean_rgb[1]:5.1f}, {mean_rgb[2]:5.1f}) | "
        f"std RGB=({std_rgb[0]:4.1f}, {std_rgb[1]:4.1f}, {std_rgb[2]:4.1f})"
    )


def match_mean_std(
    source: np.ndarray,
    reference: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Shift and scale each R/G/B channel of `source` to match `reference`'s mean and std.

    Formula per channel c:
        normalized = (source_c - mean_src) / std_src * std_ref + mean_ref

    If `valid_mask` is given, only compute stats on valid overlapping pixels
    (so black padded borders after alignment don't skew the brightness!).
    """
    src = source.astype(np.float32)
    ref = reference.astype(np.float32)

    out = np.empty_like(src)
    for c in range(3):
        if valid_mask is not None:
            src_vals = src[:, :, c][valid_mask]
            ref_vals = ref[:, :, c][valid_mask]
        else:
            src_vals = src[:, :, c]
            ref_vals = ref[:, :, c]
        src_mean, src_std = src_vals.mean(), src_vals.std() + 1e-6
        ref_mean, ref_std = ref_vals.mean(), ref_vals.std()
        out[:, :, c] = (src[:, :, c] - src_mean) / src_std * ref_std + ref_mean

    return np.clip(out, 0, 255).astype(np.uint8)


def apply_clahe(img_rgb: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Apply CLAHE on the Lightness (L) channel in LAB color space.

    Why LAB instead of RGB?
    Adjusting only Lightness boosts contrast without distorting natural colors.
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def diff_magnitude(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    """Average absolute RGB difference per pixel (0 = identical, 255 = opposite)."""
    return np.abs(img_a.astype(np.float32) - img_b.astype(np.float32)).mean(axis=2)


def main() -> None:
    data_dir = Path("data/raw")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    before = load_rgb(data_dir / "sample_before.png")
    after_raw = load_rgb(data_dir / "sample_after.png")

    # Normalize lighting on the "after" image to match the "before" image.
    after_matched = match_mean_std(after_raw, before)
    after_clahe = apply_clahe(after_matched)

    print("\n--- Pixel Statistics ---")
    print_image_stats("Before", before)
    print_image_stats("After (raw)", after_raw)
    print_image_stats("After (matched)", after_matched)
    print_image_stats("After (+CLAHE)", after_clahe)

    raw_diff = diff_magnitude(before, after_raw)
    matched_diff = diff_magnitude(before, after_matched)
    print(f"\nMean pixel diff (raw):     {raw_diff.mean():.2f}")
    print(f"Mean pixel diff (matched): {matched_diff.mean():.2f}")
    print("(Notice the drop! Next in Step 3 we will fix the slight shift too.)")

    # Save a side-by-side figure so you can visually inspect the result.
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    panels = [
        (before, "Before (reference)", None),
        (after_raw, "After (raw: haze + dark + shifted)", None),
        (after_matched, "After (mean/std matched)", None),
        (after_clahe, "After (matched + CLAHE)", None),
        (raw_diff, "Diff: |After raw - Before|", "inferno"),
        (matched_diff, "Diff: |After matched - Before|", "inferno"),
    ]
    for ax, (img, title, cmap) in zip(axes.flat, panels):
        if cmap:
            im = ax.imshow(img, cmap=cmap, vmin=0, vmax=90)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle("Step 2: Lighting & Haze Normalization (notice the remaining shift outlines!)", fontsize=12)
    plt.tight_layout()
    out_path = out_dir / "step2_lighting_comparison.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved comparison chart to: {out_path}")


if __name__ == "__main__":
    main()
