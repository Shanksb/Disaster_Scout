"""Step 3: Align (register) the 'after' satellite image to the 'before' image.

Concepts covered:
1. ORB keypoints & descriptors: finding distinctive corners/edges in both images.
2. Feature matching: pairing up corners that look the same.
3. RANSAC: ignoring outliers (damaged/flooded areas!) so only UNTOUCHED landmarks
   vote on the satellite shift.
4. Warping & valid mask: sliding the 'after' image back into place and marking
   the thin empty strip along the border where no real overlap exists.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from normalize import diff_magnitude, load_rgb, match_mean_std


def align_orb_ransac(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    max_features: int = 2000,
    reproj_threshold: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Align `after_rgb` onto `before_rgb` using ORB keypoints + RANSAC.

    Returns:
        aligned_rgb: the warped 'after' image aligned to 'before'
        valid_mask:  bool array (True where aligned pixels overlap real data)
        info:        dictionary of diagnostic stats + match visualization
    """
    h, w = before_rgb.shape[:2]

    # Step A: ORB works on grayscale intensity (edges/corners), not RGB color.
    gray_before = cv2.cvtColor(before_rgb, cv2.COLOR_RGB2GRAY)
    gray_after = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY)

    # Step B: Detect distinctive corners ("keypoints") and describe their neighborhoods.
    orb = cv2.ORB_create(nfeatures=max_features)
    kp_before, desc_before = orb.detectAndCompute(gray_before, None)
    kp_after, desc_after = orb.detectAndCompute(gray_after, None)

    if desc_before is None or desc_after is None or len(kp_before) < 4 or len(kp_after) < 4:
        raise RuntimeError("Not enough features found to align images.")

    # Step C: Match descriptors. crossCheck=True keeps only mutual best pairs.
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(desc_after, desc_before)
    matches = sorted(matches, key=lambda m: m.distance)

    if len(matches) < 4:
        raise RuntimeError(f"Too few matches ({len(matches)}) found between images.")

    pts_after = np.float32([kp_after[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_before = np.float32([kp_before[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Step D: Use RANSAC to find the shift + tiny rotation/scale agreed upon
    # by the majority of UNTOUCHED landmarks (ignoring rubble/flood outliers!).
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        pts_after,
        pts_before,
        method=cv2.RANSAC,
        ransacReprojThreshold=reproj_threshold,
    )
    if matrix is None or inlier_mask is None:
        raise RuntimeError("RANSAC failed to estimate a valid alignment transform.")

    inliers = inlier_mask.ravel().astype(bool)
    dx, dy = float(matrix[0, 2]), float(matrix[1, 2])
    angle_deg = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))

    # Step E: Warp the 'after' image AND a solid white mask to track valid overlap.
    aligned_rgb = cv2.warpAffine(
        after_rgb, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    ones = np.ones((h, w), dtype=np.uint8)
    valid_mask = cv2.warpAffine(ones, matrix, (w, h), flags=cv2.INTER_NEAREST) > 0

    # Draw up to 40 strongest inlier matches side-by-side for visual learning.
    inlier_matches = [m for m, keep in zip(matches, inliers) if keep][:40]
    match_vis = cv2.drawMatches(
        after_rgb,
        kp_after,
        before_rgb,
        kp_before,
        inlier_matches,
        None,
        matchColor=(0, 230, 120),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    info = {
        "total_matches": len(matches),
        "inliers": int(inliers.sum()),
        "dx_correction": dx,
        "dy_correction": dy,
        "angle_deg": angle_deg,
        "scale": scale,
        "match_vis": match_vis,
    }
    return aligned_rgb, valid_mask, info


def main() -> None:
    raw_dir = Path("data/raw")
    proc_dir = Path("data/processed")
    out_dir = Path("outputs")
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    before = load_rgb(raw_dir / "sample_before.png")
    after_raw = load_rgb(raw_dir / "sample_after.png")

    # 1. Align geometry first (undo satellite shift).
    after_aligned, valid_mask, info = align_orb_ransac(before, after_raw)

    # 2. Match lighting ONLY inside the valid overlapping region (ignoring black borders).
    after_aligned_norm = match_mean_std(after_aligned, before, valid_mask=valid_mask)
    after_raw_norm = match_mean_std(after_raw, before)

    # Compare difference before vs after alignment (ignoring empty border strip).
    diff_before_align = diff_magnitude(before, after_raw_norm)
    diff_after_align = diff_magnitude(before, after_aligned_norm)
    diff_after_align[~valid_mask] = 0.0

    print("\n--- Alignment Report (ORB + RANSAC) ---")
    print(f"Matched features:   {info['total_matches']} total | {info['inliers']} inliers")
    print(f"Correction applied: dx = {info['dx_correction']:+.2f} px, dy = {info['dy_correction']:+.2f} px")
    print(f"Rotation / Scale:   {info['angle_deg']:+.3f} deg | scale = {info['scale']:.4f}")
    print("  (Compare to the synthetic shift of +10 right, +6 down -> correction should be ~ -10, -6!)")
    print(f"\nMean pixel diff (normalized, NOT aligned): {diff_before_align[valid_mask].mean():.2f}")
    print(f"Mean pixel diff (normalized, ALIGNED):     {diff_after_align[valid_mask].mean():.2f}")

    # Save aligned image for later steps.
    cv2.imwrite(
        str(proc_dir / "sample_after_aligned.png"),
        cv2.cvtColor(after_aligned_norm, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(str(proc_dir / "sample_valid_mask.png"), valid_mask.astype(np.uint8) * 255)

    # Build a quick side-by-side figure showing why alignment matters.
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    panels = [
        (before, "Before (reference)", None),
        (info["match_vis"], f"Inlier ORB matches ({info['inliers']}/{info['total_matches']})", None),
        (after_aligned_norm, "After (aligned + normalized)", None),
        (diff_before_align, "Diff BEFORE alignment (ghost outlines!)", "inferno"),
        (diff_after_align, "Diff AFTER alignment (only real damage!)", "inferno"),
        (diff_after_align > 18, "Simple threshold (diff > 18)", "gray"),
    ]
    for ax, (img, title, cmap) in zip(axes.flat, panels):
        if cmap == "inferno":
            im = ax.imshow(img, cmap=cmap, vmin=0, vmax=90)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        elif cmap:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(
        f"Step 3: Image Alignment — detected shift correction dx={info['dx_correction']:+.1f}px, "
        f"dy={info['dy_correction']:+.1f}px",
        fontsize=12,
    )
    plt.tight_layout()
    out_path = out_dir / "step3_alignment_comparison.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved aligned tile to:    {proc_dir / 'sample_after_aligned.png'}")
    print(f"Saved comparison chart:   {out_path}")


if __name__ == "__main__":
    main()
