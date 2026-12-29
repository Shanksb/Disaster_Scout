"""Step 7: Turn pixel predictions into a grounded, sortable disaster triage report.

Instead of handing rescue teams a raw colored mask, we produce:
1. A 4x4 grid-sector breakdown with:
   - Composite Severity Score (0-100) and Priority label (CRITICAL / HIGH / MODERATE / LOW)
   - Dominant damage type & affected area in square meters (m^2)
   - Sector center GPS coordinates (lat, lon)
   - Model confidence + failure/error stats (for human verification!)
2. Sortable CSV table (`outputs/step7_severity_report.csv`).
3. Interactive click-to-sort HTML report (`outputs/step7_severity_report.html`).
4. 2x2 visual triage dashboard (`outputs/step7_grounded_dashboard.png`) showing
   confident predictions vs. uncertain pixels vs. actual failures.

Note on coordinates:
Our synthetic tile has no GeoTIFF header, so we use an example bounding box
and GSD (0.5 m/pixel -> 0.25 m^2/pixel). When swapping in real GeoTIFFs later,
replace `DEMO_GEO` with bounds & pixel size read via `rasterio`.
"""

import csv
import html
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

CLASS_NAMES = {
    0: "None",
    1: "Flooded area",
    2: "Building damage",
    3: "Blocked road",
}
CLASS_COLORS = np.array(
    [
        [20, 24, 30],     # 0: Background
        [30, 144, 255],   # 1: Flooded area (blue)
        [235, 64, 52],    # 2: Building damage (red)
        [245, 185, 42],   # 3: Blocked road (amber)
    ],
    dtype=np.uint8,
)

# Transparent, editable triage weights:
# Building collapse & blocked roads pose higher immediate rescue risk per m^2.
SEVERITY_WEIGHTS = {
    1: 1.0,  # Flooded area
    2: 3.0,  # Building damage
    3: 2.5,  # Blocked road (cuts off emergency access)
}

# Example georeference for a 256x256 tile at 0.5 m/pixel (128 m x 128 m patch).
DEMO_GEO = {
    "lat_north": 19.07660,
    "lat_south": 19.07545,
    "lon_west": 72.87720,
    "lon_east": 72.87842,
    "gsd_meters": 0.5,
}


def priority_label(score: float) -> str:
    if score >= 60:
        return "CRITICAL"
    if score >= 30:
        return "HIGH"
    if score >= 10:
        return "MODERATE"
    return "LOW"


def sector_center_latlon(r: int, c: int, grid_size: int, geo: dict) -> tuple[float, float]:
    """Interpolate the approximate center (lat, lon) of grid cell (r, c)."""
    frac_y = (r + 0.5) / grid_size
    frac_x = (c + 0.5) / grid_size
    lat = geo["lat_north"] - frac_y * (geo["lat_north"] - geo["lat_south"])
    lon = geo["lon_west"] + frac_x * (geo["lon_east"] - geo["lon_west"])
    return round(lat, 6), round(lon, 6)


def aggregate_grid_report(
    pred_mask: np.ndarray,
    confidence: np.ndarray,
    true_mask: np.ndarray | None = None,
    grid_size: int = 4,
    conf_threshold: float = 0.75,
    geo: dict = DEMO_GEO,
) -> list[dict]:
    """Aggregate pixel predictions into one structured row per grid sector."""
    h, w = pred_mask.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    px_area_m2 = geo["gsd_meters"] ** 2

    rows = []
    for r in range(grid_size):
        for c in range(grid_size):
            y1, y2 = r * cell_h, (r + 1) * cell_h
            x1, x2 = c * cell_w, (c + 1) * cell_w

            p_cell = pred_mask[y1:y2, x1:x2]
            conf_cell = confidence[y1:y2, x1:x2]
            total_px = p_cell.size

            areas = {}
            fracs = {}
            for cls_id in (1, 2, 3):
                cnt = int((p_cell == cls_id).sum())
                areas[cls_id] = cnt * px_area_m2
                fracs[cls_id] = cnt / total_px

            affected_m2 = sum(areas.values())
            if affected_m2 == 0:
                dom_type = "None"
            else:
                # Pick dominant class by weighted rescue impact (not just raw area).
                dom_id = max((1, 2, 3), key=lambda k: fracs[k] * SEVERITY_WEIGHTS[k])
                dom_type = CLASS_NAMES[dom_id]

            weighted_frac = sum(fracs[k] * SEVERITY_WEIGHTS[k] for k in (1, 2, 3))
            # Scale so heavily damaged sectors hit ~60-100 cleanly.
            severity = float(np.clip(weighted_frac * 150.0, 0.0, 100.0))

            lat, lon = sector_center_latlon(r, c, grid_size, geo)
            mean_conf = float(conf_cell.mean())
            low_conf_pct = float((conf_cell < conf_threshold).mean() * 100.0)

            error_pct = None
            if true_mask is not None:
                t_cell = true_mask[y1:y2, x1:x2]
                error_pct = float((p_cell != t_cell).mean() * 100.0)

            needs_review = "YES" if (low_conf_pct >= 10.0 or (severity >= 30 and mean_conf < 0.90)) else "NO"

            rows.append(
                {
                    "sector_id": f"R{r}C{c}",
                    "priority": priority_label(severity),
                    "severity_score": round(severity, 1),
                    "dominant_damage": dom_type,
                    "affected_m2": round(affected_m2, 1),
                    "flood_m2": round(areas[1], 1),
                    "building_m2": round(areas[2], 1),
                    "road_m2": round(areas[3], 1),
                    "latitude": lat,
                    "longitude": lon,
                    "mean_conf": round(mean_conf, 3),
                    "low_conf_pct": round(low_conf_pct, 1),
                    "error_pct": round(error_pct, 2) if error_pct is not None else "",
                    "needs_review": needs_review,
                }
            )

    # Sort highest severity first so rescue teams see urgent sectors at the top!
    rows.sort(key=lambda row: row["severity_score"], reverse=True)
    return rows


def save_csv(rows: list[dict], out_path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_sortable_html(rows: list[dict], out_path: Path) -> None:
    """Write a standalone click-to-sort HTML table (zero external libraries)."""
    headers = [
        ("sector_id", "Sector"),
        ("priority", "Priority"),
        ("severity_score", "Severity (0-100)"),
        ("dominant_damage", "Dominant Damage"),
        ("affected_m2", "Total Area (m²)"),
        ("flood_m2", "Flood (m²)"),
        ("building_m2", "Building (m²)"),
        ("road_m2", "Road (m²)"),
        ("latitude", "Lat"),
        ("longitude", "Lon"),
        ("mean_conf", "Mean Conf"),
        ("low_conf_pct", "Low-Conf %"),
        ("error_pct", "Error %"),
        ("needs_review", "Review?"),
    ]
    badge_colors = {
        "CRITICAL": "#d93025",
        "HIGH": "#e37400",
        "MODERATE": "#f9ab00",
        "LOW": "#1e8e3e",
    }

    thead = "".join(
        f'<th onclick="sortTable({idx})">{html.escape(label)} ▲▼</th>'
        for idx, (_, label) in enumerate(headers)
    )
    body_rows = []
    for row in rows:
        cells = []
        for key, _ in headers:
            val = row[key]
            if key == "priority":
                color = badge_colors.get(val, "#555")
                cells.append(f'<td><span class="badge" style="background:{color}">{val}</span></td>')
            else:
                cells.append(f"<td>{html.escape(str(val))}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Disaster Scout — Sector Severity Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ margin-bottom: 4px; }}
  p {{ color: #94a3b8; margin-top: 0; }}
  table {{ border-collapse: collapse; width: 100%; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 9px 11px; text-align: left; border-bottom: 1px solid #334155; font-size: 13px; }}
  th {{ background: #0f172a; cursor: pointer; user-select: none; white-space: nowrap; color: #f8fafc; }}
  th:hover {{ background: #334155; }}
  tr:hover td {{ background: #273549; }}
  .badge {{ padding: 2px 8px; border-radius: 12px; color: #fff; font-weight: 600; font-size: 11px; }}
</style>
</head>
<body>
  <h1>Disaster Scout — Sector Triage Report</h1>
  <p>Click any column header to sort. Example coordinates use GSD = 0.5 m/pixel (replace with GeoTIFF bounds for real events).</p>
  <table id="reportTable">
    <thead><tr>{thead}</tr></thead>
    <tbody>{"".join(body_rows)}</tbody>
  </table>
<script>
const dirs = {{}};
function sortTable(col) {{
  const table = document.getElementById("reportTable");
  const tbody = table.tBodies[0];
  const rows = Array.from(tbody.rows);
  const asc = !(dirs[col] ?? false);
  dirs[col] = asc;
  rows.sort((a, b) => {{
    const x = a.cells[col].innerText.trim();
    const y = b.cells[col].innerText.trim();
    const nx = parseFloat(x), ny = parseFloat(y);
    const cmp = (!isNaN(nx) && !isNaN(ny)) ? nx - ny : x.localeCompare(y);
    return asc ? cmp : -cmp;
  }});
  rows.forEach(r => tbody.appendChild(r));
}}
</script>
</body>
</html>"""
    out_path.write_text(doc, encoding="utf-8")


def save_dashboard(
    after_rgb: np.ndarray,
    pred_mask: np.ndarray,
    confidence: np.ndarray,
    true_mask: np.ndarray,
    rows: list[dict],
    out_path: Path,
    grid_size: int = 4,
    conf_threshold: float = 0.75,
) -> None:
    """Create a 2x2 grounded visual dashboard: Grid Scores, Overlay, Confidence, Failure Map."""
    h, w = pred_mask.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    score_lookup = {r["sector_id"]: r["severity_score"] for r in rows}

    # Panel 2: Semi-transparent damage overlay on top of the 'after' image.
    overlay = after_rgb.astype(np.float32).copy()
    dmg_pixels = pred_mask > 0
    overlay[dmg_pixels] = 0.45 * overlay[dmg_pixels] + 0.55 * CLASS_COLORS[pred_mask[dmg_pixels]].astype(np.float32)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # Panel 4: Confidence vs Failure overlay on dimmed 'after' image.
    #   Green  = predicted damage AND correct AND confident
    #   Yellow = uncertain (confidence < threshold) -> human should double-check!
    #   Red    = actual model error (pred != ground truth)
    diag = (after_rgb.astype(np.float32) * 0.45).astype(np.uint8)
    correct_dmg = (pred_mask == true_mask) & (pred_mask > 0) & (confidence >= conf_threshold)
    uncertain = (confidence < conf_threshold) & (pred_mask == true_mask)
    errors = pred_mask != true_mask

    diag[correct_dmg] = [34, 197, 94]   # green
    diag[uncertain] = [250, 204, 21]    # yellow
    diag[errors] = [239, 68, 68]        # red

    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5), constrained_layout=True)

    # Top-left: After image with 4x4 grid & severity scores.
    ax = axes[0, 0]
    ax.imshow(after_rgb)
    for r in range(grid_size):
        for c in range(grid_size):
            x1, y1 = c * cell_w, r * cell_h
            sid = f"R{r}C{c}"
            score = score_lookup[sid]
            edge = "#ef4444" if score >= 60 else "#f59e0b" if score >= 30 else "#e2e8f0"
            rect = plt.Rectangle((x1, y1), cell_w, cell_h, fill=False, edgecolor=edge, linewidth=1.6)
            ax.add_patch(rect)
            ax.text(
                x1 + 4,
                y1 + 14,
                f"{sid}\n{score:.0f}",
                color="white",
                fontsize=7.5,
                fontweight="bold",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "edgecolor": "none"},
            )
    ax.set_title("1. After Image + Sector Severity Scores (0-100)")
    ax.axis("off")

    # Top-right: Predicted damage overlay.
    ax = axes[0, 1]
    ax.imshow(overlay)
    ax.legend(
        handles=[
            Patch(color=CLASS_COLORS[1] / 255, label="Flooded area"),
            Patch(color=CLASS_COLORS[2] / 255, label="Building damage"),
            Patch(color=CLASS_COLORS[3] / 255, label="Blocked road"),
        ],
        loc="lower right",
        fontsize=8,
        framealpha=0.85,
    )
    ax.set_title("2. Predicted Damage Overlay")
    ax.axis("off")

    # Bottom-left: Model confidence heatmap.
    ax = axes[1, 0]
    im = ax.imshow(confidence, cmap="viridis", vmin=0.25, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Max softmax probability")
    ax.set_title("3. Model Confidence (dark = uncertain)")
    ax.axis("off")

    # Bottom-right: Confidence vs Failure overlay.
    ax = axes[1, 1]
    ax.imshow(diag)
    ax.legend(
        handles=[
            Patch(color=np.array([34, 197, 94]) / 255, label="Confident correct damage"),
            Patch(color=np.array([250, 204, 21]) / 255, label=f"Uncertain (conf < {conf_threshold})"),
            Patch(color=np.array([239, 68, 68]) / 255, label="Model error (pred != truth)"),
        ],
        loc="lower right",
        fontsize=8,
        framealpha=0.9,
    )
    ax.set_title("4. Confidence vs. Failure Overlay")
    ax.axis("off")

    fig.suptitle("Step 7: Disaster Scout — Grounded Triage Dashboard", fontsize=13, fontweight="bold")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    npz_path = Path("outputs/sample_prediction.npz")
    out_dir = Path("outputs")
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing {npz_path}. Download sample_prediction.npz from Colab into outputs/ first."
        )

    data = np.load(npz_path)
    after_rgb = data["after"]
    true_mask = data["true_mask"]
    pred_mask = data["pred_mask"]
    confidence = data["confidence"]

    rows = aggregate_grid_report(pred_mask, confidence, true_mask=true_mask, grid_size=4)

    csv_path = out_dir / "step7_severity_report.csv"
    html_path = out_dir / "step7_severity_report.html"
    dash_path = out_dir / "step7_grounded_dashboard.png"

    save_csv(rows, csv_path)
    save_sortable_html(rows, html_path)
    save_dashboard(after_rgb, pred_mask, confidence, true_mask, rows, dash_path)

    print("\n--- Top 6 Most Urgent Sectors ---")
    print(f"{'Sector':6s} | {'Priority':8s} | {'Score':5s} | {'Dominant Damage':15s} | {'Area m2':7s} | {'Conf':5s} | {'Err%':5s}")
    print("-" * 72)
    for r in rows[:6]:
        print(
            f"{r['sector_id']:6s} | {r['priority']:8s} | {r['severity_score']:5.1f} | "
            f"{r['dominant_damage']:15s} | {r['affected_m2']:7.1f} | "
            f"{r['mean_conf']:5.3f} | {str(r['error_pct']):5s}"
        )

    print(f"\nOverall pixel accuracy: {(pred_mask == true_mask).mean() * 100:.2f}%")
    print(f"Saved CSV report:       {csv_path}")
    print(f"Saved HTML report:      {html_path}  (open in browser & click headers to sort!)")
    print(f"Saved triage dashboard: {dash_path}")


if __name__ == "__main__":
    main()
