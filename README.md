# Disaster Scout

Post-disaster satellite change detection and grounded severity reporting for the first 72 hours after floods, earthquakes, or landslides.

## What We Are Building
1. **Pre-processing & Alignment** — Load paired before/after satellite tiles (PNG/JPEG/GeoTIFF), align slight shifts, and normalize lighting/weather differences.
2. **Pixel-Level Change Detection (Segmentation)** — Train/fine-tune a PyTorch segmentation model (e.g., `segmentation-models-pytorch` with a ResNet or EfficientNet backbone) on public disaster datasets (such as xBD, SpaceNet, or Copernicus EMS) to classify changed pixels (flooded areas, building/structural damage, blocked roads).
3. **Structured Output / Grounded Reporting** — Aggregate pixel predictions into grid-tile severity scores, a sortable table (damage type, affected area, coordinates), and confidence vs. failure visual overlays.

## Learning Roadmap
- [x] **Step 1:** Project setup, Python virtual environment, Git & GitHub
- [x] **Step 2:** Satellite imagery basics (pixels, RGB vs. GeoTIFF, coordinates) & lighting normalization
- [x] **Step 3:** Image registration / alignment (fixing satellite shift)
- [x] **Step 4:** Public disaster datasets (xBD / SpaceNet / Copernicus EMS) & PyTorch `Dataset`
- [x] **Step 5:** Segmentation model basics (`segmentation-models-pytorch`, stacked input, CE + Dice loss)
- [x] **Step 6:** Training, validation, metrics (IoU, Dice/F1) & failure analysis (Google Colab T4 GPU — Val mIoU `0.923` on mini dataset)
- [ ] **Step 7:** Grid aggregation, severity scoring, sortable table & confidence overlays

## Workflow
- **VS Code (Local):** Write code, test preprocessing/alignment/reporting on sample tiles, and push changes to GitHub.
- **Google Colab (Cloud GPU):** Pull this GitHub repo to train the PyTorch segmentation model on a free GPU, and save trained checkpoints to Google Drive.

## Setup (VS Code Terminal)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
