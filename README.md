# Dementia Agitation Detection (3D-MIL)

Modular PyTorch implementation of **3D Spatio-Temporal Multiple Instance Learning (3D-MIL)** for detecting CMAI physical agitation events (**throwing things** and **tipping off surfaces**) using only **video-level labels** (no frame-level timestamps required for training).

Based on Sultani et al. (*Real-world Anomaly Detection in Surveillance Videos*, Deep MIL Ranking Loss) paired with a 5-channel (RGB + Farneback Optical Flow) 3D CNN spatio-temporal encoder and temporal self-attention scorer.

---

## Directory Structure

```text
├── config.yaml                  # Hyperparameters & preprocessing settings
├── requirements.txt             # Python dependencies
├── data/
│   ├── abnormal/                # 5s CCTV/synthetic throwing & tipping-off-surface MP4 clips
│   ├── normal/                  # 5s calm baseline MP4 clips
│   └── annotations.json         # Optional frame-level intervals for test AUC-ROC / AP
├── src/
│   ├── preprocess.py            # Watermark crop, Farneback flow, 16-segment bag extraction
│   ├── model.py                 # SpatioTemporalEncoder3D + Temporal Attention MILAnomalyHead
│   ├── losses.py                # Deep MIL Ranking Loss + smoothness + sparsity constraints
│   ├── train.py                 # Paired-bag training loop, checkpointing, curve plotting
│   └── evaluate.py              # Frame-level anomaly timeline plots & AUC-ROC / AP metrics
├── checkpoints/                 # Saved model weights (best_3d_mil.pth)
└── outputs/                     # Training curves & per-video anomaly timelines
```

---

## Data Setup

1. **Abnormal clips (`./data/abnormal/`)**: Place 5-second `.mp4` clips containing throwing or tipping-off-surface events (e.g., Kling/PixVerse synthetic clips or staged clips).
2. **Normal clips (`./data/normal/`)**: Place 5-second calm baseline `.mp4` clips.
   - **Real calm phone/CCTV footage**: Split longer calm recordings into 5-second `.mp4` clips and place them in `./data/normal/`.
   - **Automatic pre-agitation augmentation**: If `./data/normal/` has fewer than `min_normal_clips` (default `10`), `src/preprocess.py` automatically slices the calm `0.0s–1.5s` pre-agitation window from each abnormal training clip and applies ping-pong temporal augmentation (`0 → 15 → 0`) to populate normal bags.
3. **Watermark cropping**: `crop_top_ratio: 0.08` crops the top 8% of every frame before resizing to `112×112` so corner AI generator watermarks cannot bias the model.
4. **Optional test annotations (`./data/annotations.json`)**:
   ```json
   {
     "sample_throw.mp4": [[2.0, 3.8]]
   }
   ```
   Each value is a list of `[start_sec, end_sec]` agitation intervals used by `src/evaluate.py` to compute Frame-Level AUC-ROC and Average Precision (AP).

---

## CLI Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Train the 3D-MIL model:
```bash
python -m src.train --config config.yaml
```
Optional overrides:
```bash
python -m src.train --config config.yaml --epochs 50 --batch-size 4
```

Evaluate on a video or directory of videos:
```bash
python -m src.evaluate --config config.yaml --checkpoint checkpoints/best_3d_mil.pth --input data/abnormal
```
Outputs:
- `./checkpoints/best_3d_mil.pth`
- `./outputs/mil_training_curves.png`
- `./outputs/mil_timeline_<video>.png`

---

## Streamlit Web App & Deployment

Run the interactive web app locally:
```bash
streamlit run app.py
```

### Deploy to Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → **Yup, I have an app**.
3. Select repository `harshitwahi49-png/cmai_testing`, branch `main`, and main file path `app.py`.
4. Click **Deploy** (uses `requirements.txt` with `opencv-python-headless` and `checkpoints/best_3d_mil.pth`).
