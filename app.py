"""Streamlit web app for 3D-MIL Dementia Agitation Detection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from src.evaluate import interpolate_segment_scores
from src.model import ThreeDMILModel
from src.preprocess import frames_to_bag, load_config, read_video_frames

CONFIG_PATH = Path("config.yaml")
CHECKPOINT_PATH = Path("checkpoints/best_3d_mil.pth")

SAMPLE_VIDEOS: Dict[str, Path] = {
    "Abnormal — Sample Throw (sample_throw.mp4)": Path("data/abnormal/sample_throw.mp4"),
    "Normal — Sample Calm (sample_calm.mp4)": Path("data/normal/sample_calm.mp4"),
    "Normal — Auto Calm Baseline (auto_calm_sample_throw_0.mp4)": Path(
        "data/normal/auto_calm_sample_throw_0.mp4"
    ),
}


@st.cache_resource(show_spinner="Loading 3D-MIL model...")
def load_model_and_config() -> Tuple[ThreeDMILModel, dict, torch.device]:
    """Load configuration, instantiate ThreeDMILModel, and load checkpoint weights."""
    cfg = load_config(CONFIG_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {CHECKPOINT_PATH}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model_cfg = ckpt.get("config", cfg)

    in_channels = 5 if model_cfg.get("use_optical_flow", True) else 3
    model = ThreeDMILModel(
        in_channels=in_channels,
        feature_dim=int(model_cfg.get("feature_dim", 512)),
        backbone=str(model_cfg.get("backbone", "lightweight_3d")),
        pretrained=False,
        dropout=float(model_cfg.get("dropout", 0.6)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, model_cfg, device


@st.cache_data(show_spinner="Extracting frames, optical flow, and scoring segments...")
def run_inference_on_bytes(video_bytes: bytes, suffix: str) -> dict:
    """Run 3D-MIL preprocessing and inference on raw video bytes (cached by content)."""
    model, model_cfg, device = load_model_and_config()

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = Path(tmp.name)

        rgb, fps = read_video_frames(
            tmp_path,
            frame_size=tuple(model_cfg["frame_size"]),
            crop_top_ratio=float(model_cfg["crop_top_ratio"]),
        )
        bag = (
            frames_to_bag(
                rgb,
                num_segments=int(model_cfg["num_segments"]),
                frames_per_segment=int(model_cfg["frames_per_segment"]),
                use_optical_flow=bool(model_cfg["use_optical_flow"]),
            )
            .unsqueeze(0)
            .to(device)
        )

        with torch.no_grad():
            seg_scores, _ = model(bag)

        seg_np = seg_scores.squeeze(0).cpu().numpy()
        frame_probs = interpolate_segment_scores(seg_np, num_frames=len(rgb))
        return {
            "num_frames": len(rgb),
            "fps": float(fps),
            "duration": float(len(rgb) / max(fps, 1e-6)),
            "seg_scores": seg_np,
            "frame_probs": frame_probs,
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def extract_alert_windows(
    frame_probs: np.ndarray, fps: float, threshold: float
) -> List[dict]:
    """Find contiguous time intervals where frame_probs >= threshold."""
    above = frame_probs >= threshold
    windows: List[dict] = []
    in_window = False
    start_idx = 0

    for idx, flag in enumerate(above):
        if flag and not in_window:
            in_window = True
            start_idx = idx
        elif not flag and in_window:
            in_window = False
            windows.append(
                {
                    "Start (s)": round(start_idx / max(fps, 1e-6), 2),
                    "End (s)": round((idx - 1) / max(fps, 1e-6), 2),
                    "Peak Score": round(float(frame_probs[start_idx:idx].max()), 4),
                }
            )

    if in_window:
        windows.append(
            {
                "Start (s)": round(start_idx / max(fps, 1e-6), 2),
                "End (s)": round((len(frame_probs) - 1) / max(fps, 1e-6), 2),
                "Peak Score": round(float(frame_probs[start_idx:].max()), 4),
            }
        )
    return windows


def build_timeline_figure(
    frame_probs: np.ndarray,
    fps: float,
    video_name: str,
    threshold: float,
    windows: List[dict],
) -> plt.Figure:
    """Create a matplotlib timeline figure with threshold line and flagged spans."""
    times = np.arange(len(frame_probs), dtype=np.float32) / max(fps, 1e-6)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(times, frame_probs, color="#d62728", linewidth=2.0, label="Anomaly Probability")
    ax.fill_between(times, 0.0, frame_probs, color="#d62728", alpha=0.16)
    ax.axhline(
        threshold,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.4,
        label=f"Threshold ({threshold:.2f})",
    )

    for idx, w in enumerate(windows):
        ax.axvspan(
            w["Start (s)"],
            w["End (s)"],
            color="#ff7f0e",
            alpha=0.22,
            label="Flagged Agitation" if idx == 0 else None,
        )

    ax.set_title(f"3D-MIL Agitation Timeline — {video_name}")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Anomaly Score [0, 1]")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Dementia Agitation Detection (3D-MIL)",
        page_icon="🎥",
        layout="wide",
    )

    st.title("🎥 Dementia Agitation Detection (3D-MIL)")
    st.caption(
        "3D Spatio-Temporal Multiple Instance Learning (RGB + Farneback Optical Flow) "
        "for detecting CMAI physical agitation events such as throwing things and tipping off surfaces."
    )

    try:
        _, model_cfg, device = load_model_and_config()
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Input & Settings")
        source_mode = st.radio(
            "Video Source",
            options=["Try Built-in Sample Clips", "Upload a Video"],
            index=0,
        )
        threshold = st.slider(
            "Agitation Alert Threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="Frames with anomaly probability >= threshold are flagged as agitation.",
        )

        st.divider()
        st.subheader("Model Configuration")
        st.markdown(
            f"- **Backbone**: `{model_cfg.get('backbone', 'lightweight_3d')}`\n"
            f"- **Channels**: `{'5 (RGB + Optical Flow)' if model_cfg.get('use_optical_flow', True) else '3 (RGB)'}`\n"
            f"- **Bag Shape**: `{model_cfg.get('num_segments', 16)} segments × {model_cfg.get('frames_per_segment', 8)} frames`\n"
            f"- **Device**: `{device.type.upper()}`"
        )

    video_bytes: bytes | None = None
    video_name: str = ""
    video_suffix: str = ".mp4"

    if source_mode == "Upload a Video":
        uploaded = st.file_uploader(
            "Upload a short CCTV or phone clip (.mp4, .mov, .avi)",
            type=["mp4", "mov", "avi", "mkv"],
        )
        if uploaded is not None:
            video_bytes = uploaded.getvalue()
            video_name = uploaded.name
            video_suffix = Path(uploaded.name).suffix or ".mp4"
    else:
        available_samples = {k: p for k, p in SAMPLE_VIDEOS.items() if p.exists()}
        if not available_samples:
            st.warning("No sample clips found in `data/`. Please switch to 'Upload a Video'.")
        else:
            choice = st.selectbox("Select a sample clip", list(available_samples.keys()))
            sample_path = available_samples[choice]
            video_bytes = sample_path.read_bytes()
            video_name = sample_path.name
            video_suffix = sample_path.suffix

    if video_bytes is None:
        st.info("Upload a video or select a built-in sample clip to run 3D-MIL inference.")
        st.stop()

    # Keyed by content hash so Streamlit caches cleanly across reruns
    _ = hashlib.sha256(video_bytes).hexdigest()
    result = run_inference_on_bytes(video_bytes, video_suffix)

    frame_probs: np.ndarray = result["frame_probs"]
    seg_scores: np.ndarray = result["seg_scores"]
    fps: float = result["fps"]
    duration: float = result["duration"]
    max_score = float(frame_probs.max())
    mean_score = float(frame_probs.mean())
    is_agitated = max_score >= threshold
    windows = extract_alert_windows(frame_probs, fps, threshold)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Detection Status", "🚨 Agitation" if is_agitated else "✅ Calm")
    col2.metric("Peak Anomaly Score", f"{max_score:.3f}")
    col3.metric("Mean Anomaly Score", f"{mean_score:.3f}")
    col4.metric("Clip Duration", f"{duration:.2f} s ({fps:.0f} fps)")

    left_col, right_col = st.columns([1, 1.4])
    with left_col:
        st.subheader("Video Preview")
        st.video(video_bytes)

    with right_col:
        st.subheader("Anomaly Probability Timeline")
        fig = build_timeline_figure(frame_probs, fps, video_name, threshold, windows)
        st.pyplot(fig, use_container_width=True)

        # Export PNG timeline
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as img_tmp:
            fig.savefig(img_tmp.name, dpi=150)
            png_bytes = Path(img_tmp.name).read_bytes()
        Path(img_tmp.name).unlink(missing_ok=True)
        plt.close(fig)

        st.download_button(
            label="Download Timeline PNG",
            data=png_bytes,
            file_name=f"mil_timeline_{Path(video_name).stem}.png",
            mime="image/png",
        )

    st.subheader("Flagged Agitation Intervals")
    if windows:
        st.dataframe(windows, use_container_width=True, hide_index=True)
        annotations_export = {
            video_name: [[w["Start (s)"], w["End (s)"]] for w in windows]
        }
        st.download_button(
            label="Download Intervals (JSON)",
            data=json.dumps(annotations_export, indent=2),
            file_name=f"{Path(video_name).stem}_intervals.json",
            mime="application/json",
        )
    else:
        st.success(f"No intervals exceeded the {threshold:.2f} anomaly threshold.")

    with st.expander("Segment-Level Scores (16 Temporal Segments)"):
        seg_table = [
            {"Segment": i + 1, "Anomaly Score": round(float(s), 4)}
            for i, s in enumerate(seg_scores)
        ]
        st.bar_chart(
            {f"Seg {i + 1:02d}": float(s) for i, s in enumerate(seg_scores)},
            use_container_width=True,
        )
        st.dataframe(seg_table, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
