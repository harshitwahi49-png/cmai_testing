"""Local video review app for 3D-MIL scores and YOLO + ByteTrack + Kalman tracks.

YOLO detections are displayed alongside the existing RGB+optical-flow 3D-MIL score.
They are not fused into the checkpoint's prediction.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
import tempfile
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from src.evaluate import interpolate_segment_scores
from src.model import ThreeDMILModel
from src.preprocess import frames_to_bag, load_config, read_video_frames

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "best_3d_mil.pth"
CONFIG = ROOT / "config.yaml"
CLASSES = {
    0: "person",
    32: "sports ball",
    39: "bottle",
    41: "cup",
    65: "remote",
    67: "cell phone",
    73: "book",
}
SAMPLE_VIDEOS: Dict[str, Path] = {
    "Abnormal — Sample Throw (sample_throw.mp4)": ROOT / "data/abnormal/sample_throw.mp4",
    "Normal — Sample Calm (sample_calm.mp4)": ROOT / "data/normal/sample_calm.mp4",
    "Normal — Auto Calm Baseline (auto_calm_sample_throw_0.mp4)": ROOT
    / "data/normal/auto_calm_sample_throw_0.mp4",
}


class BoxKalman:
    """Constant-velocity Kalman smoother over xyxy bounding boxes."""

    def __init__(self, box: np.ndarray):
        self.filter = cv2.KalmanFilter(8, 4)
        self.filter.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.filter.transitionMatrix[i, i + 4] = 1.0
        self.filter.measurementMatrix = np.concatenate(
            [np.eye(4), np.zeros((4, 4))], axis=1
        ).astype(np.float32)
        self.filter.processNoiseCov = np.eye(8, dtype=np.float32) * 0.03
        self.filter.measurementNoiseCov = np.eye(4, dtype=np.float32) * 2.0
        self.filter.errorCovPost = np.eye(8, dtype=np.float32)
        self.filter.statePost = np.r_[box, np.zeros(4)].astype(np.float32).reshape(8, 1)

    def update(self, box: np.ndarray) -> np.ndarray:
        self.filter.predict()
        estimate = self.filter.correct(box.astype(np.float32).reshape(4, 1))
        return estimate[:4, 0]


def _open_video_writer(out_path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    """Open an MP4 VideoWriter, preferring H.264 (avc1) for browser playback."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {out_path}")


@st.cache_resource(show_spinner="Loading 3D-MIL checkpoint...")
def load_mil() -> Tuple[ThreeDMILModel, dict, torch.device]:
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"MIL checkpoint is missing: {CHECKPOINT}")
    cfg = load_config(CONFIG)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model_cfg = ckpt.get("config", cfg)
    model = ThreeDMILModel(
        in_channels=5 if model_cfg.get("use_optical_flow", True) else 3,
        feature_dim=int(model_cfg.get("feature_dim", 512)),
        backbone=str(model_cfg.get("backbone", "lightweight_3d")),
        pretrained=False,
        dropout=float(model_cfg.get("dropout", 0.6)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, model_cfg, device


@st.cache_resource(show_spinner="Loading YOLO detector...")
def load_yolo():
    from ultralytics import YOLO

    local_yolo11 = ROOT / "yolo11n.pt"
    local_yolov8 = ROOT / "yolov8n.pt"
    if local_yolov8.exists():
        return YOLO(str(local_yolov8))
    if local_yolo11.exists():
        return YOLO(str(local_yolo11))
    return YOLO("yolov8n.pt")


def score_mil(path: Path) -> Tuple[np.ndarray, float, int]:
    model, cfg, device = load_mil()
    frames, fps = read_video_frames(
        path,
        frame_size=tuple(cfg["frame_size"]),
        crop_top_ratio=float(cfg["crop_top_ratio"]),
    )
    bag = (
        frames_to_bag(
            frames,
            num_segments=int(cfg["num_segments"]),
            frames_per_segment=int(cfg["frames_per_segment"]),
            use_optical_flow=bool(cfg["use_optical_flow"]),
        )
        .unsqueeze(0)
        .to(device)
    )
    with torch.inference_mode():
        segment_scores, _ = model(bag)
    frame_scores = interpolate_segment_scores(segment_scores[0].cpu().numpy(), len(frames))
    return frame_scores, float(fps), len(frames)


def run_yolo(path: Path, confidence: float, progress) -> Tuple[Path, List[dict], float]:
    model = load_yolo()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video for YOLO processing.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as annotated:
        annotated_path = Path(annotated.name)
    writer = _open_video_writer(annotated_path, fps, (width, height))

    kalman: dict[int, BoxKalman] = {}
    rows: List[dict] = []
    frame_i = 0
    bar = progress.progress(0, text="Running YOLO detection and ByteTrack...")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                classes=list(CLASSES),
                verbose=False,
            )
            result = results[0]
            display = frame.copy()
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                ids = (
                    result.boxes.id.cpu().numpy().astype(int)
                    if result.boxes.id is not None
                    else np.full(len(boxes), -1)
                )
                for box, score, cls_id, track_id in zip(boxes, scores, class_ids, ids):
                    smoother = kalman.setdefault(int(track_id), BoxKalman(box))
                    smooth_box = smoother.update(box) if track_id >= 0 else box
                    x1, y1, x2, y2 = np.rint(smooth_box).astype(int)
                    color = (35, 205, 145) if cls_id == 0 else (70, 170, 255)
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    label = f"{CLASSES.get(cls_id, str(cls_id))} ID {track_id} {score:.2f}"
                    cv2.putText(
                        display,
                        label,
                        (x1, max(20, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        color,
                        2,
                    )
                    rows.append(
                        {
                            "time_seconds": round(frame_i / max(fps, 1e-6), 3),
                            "frame": frame_i,
                            "track_id": int(track_id),
                            "class": CLASSES.get(cls_id, str(cls_id)),
                            "confidence": round(float(score), 5),
                            "x1": round(float(smooth_box[0]), 2),
                            "y1": round(float(smooth_box[1]), 2),
                            "x2": round(float(smooth_box[2]), 2),
                            "y2": round(float(smooth_box[3]), 2),
                        }
                    )
            writer.write(display)
            frame_i += 1
            if frame_i % 5 == 0 or frame_i >= total:
                bar.progress(min(1.0, frame_i / total), text=f"YOLO: {frame_i:,} / {total:,} frames")
    finally:
        cap.release()
        writer.release()
        bar.empty()

    return annotated_path, rows, fps


def kalman_smooth_video(path: Path, strength: int, progress) -> Path:
    """Motion-compensated recursive Kalman smoothing for temporal pixel flicker."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video for temporal smoothing.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    with tempfile.NamedTemporaryFile(suffix="_kalman.mp4", delete=False) as temp:
        out_path = Path(temp.name)
    writer = _open_video_writer(out_path, fps, (width, height))

    previous_gray = None
    estimate = None
    covariance = 1.0
    process_noise = 0.035
    measurement_noise = 0.5 + (strength / 100.0) * 12.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bar = progress.progress(0, text="Motion-aligning frames and applying temporal Kalman smoothing...")
    frame_i = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            current = frame.astype(np.float32)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if estimate is None:
                estimate = current
                previous_gray = gray
            else:
                flow_w = min(640, width)
                flow_h = max(1, round(height * flow_w / width))
                prev_small = cv2.resize(previous_gray, (flow_w, flow_h), interpolation=cv2.INTER_AREA)
                curr_small = cv2.resize(gray, (flow_w, flow_h), interpolation=cv2.INTER_AREA)
                backward = cv2.calcOpticalFlowFarneback(
                    curr_small, prev_small, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                backward = cv2.resize(backward, (width, height), interpolation=cv2.INTER_LINEAR)
                backward[..., 0] *= width / flow_w
                backward[..., 1] *= height / flow_h
                map_x = xx + backward[..., 0]
                map_y = yy + backward[..., 1]
                predicted = cv2.remap(
                    estimate, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
                )
                covariance += process_noise
                gain = covariance / (covariance + measurement_noise)
                estimate = predicted + gain * (current - predicted)
                covariance = (1.0 - gain) * covariance
                previous_gray = gray
            writer.write(np.clip(estimate, 0, 255).astype(np.uint8))
            frame_i += 1
            if frame_i % 5 == 0 or frame_i >= total:
                bar.progress(
                    min(1.0, frame_i / total),
                    text=f"Kalman smoothing: {frame_i:,} / {total:,} frames",
                )
    finally:
        cap.release()
        writer.release()
        bar.empty()

    return out_path


def main() -> None:
    st.set_page_config(page_title="Agitation Video Research", page_icon="🎞️", layout="wide")
    st.title("Agitation Video Research Review")
    st.caption(
        "Upload a video or pick a built-in sample to inspect the 3D-MIL (3D convolution + optical flow) "
        "anomaly timeline beside YOLO + ByteTrack + Kalman-smoothed tracks."
    )

    with st.expander("What each output means", expanded=False):
        st.markdown(
            "- **MIL timeline:** the repository 3D-CNN checkpoint scores RGB frames plus Farneback optical flow across 16 temporal segments. It is an exploratory research score.\n"
            "- **YOLO + ByteTrack:** detects people and selected COCO objects (bottle, cup, remote, cell phone, book, sports ball) and links detections across frames.\n"
            "- **Kalman smoothing:** a constant-velocity Kalman filter smooths the displayed bounding boxes after tracking, and an optional motion-compensated Kalman filter can smooth source frames.\n"
            "- **Not YOLO-fused:** YOLO features are not inputs to the saved MIL checkpoint, so the MIL timeline and YOLO tracks are separate evidence streams."
        )

    source_mode = st.radio(
        "Video source",
        options=["Upload a video", "Use built-in sample clip"],
        horizontal=True,
    )

    video_bytes: bytes | None = None
    video_name = ""
    video_suffix = ".mp4"

    if source_mode == "Upload a video":
        uploaded = st.file_uploader("Choose a research video", type=["mp4", "avi", "mov", "m4v"])
        if uploaded is not None:
            video_bytes = uploaded.getvalue()
            video_name = uploaded.name
            video_suffix = Path(uploaded.name).suffix or ".mp4"
    else:
        available = {k: p for k, p in SAMPLE_VIDEOS.items() if p.exists()}
        if available:
            choice = st.selectbox("Select a sample clip", list(available.keys()))
            sample_path = available[choice]
            video_bytes = sample_path.read_bytes()
            video_name = sample_path.name
            video_suffix = sample_path.suffix
        else:
            st.warning("No sample clips found in `data/`.")

    c1, c2 = st.columns(2)
    with c1:
        do_mil = st.checkbox("Run existing 3D-MIL anomaly scorer", value=True)
    with c2:
        do_yolo = st.checkbox("Run YOLO + ByteTrack + Kalman-smoothed boxes", value=True)

    confidence = st.slider(
        "YOLO detection confidence", 0.10, 0.90, 0.25, 0.05, disabled=not do_yolo
    )
    do_denoise = st.checkbox(
        "Create motion-compensated Kalman-smoothed video and analyze that copy", value=False
    )
    strength = st.slider(
        "Temporal flicker reduction", 0, 80, 30, 5, disabled=not do_denoise
    )

    if video_bytes is not None and st.button("Analyze video", type="primary", use_container_width=True):
        with tempfile.NamedTemporaryFile(suffix=video_suffix, delete=False) as f:
            f.write(video_bytes)
            input_path = Path(f.name)

        analysis_path = input_path
        smoothed_path: Path | None = None
        annotated_path: Path | None = None
        try:
            results: dict = {}
            if do_denoise:
                smoothed_path = kalman_smooth_video(input_path, strength, st)
                analysis_path = smoothed_path
                st.subheader("Kalman-smoothed video")
                smoothed_bytes = smoothed_path.read_bytes()
                st.video(smoothed_bytes)
                st.download_button(
                    "Download Kalman-smoothed video",
                    smoothed_bytes,
                    file_name=f"{Path(video_name).stem}_kalman.mp4",
                    mime="video/mp4",
                )

            if do_mil:
                with st.spinner("Computing the 3D-MIL anomaly timeline..."):
                    results["mil"] = score_mil(analysis_path)

            if do_yolo:
                annotated_path, detections, yolo_fps = run_yolo(analysis_path, confidence, st)
                results["yolo"] = (annotated_path, detections, yolo_fps)

            if "mil" in results:
                scores, fps, frame_count = results["mil"]
                times = np.arange(frame_count) / max(fps, 1e-6)
                fig, ax = plt.subplots(figsize=(11, 3.4))
                ax.plot(times, scores, color="#d95757", linewidth=1.8)
                ax.fill_between(times, scores, alpha=0.15, color="#d95757")
                ax.set(
                    xlabel="Time (seconds)",
                    ylabel="MIL score (0–1)",
                    ylim=(0, 1),
                    title=f"Existing 3D-MIL score (not YOLO-fused) — {video_name}",
                )
                ax.grid(alpha=0.25)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                score_csv = io.StringIO()
                score_writer = csv.writer(score_csv)
                score_writer.writerow(["time_seconds", "mil_anomaly_score"])
                score_writer.writerows(
                    (round(float(t), 3), round(float(s), 6)) for t, s in zip(times, scores)
                )
                st.download_button(
                    "Download MIL timeline (CSV)",
                    score_csv.getvalue(),
                    file_name="mil_anomaly_timeline.csv",
                    mime="text/csv",
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Duration", f"{frame_count / max(fps, 1e-6):.1f} s")
                m2.metric("Mean MIL score", f"{scores.mean():.3f}")
                m3.metric("Peak MIL score", f"{scores.max():.3f}")

            if "yolo" in results:
                ann_path, detections, _ = results["yolo"]
                st.subheader("YOLO detections and Kalman-smoothed tracks")
                ann_bytes = ann_path.read_bytes()
                st.video(ann_bytes)
                st.download_button(
                    "Download annotated video",
                    ann_bytes,
                    file_name=f"{Path(video_name).stem}_yolo_kalman.mp4",
                    mime="video/mp4",
                )
                if detections:
                    st.dataframe(detections[:500], use_container_width=True, hide_index=True)
                    csv_data = io.StringIO()
                    writer = csv.DictWriter(csv_data, fieldnames=list(detections[0]))
                    writer.writeheader()
                    writer.writerows(detections)
                    st.download_button(
                        "Download detection table (CSV)",
                        csv_data.getvalue(),
                        file_name="yolo_kalman_tracks.csv",
                        mime="text/csv",
                    )
                    st.caption(
                        f"{len(detections):,} detections across "
                        f"{len({r['track_id'] for r in detections if r['track_id'] >= 0})} tracked identities."
                    )
                else:
                    st.warning("No objects from the selected classes were detected above the confidence threshold.")

            if not do_mil and not do_yolo:
                st.warning("Select at least one analysis before processing.")
        except Exception as exc:
            st.error(f"Analysis could not finish: {exc}")
        finally:
            input_path.unlink(missing_ok=True)
            if smoothed_path is not None:
                smoothed_path.unlink(missing_ok=True)
            if annotated_path is not None:
                annotated_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
