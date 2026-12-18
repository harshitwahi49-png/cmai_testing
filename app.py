"""CMAI Dementia Agitation Detection — Showcase & Review App."""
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
    """Open an MP4 VideoWriter."""
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if writer.isOpened():
        return writer
    writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {out_path}")


def _transcode_h264(src_path: Path) -> bytes:
    """Transcode mp4v to browser-playable H.264 (yuv420p) if imageio-ffmpeg is available."""
    try:
        import subprocess
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.NamedTemporaryFile(suffix="_h264.mp4", delete=False) as dst:
            dst_path = Path(dst.name)
        try:
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(src_path),
                    "-vcodec",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(dst_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return dst_path.read_bytes()
        finally:
            dst_path.unlink(missing_ok=True)
    except Exception:
        return src_path.read_bytes()


def _discover_samples() -> Dict[str, Path]:
    """Discover flagged (abnormal) and unflagged (normal) clips in data/."""
    samples: Dict[str, Path] = {}
    for p in sorted((ROOT / "data" / "abnormal").glob("*.mp4")):
        samples[f"[Flagged] {p.name}"] = p
    for p in sorted((ROOT / "data" / "normal").glob("*.mp4")):
        if not p.name.startswith("auto_calm_"):
            samples[f"[Unflagged] {p.name}"] = p
    return samples


@st.cache_resource(show_spinner="Loading 3D-MIL model...")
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
    if local_yolo11.exists():
        return YOLO(str(local_yolo11))
    if local_yolov8.exists():
        return YOLO(str(local_yolov8))
    return YOLO("yolo11n.pt")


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


def run_yolo(
    path: Path,
    confidence: float,
    frame_scores: np.ndarray | None = None,
    threshold: float = 0.50,
    progress_cb=None,
) -> Tuple[bytes, List[dict]]:
    model = load_yolo()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video for YOLO processing.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as annotated:
        annotated_path = Path(annotated.name)
    writer = _open_video_writer(annotated_path, fps, (width, height))

    kalman: dict[int, BoxKalman] = {}
    motion_ema: dict[int, float] = {}
    prev_gray: np.ndarray | None = None
    last_detections: List[tuple] = []
    rows: List[dict] = []
    frame_i = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            diff_map = (
                cv2.absdiff(curr_gray, prev_gray).astype(np.float32) / 255.0
                if prev_gray is not None
                else np.zeros_like(curr_gray, dtype=np.float32)
            )
            prev_gray = curr_gray

            display = frame.copy()
            is_agitated_frame = (
                frame_scores is not None
                and frame_i < len(frame_scores)
                and float(frame_scores[frame_i]) >= threshold
            )

            # Run YOLO every 2nd frame for 2x speedup; Kalman filter carries boxes on odd frames
            if frame_i % 2 == 0 or not last_detections:
                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=confidence,
                    imgsz=384,
                    classes=list(CLASSES),
                    verbose=False,
                )
                result = results[0]
                last_detections = []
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
                        last_detections.append((smooth_box, float(score), int(cls_id), int(track_id)))
            else:
                updated = []
                for smooth_box, score, cls_id, track_id in last_detections:
                    if track_id >= 0 and track_id in kalman:
                        pred = kalman[track_id].filter.predict()[:4, 0]
                        updated.append((pred, score, cls_id, track_id))
                    else:
                        updated.append((smooth_box, score, cls_id, track_id))
                last_detections = updated

            if last_detections:
                smoothed_items = []
                person_motions = []
                for smooth_box, score, cls_id, track_id in last_detections:
                    x1, y1, x2, y2 = np.rint(smooth_box).astype(int)
                    cx1, cy1 = max(0, x1), max(0, y1)
                    cx2, cy2 = min(width, x2), min(height, y2)
                    roi = diff_map[cy1:cy2, cx1:cx2]
                    inst_motion = float(np.mean(roi)) if roi.size > 0 else 0.0
                    key = int(track_id) if track_id >= 0 else -1
                    ema = 0.35 * inst_motion + 0.65 * motion_ema.get(key, inst_motion)
                    motion_ema[key] = ema
                    if cls_id == 0:
                        person_motions.append(ema)
                    smoothed_items.append((x1, y1, x2, y2, score, cls_id, track_id, ema))

                max_person_motion = max(person_motions) if person_motions else 0.0
                multi_person = len(person_motions) > 1

                for x1, y1, x2, y2, score, cls_id, track_id, ema in smoothed_items:
                    if cls_id == 0:
                        if multi_person:
                            person_active = is_agitated_frame and ema >= max(0.012, 0.55 * max_person_motion)
                        else:
                            person_active = is_agitated_frame and ema >= 0.004
                        color = (45, 65, 230) if person_active else (35, 205, 145)
                        tag = "person [AGITATED]" if person_active else "person [CALM]"
                    else:
                        color = (70, 170, 255)
                        tag = CLASSES.get(cls_id, str(cls_id))
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    label = f"{tag} #{track_id} ({score:.2f})"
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
                            "confidence": round(float(score), 4),
                        }
                    )
            writer.write(display)
            frame_i += 1
            if progress_cb is not None and (frame_i % 10 == 0 or frame_i >= total_frames):
                progress_cb(min(1.0, frame_i / total_frames), frame_i, total_frames)
    finally:
        cap.release()
        writer.release()

    ann_bytes = _transcode_h264(annotated_path)
    annotated_path.unlink(missing_ok=True)
    return ann_bytes, rows


def plot_alert_timeline(
    scores: np.ndarray,
    fps: float,
    video_name: str,
    threshold: float,
) -> plt.Figure:
    times = np.arange(len(scores)) / max(fps, 1e-6)
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.plot(times, scores, color="#1f4e79", linewidth=2.0, label="Agitation Score")
    ax.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.4, label=f"Alert Threshold ({threshold:.2f})")

    above = scores >= threshold
    ax.fill_between(times, scores, threshold, where=above, interpolate=True, color="#d62728", alpha=0.25)
    ax.fill_between(times, scores, 0, where=~above, interpolate=True, color="#1f4e79", alpha=0.08)

    ax.set(
        xlabel="Time (s)",
        ylabel="Score [0, 1]",
        ylim=(0, 1),
        title=video_name,
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def analyze_video_entry(
    name: str,
    video_bytes: bytes,
    suffix: str,
    threshold: float,
    do_yolo: bool,
    confidence: float,
    progress_cb=None,
) -> dict:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
        tmp_path = Path(f.name)

    try:
        scores, fps, frame_count = score_mil(tmp_path)
        duration = frame_count / max(fps, 1e-6)
        peak_idx = int(np.argmax(scores))
        peak_score = float(scores[peak_idx])
        peak_time = float(peak_idx / max(fps, 1e-6))
        mean_score = float(np.mean(scores))
        alert_frames = int(np.sum(scores >= threshold))
        alert_seconds = float(alert_frames / max(fps, 1e-6))
        is_alert = peak_score >= threshold

        ann_bytes = None
        detections: List[dict] = []
        if do_yolo:
            ann_bytes, detections = run_yolo(
                tmp_path,
                confidence,
                frame_scores=scores,
                threshold=threshold,
                progress_cb=progress_cb,
            )

        return {
            "name": name,
            "video_bytes": video_bytes,
            "ann_bytes": ann_bytes,
            "detections": detections,
            "scores": scores,
            "fps": fps,
            "duration": duration,
            "peak_score": peak_score,
            "peak_time": peak_time,
            "mean_score": mean_score,
            "alert_seconds": alert_seconds,
            "is_alert": is_alert,
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    st.set_page_config(page_title="CMAI Agitation Detection", layout="wide")
    st.title("CMAI Agitation Detection")
    st.caption("3D Spatio-Temporal Multiple Instance Learning (RGB + Optical Flow) for Throwing & Agitation Review")

    with st.sidebar:
        st.header("Detection Settings")
        threshold = st.slider("Agitation alert threshold", 0.30, 0.85, 0.50, 0.01)
        do_yolo = st.checkbox("Show person & object tracking boxes", value=True)
        confidence = st.slider("Tracking confidence", 0.10, 0.90, 0.25, 0.05, disabled=not do_yolo)

    source_mode = st.radio(
        "Input source",
        options=["Upload flagged & unflagged videos", "Built-in dataset showcase"],
        horizontal=True,
    )

    queued_videos: List[Tuple[str, bytes, str]] = []

    if source_mode == "Upload flagged & unflagged videos":
        uploaded_files = st.file_uploader(
            "Select one or more MP4/AVI/MOV videos (mix flagged and unflagged files to compare side by side)",
            type=["mp4", "avi", "mov", "m4v"],
            accept_multiple_files=True,
        )
        for up in uploaded_files or []:
            queued_videos.append((up.name, up.getvalue(), Path(up.name).suffix or ".mp4"))
    else:
        samples = _discover_samples()
        if samples:
            default_keys = []
            first_flagged = next((k for k in samples if k.startswith("[Flagged]")), None)
            first_unflagged = next((k for k in samples if k.startswith("[Unflagged]")), None)
            if first_flagged:
                default_keys.append(first_flagged)
            if first_unflagged:
                default_keys.append(first_unflagged)

            selected = st.multiselect(
                "Select flagged and unflagged clips to compare",
                options=list(samples.keys()),
                default=default_keys,
            )
            for label in selected:
                p = samples[label]
                queued_videos.append((p.name, p.read_bytes(), p.suffix))
        else:
            st.warning("No clips found in `data/abnormal/` or `data/normal/`.")

    if queued_videos and st.button(f"Analyze {len(queued_videos)} video(s)", type="primary", use_container_width=True):
        results: List[dict] = []
        progress = st.progress(0, text="Starting analysis...")
        for idx, (name, vbytes, suffix) in enumerate(queued_videos, start=1):
            base = (idx - 1) / len(queued_videos)
            span = 1.0 / len(queued_videos)
            progress.progress(base, text=f"Analyzing {name} ({idx}/{len(queued_videos)})...")

            def _on_frame(frac: float, cur: int, tot: int, _b=base, _s=span, _n=name, _i=idx):
                progress.progress(
                    min(0.99, _b + _s * frac),
                    text=f"Tracking {_n} ({_i}/{len(queued_videos)}): frame {cur}/{tot}",
                )

            results.append(analyze_video_entry(name, vbytes, suffix, threshold, do_yolo, confidence, progress_cb=_on_frame))
        progress.empty()
        st.session_state["batch_results"] = results
        st.session_state["batch_threshold"] = threshold

    results = st.session_state.get("batch_results")
    if results:
        active_thresh = float(st.session_state.get("batch_threshold", threshold))
        alerts = sum(1 for r in results if r["is_alert"])
        normals = len(results) - alerts
        top_score = max(r["peak_score"] for r in results)

        st.subheader("Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Videos Analyzed", len(results))
        m2.metric("Agitation Alerts", alerts)
        m3.metric("Normal / Calm", normals)
        m4.metric("Highest Peak Score", f"{top_score:.3f}")

        summary_rows = [
            {
                "Video": r["name"],
                "Status": "AGITATION ALERT" if r["is_alert"] else "NORMAL",
                "Peak Score": round(r["peak_score"], 4),
                "Mean Score": round(r["mean_score"], 4),
                "Peak Time (s)": round(r["peak_time"], 2),
                "Time Above Threshold (s)": round(r["alert_seconds"], 2),
                "Duration (s)": round(r["duration"], 2),
            }
            for r in results
        ]
        headers = list(summary_rows[0].keys())
        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for row in summary_rows:
            md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
        st.markdown("\n".join(md_lines))

        csv_buf = io.StringIO()
        writer = csv.DictWriter(csv_buf, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
        st.download_button(
            "Download Batch Summary (CSV)",
            csv_buf.getvalue(),
            file_name="agitation_batch_summary.csv",
            mime="text/csv",
        )

        st.subheader("Per-Video Comparison")
        cols = st.columns(2)
        for idx, r in enumerate(results):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{r['name']}**")
                    if r["is_alert"]:
                        st.error(
                            f"AGITATION ALERT — Peak {r['peak_score']:.3f} at {r['peak_time']:.2f}s "
                            f"({r['alert_seconds']:.2f}s >= {active_thresh:.2f})"
                        )
                    else:
                        st.success(
                            f"NORMAL — Peak {r['peak_score']:.3f} at {r['peak_time']:.2f}s "
                            f"(below {active_thresh:.2f})"
                        )

                    fig = plot_alert_timeline(r["scores"], r["fps"], r["name"], active_thresh)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    c_dur, c_mean, c_peak = st.columns(3)
                    c_dur.metric("Duration", f"{r['duration']:.1f} s")
                    c_mean.metric("Mean Score", f"{r['mean_score']:.3f}")
                    c_peak.metric("Peak Score", f"{r['peak_score']:.3f}")

                    st.video(r["ann_bytes"] if r["ann_bytes"] is not None else r["video_bytes"])


if __name__ == "__main__":
    main()
