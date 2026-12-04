"""Evaluation script: frame-level anomaly timelines and optional AUC-ROC / AP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from src.model import ThreeDMILModel
from src.preprocess import frames_to_bag, load_config, read_video_frames


def interpolate_segment_scores(segment_scores: np.ndarray, num_frames: int) -> np.ndarray:
    """Interpolate K segment scores [0, 1] smoothly to frame-level anomaly probabilities."""
    k = len(segment_scores)
    seg_centers = np.linspace(0.0, max(1, num_frames - 1), k)
    frame_idx = np.arange(num_frames, dtype=np.float32)
    return np.interp(frame_idx, seg_centers, segment_scores).astype(np.float32)


def plot_timeline(
    frame_probs: np.ndarray,
    fps: float,
    video_name: str,
    out_path: Path,
    intervals: List[List[float]] | None = None,
) -> None:
    """Save frame-level anomaly probability timeline plot."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(len(frame_probs), dtype=np.float32) / max(fps, 1e-6)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(times, frame_probs, color="#d62728", linewidth=2.0, label="Anomaly Probability")
    ax.fill_between(times, 0.0, frame_probs, color="#d62728", alpha=0.18)

    if intervals:
        for idx, (s, e) in enumerate(intervals):
            ax.axvspan(s, e, color="#ff7f0e", alpha=0.25, label="Ground Truth" if idx == 0 else None)

    ax.set_title(f"3D-MIL Agitation Timeline — {video_name}")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Anomaly Score [0, 1]")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(
    cfg: dict,
    checkpoint_path: Path,
    input_path: Path,
    annotations_path: Path | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("config", cfg)

    in_channels = 5 if model_cfg["use_optical_flow"] else 3
    model = ThreeDMILModel(
        in_channels=in_channels,
        feature_dim=int(model_cfg.get("feature_dim", 512)),
        backbone=str(model_cfg.get("backbone", "lightweight_3d")),
        pretrained=False,
        dropout=float(model_cfg.get("dropout", 0.6)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    video_paths = [input_path] if input_path.is_file() else sorted(input_path.rglob("*.mp4"))
    if not video_paths:
        raise RuntimeError(f"No .mp4 videos found at {input_path}")

    annotations = {}
    if annotations_path and annotations_path.exists():
        annotations = json.loads(annotations_path.read_text(encoding="utf-8"))

    outputs_dir = Path(cfg["outputs_dir"])
    all_labels, all_preds = [], []

    for vpath in video_paths:
        rgb, fps = read_video_frames(
            vpath,
            frame_size=tuple(model_cfg["frame_size"]),
            crop_top_ratio=float(model_cfg["crop_top_ratio"]),
        )
        bag = frames_to_bag(
            rgb,
            num_segments=int(model_cfg["num_segments"]),
            frames_per_segment=int(model_cfg["frames_per_segment"]),
            use_optical_flow=bool(model_cfg["use_optical_flow"]),
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            seg_scores, _ = model(bag)
        seg_np = seg_scores.squeeze(0).cpu().numpy()
        frame_probs = interpolate_segment_scores(seg_np, num_frames=len(rgb))

        gt_intervals = annotations.get(vpath.name)
        timeline_path = outputs_dir / f"mil_timeline_{vpath.stem}.png"
        plot_timeline(frame_probs, fps, vpath.name, timeline_path, intervals=gt_intervals)

        print(
            f"Evaluated {vpath.name}: frames={len(rgb)}, "
            f"max_score={frame_probs.max():.4f}, mean_score={frame_probs.mean():.4f} -> {timeline_path}"
        )

        if gt_intervals is not None:
            gt_mask = np.zeros(len(rgb), dtype=np.int32)
            for s, e in gt_intervals:
                s_idx = max(0, int(round(s * fps)))
                e_idx = min(len(rgb), int(round(e * fps)))
                gt_mask[s_idx:e_idx] = 1
            all_labels.append(gt_mask)
            all_preds.append(frame_probs)

    if all_labels:
        y_true = np.concatenate(all_labels)
        y_score = np.concatenate(all_preds)
        if len(np.unique(y_true)) >= 2:
            auc = roc_auc_score(y_true, y_score)
            ap = average_precision_score(y_true, y_score)
            print(f"Frame-level AUC-ROC: {auc:.4f} | Average Precision (AP): {ap:.4f}")
        else:
            print("Annotations present, but only one class in y_true; skipping AUC-ROC / AP.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3D-MIL Dementia Agitation Detector.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_3d_mil.pth"))
    parser.add_argument("--input", type=Path, default=Path("data"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    evaluate(cfg, args.checkpoint, args.input, args.annotations)


if __name__ == "__main__":
    main()
