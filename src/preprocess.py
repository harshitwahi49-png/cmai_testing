"""Video preprocessing, watermark cropping, optical flow, and 16-segment bag extraction."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict:
    """Load YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def crop_and_resize(
    frame: np.ndarray,
    frame_size: Tuple[int, int] = (112, 112),
    crop_top_ratio: float = 0.08,
) -> np.ndarray:
    """Crop top watermark bar and resize frame to (W, H) in RGB float32 [0, 1]."""
    h = frame.shape[0]
    top = int(round(h * crop_top_ratio))
    cropped = frame[top:, :, :] if top < h else frame
    resized = cv2.resize(cropped, (frame_size[1], frame_size[0]), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def read_video_frames(
    video_path: Path,
    frame_size: Tuple[int, int] = (112, 112),
    crop_top_ratio: float = 0.08,
    max_seconds: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Read video frames as (N, H, W, 3) float32 RGB in [0, 1] and return source FPS."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    max_frames = int(round(max_seconds * fps)) if max_seconds is not None else None

    frames: List[np.ndarray] = []
    while True:
        if max_frames is not None and len(frames) >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(crop_and_resize(frame, frame_size=frame_size, crop_top_ratio=crop_top_ratio))
    cap.release()

    if not frames:
        raise RuntimeError(f"Video contains no readable frames: {video_path}")
    return np.stack(frames, axis=0), fps


def compute_optical_flow_sequence(rgb_frames: np.ndarray) -> np.ndarray:
    """Compute dense Farneback optical flow (u, v) clipped & scaled to [-1, 1] for (N, H, W, 3)."""
    n, h, w, _ = rgb_frames.shape
    flows = np.zeros((n, h, w, 2), dtype=np.float32)
    prev_gray = cv2.cvtColor((rgb_frames[0] * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    for i in range(1, n):
        curr_gray = cv2.cvtColor((rgb_frames[i] * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        # Normalize displacement magnitude smoothly into [-1, 1]
        flows[i] = np.clip(flow / 20.0, -1.0, 1.0)
        prev_gray = curr_gray

    return flows


def frames_to_bag(
    rgb_frames: np.ndarray,
    num_segments: int = 16,
    frames_per_segment: int = 8,
    use_optical_flow: bool = True,
) -> torch.Tensor:
    """Partition a frame sequence into K=16 segments of shape (K, C, T, H, W)."""
    total_needed = num_segments * frames_per_segment
    n = len(rgb_frames)
    indices = np.linspace(0, n - 1, total_needed).round().astype(int)
    sampled_rgb = rgb_frames[indices]  # (K*T, H, W, 3)

    if use_optical_flow:
        sampled_flow = compute_optical_flow_sequence(sampled_rgb)  # (K*T, H, W, 2)
        combined = np.concatenate([sampled_rgb, sampled_flow], axis=-1)  # (K*T, H, W, 5)
    else:
        combined = sampled_rgb  # (K*T, H, W, 3)

    h, w, c = combined.shape[1:]
    # Reshape to (K, T, H, W, C) -> permute to (K, C, T, H, W)
    bag = combined.reshape(num_segments, frames_per_segment, h, w, c)
    bag = np.transpose(bag, (0, 4, 1, 2, 3)).astype(np.float32)
    return torch.from_numpy(bag)


def ping_pong_augment(frames: np.ndarray) -> np.ndarray:
    """Apply 0 -> N-1 -> 0 ping-pong temporal augmentation to extend calm baseline windows."""
    if len(frames) <= 2:
        return frames
    return np.concatenate([frames, frames[-2:0:-1]], axis=0)


def ensure_normal_clips(
    abnormal_paths: List[Path],
    normal_dir: Path,
    min_normal_clips: int = 10,
    calm_seconds: float = 1.5,
    frame_size: Tuple[int, int] = (112, 112),
    crop_top_ratio: float = 0.08,
) -> List[Path]:
    """Ensure normal_dir has at least min_normal_clips by slicing 0.0s-1.5s calm baselines + ping-pong."""
    normal_dir.mkdir(parents=True, exist_ok=True)
    normal_paths = sorted(normal_dir.glob("*.mp4"))
    if len(normal_paths) >= min_normal_clips or not abnormal_paths:
        return normal_paths

    idx = 0
    for ab_path in abnormal_paths:
        if len(normal_paths) >= min_normal_clips:
            break
        cap = cv2.VideoCapture(str(ab_path))
        if not cap.isOpened():
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        max_frames = max(4, int(round(calm_seconds * fps)))

        raw_frames: List[np.ndarray] = []
        while len(raw_frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            raw_frames.append(frame)
        cap.release()

        if len(raw_frames) < 2:
            continue

        # Ping-pong (0 -> 15 -> 0) and tile to ~5s if needed
        pp_frames = list(ping_pong_augment(np.asarray(raw_frames)))
        target_frames = max(len(pp_frames), int(round(5.0 * fps)))
        tiled = [pp_frames[i % len(pp_frames)] for i in range(target_frames)]

        out_path = normal_dir / f"auto_calm_{ab_path.stem}_{idx}.mp4"
        idx += 1
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for fr in tiled:
            writer.write(fr)
        writer.release()
        normal_paths.append(out_path)

    return sorted(normal_paths)


class VideoBagDataset(Dataset):
    """Dataset yielding 16-segment spatio-temporal bags (K=16, C, T=8, H, W) and video-level label."""

    def __init__(self, video_paths: List[Path], label: int, cfg: dict):
        self.video_paths = video_paths
        self.label = int(label)
        self.num_segments = int(cfg["num_segments"])
        self.frames_per_segment = int(cfg["frames_per_segment"])
        self.frame_size = tuple(cfg["frame_size"])
        self.crop_top_ratio = float(cfg["crop_top_ratio"])
        self.use_optical_flow = bool(cfg["use_optical_flow"])
        self._cache: Dict[int, Tuple[torch.Tensor, int, str]] = {}

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        if idx in self._cache:
            return self._cache[idx]
        path = self.video_paths[idx]
        rgb, _ = read_video_frames(
            path,
            frame_size=self.frame_size,
            crop_top_ratio=self.crop_top_ratio,
        )
        bag = frames_to_bag(
            rgb,
            num_segments=self.num_segments,
            frames_per_segment=self.frames_per_segment,
            use_optical_flow=self.use_optical_flow,
        )
        item = (bag, self.label, path.name)
        self._cache[idx] = item
        return item
