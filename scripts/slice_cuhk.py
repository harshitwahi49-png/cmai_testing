"""Inspect and slice clips from CUHK Avenue videos into MP4 clips."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def inspect_video(video_path: Path) -> dict:
    """Return basic metadata and top motion-activity windows for a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    prev_gray = None
    diffs = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            diffs.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
        else:
            diffs.append(0.0)
        prev_gray = gray
    cap.release()

    arr = np.asarray(diffs, dtype=np.float32)
    win = max(1, int(fps * 2))
    if len(arr) >= win:
        kernel = np.ones(win, dtype=np.float32) / win
        smooth = np.convolve(arr, kernel, mode="same")
    else:
        smooth = arr

    peak_frame = int(np.argmax(smooth)) if len(smooth) else 0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration_sec": frame_count / fps if fps > 0 else 0.0,
        "width": width,
        "height": height,
        "peak_motion_frame": peak_frame,
        "peak_motion_sec": peak_frame / fps if fps > 0 else 0.0,
    }


def slice_clip(
    video_path: Path,
    output_path: Path,
    start_sec: float,
    end_sec: float,
) -> dict:
    """Slice [start_sec, end_sec] from video_path into an MP4 file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = min(total_frames - 1, int(round(end_sec * fps)))
    if end_frame <= start_frame:
        cap.release()
        raise ValueError(f"Invalid slice range: {start_frame}..{end_frame}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter: {output_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    for idx in range(start_frame, end_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        written += 1

    writer.release()
    cap.release()
    return {
        "output": str(output_path),
        "fps": fps,
        "start_frame": start_frame,
        "end_frame": start_frame + written - 1,
        "frames_written": written,
        "duration_sec": written / fps if fps > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and slice CUHK Avenue videos.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float, default=5.0)
    args = parser.parse_args()

    if args.inspect:
        info = inspect_video(args.input)
        print(info)
    if args.output:
        res = slice_clip(args.input, args.output, args.start_sec, args.end_sec)
        print(res)


if __name__ == "__main__":
    main()
