"""Training script for 3D Spatio-Temporal Multiple Instance Learning (3D-MIL)."""
from __future__ import annotations

import argparse
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from src.losses import MILRankingLoss
from src.model import ThreeDMILModel
from src.preprocess import VideoBagDataset, ensure_normal_clips, load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    """Plot MIL total loss and abnormal vs normal max-score separation curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, history["loss"], marker="o", linewidth=2, color="#1f77b4", label="Total MIL Loss")
    axes[0].set_title("3D-MIL Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["max_abn"], marker="o", linewidth=2, color="#d62728", label="Max Abnormal Score")
    axes[1].plot(epochs, history["max_norm"], marker="s", linewidth=2, color="#2ca02c", label="Max Normal Score")
    axes[1].set_title("Bag Max-Score Separation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Anomaly Score [0, 1]")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train(cfg: dict, resume_ckpt: Path | None = None) -> Path:
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(cfg["data_dir"])
    abnormal_dir = data_dir / "abnormal"
    normal_dir = data_dir / "normal"
    checkpoints_dir = Path(cfg["checkpoints_dir"])
    outputs_dir = Path(cfg["outputs_dir"])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    abnormal_paths = sorted(abnormal_dir.glob("*.mp4"))
    if not abnormal_paths:
        raise RuntimeError(f"No abnormal .mp4 clips found in {abnormal_dir}")

    normal_paths = ensure_normal_clips(
        abnormal_paths=abnormal_paths,
        normal_dir=normal_dir,
        min_normal_clips=int(cfg.get("min_normal_clips", 10)),
        calm_seconds=float(cfg.get("calm_baseline_seconds", 1.5)),
        frame_size=tuple(cfg["frame_size"]),
        crop_top_ratio=float(cfg["crop_top_ratio"]),
    )
    if not normal_paths:
        raise RuntimeError(f"No normal .mp4 clips available in {normal_dir}")

    abn_ds = VideoBagDataset(abnormal_paths, label=1, cfg=cfg)
    norm_ds = VideoBagDataset(normal_paths, label=0, cfg=cfg)

    batch_size = int(cfg["batch_size"])
    steps_per_epoch = max(1, max(len(abn_ds), len(norm_ds)) // batch_size)
    samples_per_epoch = steps_per_epoch * batch_size

    abn_loader = DataLoader(
        abn_ds,
        batch_size=batch_size,
        sampler=RandomSampler(abn_ds, replacement=True, num_samples=samples_per_epoch),
        num_workers=int(cfg.get("num_workers", 0)),
    )
    norm_loader = DataLoader(
        norm_ds,
        batch_size=batch_size,
        sampler=RandomSampler(norm_ds, replacement=True, num_samples=samples_per_epoch),
        num_workers=int(cfg.get("num_workers", 0)),
    )

    in_channels = 5 if cfg["use_optical_flow"] else 3
    model = ThreeDMILModel(
        in_channels=in_channels,
        feature_dim=int(cfg.get("feature_dim", 512)),
        backbone=str(cfg.get("backbone", "lightweight_3d")),
        pretrained=bool(cfg.get("pretrained_backbone", False)),
        dropout=float(cfg.get("dropout", 0.6)),
    ).to(device)
    if resume_ckpt is not None and resume_ckpt.exists():
        state = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        print(f"Resumed weights from {resume_ckpt} (prev loss={state.get('loss', 'n/a')})")

    criterion = MILRankingLoss(
        margin=float(cfg.get("margin", 1.0)),
        sparsity_weight=float(cfg["sparsity_weight"]),
        smoothness_weight=float(cfg["smoothness_weight"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )

    epochs = int(cfg["epochs"])
    history: dict[str, list[float]] = {"loss": [], "max_abn": [], "max_norm": []}
    best_loss = float("inf")
    best_ckpt = checkpoints_dir / "best_3d_mil.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses, epoch_abn, epoch_norm = [], [], []
        pbar = tqdm(zip(abn_loader, norm_loader), total=steps_per_epoch, desc=f"Epoch {epoch}/{epochs}", leave=False)

        for (abn_bags, _, _), (norm_bags, _, _) in pbar:
            abn_bags = abn_bags.to(device)
            norm_bags = norm_bags.to(device)

            optimizer.zero_grad()
            abn_scores, _ = model(abn_bags)
            norm_scores, _ = model(norm_bags)
            loss, metrics = criterion(abn_scores, norm_scores)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_losses.append(metrics["total"])
            epoch_abn.append(metrics["max_abn"])
            epoch_norm.append(metrics["max_norm"])
            pbar.set_postfix(loss=f"{metrics['total']:.4f}", gap=f"{metrics['max_abn'] - metrics['max_norm']:.3f}")

        mean_loss = float(np.mean(epoch_losses))
        mean_abn = float(np.mean(epoch_abn))
        mean_norm = float(np.mean(epoch_norm))
        history["loss"].append(mean_loss)
        history["max_abn"].append(mean_abn)
        history["max_norm"].append(mean_norm)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={mean_loss:.4f} | "
            f"max_abn={mean_abn:.4f} | max_norm={mean_norm:.4f}"
        )

        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(
                {
                    "epoch": epoch,
                    "loss": best_loss,
                    "config": cfg,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt,
            )

    curves_path = outputs_dir / "mil_training_curves.png"
    plot_training_curves(history, curves_path)
    print(f"Saved best checkpoint: {best_ckpt}")
    print(f"Saved training curves: {curves_path}")
    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3D-MIL Dementia Agitation Detector.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    train(cfg, resume_ckpt=args.resume)


if __name__ == "__main__":
    main()
