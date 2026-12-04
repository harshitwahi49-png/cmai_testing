"""Spatiotemporal Autoencoder (PyTorch) + Person 2 VideoEncoder plugin."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from person1.features import KEY_JOINTS
from person1.io import load_perception
from person2.chunking import temporal_chunks
from person2.config import Person2Config
from person2.contracts import Embedding
from person2.embeddings import packed, space_id, usable_pose


NUM_JOINTS = len(KEY_JOINTS)  # 13
IN_CHANNELS = NUM_JOINTS * 2  # 26 (x, y per joint)


class PoseSpatiotemporalAutoencoder(nn.Module):
    """1D temporal-convolutional autoencoder over 13-joint body-normalized pose sequences."""

    def __init__(self, seq_len: int = 16, latent_dim: int = 16):
        super().__init__()
        if seq_len % 4 != 0:
            raise ValueError("seq_len must be divisible by 4")
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        reduced_len = seq_len // 4

        self.encoder_conv = nn.Sequential(
            nn.Conv1d(IN_CHANNELS, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.fc_enc = nn.Linear(16 * reduced_len, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 16 * reduced_len)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose1d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(32, IN_CHANNELS, kernel_size=3, padding=1),
        )
        self.reduced_len = reduced_len

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder_conv(x)
        h = h.flatten(start_dim=1)
        return self.fc_enc(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z)
        h = h.view(z.size(0), 16, self.reduced_len)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z


def observations_to_tensor(
    observations: Sequence, seq_len: int = 16
) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert chunk observations into (IN_CHANNELS, seq_len) pose tensor and validity mask."""
    if len(observations) < 2:
        return None
    raw = np.zeros((len(observations), IN_CHANNELS), dtype=np.float32)
    mask = np.zeros((len(observations), IN_CHANNELS), dtype=np.float32)

    valid_frames = 0
    for t, obs in enumerate(observations):
        frame_ok = False
        for j_idx, joint in enumerate(KEY_JOINTS):
            if usable_pose(obs, joint):
                pt = obs.normalized_pose.landmarks[joint]
                raw[t, 2 * j_idx] = float(pt.x)
                raw[t, 2 * j_idx + 1] = float(pt.y)
                mask[t, 2 * j_idx] = 1.0
                mask[t, 2 * j_idx + 1] = 1.0
                frame_ok = True
        if frame_ok:
            valid_frames += 1

    if valid_frames < 2:
        return None

    # Resample linearly along time indices to fixed seq_len
    src_t = np.linspace(0.0, 1.0, len(observations))
    dst_t = np.linspace(0.0, 1.0, seq_len)
    resampled = np.zeros((IN_CHANNELS, seq_len), dtype=np.float32)
    res_mask = np.zeros((IN_CHANNELS, seq_len), dtype=np.float32)

    for c in range(IN_CHANNELS):
        valid_idx = np.where(mask[:, c] > 0.5)[0]
        if len(valid_idx) >= 2:
            resampled[c] = np.interp(dst_t, src_t[valid_idx], raw[valid_idx, c])
            res_mask[c] = 1.0
        elif len(valid_idx) == 1:
            resampled[c] = raw[valid_idx[0], c]
            res_mask[c] = 1.0

    return resampled, res_mask


class STAutoencoderEncoder:
    """Person 2 VideoEncoder exposing trained PoseSpatiotemporalAutoencoder latent + recon MSE."""

    def __init__(self, checkpoint_path: str):
        ckpt_path = Path(checkpoint_path)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.seq_len = int(payload["seq_len"])
        self.latent_dim = int(payload["latent_dim"])
        self.mean = np.asarray(payload["mean"], dtype=np.float32).reshape(IN_CHANNELS, 1)
        self.std = np.asarray(payload["std"], dtype=np.float32).reshape(IN_CHANNELS, 1)

        self.model = PoseSpatiotemporalAutoencoder(seq_len=self.seq_len, latent_dim=self.latent_dim)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

        self.feature_names = [f"st_ae.latent_{i}" for i in range(self.latent_dim)] + ["st_ae.recon_mse"]
        self.space = space_id(
            "pose_st_ae_v1",
            self.feature_names,
            {"seq_len": self.seq_len, "latent_dim": self.latent_dim, "ckpt": ckpt_path.name},
        )

    def encode(self, observations) -> Embedding:
        converted = observations_to_tensor(observations, seq_len=self.seq_len)
        if converted is None:
            return packed(self.space, [None] * len(self.feature_names))

        seq, mask = converted
        normed = np.where(mask > 0.5, (seq - self.mean) / self.std, 0.0).astype(np.float32)
        x = torch.from_numpy(normed).unsqueeze(0)
        m = torch.from_numpy(mask).unsqueeze(0)
        with torch.no_grad():
            recon, z = self.model(x)
            denom = torch.clamp(m.sum(), min=1.0)
            mse = float((((recon - x) ** 2) * m).sum().item() / denom.item())
            latent = z.squeeze(0).cpu().numpy().tolist()

        return packed(self.space, latent + [mse])


def train_autoencoder(
    perception_paths: list[Path],
    checkpoint_out: Path,
    seq_len: int = 16,
    latent_dim: int = 16,
    epochs: int = 120,
    lr: float = 1e-3,
) -> dict:
    """Train PoseSpatiotemporalAutoencoder on all valid 2s chunks from Person 1 JSONs."""
    sequences, masks = [], []
    cfg = Person2Config()
    for path in perception_paths:
        p1 = load_perception(path)
        fps = p1.video.processed_fps or p1.video.fps
        for person in p1.persons:
            for chunk in temporal_chunks(person.observations, cfg, fps):
                converted = observations_to_tensor(chunk.observations, seq_len=seq_len)
                if converted is not None:
                    sequences.append(converted[0])
                    masks.append(converted[1])

    if not sequences:
        raise RuntimeError("No valid pose sequences found to train the spatiotemporal autoencoder.")

    x_np = np.stack(sequences, axis=0)  # (N, 26, seq_len)
    m_np = np.stack(masks, axis=0)

    # Channel-wise mean/std over valid entries
    counts = np.maximum(m_np.sum(axis=(0, 2)), 1.0)
    mean = (x_np * m_np).sum(axis=(0, 2)) / counts
    var = (((x_np - mean[None, :, None]) ** 2) * m_np).sum(axis=(0, 2)) / counts
    std = np.maximum(np.sqrt(var), 1e-3).astype(np.float32)
    mean = mean.astype(np.float32)

    x_norm = np.where(m_np > 0.5, (x_np - mean[None, :, None]) / std[None, :, None], 0.0).astype(np.float32)

    torch.manual_seed(42)
    model = PoseSpatiotemporalAutoencoder(seq_len=seq_len, latent_dim=latent_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    x_t = torch.from_numpy(x_norm)
    m_t = torch.from_numpy(m_np)
    denom = torch.clamp(m_t.sum(), min=1.0)

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        recon, _ = model(x_t)
        loss = (((recon - x_t) ** 2) * m_t).sum() / denom
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seq_len": seq_len,
            "latent_dim": latent_dim,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "state_dict": model.state_dict(),
        },
        checkpoint_out,
    )
    return {"samples": len(sequences), "epochs": epochs, "final_masked_mse": round(final_loss, 6), "checkpoint": str(checkpoint_out)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Pose Spatiotemporal Autoencoder from Person 1 JSONs.")
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()

    stats = train_autoencoder(args.inputs, args.output, args.seq_len, args.latent_dim, args.epochs)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
