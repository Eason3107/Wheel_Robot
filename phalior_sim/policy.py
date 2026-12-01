"""Standalone actor policy loader for rsl-rl Phalior checkpoints (e.g. model_11500.pt)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class PhaliorActorMLP(nn.Module):
    """Exact 21 -> 128 -> 128 -> 64 -> 4 ELU actor matching PhaliorShoulderServoCfgPPO."""

    def __init__(self, obs_dim: int = 21, hidden_dims: tuple[int, ...] = (128, 128, 64), act_dim: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ELU())
            in_dim = h
        layers.append(nn.Linear(in_dim, act_dim))
        self.actor = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def load_phalior_actor(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> PhaliorActorMLP:
    """Load actor weights from an rsl-rl checkpoint dict or TorchScript archive."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    actor_sd = {k: v for k, v in sd.items() if k.startswith("actor.")}
    if not actor_sd:
        raise ValueError(f"No 'actor.*' weights found in {ckpt_path}")

    model = PhaliorActorMLP()
    missing, unexpected = model.load_state_dict(actor_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")

    model.to(device=device, dtype=torch.float32)
    model.eval()
    return model
