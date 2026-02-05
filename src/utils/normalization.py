"""Normalization utilities for per-channel mean/std handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class ChannelNormStats:
    mean: torch.Tensor  # [C]
    std: torch.Tensor   # [C]

    def to(self, device: torch.device) -> "ChannelNormStats":
        return ChannelNormStats(mean=self.mean.to(device), std=self.std.to(device))


def normalize(tensor: torch.Tensor, stats: Optional[ChannelNormStats]) -> torch.Tensor:
    if stats is None:
        return tensor
    # assume tensor shape [B, C, H, W]
    return (tensor - stats.mean[None, :, None, None]) / (stats.std[None, :, None, None] + 1e-6)


def denormalize(tensor: torch.Tensor, stats: Optional[ChannelNormStats]) -> torch.Tensor:
    if stats is None:
        return tensor
    return tensor * (stats.std[None, :, None, None] + 1e-6) + stats.mean[None, :, None, None]
