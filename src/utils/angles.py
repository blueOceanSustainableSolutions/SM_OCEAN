"""Angle encoding/decoding utilities for wave direction fields.

Angles are in degrees in [0, 360) at the data interface.
Internally we use sin/cos encoding to avoid wrap-around issues.
"""

from __future__ import annotations

import torch


def deg_to_rad(deg: torch.Tensor) -> torch.Tensor:
    return deg * torch.pi / 180.0


def rad_to_deg(rad: torch.Tensor) -> torch.Tensor:
    deg = rad * 180.0 / torch.pi
    # Map to [0, 360)
    return (deg + 360.0) % 360.0


def encode_direction_deg(direction_deg: torch.Tensor) -> torch.Tensor:
    """Encode direction (degrees) into sin/cos channels.

    Args:
        direction_deg: Tensor [...], degrees in [0, 360).

    Returns:
        Tensor [..., 2] where last dim is (sin, cos).
    """
    rad = deg_to_rad(direction_deg)
    sin = torch.sin(rad)
    cos = torch.cos(rad)
    return torch.stack([sin, cos], dim=-1)


def decode_direction_deg(sin_dir: torch.Tensor, cos_dir: torch.Tensor) -> torch.Tensor:
    """Decode direction in degrees from sin/cos.

    Args:
        sin_dir: Tensor [...]
        cos_dir: Tensor [...]

    Returns:
        Tensor [...], direction in degrees in [0, 360).
    """
    rad = torch.atan2(sin_dir, cos_dir)
    return rad_to_deg(rad)


def angular_mae_deg(pred_deg: torch.Tensor, target_deg: torch.Tensor) -> torch.Tensor:
    """Compute angular MAE in degrees, accounting for wrap-around."""
    diff = torch.abs(pred_deg - target_deg) % 360.0
    diff = torch.minimum(diff, 360.0 - diff)
    return diff.mean()
