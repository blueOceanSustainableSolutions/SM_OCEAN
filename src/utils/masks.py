"""Mask utilities for land/sea handling and loss masking."""

from __future__ import annotations

import torch


def bathy_to_sea_mask(bathy: torch.Tensor, threshold: float = 0.0, sea_if_deeper: bool = True) -> torch.Tensor:
    """Create a binary sea mask from bathymetry.

    Args:
        bathy: Tensor [B, 1, H, W] depth values (m), convention up to the caller.
        threshold: Depth threshold to classify land vs sea.
        sea_if_deeper: If True, depth < threshold is land and >= is sea (or vice versa depending on convention).

    Returns:
        mask: Tensor [B, 1, H, W] with 1 for sea, 0 for land.
    """
    if sea_if_deeper:
        sea = (bathy <= threshold).to(bathy.dtype)
    else:
        sea = (bathy >= threshold).to(bathy.dtype)
    return sea


def apply_sea_mask(tensor: torch.Tensor, sea_mask: torch.Tensor) -> torch.Tensor:
    """Apply sea mask to a tensor (broadcast over channels).

    Args:
        tensor: [B, C, H, W]
        sea_mask: [B, 1, H, W]
    """
    return tensor * sea_mask
