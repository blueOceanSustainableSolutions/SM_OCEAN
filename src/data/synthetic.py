"""Synthetic dataset generator for SWAN surrogate.

Creates random but structured fields for bathymetry, wind, and wave variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch.utils.data import Dataset

from src.utils.angles import encode_direction_deg


@dataclass
class SyntheticConfig:
    num_scenarios: int = 10
    steps_per_scenario: int = 48
    grid_h: int = 64
    grid_w: int = 64
    k_past: int = 6
    dt_hours: float = 1.0


class SyntheticWaveDataset(Dataset):
    """Synthetic dataset mimicking SWAN outputs.

    Each item corresponds to a (scenario, time) pair with k past steps.
    """

    def __init__(self, cfg: SyntheticConfig):
        super().__init__()
        self.cfg = cfg
        self.num_items = cfg.num_scenarios * (cfg.steps_per_scenario - cfg.k_past - 1)

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, idx: int) -> Dict:
        c = self.cfg
        scenario_idx = idx // (c.steps_per_scenario - c.k_past - 1)
        t_idx = idx % (c.steps_per_scenario - c.k_past - 1)

        H, W = c.grid_h, c.grid_w

        # Bathymetry: simple sloping plane with noise
        y = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        bathy = -50.0 * y + 5.0 * torch.randn(H, W)  # [H, W]
        bathy = bathy.unsqueeze(0)  # [1, H, W]

        # Optional land/sea mask: sea where depth < -1 m
        mask = (bathy < -1.0).to(torch.float32)

        # Wind sequence (k, 2, H, W)
        wind_seq = torch.randn(c.k_past, 2, H, W) * 10.0

        # Wave sequence (Hs, Tp, Dir) for k past steps
        hs_seq = torch.rand(c.k_past, 1, H, W) * 5.0
        tp_seq = torch.rand(c.k_past, 1, H, W) * 15.0
        dir_deg_seq = torch.rand(c.k_past, 1, H, W) * 360.0

        # Encode direction to sin/cos per timestep, vectorized over k
        dir_enc = encode_direction_deg(dir_deg_seq)  # [k, 1, H, W, 2]
        sin_dir = dir_enc[..., 0]  # [k, 1, H, W]
        cos_dir = dir_enc[..., 1]  # [k, 1, H, W]

        wave_seq = torch.cat([hs_seq, tp_seq, sin_dir, cos_dir], dim=1)  # [k, 4, H, W]

        # Target at t+1 (simple evolution: add small noise/drift)
        target_hs = hs_seq[-1] + 0.1 * torch.randn(1, H, W)
        target_tp = tp_seq[-1] + 0.1 * torch.randn(1, H, W)
        target_dir_deg = (dir_deg_seq[-1] + 10.0) % 360.0
        target_dir_enc = encode_direction_deg(target_dir_deg)  # [1, H, W, 2]
        target_sin = target_dir_enc[..., 0]
        target_cos = target_dir_enc[..., 1]
        target_wave = torch.cat([target_hs, target_tp, target_sin, target_cos], dim=0)  # [4, H, W]

        sample = {
            "bathy": bathy,  # [1, H, W]
            "mask": mask,    # [1, H, W]
            "wind_seq": wind_seq,  # [k, 2, H, W]
            "wave_seq": wave_seq,  # [k, 4, H, W]
            "target_wave": target_wave,  # [4, H, W]
            "metadata": {
                "dt_hours": c.dt_hours,
                "scenario_id": int(scenario_idx),
                "t_idx": int(t_idx),
            },
        }
        return sample
