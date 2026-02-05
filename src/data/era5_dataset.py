from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset
import xarray as xr


@dataclass
class Era5Config:
    wave_path: str = "../../scripts/data/wave_era5_new.nc"
    wind_path: str = "../../scripts/data/wind_era5_new.nc"
    bathy_path: str = "../../scripts/data/bathy_era5_grid.nc"
    k_past: int = 6
    dt_hours: float = 1.0
    train_frac: float = 0.8
    val_frac: float = 0.1


class Era5WaveDataset(Dataset):
    """Dataset that builds k-past sequences from ERA5 + bathymetry files.

    Each item corresponds to a single time index t, with k_past past steps
    used as input and the field at t as target.
    """

    def __init__(self, cfg: Era5Config, indices: List[int] | None = None):
        super().__init__()
        self.cfg = cfg

        # Load datasets lazily but keep references; xarray handles on-demand IO.
        self.wave_ds = xr.open_dataset(cfg.wave_path, engine="h5netcdf")
        self.wind_ds = xr.open_dataset(cfg.wind_path, engine="h5netcdf")
        self.bathy_ds = xr.open_dataset(cfg.bathy_path, engine="h5netcdf")

        # Assume standard dimension names: time, latitude, longitude
        self.times = self.wave_ds["time"].values
        num_steps = len(self.times)

        # Valid target times: t where we have k_past history
        all_indices = list(range(cfg.k_past, num_steps))

        if indices is None:
            self.indices = all_indices
        else:
            self.indices = indices

        # Cache bathymetry and mask in memory
        depth = self.bathy_ds["depth"].values  # [H, W]
        mask = self.bathy_ds["mask"].values   # [H, W]
        self.bathy = torch.from_numpy(depth.astype("float32")).unsqueeze(0)  # [1, H, W]
        self.mask = torch.from_numpy(mask.astype("float32")).unsqueeze(0)    # [1, H, W]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict:
        t = self.indices[idx]
        k = self.cfg.k_past

        # Select time window [t-k, ..., t-1] for inputs
        t_start = t - k
        t_end = t  # exclusive in slice below

        # Wind variables (standard ERA5 single-level names u10, v10)
        u10 = self.wind_ds["u10"].isel(time=slice(t_start, t_end)).values  # [k, H, W]
        v10 = self.wind_ds["v10"].isel(time=slice(t_start, t_end)).values  # [k, H, W]

        wind_seq_np = np.stack([u10, v10], axis=1)  # [k, 2, H, W]

        # Wave variables: Hs (swh), Tp (pp1d), mean wave direction (mwd, degrees)
        hs = self.wave_ds["swh"].isel(time=slice(t_start, t_end)).values    # [k, H, W]
        tp = self.wave_ds["pp1d"].isel(time=slice(t_start, t_end)).values   # [k, H, W]
        mwd_deg = self.wave_ds["mwd"].isel(time=slice(t_start, t_end)).values  # [k, H, W]

        mwd_rad = np.deg2rad(mwd_deg)
        sin_dir = np.sin(mwd_rad)
        cos_dir = np.cos(mwd_rad)

        wave_seq_np = np.stack([hs, tp, sin_dir, cos_dir], axis=1)  # [k, 4, H, W]

        # Target at time t (next step after the k past inputs)
        hs_t = self.wave_ds["swh"].isel(time=t).values  # [H, W]
        tp_t = self.wave_ds["pp1d"].isel(time=t).values
        mwd_t_deg = self.wave_ds["mwd"].isel(time=t).values
        mwd_t_rad = np.deg2rad(mwd_t_deg)
        sin_t = np.sin(mwd_t_rad)
        cos_t = np.cos(mwd_t_rad)

        target_wave_np = np.stack([hs_t, tp_t, sin_t, cos_t], axis=0)  # [4, H, W]

        wind_seq = torch.from_numpy(wind_seq_np.astype("float32"))
        wave_seq = torch.from_numpy(wave_seq_np.astype("float32"))
        target_wave = torch.from_numpy(target_wave_np.astype("float32"))

        sample = {
            "bathy": self.bathy,             # [1, H, W]
            "mask": self.mask,               # [1, H, W]
            "wind_seq": wind_seq,           # [k, 2, H, W]
            "wave_seq": wave_seq,           # [k, 4, H, W]
            "target_wave": target_wave,     # [4, H, W]
            "metadata": {
                "dt_hours": self.cfg.dt_hours,
                "time_index": int(t),
            },
        }
        return sample
