"""LightningDataModule for SWAN surrogate model.

Currently backed by a synthetic dataset but structured to later accept
real NetCDF/Zarr/NumPy data.
"""

from __future__ import annotations

from typing import Optional

import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split

from src.data.synthetic import SyntheticConfig, SyntheticWaveDataset
from src.data.era5_dataset import Era5Config, Era5WaveDataset


class WaveDataModule(pl.LightningDataModule):
    def __init__(
        self,
        batch_size: int = 2,
        num_workers: int = 4,
        synthetic_cfg: Optional[SyntheticConfig] = None,
        era5_cfg: Optional[Era5Config] = None,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.synthetic_cfg = synthetic_cfg or SyntheticConfig()
        self.era5_cfg = era5_cfg

    def setup(self, stage: Optional[str] = None) -> None:
        # Prefer ERA5 dataset if configuration is provided, otherwise fall back to synthetic.
        if self.era5_cfg is not None:
            full_ds = Era5WaveDataset(self.era5_cfg)
        else:
            full_ds = SyntheticWaveDataset(self.synthetic_cfg)

        n_total = len(full_ds)
        n_val = max(int(0.1 * n_total), 1)
        n_test = max(int(0.1 * n_total), 1)
        n_train = n_total - n_val - n_test
        self.train_ds, self.val_ds, self.test_ds = random_split(
            full_ds, [n_train, n_val, n_test]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
