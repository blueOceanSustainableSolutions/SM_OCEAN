"""Command-line training entrypoint used by train.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml

from src.data.datamodule import WaveDataModule
from src.data.synthetic import SyntheticConfig
from src.data.era5_dataset import Era5Config
from src.training.lit_module import ScheduledSamplingConfig, WaveLightningModule
from src.utils.seeding import seed_everything


def build_module(cfg: dict) -> WaveLightningModule:
    model_cfg = cfg.get("model", {})
    scheduled_cfg = cfg.get("scheduled_sampling", {})
    loss_cfg = cfg.get("loss", {})

    sched = ScheduledSamplingConfig(
        schedule_type=scheduled_cfg.get("schedule_type", "linear"),
        start_epoch=scheduled_cfg.get("start_epoch", 0),
        end_epoch=scheduled_cfg.get("end_epoch", cfg.get("trainer", {}).get("max_epochs", 10)),
        start_p=scheduled_cfg.get("start_p", 1.0),
        end_p=scheduled_cfg.get("end_p", 0.1),
    )

    module = WaveLightningModule(
        lr=model_cfg.get("lr", 1e-3),
        weight_hs=loss_cfg.get("weight_hs", 1.0),
        weight_tp=loss_cfg.get("weight_tp", 1.0),
        weight_dir=loss_cfg.get("weight_dir", 1.0),
        sched_cfg=sched,
    )
    return module


def build_datamodule(cfg: dict) -> WaveDataModule:
    data_cfg = cfg.get("data", {})
    syn_cfg = data_cfg.get("synthetic", {})
    era5_cfg_dict = data_cfg.get("era5", {})

    # Synthetic configuration (default / fallback)
    synthetic = SyntheticConfig(
        num_scenarios=syn_cfg.get("num_scenarios", 10),
        steps_per_scenario=syn_cfg.get("steps_per_scenario", 48),
        grid_h=syn_cfg.get("grid_h", 64),
        grid_w=syn_cfg.get("grid_w", 64),
        k_past=cfg.get("model", {}).get("k_past", 6),
        dt_hours=syn_cfg.get("dt_hours", 1.0),
    )

    # Optional ERA5 configuration. If data.era5.enabled is true, prefer ERA5.
    era5_enabled = era5_cfg_dict.get("enabled", False)
    era5_cfg = None
    if era5_enabled:
        era5_cfg = Era5Config(
            wave_path=era5_cfg_dict.get("wave_path", "data/wave_era5_new.nc"),
            wind_path=era5_cfg_dict.get("wind_path", "data/wind_era5_new.nc"),
            bathy_path=era5_cfg_dict.get("bathy_path", "data/bathy_era5_grid.nc"),
            k_past=cfg.get("model", {}).get("k_past", 6),
            dt_hours=era5_cfg_dict.get("dt_hours", 1.0),
        )

    dm = WaveDataModule(
        batch_size=data_cfg.get("batch_size", 2),
        num_workers=data_cfg.get("num_workers", 4),
        synthetic_cfg=synthetic,
        era5_cfg=era5_cfg,
    )
    return dm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg.get("seed", 42))

    module = build_module(cfg)
    datamodule = build_datamodule(cfg)

    trainer_cfg = cfg.get("trainer", {})
    precision = trainer_cfg.get("precision", 16)

    trainer = pl.Trainer(
        default_root_dir=args.output_dir,
        max_epochs=trainer_cfg.get("max_epochs", 10),
        accelerator=trainer_cfg.get("accelerator", "auto"),
        devices=trainer_cfg.get("devices", 1),
        precision=precision,
        log_every_n_steps=10,
    )

    trainer.fit(module, datamodule=datamodule)

    # Save final checkpoint
    ckpt_path = Path(args.output_dir) / "last.ckpt"
    trainer.save_checkpoint(str(ckpt_path))


if __name__ == "__main__":
    main()
