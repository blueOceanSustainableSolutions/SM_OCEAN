"""CLI for running rollout predictions using a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch

from src.data.datamodule import WaveDataModule
from src.data.synthetic import SyntheticConfig
from src.training.lit_module import WaveLightningModule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--output", type=str, default="rollout.pt")
    args = parser.parse_args()

    # Minimal synthetic datamodule just to get a batch shape; in practice, replace
    # with real dataset/datamodule loading SWAN outputs.
    dm = WaveDataModule(synthetic_cfg=SyntheticConfig(num_scenarios=1, steps_per_scenario=48))
    dm.setup()
    batch = next(iter(dm.test_dataloader()))

    model = WaveLightningModule.load_from_checkpoint(args.checkpoint)
    model.eval()
    model.freeze()

    with torch.no_grad():
        rollout = model.rollout(batch, horizon=args.horizon)  # [B, H, 4, H, W]

    torch.save({"rollout": rollout.cpu(), "metadata": batch["metadata"]}, args.output)
    print(f"Saved rollout to {args.output}")


if __name__ == "__main__":
    main()
