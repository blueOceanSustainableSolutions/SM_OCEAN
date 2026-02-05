"""LightningModule wrapping WaveFieldForecaster with scheduled sampling and metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import pytorch_lightning as pl
import torch
from torch import nn

from src.models.wave_forecaster import WaveFieldForecaster
from src.utils.angles import angular_mae_deg, decode_direction_deg


@dataclass
class ScheduledSamplingConfig:
    schedule_type: str = "linear"  # or "inverse_sigmoid"
    start_epoch: int = 0
    end_epoch: int = 10
    start_p: float = 1.0
    end_p: float = 0.1


def scheduled_sampling_prob(cfg: ScheduledSamplingConfig, current_epoch: int) -> float:
    if current_epoch <= cfg.start_epoch:
        return cfg.start_p
    if current_epoch >= cfg.end_epoch:
        return cfg.end_p
    t = (current_epoch - cfg.start_epoch) / max(cfg.end_epoch - cfg.start_epoch, 1)
    if cfg.schedule_type == "linear":
        return cfg.start_p + t * (cfg.end_p - cfg.start_p)
    elif cfg.schedule_type == "inverse_sigmoid":
        k = 1.0
        return cfg.end_p + (cfg.start_p - cfg.end_p) / (1.0 + torch.exp(torch.tensor(k * (t - 0.5)))).item()
    else:
        raise ValueError(f"Unknown schedule_type: {cfg.schedule_type}")


class WaveLightningModule(pl.LightningModule):
    def __init__(
        self,
        model: Optional[WaveFieldForecaster] = None,
        lr: float = 1e-3,
        weight_hs: float = 1.0,
        weight_tp: float = 1.0,
        weight_dir: float = 1.0,
        sched_cfg: Optional[ScheduledSamplingConfig] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["model", "sched_cfg"])
        self.model = model or WaveFieldForecaster()
        self.lr = lr
        self.weight_hs = weight_hs
        self.weight_tp = weight_tp
        self.weight_dir = weight_dir
        self.sched_cfg = sched_cfg or ScheduledSamplingConfig()
        self.criterion = nn.SmoothL1Loss(reduction="none")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        # pred/target: [B, 4, H, W] -> (Hs, Tp, sinDir, cosDir)
        sea_mask = mask  # [B, 1, H, W]
        hs_loss = self.criterion(pred[:, 0:1], target[:, 0:1]) * sea_mask
        tp_loss = self.criterion(pred[:, 1:2], target[:, 1:2]) * sea_mask
        sin_loss = self.criterion(pred[:, 2:3], target[:, 2:3]) * sea_mask
        cos_loss = self.criterion(pred[:, 3:4], target[:, 3:4]) * sea_mask
        dir_loss = (sin_loss + cos_loss) * 0.5

        hs_loss = hs_loss.sum() / (sea_mask.sum() + 1e-6)
        tp_loss = tp_loss.sum() / (sea_mask.sum() + 1e-6)
        dir_loss = dir_loss.sum() / (sea_mask.sum() + 1e-6)

        total = self.weight_hs * hs_loss + self.weight_tp * tp_loss + self.weight_dir * dir_loss
        return {"loss": total, "hs": hs_loss, "tp": tp_loss, "dir": dir_loss}

    def _step(self, batch: Dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        pred = self.model(batch)
        target = batch["target_wave"]  # [B, 4, H, W]
        mask = batch["mask"]
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        losses = self._compute_loss(pred, target, mask)

        # Metrics: RMSE for Hs/Tp, angular MAE for Dir
        hs_rmse = torch.sqrt(losses["hs"] + 1e-8)
        tp_rmse = torch.sqrt(losses["tp"] + 1e-8)

        pred_sin = pred[:, 2]
        pred_cos = pred[:, 3]
        tgt_sin = target[:, 2]
        tgt_cos = target[:, 3]
        pred_deg = decode_direction_deg(pred_sin, pred_cos)
        tgt_deg = decode_direction_deg(tgt_sin, tgt_cos)
        ang_mae = angular_mae_deg(pred_deg, tgt_deg)

        self.log(f"{stage}_loss", losses["loss"], prog_bar=True)
        self.log(f"{stage}_hs_rmse", hs_rmse, prog_bar=True)
        self.log(f"{stage}_tp_rmse", tp_rmse, prog_bar=True)
        self.log(f"{stage}_dir_mae_deg", ang_mae, prog_bar=True)
        return losses["loss"]

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        # For now, we just use teacher forcing; scheduled sampling can be applied
        # in an extended multi-step training setup if desired.
        return self._step(batch, "train")

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "test")

    def rollout(self, batch: Dict[str, torch.Tensor], horizon: int) -> torch.Tensor:
        """Autoregressive multi-step rollout (Network B).

        Args:
            batch: dict with keys bathy, mask, wind_seq, wave_seq, target_wave. wave_seq has shape [B, T, 4, H, W].
            horizon: number of future steps to predict.
        Returns:
            Tensor [B, horizon, 4, H, W]
        """
        bathy = batch["bathy"]
        mask = batch["mask"]
        wind_seq = batch["wind_seq"]
        wave_seq = batch["wave_seq"]

        preds = []
        cur_wave_seq = wave_seq
        for h in range(horizon):
            step_batch = {
                "bathy": bathy,
                "mask": mask,
                "wind_seq": wind_seq,
                "wave_seq": cur_wave_seq,
            }
            next_wave = self.model.predict_next(step_batch)
            preds.append(next_wave)
            # shift and append prediction
            cur_wave_seq = torch.cat([cur_wave_seq[:, 1:], next_wave.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)
