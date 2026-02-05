"""Full WaveFieldForecaster model combining bathymetry, temporal encoder, fusion, and UNet decoder."""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from src.models.blocks import BathymetryEncoder, ConvLSTM, FusionBlock, UNetEncoder, UNetDecoder


class WaveFieldForecaster(nn.Module):
    """Network A: short-time wave field forecasting.

    Expects inputs:
      - bathy: [B, 1, H, W]
      - mask: [B, 1, H, W]
      - wind_seq: [B, T, 2, H, W]
      - wave_seq: [B, T, 4, H, W]  (Hs, Tp, sinDir, cosDir)
    Outputs:
      - next_wave: [B, 4, H, W]
    """

    def __init__(
        self,
        in_channels_wave: int = 4,
        in_channels_wind: int = 2,
        bathy_channels: int = 1,
        base_channels: int = 64,
        num_unet_layers: int = 4,
        convlstm_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.bathy_encoder = BathymetryEncoder(bathy_channels, base_channels)

        # temporal encoder operates on concatenated wind+wave features
        self.temporal_proj = nn.Conv2d(in_channels_wave + in_channels_wind, base_channels, kernel_size=3, padding=1)
        self.temporal_encoder = ConvLSTM(base_channels, convlstm_hidden, kernel_size=3)

        # UNet encoder/decoder for spatial structure of fused features
        self.unet_encoder = UNetEncoder(in_ch=convlstm_hidden + base_channels, base_ch=base_channels, num_layers=num_unet_layers)
        self.fusion_block = FusionBlock(in_ch=self.unet_encoder.out_channels, out_ch=self.unet_encoder.out_channels)
        self.unet_decoder = UNetDecoder(out_channels=4, base_ch=base_channels, num_layers=num_unet_layers)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        bathy = batch["bathy"]  # [B, 1, H, W]
        wind_seq = batch["wind_seq"]  # [B, T, 2, H, W]
        wave_seq = batch["wave_seq"]  # [B, T, 4, H, W]

        B, T, _, H, W = wind_seq.shape

        bathy_feat = self.bathy_encoder(bathy)  # [B, Cb, H, W]

        # temporal encoding over concatenated wind+wave features
        x_seq = torch.cat([wind_seq, wave_seq], dim=2)  # [B, T, 6, H, W]
        x_seq = x_seq.view(B * T, -1, H, W)
        x_seq = self.temporal_proj(x_seq)
        x_seq = x_seq.view(B, T, -1, H, W)
        temporal_latent = self.temporal_encoder(x_seq)  # [B, convlstm_hidden, H, W]

        fused = torch.cat([temporal_latent, bathy_feat], dim=1)  # [B, C, H, W]
        enc_out, skips = self.unet_encoder(fused)
        enc_out = self.fusion_block(enc_out)
        out = self.unet_decoder(enc_out, skips)  # [B, 4, H, W]
        return out

    def predict_next(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Single-step prediction convenience wrapper."""
        return self.forward(batch)
