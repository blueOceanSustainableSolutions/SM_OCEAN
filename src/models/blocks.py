"""Model building blocks: ConvLSTM, UNet encoder/decoder, fusion, etc."""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=padding)
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_state(self, batch: int, spatial: Tuple[int, int], device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        H, W = spatial
        h = torch.zeros(batch, self.hidden_dim, H, W, device=device, dtype=dtype)
        c = torch.zeros(batch, self.hidden_dim, H, W, device=device, dtype=dtype)
        return h, c


class ConvLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        self.cell = ConvLSTMCell(input_dim, hidden_dim, kernel_size)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Process a sequence of feature maps.

        Args:
            x_seq: [B, T, C, H, W]
        Returns:
            h_T: [B, hidden_dim, H, W] final hidden state.
        """
        B, T, C, H, W = x_seq.shape
        device = x_seq.device
        dtype = x_seq.dtype
        h, c = self.cell.init_state(B, (H, W), device, dtype)
        for t in range(T):
            h, c = self.cell(x_seq[:, t], (h, c))
        return h


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetEncoder(nn.Module):
    def __init__(self, in_ch: int, base_ch: int, num_layers: int):
        super().__init__()
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_ch
        for i in range(num_layers):
            out_ch = base_ch * (2 ** i)
            self.downs.append(DoubleConv(ch, out_ch))
            self.pools.append(nn.MaxPool2d(2))
            ch = out_ch
        self.out_channels = ch

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        feats: List[torch.Tensor] = []
        for down, pool in zip(self.downs, self.pools):
            x = down(x)
            feats.append(x)
            x = pool(x)
        return x, feats


class UNetDecoder(nn.Module):
    def __init__(self, out_channels: int, base_ch: int, num_layers: int):
        super().__init__()
        self.ups = nn.ModuleList()
        self.convs = nn.ModuleList()
        # Start from the encoder bottleneck channel count and step down.
        prev_ch = base_ch * (2 ** (num_layers - 1))
        for i in reversed(range(num_layers)):
            in_ch = base_ch * (2 ** i)
            # Upsample from previous channels to the current in_ch, then
            # concatenate with the corresponding skip (also in_ch), so the
            # DoubleConv sees 2 * in_ch channels.
            self.ups.append(nn.ConvTranspose2d(prev_ch, in_ch, kernel_size=2, stride=2))
            self.convs.append(DoubleConv(in_ch * 2, in_ch))
            prev_ch = in_ch
        self.final_conv = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, feats: List[torch.Tensor]) -> torch.Tensor:
        for up, conv, skip in zip(self.ups, self.convs, reversed(feats)):
            x = up(x)
            # handle odd sized inputs by center-crop skip if needed
            if x.shape[-2:] != skip.shape[-2:]:
                dh = skip.shape[-2] - x.shape[-2]
                dw = skip.shape[-1] - x.shape[-1]
                skip = skip[:, :, dh // 2 : skip.shape[-2] - (dh - dh // 2), dw // 2 : skip.shape[-1] - (dw - dw // 2)]
            x = torch.cat([skip, x], dim=1)
            x = conv(x)
        return self.final_conv(x)


class BathymetryEncoder(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            DoubleConv(in_ch, out_ch),
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FusionBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1x1 = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv1x1(x)
