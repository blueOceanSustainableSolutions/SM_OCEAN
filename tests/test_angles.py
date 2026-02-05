import torch

from src.utils.angles import encode_direction_deg, decode_direction_deg, angular_mae_deg


def test_angle_encode_decode_identity():
    deg = torch.tensor([0.0, 90.0, 180.0, 270.0, 359.0]).view(-1, 1, 1)
    enc = encode_direction_deg(deg)
    dec = decode_direction_deg(enc[..., 0], enc[..., 1])
    assert torch.allclose(((deg - dec + 540.0) % 360.0) - 180.0, torch.zeros_like(deg), atol=1e-4)


def test_angular_mae_deg_wraparound():
    a = torch.tensor([1.0])
    b = torch.tensor([359.0])
    mae = angular_mae_deg(a, b)
    assert mae < 2.0
