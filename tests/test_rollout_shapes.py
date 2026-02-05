import torch

from src.data.synthetic import SyntheticConfig, SyntheticWaveDataset
from src.training.lit_module import WaveLightningModule


def test_rollout_shape():
    cfg = SyntheticConfig(num_scenarios=1, steps_per_scenario=16, grid_h=32, grid_w=32, k_past=6)
    ds = SyntheticWaveDataset(cfg)
    batch = ds[0]
    # add batch dimension
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    model = WaveLightningModule()
    horizon = 5
    rollout = model.rollout(batch, horizon=horizon)
    assert rollout.shape[0] == 1
    assert rollout.shape[1] == horizon
    assert rollout.shape[2] == 4
    assert rollout.shape[3] == cfg.grid_h
    assert rollout.shape[4] == cfg.grid_w
