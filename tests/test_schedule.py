from src.training.lit_module import ScheduledSamplingConfig, scheduled_sampling_prob


def test_linear_schedule_bounds():
    cfg = ScheduledSamplingConfig(schedule_type="linear", start_epoch=0, end_epoch=10, start_p=1.0, end_p=0.0)
    assert scheduled_sampling_prob(cfg, -1) == 1.0
    assert scheduled_sampling_prob(cfg, 0) == 1.0
    assert scheduled_sampling_prob(cfg, 10) == 0.0


def test_linear_schedule_monotonic():
    cfg = ScheduledSamplingConfig(schedule_type="linear", start_epoch=0, end_epoch=10, start_p=1.0, end_p=0.0)
    p_prev = scheduled_sampling_prob(cfg, 0)
    for e in range(1, 11):
        p = scheduled_sampling_prob(cfg, e)
        assert p <= p_prev + 1e-6
        p_prev = p
