from __future__ import annotations

import pytest
import torch

from src.platform.plugins.sampling import ScheduleContext
from src.platform.runtime.native.sampling.flow_schedule import (
    _build_ideogram_logit_normal_schedule,
    ideogram_logit_normal_sigmas,
)

THIRD_PARTY_WORKFLOW_1024 = [
    0.999876605, 0.991060628, 0.977539316, 0.957473699, 0.928621864, 0.887956690, 0.831538952,
    0.754565079, 0.651908121, 0.519732659, 0.358903847, 0.180174868, 0.000552779,
]


def _reference(steps, pixels, mu=1.25, std=2.25, alpha=0.25):
    import math
    mean = mu + alpha * math.log(pixels / (512 * 512))
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32).to(torch.float64)
    t = 1 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t = t.clamp(1 / (1 + math.exp(9.0)), 1 / (1 + math.exp(-7.5))).to(torch.float32)
    return [1.0 - float(t[steps - k]) for k in range(steps + 1)]


def test_twelve_steps_at_1024_reproduce_a_published_46_schedule():
    sigmas = ideogram_logit_normal_sigmas(12, 64 * 64)
    assert sigmas.dtype == torch.float32
    assert sigmas.tolist() == pytest.approx(THIRD_PARTY_WORKFLOW_1024, abs=1e-6)


@pytest.mark.parametrize("steps,tokens", [(12, 128 * 128), (4, 64 * 32), (20, 256 * 256)])
def test_the_schedule_follows_ideograms_sampler_at_other_sizes(steps, tokens):
    sigmas = ideogram_logit_normal_sigmas(steps, tokens)
    assert sigmas.tolist() == pytest.approx(_reference(steps, tokens * 256), abs=1e-6)
    assert all(a > b for a, b in zip(sigmas.tolist(), sigmas.tolist()[1:]))


def test_the_builder_reads_the_token_count_and_options():
    ctx = ScheduleContext(steps=12, options={"mu": 0.0, "std": 1.5, "alpha": 0.5}, image_seq_len=128 * 128)
    expected = ideogram_logit_normal_sigmas(12, 128 * 128, 0.0, 1.5, 0.5)
    torch.testing.assert_close(_build_ideogram_logit_normal_schedule(ctx), expected)
    default = _build_ideogram_logit_normal_schedule(ScheduleContext(steps=12, image_seq_len=4096))
    torch.testing.assert_close(default, ideogram_logit_normal_sigmas(12, 4096))


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        ideogram_logit_normal_sigmas(0, 4096)
    with pytest.raises(ValueError):
        ideogram_logit_normal_sigmas(12, 4096, std=0.0)
