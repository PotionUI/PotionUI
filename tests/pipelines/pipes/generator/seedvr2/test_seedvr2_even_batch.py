from __future__ import annotations

import pytest

from src.pipelines.pipes.generator.seedvr2 import batching as B
from src.pipelines.pipes.generator.seedvr2.main import _count_windows, _even_batch_size


@pytest.mark.parametrize(
    "frames,cap,expected",
    [
        (55, 49, 29),
        (49, 49, 49),
        (30, 49, 49),
        (50, 49, 25),
        (98, 49, 49),
        (99, 49, 33),
        (200, 49, 41),
        (0, 49, 49),
    ],
)
def test_even_batch_size_splits_evenly(frames, cap, expected):
    assert _even_batch_size(frames, cap, 0) == expected


def test_even_batch_size_never_exceeds_cap_and_stays_4n1():
    for frames in range(1, 400):
        size = _even_batch_size(frames, 49, 0)
        assert size <= 49
        assert (size - 1) % 4 == 0


def test_even_batch_size_keeps_window_count_minimal():
    for frames in range(50, 400):
        size = _even_batch_size(frames, 49, 0)
        assert _count_windows(frames, size, 0) == _count_windows(frames, 49, 0)


def test_even_batch_size_shrinks_padded_tail():
    windows, _ = B.plan_batches(55, _even_batch_size(55, 49, 0), 0)
    assert windows[-1][1] - windows[-1][0] >= 26


def test_even_batch_size_accounts_for_overlap():
    for frames in range(50, 300):
        for overlap in (0, 4, 8):
            size = _even_batch_size(frames, 49, overlap)
            assert size <= 49
            assert _count_windows(frames, size, overlap) <= _count_windows(frames, 49, overlap)
            windows, _ = B.plan_batches(frames, size, overlap)
            assert windows[-1][1] == frames


def test_even_batch_size_counts_prepended_frames():
    assert _even_batch_size(45, 49, 0, prepend_frames=10) == _even_batch_size(55, 49, 0)


def test_video_auto_batch_splits_a_just_over_cap_clip_evenly(monkeypatch):
    from tests.pipelines.pipes.generator.seedvr2 import test_seedvr2_throughput as t

    gen = t._FakeGen(oom_at_or_above=999)
    t._wire(monkeypatch, gen, n_frames=55)
    monkeypatch.setattr(t.m, "free_vram_gb", lambda device: 24.0)
    pipe = t.GeneratorSeedVR2Pipe(t._base_config(batch_size=0))

    pipe.process(t._video_input(), lambda o: None)

    assert gen.batch_calls == [29]


def test_video_explicit_batch_is_not_rebalanced(monkeypatch):
    from tests.pipelines.pipes.generator.seedvr2 import test_seedvr2_throughput as t

    gen = t._FakeGen(oom_at_or_above=999)
    t._wire(monkeypatch, gen, n_frames=55)
    monkeypatch.setattr(t.m, "free_vram_gb", lambda device: 24.0)
    pipe = t.GeneratorSeedVR2Pipe(t._base_config(batch_size=49))

    pipe.process(t._video_input(), lambda o: None)

    assert gen.batch_calls == [49]
