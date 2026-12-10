"""The streaming-statistics helpers of the MACE invariant analysis."""

import numpy as np
import pytest
import torch
from e3nn.o3 import Irreps

from remedi.latent_evaluation.mace_invariant_stats import (
    LayerSpec,
    LayerStreamStats,
    _CovarianceAccumulator,
    _ReservoirSampler,
    _Welford,
    coding_rate,
    get_layer_invariant_specs,
    mean_abs_correlation,
    summarise_layer,
    summarise_total,
)


@pytest.mark.parametrize(
    ("irreps", "expected"),
    [
        # MACE-POLAR-1-M: two layers, each 512x0e + 512x1o.
        ("512x0e+512x1o+512x0e+512x1o", [(0, 0, 512, 512), (1, 512, 1024, 512)]),
        ("4x0e+2x1o+8x0e", [(0, 0, 4, 4), (1, 4, 12, 8)]),
    ],
    ids=["mace_polar", "uneven_widths"],
)
def test_get_layer_invariant_specs(irreps, expected):
    """One block of invariants per layer, at its position among the invariants."""
    specs = get_layer_invariant_specs(Irreps(irreps))
    assert [(s.layer_index, s.start, s.stop, s.width) for s in specs] == expected


def test_get_layer_invariant_specs_no_invariants_raises():
    with pytest.raises(ValueError):
        get_layer_invariant_specs(Irreps("3x1o"))


def test_welford_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=2.0, scale=3.0, size=(5000, 7)).astype(np.float64)
    w = _Welford(dim=7, device=torch.device("cpu"))
    for chunk in np.array_split(x, 11):
        w.update(torch.from_numpy(chunk))
    np.testing.assert_allclose(w.mean.numpy(), x.mean(axis=0), atol=1e-9)
    np.testing.assert_allclose(w.std.numpy(), x.std(axis=0, ddof=1), atol=1e-7)
    np.testing.assert_allclose(w.min.numpy(), x.min(axis=0))
    np.testing.assert_allclose(w.max.numpy(), x.max(axis=0))


def test_covariance_accumulator_matches_numpy():
    rng = np.random.default_rng(1)
    d = 6
    x = rng.normal(size=(2000, d)).astype(np.float64)
    acc = _CovarianceAccumulator(dim=d, device=torch.device("cpu"))
    for chunk in np.array_split(x, 8):
        acc.update(torch.from_numpy(chunk))
    cov = acc.covariance().numpy()
    np.testing.assert_allclose(cov, np.cov(x, rowvar=False), atol=1e-9)


def test_reservoir_sampler_unbiased_size():
    sampler = _ReservoirSampler(capacity=200, dim=3, seed=0)
    rng = np.random.default_rng(0)
    total = 0
    for _ in range(20):
        n = int(rng.integers(50, 200))
        sampler.update(rng.normal(size=(n, 3)).astype(np.float32))
        total += n
    sample = sampler.sample()
    assert sample.shape == (200, 3)
    assert sampler.seen == total


def test_coding_rate_zero_for_zero_cov():
    cov = np.zeros((4, 4))
    assert coding_rate(cov, eps_sq=1.0, n_samples=100) == pytest.approx(0.0, abs=1e-9)


def test_coding_rate_increases_with_variance():
    cov_small = 0.01 * np.eye(4)
    cov_large = 1.0 * np.eye(4)
    r_small = coding_rate(cov_small, eps_sq=0.25, n_samples=1000)
    r_large = coding_rate(cov_large, eps_sq=0.25, n_samples=1000)
    assert r_large > r_small


def test_mean_abs_correlation_uncorrelated_is_small():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5000, 6))
    cov = np.cov(x, rowvar=False)
    assert mean_abs_correlation(cov) < 0.05


def test_mean_abs_correlation_perfect_correlation_is_one():
    # Two perfectly correlated copies of one signal
    rng = np.random.default_rng(3)
    z = rng.normal(size=(2000, 1))
    x = np.hstack([z, z])
    cov = np.cov(x, rowvar=False)
    assert mean_abs_correlation(cov) == pytest.approx(1.0, abs=1e-6)


def test_reservoir_sampler_keeps_every_row_with_equal_probability():
    """Algorithm R: after streaming N rows, each is in the reservoir with
    probability capacity / N, whatever batch it arrived in."""
    capacity, total, trials = 10, 50, 2000
    rows = np.arange(total, dtype=np.float32).reshape(-1, 1)
    inclusion = np.zeros(total)
    for seed in range(trials):
        sampler = _ReservoirSampler(capacity=capacity, dim=1, seed=seed)
        for batch in np.array_split(rows, [7, 8, 30]):
            sampler.update(batch)
        kept = sampler.sample()[:, 0].astype(int)
        assert len(set(kept.tolist())) == capacity
        inclusion[kept] += 1
    np.testing.assert_allclose(inclusion / trials, capacity / total, atol=0.04)


def test_reservoir_sampler_later_replacement_wins():
    """Replacements are applied in stream order: with a one-slot reservoir the
    kept row is the last row whose draw hit the slot."""
    sampler = _ReservoirSampler(capacity=1, dim=1, seed=3)
    rows = np.arange(1, 200, dtype=np.float32).reshape(-1, 1)
    sampler.update(np.zeros((1, 1), dtype=np.float32))
    reference = np.random.default_rng(3)
    draws = reference.integers(0, np.arange(2, 201))
    hits = np.flatnonzero(draws == 0)
    sampler.update(rows)
    expected = rows[hits[-1], 0] if hits.size else 0.0
    assert sampler.sample()[0, 0] == expected


def test_streamed_layer_summary_matches_the_pooled_atoms():
    """Two independent channels and one constant (dead) channel, streamed in
    chunks: the summary describes the pooled atoms."""
    generator = np.random.default_rng(5)
    values = np.column_stack(
        [
            generator.normal(1.0, 2.0, size=3000),
            generator.uniform(0.0, 1.0, size=3000),
            np.full(3000, 4.0),
        ]
    )
    stats = LayerStreamStats(
        LayerSpec(layer_index=0, start=0, stop=3),
        device=torch.device("cpu"),
        reservoir_capacity=1000,
        seed=0,
    )
    for chunk in np.array_split(values, 7):
        stats.update(torch.from_numpy(chunk))

    summary = summarise_layer(
        stats, histogram_bins=16, coding_rate_eps=0.5, dead_threshold=0.05
    )
    assert summary.n_atoms == 3000
    np.testing.assert_allclose(summary.mean_per_dim, values.mean(axis=0), atol=1e-9)
    np.testing.assert_allclose(summary.max_per_dim, values.max(axis=0))
    norms = np.linalg.norm(values, axis=1)
    assert summary.l2_norm_mean == pytest.approx(norms.mean(), rel=1e-5)
    # Two channels carry variance (of very different size), one is dead.
    assert 1.0 <= summary.participation_ratio < 2.0
    assert summary.dead_dims == 1
    assert summary.H_per_dim[2] == 0.0
    assert summary.mean_abs_correlation < 0.05

    total = summarise_total(stats, coding_rate_eps=0.5)
    assert total.n_atoms == 3000
    assert total.participation_ratio == pytest.approx(summary.participation_ratio)
    assert total.coding_rate == pytest.approx(summary.coding_rate)
