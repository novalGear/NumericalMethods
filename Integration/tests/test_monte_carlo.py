from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from Integration.monte_carlo import estimate_from_values, sample_uniform, study


def test_estimate_from_fixed_values():
    # Sample mean = 2, sample SD = sqrt(8), and the interval has length 3.
    result = estimate_from_values([0, 4], 1, 4)

    assert result.estimate == 6
    assert result.se == pytest.approx(6)
    assert result.ci95 == pytest.approx((-5.76, 17.76))


def test_constant_integrand_on_reverse_and_zero_width_intervals():
    reverse = estimate_from_values([2, 2, 2], 4, 1)
    assert (reverse.estimate, reverse.se, reverse.ci95) == (-6, 0, (-6, -6))

    zero = estimate_from_values([1, 7], 4, 4)
    assert (zero.estimate, zero.se, zero.ci95) == (0, 0, (0, 0))


def test_large_constant_integrand_has_finite_estimate_and_zero_se():
    result = estimate_from_values([1e308, 1e308], 0, 0.5)

    assert (result.estimate, result.se, result.ci95) == (5e307, 0, (5e307, 5e307))


def test_large_varying_integrand_has_finite_se_on_reversed_interval():
    # The sample mean is zero, and the sample SE of the mean is 1.5e308.
    result = estimate_from_values([-1.5e308, 1.5e308], 0.25, 0)

    assert result.estimate == 0
    assert result.se == pytest.approx(3.75e307)
    assert result.ci95 == pytest.approx((-7.35e307, 7.35e307))


def test_large_interval_preserves_representable_endpoint():
    result = estimate_from_values([0, 1e308], 0, 2)
    assert result.ci95[0] == pytest.approx(-9.6e307)
    assert result.ci95[1] == float("inf")


@pytest.mark.parametrize(
    "values", [[], [3], [[1, 2]], [1, np.nan], [1, np.inf], [1, 2j], ["1", "2"]]
)
def test_estimator_rejects_invalid_samples(values):
    with pytest.raises(ValueError):
        estimate_from_values(values, 0, 2)


def test_uniform_sampler_uses_supplied_generator():
    rng = np.random.default_rng(42)
    points = sample_uniform(3, -1, 200, rng=rng)

    assert points.shape == (200,)
    assert np.all((-1 <= points) & (points < 3))
    np.testing.assert_array_equal(
        points, sample_uniform(-1, 3, 200, rng=np.random.default_rng(42))
    )
    assert not np.array_equal(points, sample_uniform(-1, 3, 200, rng=rng))


def test_sampling_and_estimation_reject_nonfinite_bounds():
    with pytest.raises(ValueError):
        sample_uniform(0, np.inf, 2, rng=np.random.default_rng(42))
    with pytest.raises(ValueError):
        estimate_from_values([1, 2], np.nan, 2)


def test_study_returns_reproducible_frozen_records_in_input_order():
    counts = [400, 100, 400]
    records = study(iter(counts))

    assert isinstance(records, tuple)
    assert [row.n for row in records] == counts
    assert all((row.repeats, row.seed) == (30, 2026) for row in records)
    assert records == study(counts, repeats=30, seed=2026)
    assert records != study(counts, seed=2027)
    assert records[0] != records[2]  # Same budget, separate streams.
    with pytest.raises(FrozenInstanceError):
        records[0].n = 200


@pytest.mark.parametrize(
    "counts, options, error",
    [
        ([], {}, ValueError),
        ([100, 1], {}, ValueError),
        ([100.0], {}, TypeError),
        ([True], {}, TypeError),
        ([100], {"repeats": 1}, ValueError),
        ([100], {"repeats": 2.5}, TypeError),
        ([100], {"seed": -1}, ValueError),
        ([100], {"seed": None}, TypeError),
    ],
)
def test_study_rejects_invalid_experiment_parameters(counts, options, error):
    with pytest.raises(error):
        study(counts, **options)


def test_study_uncertainty_and_rmse_scaling_for_sinc():
    records = study([100, 400, 1600], repeats=300)

    for row in records:
        assert 0.8 < row.empirical_sd / row.mean_se < 1.2
        assert 0.8 < row.rmse / row.mean_se < 1.2
        assert 0.90 <= row.coverage <= 0.99

    # Sixteen times as many samples should bring RMSE to about a quarter.
    assert 0.19 < records[-1].rmse / records[0].rmse < 0.32
