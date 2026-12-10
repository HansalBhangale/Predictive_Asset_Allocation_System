"""Regression tests: Monte Carlo tiers must stay ordered and symmetric."""

import numpy as np

from services.monte_carlo import compute_tier_returns, run_monte_carlo


def test_tiers_are_ordered_for_any_realized_return():
    for realized in (-0.02, 0.02, 0.04, 0.0838, 0.15, 0.30):
        tiers = compute_tier_returns(realized, n_months=34)
        assert (
            tiers["conservative"] <= tiers["base"] <= tiers["optimistic"]
        ), (realized, tiers)


def test_tiers_are_symmetric_around_base_away_from_clips():
    tiers = compute_tier_returns(0.0838, n_months=34)
    base = tiers["base"]
    assert np.isclose(
        base - tiers["conservative"],
        tiers["optimistic"] - base,
        atol=1e-9,
    )


def test_identical_inputs_get_identical_tier_assumptions():
    result = run_monte_carlo(
        initial_capital=100_000,
        annual_return=0.10,
        annual_vol=0.15,
        spy_return=0.10,
        spy_vol=0.15,
        benchmark_return=0.10,
        benchmark_vol=0.15,
        n_simulations=100,
        time_horizons=[1],
        n_months=24,
        tier="base",
    )

    assumed = result["assumed_returns"]
    assert assumed["portfolio"] == assumed["benchmark"] == assumed["spy"]
