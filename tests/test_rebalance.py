import pytest

from gui.core.rebalance import calculate_rebalance_actions, check_rebalance_needed


def test_rebalance_not_needed_within_threshold():
    current = [
        {"ticker": "AAPL", "weight_pct": 10.5},
        {"ticker": "MSFT", "weight_pct": 9.8},
    ]
    target = [
        {"ticker": "AAPL", "weight_pct": 10.0},
        {"ticker": "MSFT", "weight_pct": 10.0},
    ]
    assert check_rebalance_needed(current, target, threshold=0.05) is False


def test_rebalance_triggers_sell_above_threshold_and_holds_below():
    target = [
        {"ticker": "AAPL", "weight_pct": 10.0},
        {"ticker": "MSFT", "weight_pct": 10.0},
    ]

    # 6% drift -> must trigger SELL on AAPL
    current_over = [
        {"ticker": "AAPL", "weight_pct": 16.0, "capital_allocated": 16000},
        {"ticker": "MSFT", "weight_pct": 10.0, "capital_allocated": 10000},
    ]
    res_over = calculate_rebalance_actions(
        current_over, target, threshold=0.05, current_capital=100000
    )
    aapl_over = next(a for a in res_over["actions"] if a["ticker"] == "AAPL")
    assert aapl_over["action"] == "SELL"
    assert res_over["summary"]["max_drift"] >= 5.9

    # 4% drift -> must HOLD (within 5% threshold)
    current_within = [
        {"ticker": "AAPL", "weight_pct": 14.0, "capital_allocated": 14000},
        {"ticker": "MSFT", "weight_pct": 10.0, "capital_allocated": 10000},
    ]
    res_within = calculate_rebalance_actions(
        current_within, target, threshold=0.05, current_capital=100000
    )
    aapl_within = next(a for a in res_within["actions"] if a["ticker"] == "AAPL")
    assert aapl_within["action"] == "HOLD"
    assert res_within["summary"]["max_drift"] == pytest.approx(4.0, abs=0.1)