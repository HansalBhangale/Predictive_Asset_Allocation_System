# Backtest Honesty & Allocation Control Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the backtest report a fair matched-policy verdict, expose an equity what-if, add a quarterly point-in-time rebalance engine, and make Monte Carlo inherit the honest baseline.

**Architecture:** Attribution math and the shared equity-target adjuster live in `services/backtest_service.py`. A new `services/pit_backtest_service.py` rebuilds holdings from as-of features at each quarter-end and stitches segment returns. The static and PIT jobs share the same API job store and serializer. The frontend renders one result shape with a mode toggle.

**Tech Stack:** Python 3, pandas, FastAPI background jobs, pytest; React 19, TypeScript, Vite, Recharts.

**Spec:** `docs/superpowers/specs/2026-12-10-backtest-honesty-design.md`

## Global Constraints

- Do not modify anything under `gui/`.
- Do not add dependencies.
- Do not commit: the branch has pre-existing uncommitted work. Verify only.
- `python -m pytest -q` stays green.
- `npx tsc -p tsconfig.app.json --noEmit` and `npm run build` stay green from `frontend/`.
- Default costs stay 5 bps commission + 5 bps slippage.
- PIT rebalances quarterly only.
- PIT uses as-of features/prices but the model parameters remain trained through today. Every PIT surface must disclose this.
- PIT uses neutral sentiment and current bond scores; disclose both.
- The static path must remain backward compatible when `end_date` and `equity_target` are absent.

## Review Focus

- Fundamental data contains future-dated quarter-ends (through 2026-11). An as-of build must never see a row whose availability date is after the rebalance date. Test: `latest_as_of` with a future row.
- An equity target below the current bond weight must leave bonds untouched and move the difference to cash, never produce negative cash. Test: target 40 with 30% bonds.
- A ticker with no as-of fundamental or technical row must be dropped, not scored on NaN. Test: `latest_as_of` per-ticker filtering.
- A segment with no common trading days must be skipped without crashing the stitch. Test: `stitch_segments` with an empty segment.
- A portfolio with zero equity must pass through the equity-target helper unchanged. Test: zero-equity input.

---

### Task 1: Backtest window, attribution, equity-target helper

**Files:**
- Modify: `services/backtest_service.py`
- Test: `tests/test_backtest_attribution.py` (create)

**Interfaces:**
- Produces: `calculate_real_backtest(..., end_date: Optional[str] = None)`; result adds `daily_returns`, `daily_benchmark_returns`, `daily_spy_returns` (pandas Series, internal), `equity_contribution_annual`, `bond_contribution_annual`, `cash_contribution_annual`, `equity_sleeve_weight`, `bond_sleeve_weight`, `cash_sleeve_weight`, `equity_sleeve_return`, `bond_sleeve_return`, `cash_sleeve_return`.
- Produces: `apply_equity_target(portfolio: Dict, target_pct: float) -> Dict`.
- `serialize_backtest_for_api` must exclude the three daily series keys from the scalar payload.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_backtest_attribution.py`:

```python
import numpy as np
import pandas as pd
import pytest

from services.backtest_service import apply_equity_target, calculate_real_backtest


def _prices(periods: int = 320):
    dates = pd.bdate_range("2024-01-02", periods=periods)
    frames = []
    for ticker, drift in (("AAA", 0.0008), ("BBB", 0.0005)):
        frames.append(pd.DataFrame({
            "date": dates,
            "ticker": ticker,
            "adj_close": 100.0 * (1.0 + drift) ** np.arange(len(dates)),
        }))
    spy = pd.DataFrame({
        "date": dates,
        "ticker": "SPY",
        "adj_close": 100.0 * (1.0006 ** np.arange(len(dates))),
    })
    return pd.concat(frames, ignore_index=True), spy


def _portfolio(cash_pct: float = 20.0):
    stock = (100.0 - cash_pct) / 2.0
    return {
        "cash_weight": cash_pct,
        "allocations": [
            {"ticker": "AAA", "type": "Equity", "weight_pct": stock},
            {"ticker": "BBB", "type": "Equity", "weight_pct": stock},
        ],
    }


def test_attribution_contributions_sum_to_gross_return():
    daily_prices, spy = _prices()
    bt = calculate_real_backtest(_portfolio(), daily_prices, spy, start_date="2024-01-02")

    total = (
        bt["equity_contribution_annual"]
        + bt["bond_contribution_annual"]
        + bt["cash_contribution_annual"]
    )
    assert total == pytest.approx(bt["annual_return_gross"], abs=1e-9)
    assert bt["equity_sleeve_weight"] == pytest.approx(0.8)
    assert bt["cash_sleeve_weight"] == pytest.approx(0.2)
    assert np.isfinite(bt["equity_sleeve_return"])
    assert np.isfinite(bt["cash_sleeve_return"])
    assert len(bt["daily_returns"]) == bt["n_periods"]


def test_dynamic_attribution_preserves_cash_and_sums_to_gross():
    daily_prices, spy = _prices()
    dates = spy["date"]
    crash = np.linspace(100.0, 40.0, len(dates))
    spy = spy.assign(adj_close=crash)

    bt = calculate_real_backtest(
        _portfolio(cash_pct=20.0),
        daily_prices,
        spy,
        start_date="2024-01-02",
        use_dynamic_regime=True,
        risk_off_exposure=0.75,
    )

    total = (
        bt["equity_contribution_annual"]
        + bt["bond_contribution_annual"]
        + bt["cash_contribution_annual"]
    )
    assert total == pytest.approx(bt["annual_return_gross"], abs=1e-9)
    assert bt["equity_sleeve_weight"] < 0.8
    assert bt["equity_sleeve_weight"] + bt["bond_sleeve_weight"] + bt["cash_sleeve_weight"] == pytest.approx(1.0)
    assert bt["cash_sleeve_weight"] > 0.2


def test_end_date_truncates_the_window():
    daily_prices, spy = _prices()
    bt = calculate_real_backtest(
        _portfolio(),
        daily_prices,
        spy,
        start_date="2024-01-02",
        end_date="2024-06-28",
    )
    assert bt["end_date"] <= "2024-06-28"
    assert bt["n_periods"] < 320


def test_equity_target_spends_cash_before_bonds():
    portfolio = {
        "cash_weight": 10.0,
        "equity_weight": 60.0,
        "bond_weight": 30.0,
        "equity_amount": 60000.0,
        "bond_amount": 30000.0,
        "cash_amount": 10000.0,
        "allocations": [
            {"ticker": "AAA", "type": "Equity", "weight_pct": 30.0, "capital_allocated": 30000.0},
            {"ticker": "BBB", "type": "Equity", "weight_pct": 30.0, "capital_allocated": 30000.0},
            {"ticker": "AGG", "type": "Bond", "weight_pct": 30.0, "capital_allocated": 30000.0},
        ],
    }

    raised = apply_equity_target(portfolio, 80.0)
    assert raised["equity_weight"] == pytest.approx(80.0)
    assert raised["bond_weight"] == pytest.approx(20.0)
    assert raised["cash_weight"] == pytest.approx(0.0)
    assert sum(a["weight_pct"] for a in raised["allocations"]) == pytest.approx(100.0)

    lowered = apply_equity_target(portfolio, 40.0)
    assert lowered["equity_weight"] == pytest.approx(40.0)
    assert lowered["bond_weight"] == pytest.approx(30.0)
    assert lowered["cash_weight"] == pytest.approx(30.0)

    assert portfolio["equity_weight"] == 60.0  # input not mutated


def test_equity_target_leaves_zero_equity_portfolio_unchanged():
    portfolio = {
        "cash_weight": 50.0,
        "allocations": [
            {"ticker": "AGG", "type": "Bond", "weight_pct": 50.0, "capital_allocated": 50000.0},
        ],
    }
    out = apply_equity_target(portfolio, 80.0)
    assert out == portfolio
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_backtest_attribution.py -q`
Expected: FAIL with `ImportError: cannot import name 'apply_equity_target'`.

- [ ] **Step 3: Implement the window and daily series**

In `calculate_real_backtest`, add `end_date: Optional[str] = None`. After the `start_ts` slice, also filter both frames to `<= pd.Timestamp(end_date)` when provided. Compute `fetch_end_ts` from the sliced frames as now.

After `port_daily_return` and `spy_returns` are aligned to `common_dates`, add to the returned dict:

```python
"daily_returns": port_daily_return,
"daily_benchmark_returns": bm_daily_return,
"daily_spy_returns": spy_returns,
```

`bm_daily_return` is already indexed by `common_dates`; move its construction before the return dict (it already is).

In `serialize_backtest_for_api`, add the three keys to `series_keys` so they are not JSON-serialized.

- [ ] **Step 4: Implement attribution**

Retain the sleeve contribution series already computed:

```python
stock_contrib  # Series indexed by sleeve_dates
bond_contrib   # Series indexed by sleeve_dates
```

For missing sleeves use `pd.Series(0.0, index=common_dates)`.

Reindex both to `common_dates` and apply the dynamic exposure:

```python
exposure = pd.Series(1.0, index=common_dates)
if use_dynamic_regime:
    exposure = pd.Series(daily_exposure, index=invested_daily_return.index).reindex(common_dates)

eq_daily = stock_daily * exposure
bond_daily = bond_daily * exposure
cash_daily = (cash_weight * cash_daily_ret) * exposure + (1.0 - exposure) * cash_daily_ret
```

Annualize with `mean * 252`. Weight the sleeves with `stock_sum * avg_exposure`, `bond_sum * avg_exposure`, and the existing effective cash weight. Sleeve return = contribution / weight, or `0.0` when the weight is zero. Add the fields to the result dict. The sum of contributions equals `annual_return_gross` by construction.

- [ ] **Step 5: Implement `apply_equity_target`**

Add near the top-level helpers in `services/backtest_service.py`:

```python
def apply_equity_target(portfolio: Dict, target_pct: float) -> Dict:
    """Return a copy with the equity sleeve set to target_pct of capital.

    Raises equity by spending cash first, then bonds. Lowers equity by
    raising cash. Bonds are never increased by this helper.
    """
```

Rules: clamp target to 5–95. Identify equity and bond rows using the same rule as the backtest (`type == "Bond"` or ticker in `BOND_ETFS`). If current equity weight is `<= 0`, return the input unchanged. New bond weight = `min(current_bond, 100 - target)`; new cash = `100 - target - new_bond`. Scale each sleeve row proportionally to its new total. Recompute `capital_allocated` from `total_capital = equity_amount + bond_amount + cash_amount` when those fields exist, otherwise from `sum(capital_allocated)`. Update top-level `equity_weight`, `bond_weight`, `cash_weight`, `equity_amount`, `bond_amount`, `cash_amount`. Round weights to 2 decimals; do not mutate the input.

- [ ] **Step 6: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_backtest_attribution.py tests/test_dynamic_regime_backtest.py -q`
Expected: all pass.

- [ ] **Step 7: Compile check**

Run: `.\.venv\Scripts\python.exe -m py_compile services/backtest_service.py`
Expected: no output.

---

### Task 2: Static API accepts `equity_target` and echoes mode

**Files:**
- Modify: `api/schemas.py`
- Modify: `api/routers/analytics.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `apply_equity_target` from Task 1.
- Produces: `BacktestJobRequest.equity_target: Optional[float]`.
- Produces: static result includes `mode: "static"` and `equity_target: Optional[float]`.

- [ ] **Step 1: Write the failing API test**

Append to `tests/test_api.py`:

```python
def test_backtest_equity_target_is_applied():
    token = create_access_token("test-user-2", "test2@example.com", "Test User")
    headers = {"Authorization": f"Bearer {token}"}
    portfolio = {
        "cash_weight": 10.0,
        "allocations": [
            {"ticker": "AAPL", "type": "Equity", "weight_pct": 45.0},
            {"ticker": "MSFT", "type": "Equity", "weight_pct": 45.0},
        ],
    }

    with TestClient(app) as client:
        start = client.post(
            "/api/analytics/backtest",
            json={
                "portfolio": portfolio,
                "start_date": "2024-01-02",
                "equity_target": 80.0,
            },
            headers=headers,
        )
        assert start.status_code == 202

        poll = client.get(
            f"/api/analytics/jobs/{start.json()['job_id']}", headers=headers
        )
        assert poll.status_code == 200
        body = poll.json()
        assert body["status"] == "completed", body.get("error")
        result = body["result"]
        assert result["mode"] == "static"
        assert result["equity_target"] == 80.0
        assert result["benchmark_weights"]["equity"] == pytest.approx(0.8, abs=0.01)
```

Add `import pytest` at the top of `tests/test_api.py`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_api.py::test_backtest_equity_target_is_applied -q`
Expected: FAIL because the request field is ignored, `mode` is missing, or the result is empty.

- [ ] **Step 3: Implement**

In `api/schemas.py`:

```python
class BacktestJobRequest(BaseModel):
    portfolio: Dict[str, Any]
    start_date: str = "2024-01-01"
    commission_bps: float = 5.0
    slippage_bps: float = 5.0
    use_dynamic_regime: bool = False
    equity_target: Optional[float] = Field(default=None, ge=5, le=95)
```

In `_run_backtest_job`:

```python
from services.backtest_service import apply_equity_target

portfolio = req.portfolio
if req.equity_target is not None:
    portfolio = apply_equity_target(portfolio, req.equity_target)

bt = calculate_real_backtest(portfolio=portfolio, ...)
bt["mode"] = "static"
bt["equity_target"] = req.equity_target
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_api.py::test_backtest_equity_target_is_applied -q`
Expected: PASS.

- [ ] **Step 5: Run the full suite**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: all pass.

---

### Task 3: Attribution card and benchmark-first labels

**Files:**
- Modify: `frontend/src/components/BacktestLab.tsx`
- Modify: `frontend/src/components/MonteCarloLab.tsx`

**Interfaces:**
- Consumes: the Task 1 result fields.
- Produces: `BacktestResult` gains optional attribution fields, `mode`, `equity_target`, `benchmark_weights`, `rebalance_dates`, `turnover`.

- [ ] **Step 1: Extend `BacktestResult`**

Add:

```ts
annual_return_gross?: number;
cost_drag_annualised?: number;
equity_contribution_annual?: number;
bond_contribution_annual?: number;
cash_contribution_annual?: number;
equity_sleeve_weight?: number;
bond_sleeve_weight?: number;
cash_sleeve_weight?: number;
equity_sleeve_return?: number;
bond_sleeve_return?: number;
cash_sleeve_return?: number;
benchmark_weights?: { equity: number; bond: number; cash: number };
mode?: "static" | "point_in_time";
equity_target?: number | null;
rebalance_dates?: string[];
turnover?: number;
```

- [ ] **Step 2: Add the "Why the gap?" card**

Above the cumulative chart, when `hasBm`, render three rows:

```tsx
const totalGap = bt.annual_return - bt.spy_annual_return;
const policyGap = bmRet - bt.spy_annual_return;
const selectionGap = bt.annual_return - bmRet;
```

- `Total gap vs S&P 500`: totalGap
- `Policy mix (matched benchmark vs S&P 500)`: policyGap
- `Selection + timing (portfolio vs matched benchmark)`: selectionGap

Format each as `+x.x% / yr` and color by sign. Add the sentence: "S&P 500 is 100% equity, so most of this gap is the bond/cash allocation, not stock selection."

- [ ] **Step 3: Add the sleeve strip**

When `bt.equity_sleeve_return !== undefined`, render:

```tsx
Equity {Math.round((bt.equity_sleeve_weight ?? 0) * 100)}% → {(bt.equity_sleeve_return * 100).toFixed(1)}%/yr
Bond {Math.round((bt.bond_sleeve_weight ?? 0) * 100)}% → {(bt.bond_sleeve_return * 100).toFixed(1)}%/yr
Cash {Math.round((bt.cash_sleeve_weight ?? 0) * 100)}% → {(bt.cash_sleeve_return * 100).toFixed(1)}%/yr
```

Footnote: `Gross sleeve returns; net cost drag {((bt.cost_drag_annualised ?? 0) * 100).toFixed(2)}%/yr.`

Hide the strip when the fields are absent (PIT results).

- [ ] **Step 4: Label S&P 500 as a different-risk comparison**

In the chart legend and table header, use `S&P 500 (100% equity)`. Keep the matched benchmark as the primary verdict. Add a one-line note under the verdict: `S&P 500 is 100% equity, not risk-matched.`

- [ ] **Step 5: Monte Carlo source and mix note**

In `MonteCarloLab.tsx`:

- Replace the amber calibration line with a mode-aware line:
  - `backtest.mode === "point_in_time"`: "Calibrated from the point-in-time rebalanced backtest. Model parameters remain trained in-sample."
  - otherwise: "Calibrated from the in-sample holdings backtest; projections inherit its look-ahead bias."
- Show the calibration source as a small badge: `PIT · quarterly rebalance` or `Today's holdings · in-sample`.
- When `backtest.benchmark_weights` exists and the benchmark cash+bond weight is above 5%, add: `The portfolio assumption reflects a {equity}/{bond}/{cash} mix, not a simulation penalty.`
- Keep the existing benchmark-first beat-probability display.

- [ ] **Step 6: Verify TypeScript and build**

Run from `frontend/`:
- `npx tsc -p tsconfig.app.json --noEmit`
- `npm run build`

Expected: both clean.

---

### Task 4: Equity what-if slider (static mode)

**Files:**
- Modify: `frontend/src/components/BacktestLab.tsx`

**Interfaces:**
- Consumes: Task 2's `equity_target` request field.
- Produces: a slider that re-runs the backtest with the target, and a reset to the model weight.

- [ ] **Step 1: Add slider state and request wiring**

At the top of `BacktestLab`:

```ts
const modelEquity = Math.round(
  Number((portfolio as { equity_weight?: number }).equity_weight ?? 50)
);
const [equityTarget, setEquityTarget] = useState<number>(
  cachedResult?.equity_target ?? modelEquity
);
```

Reset when a new portfolio arrives:

```ts
useEffect(() => {
  setEquityTarget(cachedResult?.equity_target ?? modelEquity);
}, [portfolio]);
```

- [ ] **Step 2: Re-run on target change**

Remove the `if (cachedResult) { ... return; }` early return. Keep a `didMount` ref so a remount with a cached result does not re-run immediately:

```ts
const didMount = useRef(false);
```

Inside the effect, before setting status:

```ts
if (!didMount.current) {
  didMount.current = true;
  if (cachedResult) return;
}
```

Add `equityTarget` to the effect dependencies. Wrap the job start in a 600 ms `setTimeout`; clear it in cleanup. Include `equity_target: equityTarget` in the POST body.

- [ ] **Step 3: Add the slider panel**

Above the "Why the gap?" card:

```tsx
<div className="panel p-4">
  <div className="flex flex-wrap items-center justify-between gap-2">
    <div className="text-xs font-semibold text-slate-200">Equity exposure what-if</div>
    <button onClick={() => setEquityTarget(modelEquity)}>Reset to model</button>
  </div>
  <input
    type="range"
    min={5}
    max={95}
    step={5}
    value={equityTarget}
    onChange={(e) => setEquityTarget(Number(e.target.value))}
    className="w-full accent-blue-500"
  />
  <div className="text-[11px] text-slate-400">
    Model {modelEquity}% · What-if {equityTarget}% · the rest fills bonds then cash
  </div>
</div>
```

Add a note: "This changes the tested portfolio only; the saved portfolio is unchanged."

- [ ] **Step 4: Verify**

Run `npx tsc -p tsconfig.app.json --noEmit` and `npm run build` from `frontend/`.
Expected: both clean.

---

### Task 5: Point-in-time rebalanced engine and API

**Files:**
- Create: `services/pit_backtest_service.py`
- Modify: `api/schemas.py`
- Modify: `api/routers/analytics.py`
- Test: `tests/test_pit_backtest.py` (create)

**Interfaces:**
- Consumes: `calculate_real_backtest`, `apply_equity_target`, `serialize_backtest_for_api` from Task 1.
- Produces:

```python
def latest_as_of(df: pd.DataFrame, as_of_date: str, date_col: str) -> pd.DataFrame
def rebalance_dates(prices: pd.DataFrame, start_date: str, end_date: Optional[str] = None) -> list[pd.Timestamp]
def build_investor_portfolio_as_of(
    risk_score: float,
    as_of_date: str,
    capital: float,
    use_regime: bool,
    equity_target: Optional[float],
    reg: DataRegistry,
) -> Dict
def stitch_segments(segments: list[Dict], rebalance_dates: list[str], turnover: float = 0.0) -> Dict
def run_point_in_time_backtest(
    risk_score: float,
    capital: float,
    start_date: str = "2024-01-01",
    end_date: Optional[str] = None,
    use_regime: bool = True,
    equity_target: Optional[float] = None,
    commission_bps: float = 5.0,
    slippage_bps: float = 5.0,
    reg: DataRegistry = registry,
) -> Dict
```

- [ ] **Step 1: Write the failing tests**

Create `tests/test_pit_backtest.py`:

```python
import numpy as np
import pandas as pd
import pytest

from services.pit_backtest_service import (
    latest_as_of,
    rebalance_dates,
    run_point_in_time_backtest,
    stitch_segments,
)


def test_latest_as_of_ignores_future_rows_and_keeps_latest():
    df = pd.DataFrame({
        "ticker": ["A", "A", "A", "B"],
        "available_date": ["2024-01-01", "2024-06-01", "2024-03-01", "2024-02-01"],
        "value": [1, 2, 3, 4],
    })
    out = latest_as_of(df, "2024-03-15", "available_date")
    assert set(out["ticker"]) == {"A", "B"}
    assert out.loc[out["ticker"] == "A", "value"].item() == 3
    assert out.loc[out["ticker"] == "B", "value"].item() == 4


def test_rebalance_dates_use_last_trading_day_of_each_quarter():
    dates = pd.bdate_range("2024-01-01", "2024-12-31")
    prices = pd.DataFrame({"date": dates, "ticker": "AAA", "adj_close": 1.0})
    out = rebalance_dates(prices, "2024-01-01", "2024-12-31")

    assert out[0] == dates[0]
    q1_end = dates[dates < pd.Timestamp("2024-04-01")][-1]
    assert out[1] == q1_end
    assert dates[-1] not in out[1:]


def _segment(index, ret, bm, spy, cost=0.002):
    return {
        "daily_returns": pd.Series(ret, index=index),
        "daily_benchmark_returns": pd.Series(bm, index=index),
        "daily_spy_returns": pd.Series(spy, index=index),
        "cost_drag_annualised": cost,
        "n_periods": len(index),
        "benchmark_weights": {"equity": 0.6, "bond": 0.3, "cash": 0.1},
        "cash_weight": 10.0,
        "bonds_included": True,
        "n_stocks": 5,
        "n_bonds": 2,
        "dynamic_regime_applied": True,
        "regime_risk_off_pct": 0.0,
    }


def test_stitch_segments_compounds_and_skips_empty():
    idx1 = pd.bdate_range("2024-01-02", periods=3)
    idx2 = pd.bdate_range("2024-01-05", periods=2)
    out = stitch_segments(
        [
            _segment(idx1, [0.01, 0.02, -0.01], [0.005, 0.004, -0.002], [0.006, 0.005, -0.001]),
            {},
            _segment(idx2, [0.03, 0.01], [0.002, 0.002], [0.003, 0.003]),
        ],
        ["2024-01-02", "2024-01-05"],
    )

    assert out["n_periods"] == 5
    expected = (1.01 * 1.02 * 0.99 * 1.03 * 1.01)
    assert out["cumulative_portfolio"].iloc[-1] == pytest.approx(expected, rel=1e-9)
    assert np.isfinite(out["annual_return"])
    assert out["benchmark_weights"]["equity"] == pytest.approx(0.6)
    assert out["mode"] == "point_in_time"


def test_run_returns_empty_without_two_rebalances():
    class FakeRegistry:
        is_loaded = True
        daily_prices = pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=10),
            "ticker": "AAA",
            "adj_close": 1.0,
        })

    out = run_point_in_time_backtest(50, 100_000, "2024-01-01", reg=FakeRegistry())
    assert out["n_periods"] == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_pit_backtest.py -q`
Expected: FAIL with `ModuleNotFoundError: services.pit_backtest_service`.

- [ ] **Step 3: Implement `latest_as_of` and `rebalance_dates`**

`latest_as_of`: parse `date_col`, filter `<= as_of_date`, sort by `[ticker, date_col]`, `groupby("ticker").tail(1)`. Return a copy.

`rebalance_dates`: parse/normalize `prices["date"]`; keep unique sorted dates between start and end inclusive. Convert to a `DatetimeIndex`. Build `quarter_ends = dates.to_series().groupby(dates.to_period("Q")).max()`. Return `[dates[0]] + [d for d in quarter_ends if dates[0] < d < dates[-1]]`. Fewer than 2 dates means no valid multi-segment run.

- [ ] **Step 4: Implement `build_investor_portfolio_as_of`**

1. `reg.load_all()` if not loaded.
2. Pick `fund_date_col` from `("available_date", "filing_date", "quarter_end")`, whichever exists.
3. Slice fundamentals to `<= as_of_ts` (full history for earnings volatility/quality), then `latest_as_of` for prediction rows.
4. Slice technicals to `<= as_of_ts`, then `latest_as_of` on `quarter_end`.
5. `predict_stock_scores` for both models. Return `{"error": ...}` if both are empty.
6. Slice prices and SPY to `<= as_of_ts`.
7. Regime: `detect_market_regime(spy_slice)` when `use_regime`, else `{"fund_weight": 0.5, "tech_weight": 0.5, "equity_exposure": 1.0}`.
8. `compute_composite_scores(fund_scores, tech_scores, sentiment_scores=None, fund_weight=..., tech_weight=..., sentiment_weight=0.0)`.
9. `compute_stock_risk_scores(prices_slice, spy_slice, fund_hist)`.
10. `build_portfolio_enhanced(..., max_stocks=10, as_of_date=as_of_date, bond_scores=load_bond_scores(reg.base_path), equity_exposure=regime["equity_exposure"], daily_prices=prices_slice, spy_daily=spy_slice, fundamental_df=fund_hist)`.
11. Apply `apply_equity_target(portfolio, equity_target)` when provided.

- [ ] **Step 5: Implement `stitch_segments`**

- Drop segments without a non-empty `daily_returns` Series.
- Concatenate `daily_returns`, `daily_benchmark_returns`, `daily_spy_returns`; sort and dedupe by index (keep last).
- If no returns, return `_empty_backtest_result(start_date)` with `mode: "point_in_time"`.
- Recompute gross annual return (`mean * 252`), vol, Sharpe (risk-free 4%), beta/alpha vs the stitched SPY returns, cumulative curves, and drawdowns using the same formulas as the static service.
- Cost drag = weighted mean of segment `cost_drag_annualised` by `n_periods`. Net annual return = gross − cost.
- Benchmark weights = weighted mean by `n_periods`, rounded to 4 decimals. Label as in the static service.
- `cash_weight` = weighted mean of segment `cash_weight`.
- Include `mode: "point_in_time"`, `rebalance_dates`, `n_rebalances=len(rebalance_dates)`, and the supplied `turnover` (a fraction of the portfolio traded, computed by the caller).
- `dynamic_regime_applied` = any segment's flag; `regime_risk_off_pct` = weighted mean.
- Include `beat_spy`, `outperformance`, `beat_benchmark`, `benchmark_outperformance`, `benchmark_label`, `benchmark_annual_return`, `benchmark_annual_volatility`, `benchmark_sharpe`, `benchmark_max_drawdown`, `spy_*`, `start_date`, `end_date`, `n_periods`, `n_stocks`, `n_bonds`, `bonds_included`, `cumulative_*`, `drawdown_series`, `benchmark_drawdown_series`.

- [ ] **Step 6: Implement `run_point_in_time_backtest`**

```python
if not reg.is_loaded:
    reg.load_all()
rebalances = rebalance_dates(reg.daily_prices, start_date, end_date)
if len(rebalances) < 2:
    return _empty_backtest_result(start_date) | {"mode": "point_in_time", "rebalance_dates": []}
```

For each rebalance `r_i`, segment end is `r_{i+1}` (inclusive); the final segment ends at `end_date` or the last price date. Call `build_investor_portfolio_as_of` at `r_i`, then `calculate_real_backtest(portfolio, reg.daily_prices, reg.spy_daily, start_date=str(r_i.date()), end_date=str(seg_end.date()), commission_bps=..., slippage_bps=..., use_dynamic_regime=False)`. Regime is applied quarterly at portfolio construction, not as a daily overlay. Log and skip error portfolios. While looping, compute turnover from consecutive allocation maps (ticker → weight, plus `"CASH"`), summing `abs(new - old) / 2` and dividing by 100. Pass the segment list and turnover to `stitch_segments`.

- [ ] **Step 7: Add the PIT API**

In `api/schemas.py`:

```python
class PointInTimeBacktestRequest(BaseModel):
    risk_score: float = Field(..., ge=0, le=100)
    capital: float = Field(..., ge=1000)
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    use_regime: bool = True
    equity_target: Optional[float] = Field(default=None, ge=5, le=95)
    commission_bps: float = 5.0
    slippage_bps: float = 5.0
```

In `api/routers/analytics.py`, add `_run_pit_backtest_job` using the same job store and `POST /api/analytics/backtest/pit` (202). Serialize with `serialize_backtest_for_api`.

- [ ] **Step 8: Run the PIT tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_pit_backtest.py -q`
Expected: PASS.

- [ ] **Step 9: Manual integration run**

Run a one-off script calling `run_point_in_time_backtest(50, 100000, "2024-01-01")` and print `annual_return`, `benchmark_annual_return`, `spy_annual_return`, `n_rebalances`, `n_periods`, `mode`. Expected: no exception, `n_rebalances >= 10`, and a result that differs from the static score-50 run.

- [ ] **Step 10: Full suite**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: all pass.

---

### Task 6: PIT toggle and final verification

**Files:**
- Modify: `frontend/src/components/BacktestLab.tsx`
- Modify: `frontend/src/pages/BuilderPage.tsx`

**Interfaces:**
- Consumes: Task 5's `POST /api/analytics/backtest/pit`.
- Produces: `BacktestLab` props gain `riskScore: number` and `capital: number`.

- [ ] **Step 1: Add props and mode state**

```ts
export function BacktestLab({ portfolio, useRegime, cachedResult, onComplete, riskScore, capital }: {
  portfolio: Record<string, unknown>;
  useRegime: boolean;
  cachedResult: BacktestResult | null;
  onComplete: (res: BacktestResult) => void;
  riskScore: number;
  capital: number;
}) {
  const [mode, setMode] = useState<"pit" | "static">(
    cachedResult?.mode === "static" ? "static" : "pit"
  );
```

In `BuilderPage.tsx`:

```tsx
<BacktestLab
  portfolio={result.portfolio}
  useRegime={form.use_regime}
  cachedResult={backtestResult}
  onComplete={setBacktestResult}
  riskScore={result.risk_score}
  capital={form.capital}
/>
```

- [ ] **Step 2: Switch endpoints**

When `mode === "pit"`, POST to `/api/analytics/backtest/pit` with:

```json
{
  "risk_score": riskScore,
  "capital": capital,
  "start_date": "2024-01-01",
  "use_regime": useRegime,
  "equity_target": equityTarget
}
```

Otherwise keep the existing static body plus `equity_target`.

Add `mode` and `equityTarget` to the effect dependencies. Reuse the debounce and first-mount skip.

- [ ] **Step 3: Add the toggle and conditional disclosure**

In the status banner, add a segmented control:

```tsx
<button ...>Point-in-time</button>
<button ...>Today's holdings</button>
```

Caveat banner:

- `mode === "pit"`: blue info banner: "Point-in-time holdings · quarterly rebalance · features and prices as-of each date. Model parameters remain trained in-sample. Sentiment is neutral; bond scores are current."
- otherwise: keep the existing amber look-ahead banner.

Status badge for PIT: `PIT · quarterly rebalance · model trained in-sample`.

Loading copy for PIT: "Rebuilding holdings at each quarter-end (about 30–60 seconds)..."

For PIT, replace the "Dynamic Regime · Risk-Off X% of days" badge with `Regime applied at each quarterly rebalance` when `useRegime`.

- [ ] **Step 4: Verify TypeScript and build**

Run from `frontend/`:
- `npx tsc -p tsconfig.app.json --noEmit`
- `npm run build`

Expected: both clean.

- [ ] **Step 5: Full verification**

Run:
- `.\.venv\Scripts\python.exe -m pytest -q`
- `.\.venv\Scripts\python.exe -m py_compile services/backtest_service.py services/pit_backtest_service.py api/routers/analytics.py api/schemas.py`
- `npx tsc -p tsconfig.app.json --noEmit` (from `frontend/`)
- `npm run build` (from `frontend/`)

Expected: all pass.

- [ ] **Step 6: Reproduce 25/50/75 PIT results**

Run a one-off script for `risk_score` in `(25, 50, 75)` printing PIT annual return vs matched benchmark vs SPY. Report the numbers to the user. Do not tune the backtest to close the SPY gap.

---

## Self-Review Notes

- Spec coverage: attribution (Task 1), benchmark-first UI (Task 3), equity lever (Tasks 1, 2, 4), PIT (Tasks 5, 6), MC inheritance (Tasks 3, 6).
- Type consistency: `mode` is `"static" | "point_in_time"` in Python and TS; `equity_target` is percent everywhere; `apply_equity_target` takes percent.
- PIT deliberately omits attribution sleeve fields; the UI hides that strip when absent.
- No commits because the branch already has uncommitted user work.
