# Backtest Honesty & Allocation Control — Design

**Date:** 2026-12-10
**Status:** Proposed
**Scope:** `services/`, `api/`, `frontend/`, `tests/`; `gui/` is untouched.

## Why

The current backtest applies today's model holdings to the whole history. In a
window where the S&P 500 returned about 17%/yr, a 34/50/16 portfolio returns
about 8%/yr and looks like it is underperforming. The equity sleeve actually
matched SPY; the gap is the bond/cash allocation. The score-75 result is
inflated by look-ahead because today's winners are applied retroactively.

Users need four things:

1. A fair comparison against the matched policy mix, with the S&P 500 clearly
   labeled as a different-risk, 100%-equity comparison.
2. A way to see the return/risk trade-off of holding more equity.
3. A point-in-time holdings test, not "today's portfolio applied to the past."
4. Monte Carlo projections that use the same honest baseline and explain the
   allocation gap.

## Goals

- Make the matched policy benchmark the primary verdict in Backtest and
  Monte Carlo.
- Show a return attribution: policy mix vs selection/timing.
- Add an equity-exposure what-if slider to the backtest. It changes the tested
  portfolio, not the saved one.
- Add a quarterly, point-in-time rebalanced backtest using only data available
  at each rebalance date.
- Make Monte Carlo use whichever backtest is selected and label the calibration
  source.

## Non-goals

- Re-fitting the ML models at every rebalance. The model parameters remain
  trained through today; only the features, holdings, and prices are as-of.
  The UI will say so.
- Historical sentiment. Sentiment is off for the PIT run because no historical
  sentiment series exists.
- Historical bond-model scores. The bond sleeve uses the current generic bond
  scores and current eligible ETF list.
- Intra-quarter rebalancing, taxes, or a full walk-forward model retrain.
- Any change under `gui/`.

## Approaches considered

1. **Reporting-only.** Matched benchmark plus attribution. Cheap and honest,
   but still cannot answer whether the selection process adds alpha.
2. **Reporting + equity slider.** Adds the allocation lever, still in-sample.
3. **Full point-in-time test.** Adds as-of holdings and rebalancing. Chosen,
   because it is the only way to separate selection from allocation.

Order of delivery: 1 → 2 → 3 → 4. Reporting first because it is low risk and
immediately explains the current screenshots. PIT last because it is the only
large piece.

## Design

### 1. Attribution and benchmark-first reporting

**Backend — `services/backtest_service.py`**

Add `end_date: Optional[str] = None` to `calculate_real_backtest` so it can
simulate a segment for the PIT engine. Default `None` preserves current
behavior.

Add annualized attribution fields to the result:

- `equity_contribution = mean(equity_daily * exposure) * 252`
- `bond_contribution = mean(bond_daily * exposure) * 252`
- `cash_contribution = mean(cash_daily * exposure + (1 - exposure) * cash_ret) * 252`
- `equity_weight = stock_sum * avg_exposure`
- `bond_weight = bond_sum * avg_exposure`
- `equity_sleeve_return = equity_contribution / equity_weight`
- `bond_sleeve_return = bond_contribution / bond_weight`
- `cash_sleeve_return = cash_contribution / effective_cash_weight`

The three contributions sum to the gross return before costs. Guard against
zero weights. For the static path `avg_exposure = 1`; for the dynamic path the
existing daily exposure is used.

**Frontend — `BacktestLab.tsx`**

Add a compact "Why the gap?" card above the chart:

- **Total gap vs S&P 500** = `annual_return - spy_annual_return`
- **Policy mix** = `benchmark_annual_return - spy_annual_return`
- **Selection + timing** = `annual_return - benchmark_annual_return`

Show the sleeve strip when the new fields exist, for example:

`Equity 34% → 18.3%/yr · Bond 50% → 3.2%/yr · Cash 16% → 4.0%/yr`

Keep the S&P 500 line and table column, but label it "100% equity (not
risk-matched)" in the verdict area. The matched benchmark remains the primary
green/red verdict.

### 2. Equity-exposure what-if slider

**Frontend — `BacktestLab.tsx`**

Add a pure helper:

```ts
applyEquityTarget(portfolio, targetPct): portfolio
```

Rules:

- Target is clamped to 10–95%.
- Current equity `E`, bonds `B`, cash `C`.
- New bond weight = `min(B, 100 - target)`.
- New cash weight = `100 - target - newBondWeight`.
- Scale stock weights proportionally to `target`.
- Scale bond weights proportionally to `newBondWeight`.
- Update `weight_pct`, `capital_allocated`, `cash_weight`, `equity_weight`,
  and `bond_weight` on a cloned portfolio.

UI:

- Range input in the Backtest header, default = model equity weight.
- Label the model value and the what-if value.
- "Reset to model" button.
- Debounce 500 ms before re-running the backtest.
- Remove the `cachedResult` early return from the backtest effect so slider
  changes actually re-run. Keep `onComplete` to feed Monte Carlo.
- The slider is explicitly a what-if; it does not alter the saved portfolio.

The backend needs no change for the static path because the adjusted
portfolio is sent as-is and the matched benchmark is derived from its weights.

For PIT, the slider target is sent to the API and applied to each rebalance
portfolio before simulation.

### 3. Point-in-time rebalanced backtest

**New service — `services/pit_backtest_service.py`**

Helpers:

- `latest_as_of(df, as_of_date, pit_col)` — filter rows with
  `pit_col <= as_of_date`, take the latest row per ticker. Fallback column
  order: `available_date`, `filing_date`, `quarter_end`.
- `build_investor_portfolio_as_of(risk_score, as_of_date, capital, use_regime, equity_target, reg)`:
  - Fundamental frame: `latest_as_of(reg.fund_df, as_of_date, "available_date")`.
  - Technical frame: `latest_as_of(reg.tech_df, as_of_date, "quarter_end")`.
  - Predict fund/tech scores with the loaded models.
  - Regime: `detect_market_regime(reg.spy_daily[date <= as_of_date])` when
    `use_regime`, else the neutral 50/50, 100% exposure default.
  - Composite scores with the regime's fund/tech weights.
  - Prices and SPY sliced to `as_of_date`; risk scores recomputed from the
    sliced prices/fundamentals.
  - `build_portfolio_enhanced(..., as_of_date=as_of_date,
    equity_exposure=regime["equity_exposure"])`.
  - Apply `equity_target` if provided.
  - Sentiment is neutral (50) and `use_sentiment=False`.

- `run_point_in_time_backtest(...)`:
  - Rebalance dates: the last trading day on or before each quarter-end
    between `start_date` and the data end, plus the start date.
  - For each segment, build the as-of portfolio, then call
    `calculate_real_backtest` with `start_date=segment_start` and
    `end_date=segment_end - 1 day`.
  - Stitch the segment cumulative series multiplicatively.
  - Compound the portfolio, matched benchmark, and SPY curves.
  - Recompute annualized return/vol/Sharpe/drawdown/alpha/beta from the
    stitched daily returns with the same formulas as the static service.
  - Benchmark label: average equity/bond/cash weights across segments, rounded.
  - Include `mode: "point_in_time"`, `rebalance_dates`, and `turnover`
    (sum of absolute weight changes / 2).
  - Costs: the segment function's entry cost (10 bps one-way on invested
    weight) is charged at each rebalance. Label it.

- Performance guard: cache the as-of fundamental/technical frames per
  quarter in-process. A 3-year quarterly run is 12 rebalances. If it exceeds
  roughly 60 seconds locally, reduce model calls by caching risk scores per
  quarter.

**API — `api/schemas.py`, `api/routers/analytics.py`**

Add `PointInTimeBacktestRequest`:

```python
risk_score: float = Field(..., ge=0, le=100)
capital: float = Field(..., ge=1000)
start_date: str = "2024-01-01"
use_regime: bool = True
equity_target: Optional[float] = Field(default=None, ge=10, le=95)
rebalance_freq: Literal["quarterly"] = "quarterly"
commission_bps: float = 5.0
slippage_bps: float = 5.0
```

Add `POST /api/analytics/backtest/pit` using the same async job store and
serializer.

**Frontend — `BacktestLab.tsx`, `BuilderPage.tsx`**

- Add a "Holdings" toggle: `Today's holdings (in-sample)` vs
  `Point-in-time (rebalanced)`.
- PIT mode calls the new endpoint with `risk_score`, `capital`, `use_regime`,
  and the slider's `equity_target`.
- Pass `riskScore={result.risk_score}` and `capital={form.capital}` from
  `BuilderPage`.
- The result shape is unchanged, so the existing charts and metrics render.
- Show a small badge: `PIT · Quarterly rebalance · Model trained in-sample`.
- The PIT result's `mode` controls the Monte Carlo label.

### 4. Monte Carlo

**Frontend — `MonteCarloLab.tsx`**

- Show the calibration source: `Point-in-time rebalanced` or
  `Today's holdings (in-sample)`.
- Make the matched benchmark the first baseline, with S&P 500 second and
  labeled "100% equity."
- Add a one-line explanation:
  "The portfolio's lower assumption reflects its X% bond/cash mix, not a
  simulation penalty."
- Use `backtest.benchmark_weights` and `backtest.equity_weight`/`cash_weight`
  for the mix line when present.
- Keep the existing symmetric tier logic unchanged.

**API** — no MC request change; the existing fields carry the selected
backtest's return/vol and benchmark label.

## Files touched

- `services/backtest_service.py` — `end_date`, attribution fields.
- `services/pit_backtest_service.py` — new PIT engine.
- `api/schemas.py` — PIT request.
- `api/routers/analytics.py` — PIT endpoint/job.
- `frontend/src/components/BacktestLab.tsx` — attribution card, slider, PIT
  toggle.
- `frontend/src/components/MonteCarloLab.tsx` — source label, baseline
  ordering, mix note.
- `frontend/src/pages/BuilderPage.tsx` — pass `riskScore`/`capital`, reset
  slider on new portfolio.
- `tests/test_backtest_attribution.py` — attribution invariants.
- `tests/test_pit_backtest.py` — as-of slicing, no-look-ahead, stitching.
- `tests/test_dynamic_regime_backtest.py` — keep passing.

## Tests

- Attribution: contributions sum to gross return; dynamic weights match
  benchmark weights; sleeve returns are finite.
- `latest_as_of`: future rows are ignored; latest per ticker is chosen.
- PIT rebalance dates: quarter-ends are mapped to trading days.
- PIT no-look-ahead: a monkeypatched `build_investor_portfolio_as_of` records
  each `as_of_date`; no call exceeds the segment date.
- PIT stitching: a synthetic two-segment series compounds correctly and
  produces finite metrics.
- Existing parity and dynamic-regime tests stay green.
- Frontend: `tsc -p tsconfig.app.json --noEmit` and `npm run build`.

## Risks and limits

- PIT is slower than the static path. Quarterly rebalances keep it bounded.
- The model is still trained in-sample. PIT removes the "today's picks applied
  to the past" bias, not the model's in-sample parameter bias. The UI says
  this.
- Historical sentiment and bond-score history do not exist; both are held
  constant or neutral.
- The slider is a what-if that bypasses the questionnaire glide path. It is
  labeled as such and does not change the saved portfolio.
- `calculate_real_backtest` is shared with the Streamlit legacy path; the
  `end_date` default must preserve existing behavior.

## Rollout

1. Attribution + benchmark-first labels + MC source label.
2. Equity slider.
3. PIT service + API + tests.
4. PIT UI toggle + MC wiring.
5. Full pytest, py_compile, tsc, build, and the 25/50/75 reproduction.
