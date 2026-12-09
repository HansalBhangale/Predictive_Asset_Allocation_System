#!/usr/bin/env python
"""
Portfolio Backtester — compares risk-matched portfolios against S&P 500.

For each investor profile (Conservative, Moderate, Aggressive):
1. Uses historical model predictions (quarter by quarter)
2. Builds risk-matched portfolios
3. Computes 1-year forward returns
4. Compares to SPY benchmark
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from composite.regime import detect_market_regime
import warnings
import argparse
import warnings


warnings.filterwarnings('ignore')

from composite.loaders import load_daily_prices_panel

from composite.scorer import compute_composite_scores
from composite.stock_risk import compute_stock_risk_scores
from composite.portfolio_enhanced import build_portfolio_enhanced

def load_model_predictions_from_data(model_path, scaler_path, data_df, feature_col_name='feature_names'):
    """Load model and generate predictions for given data."""
    if Path(model_path).name.endswith('_ensemble.pkl'):
        from sp500_ml.ensemble import WalkForwardEnsemble

        model = WalkForwardEnsemble.load(model_path)
        preds = model.predict(data_df)
    else:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        model = model_data['model']
        feature_cols = model_data.get(feature_col_name, model_data.get('feature_names', []))

        # Prepare features
        available_cols = [c for c in feature_cols if c in data_df.columns]
        if len(available_cols) < len(feature_cols):
            missing = set(feature_cols) - set(available_cols)
            print(f"    Missing {len(missing)} features, filling with median")

        X = data_df[feature_cols].copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        for col in X.columns:
            median_val = X[col].median()
            X[col] = X[col].fillna(median_val)

        preds = model.predict(X)
    return {ticker: float(pred) for ticker, pred in zip(data_df['ticker'].values, preds)}


FULL_YEAR_TOLERANCE = pd.Timedelta(days=7)


def total_portfolio_return(equity_weight, equity_return, cash_return):
    """Total return of the equity sleeve plus the cash sleeve."""
    return equity_weight * equity_return + (1.0 - equity_weight) * cash_return


def compute_1y_forward_returns(daily_prices):
    """Compute fully matured 1-year forward returns at each quarter-end."""
    daily_prices = daily_prices.copy()
    daily_prices['date'] = pd.to_datetime(daily_prices['date'])
    daily_prices = daily_prices.sort_values(['ticker', 'date'])

    # Get quarter-end dates
    quarter_ends = daily_prices['date'].dt.to_period('Q').unique()
    quarter_ends = pd.Series(quarter_ends).sort_values()
    quarter_ends = quarter_ends.dt.to_timestamp(how='end')

    returns_data = []
    for ticker, grp in daily_prices.groupby('ticker'):
        grp = grp.sort_values('date')
        for q_end in quarter_ends:
            # Find price at quarter-end
            mask_before = grp['date'] <= q_end
            before = grp[mask_before]
            if len(before) == 0:
                continue
            price_start = before.iloc[-1]['adj_close']
            actual_date = before.iloc[-1]['date']

            # Find price 1 year later
            target_date = q_end + pd.DateOffset(years=1)
            mask_after = (grp['date'] > q_end) & (grp['date'] <= target_date)
            after = grp[mask_after]
            if len(after) == 0:
                continue
            end_row = after.iloc[-1]
            if target_date - end_row['date'] > FULL_YEAR_TOLERANCE:
                continue  # data ends before the window matures
            price_end = end_row['adj_close']

            fwd_return = (price_end / price_start) - 1
            returns_data.append({
                'ticker': ticker,
                'quarter_end': q_end,
                'start_date': actual_date,
                'end_date': end_row['date'],
                'fwd_return_1y': fwd_return,
            })

    if not returns_data:
        return pd.DataFrame(columns=['ticker', 'quarter_end', 'start_date', 'end_date', 'fwd_return_1y'])
    df = pd.DataFrame(returns_data)
    df['quarter_end'] = pd.to_datetime(df['quarter_end'])
    df['start_date'] = pd.to_datetime(df['start_date'])
    df['end_date'] = pd.to_datetime(df['end_date'])
    return df.reset_index(drop=True)


def compute_spy_returns(spy_daily):
    """Compute SPY 1-year forward returns at each quarter-end."""
    spy = spy_daily.copy()
    spy['date'] = pd.to_datetime(spy['date'])
    spy = spy.sort_values('date')

    quarter_ends = spy['date'].dt.to_period('Q').unique()
    quarter_ends = pd.Series(quarter_ends).sort_values()
    quarter_ends = quarter_ends.dt.to_timestamp(how='end')

    spy_returns = []
    for q_end in quarter_ends:
        q_end_ts = pd.Timestamp(q_end)
        mask_before = spy['date'] <= q_end_ts
        before = spy[mask_before]
        if len(before) == 0:
            continue
        price_start = before.iloc[-1]['adj_close']

        target_date = q_end_ts + pd.DateOffset(years=1)
        mask_after = (spy['date'] > q_end_ts) & (spy['date'] <= target_date)
        after = spy[mask_after]
        if len(after) == 0:
            continue
        end_row = after.iloc[-1]
        if target_date - end_row['date'] > FULL_YEAR_TOLERANCE:
            continue  # data ends before the window matures
        price_end = end_row['adj_close']

        fwd_return = (price_end / price_start) - 1
        spy_returns.append({
            'quarter_end': q_end_ts,
            'end_date': end_row['date'],
            'spy_return_1y': fwd_return,
        })

    if not spy_returns:
        return pd.DataFrame(columns=['quarter_end', 'spy_return_1y'])
    df = pd.DataFrame(spy_returns)
    df['quarter_end'] = pd.to_datetime(df['quarter_end'])
    return df.reset_index(drop=True)


def compute_quarterly_forward_returns(daily_prices, quarters):
    """Compute non-overlapping quarter-to-quarter returns from q_end[i] to q_end[i+1]."""
    daily_prices = daily_prices.copy()
    daily_prices['date'] = pd.to_datetime(daily_prices['date'])
    daily_prices = daily_prices.sort_values(['ticker', 'date'])

    rows = []
    for ticker, grp in daily_prices.groupby('ticker'):
        dates = grp['date'].values
        prices = grp['adj_close'].values
        for i in range(len(quarters) - 1):
            q_start = np.datetime64(quarters[i])
            q_end = np.datetime64(quarters[i + 1])

            idx_s = np.searchsorted(dates, q_start, side='right') - 1
            idx_e = np.searchsorted(dates, q_end, side='right') - 1
            if idx_s < 0 or idx_e <= idx_s:
                continue

            p_start, p_end = prices[idx_s], prices[idx_e]
            if p_start > 0 and not np.isnan(p_start) and not np.isnan(p_end):
                rows.append({
                    'ticker': ticker,
                    'q_str': quarters[i].strftime('%Y-%m-%d'),
                    'fwd_return_q': (p_end / p_start) - 1.0,
                })

    return pd.DataFrame(rows, columns=['ticker', 'q_str', 'fwd_return_q'])


def compute_spy_quarterly_returns(spy_daily, quarters):
    """Compute SPY non-overlapping quarter-to-quarter returns."""
    spy = spy_daily.copy()
    spy['date'] = pd.to_datetime(spy['date'])
    spy = spy.sort_values('date')
    dates = spy['date'].values
    prices = spy['adj_close'].values

    out = {}
    for i in range(len(quarters) - 1):
        q_start = np.datetime64(quarters[i])
        q_end = np.datetime64(quarters[i + 1])
        idx_s = np.searchsorted(dates, q_start, side='right') - 1
        idx_e = np.searchsorted(dates, q_end, side='right') - 1
        if idx_s >= 0 and idx_e > idx_s and prices[idx_s] > 0:
            out[quarters[i].strftime('%Y-%m-%d')] = (prices[idx_e] / prices[idx_s]) - 1.0
    return out


def compute_institutional_metrics(q_returns, turnovers=None, rf_annual: float = 0.04):
    """Compute CAGR, Vol, Sharpe, Sortino, Max Drawdown, Calmar from quarterly net returns."""
    rets = np.array([r for r in q_returns if not np.isnan(r)], dtype=float)
    n = len(rets)
    if n == 0:
        return None

    equity = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    years = n / 4.0
    cagr = (equity[-1] ** (1.0 / years)) - 1.0
    ann_vol = np.std(rets, ddof=1) * np.sqrt(4.0) if n > 1 else 0.0

    rf_q = rf_annual / 4.0
    excess_rets = rets - rf_q
    sharpe = (np.mean(excess_rets) * 4.0) / (ann_vol + 1e-10)

    downside = excess_rets[excess_rets < 0]
    downside_vol = np.sqrt(np.mean(downside ** 2)) * np.sqrt(4.0) if len(downside) > 0 else 0.0
    sortino = (np.mean(excess_rets) * 4.0) / (downside_vol + 1e-10) if downside_vol > 0 else np.inf

    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity / running_max) - 1.0
    max_dd = float(np.min(drawdowns))
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.inf

    return {
        'quarters': n,
        'total_return': equity[-1] - 1.0,
        'cagr': cagr,
        'ann_vol': ann_vol,
        'sharpe': sharpe,
        'sortino': sortino,
        'max_dd': max_dd,
        'calmar': calmar,
        'win_rate': float(np.mean(rets > 0)),
        'avg_turnover': float(np.mean(turnovers)) if turnovers else 0.0,
    }

def compute_factor_attribution(q_returns, quarters, daily_prices, spy_daily):
    """
    Regress quarterly net returns on market (SPY) + any available factor ETFs
    in daily_prices (e.g., MTUM, VLUE/VTV, QUAL, IWM/VB) to estimate annualized alpha.
    """
    rets = np.asarray(q_returns, dtype=float)
    q_strs = [pd.Timestamp(q).strftime('%Y-%m-%d') for q in quarters[:-1]]
    n = min(len(rets), len(q_strs))
    if n < 8:
        return None

    y = rets[:n]
    valid = ~np.isnan(y)

    # Market factor (SPY quarterly return)
    spy_q = compute_spy_quarterly_returns(spy_daily, quarters[: n + 1])
    mkt = np.array([spy_q.get(qs, np.nan) for qs in q_strs[:n]], dtype=float)
    valid &= ~np.isnan(mkt)

    factor_cols = {'Mkt-RF (SPY)': mkt}
    candidate_tickers = {
        'Mom (MTUM)': ['MTUM'],
        'Val (VLUE/VTV)': ['VLUE', 'VTV'],
        'Qual (QUAL)': ['QUAL'],
        'Size (IWM/VB)': ['IWM', 'VB'],
    }

    if daily_prices is not None and len(daily_prices) > 0:
        dp = daily_prices.copy()
        dp['date'] = pd.to_datetime(dp['date'])
        available_tickers = set(dp['ticker'].unique())
        for label, tickers in candidate_tickers.items():
            match = next((t for t in tickers if t in available_tickers), None)
            if match:
                sub = dp[dp['ticker'] == match].sort_values('date')
                dates = sub['date'].values
                prices = sub['adj_close'].values
                f_vals = []
                for i in range(n):
                    idx_s = np.searchsorted(dates, np.datetime64(quarters[i]), side='right') - 1
                    idx_e = np.searchsorted(dates, np.datetime64(quarters[i + 1]), side='right') - 1
                    if idx_s >= 0 and idx_e > idx_s and prices[idx_s] > 0:
                        f_vals.append((prices[idx_e] / prices[idx_s]) - 1.0)
                    else:
                        f_vals.append(np.nan)
                arr = np.array(f_vals, dtype=float)
                if np.sum(~np.isnan(arr[valid])) >= 8:
                    valid &= ~np.isnan(arr)
                    factor_cols[label] = arr

    y_clean = y[valid]
    m_obs = len(y_clean)
    X_factors = np.column_stack([factor_cols[k][valid] for k in factor_cols])
    X = np.column_stack([np.ones(m_obs), X_factors])  # intercept = quarterly alpha

    k_params = X.shape[1]
    if m_obs <= k_params + 1:
        return None

    beta_hat, _, _, _ = np.linalg.lstsq(X, y_clean, rcond=None)
    resid = y_clean - (X @ beta_hat)
    s2 = float(np.sum(resid ** 2)) / (m_obs - k_params)
    cov_beta = s2 * np.linalg.pinv(X.T @ X)
    se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 1e-16))

    q_alpha = float(beta_hat[0])
    ann_alpha = ((1.0 + q_alpha) ** 4.0) - 1.0
    t_alpha = q_alpha / float(se_beta[0])

    ss_tot = float(np.sum((y_clean - np.mean(y_clean)) ** 2))
    r2 = 1.0 - (float(np.sum(resid ** 2)) / ss_tot) if ss_tot > 0 else 0.0

    betas = {}
    for idx, fname in enumerate(factor_cols.keys(), start=1):
        betas[fname] = float(beta_hat[idx])

    return {
        'obs': m_obs,
        'ann_alpha': ann_alpha,
        't_alpha': t_alpha,
        'r2': r2,
        'betas': betas,
    }



def select_latest_fundamentals(
    df: pd.DataFrame,
    as_of_date,
    allow_quarter_end_fallback: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if 'available_date' in df.columns:
        date_col = 'available_date'
    elif allow_quarter_end_fallback and 'quarter_end' in df.columns:
        warnings.warn(
            "select_latest_fundamentals: 'available_date' missing; falling back to "
            "'quarter_end' (risk of look-ahead bias).",
            UserWarning,
            stacklevel=2,
        )
        date_col = 'quarter_end'
    else:
        raise ValueError(
            "Point-in-time selection requires 'available_date' column. "
            "Pass allow_quarter_end_fallback=True only for legacy non-PIT data."
        )

    as_of_ts = pd.Timestamp(as_of_date)
    hist_fund = df[pd.to_datetime(df[date_col]) <= as_of_ts].copy()
    latest_fund = (
        hist_fund.sort_values([date_col, 'quarter_end'])
        .groupby('ticker')
        .last()
        .reset_index()
    )
    return hist_fund, latest_fund

def run_backtest(
    daily_prices,
    fundamental_df,
    spy_daily,
    risk_model_path,
    capital=100_000,
    ablation_constant: bool = False,
    cost_bps: float = 10.0,
    use_regime: bool = False,
):
    """
    Full backtest: for each quarter, build portfolios and compute 1-year returns.
    """
    print("\n" + "=" * 80)
    print(" PORTFOLIO BACKTEST vs S&P 500")
    print("=" * 80)

    # Load models
    fund_ensemble_path = Path('output/model_1y_ensemble.pkl')
    fund_model_path = fund_ensemble_path if fund_ensemble_path.exists() else Path('output/model_1y.pkl')
    tech_ensemble_path = Path('output_technical/model_1y_ensemble.pkl')
    tech_model_path = tech_ensemble_path if tech_ensemble_path.exists() else Path('output_technical/model_1y.pkl')

    if not fund_model_path.exists() or not tech_model_path.exists():
        print("  ERROR: Model files not found. Run training first.")
        return

    # Compute 1-year forward returns
    print("  Computing 1-year forward returns...")
    fwd_returns = compute_1y_forward_returns(daily_prices)
    spy_rets = compute_spy_returns(spy_daily)

    # Get quarter-end dates from fundamental data
    fundamental_df['quarter_end'] = pd.to_datetime(fundamental_df['quarter_end'])
    if 'available_date' in fundamental_df.columns:
        fundamental_df['available_date'] = pd.to_datetime(fundamental_df['available_date'])
    max_price_date = min(
        pd.to_datetime(daily_prices['date']).max(),
        pd.to_datetime(spy_daily['date']).max(),
    )
    quarters = sorted(fundamental_df['quarter_end'].dt.to_period('Q').unique())
    quarters = [q.to_timestamp(how='end') for q in quarters]
    quarters = [
        q for q in quarters
        if pd.Timestamp('2022-01-01') <= q <= max_price_date + FULL_YEAR_TOLERANCE
    ]
    q_fwd_returns = compute_quarterly_forward_returns(daily_prices, quarters)
    q_ret_lookup = q_fwd_returns.set_index(['ticker', 'q_str'])['fwd_return_q'].to_dict()
    spy_q_lookup = compute_spy_quarterly_returns(spy_daily, quarters)

    # Investor profiles
    profiles = {
        'Conservative': {'risk_score': 35, 'buckets': [1, 2]},
        'Moderate': {'risk_score': 50, 'buckets': [2, 3]},
        'Aggressive': {'risk_score': 85, 'buckets': [4, 5]},
    }

    q_net_returns = {name: [] for name in profiles}
    q_turnovers = {name: [] for name in profiles}
    prev_weights = {name: {} for name in profiles}
    spy_q_returns = []
    regime_counts = {'Risk-On': 0, 'Neutral': 0, 'Risk-Off': 0}
    holdings_records = []
    cash_q_ret = 0.01  
    cash_1y = (1.0 + cash_q_ret) ** 4 - 1.0
    # Load technical features once before the loop (avoid re-reading 32 MB CSV every quarter)
    tech_features_path = Path('output_technical/technical_features.csv')
    if tech_features_path.exists():
        tech_df_all = pd.read_csv(tech_features_path, parse_dates=['quarter_end'])
        from sp500_technical.preprocessing import compute_sector_zscores, clip_outliers
    else:
        tech_df_all = None
    # For each quarter, generate predictions and build portfolios
    print(f"\n  Backtesting {len(quarters)} quarters...")

    portfolio_returns = {name: [] for name in profiles}
    spy_returns_list = []
    quarter_labels = []

    for i, q_end in enumerate(quarters):
        print(f"  [{i+1}/{len(quarters)}] Backtesting {q_end.strftime('%Y-%m-%d')}...", flush=True)
        # Get data filed (not just fiscal periods ended) by this quarter
        hist_fund, latest_fund = select_latest_fundamentals(fundamental_df, q_end)
        hist_daily = daily_prices[daily_prices['date'] <= q_end].copy()
        hist_spy = spy_daily[spy_daily['date'] <= q_end].copy()

        if len(hist_fund) < 100 or len(hist_daily) < 100:
            continue

        # Generate predictions for this quarter's latest filed data
        latest_daily = hist_daily.sort_values('date').groupby('ticker').last().reset_index()

        # Load models and generate predictions
        try:
            fund_scores = load_model_predictions_from_data(
                str(fund_model_path), None, latest_fund
            )
        except:
            continue

        # For technical, we need to compute features from historical daily data
        # Simplified: use the latest technical features if available
        tech_features_path = Path('output_technical/technical_features.csv')
        if tech_df_all is not None:
            tech_hist = tech_df_all[tech_df_all['quarter_end'] <= q_end]
            if len(tech_hist) > 0:
                latest_tech = tech_hist.sort_values('quarter_end').groupby('ticker').last().reset_index()
                latest_tech = clip_outliers(latest_tech)
                latest_tech = compute_sector_zscores(latest_tech)
                try:
                    tech_scores = load_model_predictions_from_data(
                        str(tech_model_path), None, latest_tech
                    )
                except Exception:
                    continue
            else:
                continue
        else:
            continue

        # Compute composite scores
        if use_regime:
            regime_info = detect_market_regime(hist_spy)
            regime_counts[regime_info['regime']] += 1
            eq_exp = regime_info['equity_exposure']
            print(
                f"    Regime: {regime_info['regime']} "
                f"(SPY/SMA200={regime_info['sma200_ratio']:.2f}, "
                f"Vol63d={regime_info['vol_63d']:.1%}, EqExp={eq_exp:.0%})"
            )
            composite_df = compute_composite_scores(
                fund_scores,
                tech_scores,
                fund_weight=regime_info['fund_weight'],
                tech_weight=regime_info['tech_weight'],
            )
        else:
            eq_exp = 1.00
            composite_df = compute_composite_scores(fund_scores, tech_scores)
        if ablation_constant:
            composite_df['composite_score'] = 0.5
            composite_df = composite_df.sample(frac=1, random_state=42).reset_index(drop=True)
        # Recompute stock risk for this quarter
        try:
            cutoff_400d = q_end - pd.Timedelta(days=400)
            recent_daily = hist_daily[hist_daily['date'] >= cutoff_400d]
            recent_spy = hist_spy[hist_spy['date'] >= cutoff_400d]
            stock_risk = compute_stock_risk_scores(recent_daily, recent_spy, hist_fund)
        except:
            continue

        # Build portfolios for each profile
        for name, params in profiles.items():
            portfolio = build_portfolio_enhanced(
                composite_df=composite_df,
                stock_risk_df=stock_risk,
                investor_risk_score=params['risk_score'],
                capital=capital,
                fundamental_df=hist_fund,
                daily_prices=hist_daily,
                spy_daily=hist_spy,
                top_n=25,
                max_stocks=10,
                use_optimization=True,
                as_of_date=pd.Timestamp(q_end).strftime('%Y-%m-%d'),
)
            if 'error' in portfolio or not portfolio.get('allocations'):
                portfolio_returns[name].append(np.nan)
                q_net_returns[name].append(np.nan)
                continue

            # Quarterly mark-to-market return + transaction cost drag
            q_end_str = pd.Timestamp(q_end).strftime('%Y-%m-%d')
            curr_w = {a['ticker']: a['weight_pct'] / 100.0 for a in portfolio['allocations']}
            w_sum = sum(curr_w.values())
            if w_sum > 0:
                curr_w = {k: v / w_sum for k, v in curr_w.items()}

            # Total exposure = profile glide path (55/70/90%) x regime overlay.
            exposure = (portfolio['equity_weight'] / 100.0) * eq_exp

            # Scale equity weights so turnover captures moving into/out of cash
            eff_w = {k: v * exposure for k, v in curr_w.items()}
            sorted_w = sorted(eff_w.items(), key=lambda x: x[1], reverse=True)
            for ticker, w in sorted_w:
                holdings_records.append({
                    'quarter': q_end_str,
                    'profile': name,
                    'regime': regime_info['regime'] if use_regime else 'Static',
                    'ticker': ticker,
                    'weight_pct': round(w * 100, 2),
                    'capital_allocated': round(w * capital, 2),
                })
            if exposure < 1.0:
                holdings_records.append({
                    'quarter': q_end_str,
                    'profile': name,
                    'regime': regime_info['regime'] if use_regime else 'Static',
                    'ticker': 'CASH / T-BILL',
                    'weight_pct': round((1.0 - exposure) * 100, 2),
                    'capital_allocated': round((1.0 - exposure) * capital, 2),
                })

            # Print a compact 1-line portfolio snapshot in the terminal
            top_str = ", ".join(f"{t} {w*100:.1f}%" for t, w in sorted_w[:6])
            cash_str = f" | CASH {(1.0 - exposure)*100:.0f}%" if exposure < 1.0 else ""
            print(f"      [{name}] ({len(sorted_w)} stocks): {top_str}{cash_str}")
            if prev_weights[name]:
                all_t = set(eff_w) | set(prev_weights[name])
                traded_vol = sum(abs(eff_w.get(t, 0.0) - prev_weights[name].get(t, 0.0)) for t in all_t)
                one_way_to = 0.5 * traded_vol
                tx_cost = traded_vol * (cost_bps / 10_000.0)
                q_turnovers[name].append(one_way_to)
            else:
                tx_cost = 0.0
            prev_weights[name] = eff_w

            q_gross, q_w_tot = 0.0, 0.0
            for ticker, w in curr_w.items():
                r_q = q_ret_lookup.get((ticker, q_end_str), np.nan)
                if not np.isnan(r_q):
                    q_gross += w * r_q
                    q_w_tot += w

            if q_w_tot > 0:
                eq_sleeve_ret = q_gross / q_w_tot
                net_q_ret = total_portfolio_return(
                    exposure, eq_sleeve_ret, cash_q_ret
                ) - tx_cost
                q_net_returns[name].append(net_q_ret)
            else:
                q_net_returns[name].append(np.nan)

            # Compute portfolio return
            port_ret = 0.0
            total_weight = 0.0
            for alloc in portfolio['allocations']:
                ticker = alloc['ticker']
                weight = alloc['weight_pct'] / 100.0
                # Get forward return for this stock
                q_end_str = pd.Timestamp(q_end).strftime('%Y-%m-%d')
                if 'q_str' not in fwd_returns.columns:
                    fwd_returns['q_str'] = fwd_returns['quarter_end'].dt.strftime('%Y-%m-%d')
                stock_rets = fwd_returns[
                    (fwd_returns['ticker'] == ticker) &
                    (fwd_returns['q_str'] == q_end_str)
                ]
                if len(stock_rets) > 0:
                    ret = stock_rets.iloc[0]['fwd_return_1y']
                    if not np.isnan(ret):
                        port_ret += weight * ret
                        total_weight += weight

            if total_weight > 0:
                eq_sleeve_ret = port_ret / total_weight
                portfolio_returns[name].append(
                    total_portfolio_return(exposure, eq_sleeve_ret, cash_1y)
                )
            else:
                portfolio_returns[name].append(np.nan)

        # Get SPY return for this quarter
        q_end_str = pd.Timestamp(q_end).strftime('%Y-%m-%d')
        spy_rets['q_str'] = spy_rets['quarter_end'].dt.strftime('%Y-%m-%d')
        spy_ret_match = spy_rets[spy_rets['q_str'] == q_end_str]
        if len(spy_ret_match) > 0:
            spy_returns_list.append(spy_ret_match.iloc[0]['spy_return_1y'])
        else:
            spy_returns_list.append(np.nan)
        spy_q_returns.append(spy_q_lookup.get(q_end_str, np.nan))

        quarter_labels.append(q_end.strftime('%Y-%m'))

    # Compute results
    print("\n  Rolling 1-year TOTAL returns (equity sleeve + cash), overlapping, gross of costs")
    print("-" * 80)
    print(f"  {'Quarter':<12}", end='')
    for name in profiles:
        print(f" {name:>14}", end='')
    print(f" {'S&P 500':>12}")
    print("  " + "-" * 76)

    for i, label in enumerate(quarter_labels):
        print(f"  {label:<12}", end='')
        for name in profiles:
            ret = portfolio_returns[name][i] if i < len(portfolio_returns[name]) else np.nan
            if np.isnan(ret):
                print(f" {'N/A':>14}", end='')
            else:
                print(f" {ret:>+13.2%}", end='')
        spy_ret = spy_returns_list[i] if i < len(spy_returns_list) else np.nan
        if np.isnan(spy_ret):
            print(f" {'N/A':>12}")
        else:
            print(f" {spy_ret:>+11.2%}")

    if holdings_records:
        holdings_df = pd.DataFrame(holdings_records)
        holdings_df.to_csv("backtest_holdings.csv", index=False)
        print(f"\n  Saved {len(holdings_df)} holding rows across all quarters to backtest_holdings.csv")

    # Summary statistics
    print("\n" + "=" * 80)
    print(" ROLLING 1-YEAR SUMMARY (OVERLAPPING WINDOWS, GROSS OF COSTS)")
    print("=" * 80)

    print(f"\n  {'Metric':<25}", end='')
    for name in profiles:
        print(f" {name:>14}", end='')
    print(f" {'S&P 500':>12}")
    print("  " + "-" * 76)

    for name in profiles:
        rets = np.array([r for r in portfolio_returns[name] if not np.isnan(r)])
        if len(rets) > 0:
            mean_ret = np.mean(rets)
            std_ret = np.std(rets)
            ret_vol = mean_ret / (std_ret + 1e-10)
            win_rate = np.mean(rets > 0)
            print(f"  {name:<25}")
            print(f"    Matured 1Y Windows:   {len(rets)}")
            print(f"    Avg 1Y Total Return:  {mean_ret:+.2%}")
            print(f"    Std of 1Y Returns:    {std_ret:.2%}")
            print(f"    Return / Vol (1Y):    {ret_vol:.2f}")
            print(f"    % Positive 1Y:        {win_rate:.0%}")
        else:
            print(f"  {name:<25}: No valid periods")

    spy_rets_arr = np.array([r for r in spy_returns_list if not np.isnan(r)])
    if len(spy_rets_arr) > 0:
        spy_mean = np.mean(spy_rets_arr)
        spy_vol = np.std(spy_rets_arr)
        print(f"\n  S&P 500 Benchmark:")
        print(f"    Matured 1Y Windows:   {len(spy_rets_arr)}")
        print(f"    Avg 1Y Total Return:  {spy_mean:+.2%}")
        print(f"    Std of 1Y Returns:    {spy_vol:.2%}")
        print(f"    Return / Vol (1Y):    {spy_mean / (spy_vol + 1e-10):.2f}")
        print(f"    % Positive 1Y:        {np.mean(spy_rets_arr > 0):.0%}")

    print("\n" + "=" * 80)
    print("\n" + "=" * 80)
    print(f" INSTITUTIONAL MARK-TO-MARKET SUMMARY (Non-Overlapping Quarterly, Net of {cost_bps:.0f} bps/side)")
    print("=" * 80)
    print(f"  {'Profile':<14} {'CAGR':>8} {'Vol':>8} {'Sharpe':>8} {'Sortino':>8} {'MaxDD':>9} {'Calmar':>8} {'Turnover':>9}")
    print("  " + "-" * 76)

    for name in profiles:
        m = compute_institutional_metrics(q_net_returns[name], q_turnovers[name])
        if m:
            print(
                f"  {name:<14} {m['cagr']:>+7.2%} {m['ann_vol']:>7.2%} "
                f"{m['sharpe']:>8.2f} {m['sortino']:>8.2f} {m['max_dd']:>+8.2%} "
                f"{m['calmar']:>8.2f} {m['avg_turnover']:>8.1%}"
            )

    m_spy = compute_institutional_metrics(spy_q_returns)
    if m_spy:
        print(
            f"  {'S&P 500':<14} {m_spy['cagr']:>+7.2%} {m_spy['ann_vol']:>7.2%} "
            f"{m_spy['sharpe']:>8.2f} {m_spy['sortino']:>8.2f} {m_spy['max_dd']:>+8.2%} "
            f"{m_spy['calmar']:>8.2f} {'0.0%':>9}"
        )
    print("=" * 80)
    print("\n" + "=" * 80)
    print(" FACTOR ATTRIBUTION SUMMARY (Quarterly Net Returns)")
    print("=" * 80)
    print(f"  {'Profile':<14} {'Ann Alpha':>10} {'t-stat':>8} {'R²':>7}  Factor Betas")
    print("  " + "-" * 76)

    for name in profiles:
        fa = compute_factor_attribution(q_net_returns[name], quarters, daily_prices, spy_daily)
        if fa:
            beta_str = ", ".join(f"{k.split()[0]}={v:+.2f}" for k, v in fa['betas'].items())
            print(
                f"  {name:<14} {fa['ann_alpha']:>+9.2%} {fa['t_alpha']:>8.2f} "
                f"{fa['r2']:>7.2f}  {beta_str}"
            )
    print("=" * 80)

def main():
    """Run the backtest."""
    parser = argparse.ArgumentParser(description='Portfolio Backtest vs S&P 500')
    parser.add_argument(
        '--ablation-constant', action='store_true',
        help='Replace ML composite scores with constant 0.5 to isolate bucketing/optimizer effect',
    )
    parser.add_argument('--cost-bps', type=float, default=10.0, help='Transaction cost in bps per side (default: 10)')
    parser.add_argument('--use-regime', action='store_true', help='Enable point-in-time macro regime tilting & defensive sleeve')
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print(" LOADING DATA")
    print("=" * 80)

    # Load daily prices
    daily_prices, spy_daily = load_daily_prices_panel('daily_prices_all.csv')
    if daily_prices.empty:
        print("  ERROR: daily_prices_all.csv not found.")
        return
    print(f"  Daily prices: {len(daily_prices)} rows, {daily_prices['ticker'].nunique()} tickers")

    # Load fundamental data
    fund_path = Path('output/preprocessed_data.csv')
    if fund_path.exists():
        fundamental_df = pd.read_csv(fund_path)
    else:
        fundamental_df = pd.read_csv('sp500_fundamental_dataset.csv')
    print(f"  Fundamental data: {len(fundamental_df)} rows")

    # Run backtest
    run_backtest(
        daily_prices, fundamental_df, spy_daily,
        risk_model_path='risk prediction/risk_tolerance_model.pkl',
        capital=100_000,
        ablation_constant=args.ablation_constant,
        cost_bps=args.cost_bps,
        use_regime=args.use_regime,
    )
    

if __name__ == '__main__':
    main()
