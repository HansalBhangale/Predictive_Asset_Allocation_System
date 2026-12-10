"""
Enhanced Portfolio Construction - Composite Ranking + Risk Controls.

Key improvements:
1. Dynamic bucket weights based on exact risk score
2. Fundamental quality and technical momentum diagnostics
3. PyPortfolioOpt optimization for optimal weights
4. All profiles designed to beat S&P 500 while managing risk
5. Proper risk controls per profile
"""
import scipy.cluster.hierarchy as sch
if not hasattr(sch, "_LINKAGE_METHODS"):
    sch._LINKAGE_METHODS = {
        "single", "complete", "average", "weighted", "centroid", "median", "ward"
    }
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

MAX_SECTOR_WEIGHT = 0.25
MAX_STOCK_WEIGHT = 0.20
MIN_HOLDINGS = 10


def get_sector_mapping(fundamental_df: pd.DataFrame) -> Dict[str, str]:
    """Map ticker → GICS sector from latest fundamental data."""
    if fundamental_df is None or len(fundamental_df) == 0:
        return {}
    latest = fundamental_df.sort_values('quarter_end').groupby('ticker').last().reset_index()
    sector_map = {}
    for _, row in latest.iterrows():
        ticker = row['ticker']
        sector = row.get('sector') or row.get('gics_sector')
        if pd.notna(sector) and str(sector).strip():
            sector_map[ticker] = str(sector).strip()
    return sector_map


def _apply_sector_constraints(
    weights: np.ndarray,
    tickers: List[str],
    sector_map: Dict[str, str],
    max_sector_weight: float = MAX_SECTOR_WEIGHT,
) -> np.ndarray:
    """Apply sector constraints via iterative rebalancing."""
    weights = weights.copy()
    tickers = list(tickers)
    
    for _ in range(20):
        sector_weights = {}
        for i, t in enumerate(tickers):
            sector = sector_map.get(t, 'Unknown')
            sector_weights[sector] = sector_weights.get(sector, 0.0) + weights[i]
        
        excess_sectors = {s: w - max_sector_weight for s, w in sector_weights.items() if w > max_sector_weight}
        if not excess_sectors:
            break
        
        for s, excess in excess_sectors.items():
            sector_tickers = [tickers[i] for i in range(len(tickers)) if sector_map.get(tickers[i]) == s]
            if not sector_tickers:
                continue
            sector_indices = [tickers.index(t) for t in sector_tickers]
            sector_sum = sum(weights[i] for i in sector_indices)
            if sector_sum > 0:
                for idx in sector_indices:
                    weights[idx] = weights[idx] * (max_sector_weight / sector_sum)
        
        total = weights.sum()
        if total > 0:
            weights = weights / total
    
    return weights


_LOCAL_PRICES_PIVOT: Optional[pd.DataFrame] = None


def _load_local_prices_pivot() -> pd.DataFrame:
    """Load daily_prices_all.csv once into memory as a date x ticker pivot."""
    global _LOCAL_PRICES_PIVOT
    if _LOCAL_PRICES_PIVOT is not None:
        return _LOCAL_PRICES_PIVOT

    csv_path = Path(__file__).resolve().parent.parent / "daily_prices_all.csv"
    if not csv_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(csv_path, usecols=["date", "ticker", "adj_close"], parse_dates=["date"])
    _LOCAL_PRICES_PIVOT = (
        df.pivot_table(index="date", columns="ticker", values="adj_close")
        .sort_index()
    )
    return _LOCAL_PRICES_PIVOT


def _fetch_historical_prices(
    tickers: List[str],
    period: str = "1y",
    as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    """Slice historical daily closing prices from local daily_prices_all.csv."""
    try:
        pivot = _load_local_prices_pivot()
        if not pivot.empty:
            if as_of_date is not None:
                pivot = pivot.loc[:pd.Timestamp(as_of_date)]

            lookback_days = {"6mo": 126, "1y": 252, "2y": 504, "3y": 756}.get(period, 252)
            available = [t for t in tickers if t in pivot.columns]
            if not available:
                return pd.DataFrame()

            price_data = pivot[available].tail(lookback_days)
            price_data = price_data.dropna(axis=1, thresh=int(len(price_data) * 0.8))
            if not price_data.empty and len(price_data) >= 60:
                return price_data

        # Fallback to yfinance only if local CSV is missing
        import yfinance as yf

        data = yf.download(tickers, period=period, progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            price_cols = [c for c in ["Adj Close", "Close"] if c in data.columns.get_level_values(0)]
            price_data = data.xs(price_cols[0], level=0, axis=1) if price_cols else pd.DataFrame()
        else:
            price_data = data

        if isinstance(price_data, pd.Series):
            price_data = price_data.to_frame()

        price_data = price_data.dropna(axis=1, thresh=int(len(price_data) * 0.8))
        return price_data if (not price_data.empty and len(price_data) >= 60) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def compute_momentum_scores(daily_prices: pd.DataFrame, lookback: int = 252) -> Dict[str, float]:
    """
    Compute momentum score for each stock based on recent performance.
    """
    daily_prices = daily_prices.copy()
    daily_prices['date'] = pd.to_datetime(daily_prices['date'])
    momentum_scores = {}

    for ticker, grp in daily_prices.groupby('ticker'):
        grp = grp.sort_values('date').reset_index(drop=True)
        if len(grp) < lookback:
            continue
        close = grp['adj_close'].values[-lookback:]
        price_return = (close[-1] - close[0]) / close[0]
        returns = np.diff(close) / close[:-1]
        vol = np.std(returns) * np.sqrt(252)
        risk_adj_return = price_return / (vol + 0.01) if vol > 0 else 0
        positive_days = np.sum(returns > 0) / len(returns) if len(returns) > 0 else 0.5
        momentum_score = (
            0.4 * (1 / (1 + np.exp(-5 * price_return))) +
            0.4 * (1 / (1 + np.exp(-2 * risk_adj_return))) +
            0.2 * positive_days
        )
        momentum_scores[ticker] = momentum_score

    return momentum_scores


def compute_quality_scores(fundamental_df: pd.DataFrame) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute quality score and confidence score based on fundamentals.
    
    Returns:
        quality_scores: {ticker: quality_score (0-1)}
        confidence_scores: {ticker: confidence (0-1)} - proportion of data available
    """
    if fundamental_df is None or len(fundamental_df) == 0:
        return {}, {}

    quality_scores = {}
    confidence_scores = {}

    fund_latest = fundamental_df.sort_values('quarter_end').groupby('ticker').last().reset_index()

    sector_medians = {}
    if 'sector' in fund_latest.columns:
        for col in ['net_income', 'stockholders_equity', 'total_debt', 'revenue']:
            if col in fund_latest.columns:
                sector_medians[col] = fund_latest.groupby('sector')[col].median().to_dict()

    market_medians = {}
    for col in ['net_income', 'stockholders_equity', 'total_debt', 'revenue']:
        if col in fund_latest.columns:
            market_medians[col] = fund_latest[col].median()

    for _, row in fund_latest.iterrows():
        ticker = row['ticker']
        scores = []
        fields_found = 0
        total_fields = 3

        has_equity = 'stockholders_equity' in row and pd.notna(row.get('stockholders_equity'))
        has_income = 'net_income' in row and pd.notna(row.get('net_income'))
        has_debt = 'total_debt' in row and pd.notna(row.get('total_debt'))
        has_revenue = 'revenue' in row and pd.notna(row.get('revenue'))

        if has_equity and has_income:
            equity = abs(row['stockholders_equity'])
            net_income = row['net_income']
            roe = net_income / (equity + 1e-10)
            if -1 <= roe <= 2:
                scores.append(max(0, min(1, (roe + 0.5) / 1.5)))
                fields_found += 1
            else:
                if 'sector' in row and 'net_income' in sector_medians:
                    sector = row['sector']
                    if sector in sector_medians['net_income']:
                        scores.append(0.5)
                        fields_found += 0.5

        if has_equity and has_debt:
            debt = row['total_debt']
            equity = abs(row['stockholders_equity'])
            dte = debt / (equity + 1e-10)
            if dte >= 0:
                scores.append(max(0, 1 - dte / 5))
                fields_found += 1

        if has_revenue:
            fields_found += 1

        if scores:
            quality_scores[ticker] = np.mean(scores)
            confidence_scores[ticker] = fields_found / total_fields
        else:
            quality_scores[ticker] = 0.5
            confidence_scores[ticker] = 0.0

    return quality_scores, confidence_scores


def calculate_bucket_weights(risk_score: float) -> Dict:
    """
    Calculate bucket weights dynamically based on exact risk score.
    Higher investor risk score = higher stock buckets (riskier stocks).
    Lower investor risk score = lower stock buckets (safer stocks).
    """
    if risk_score <= 20:
        return {'buckets': [1, 2, 3], 'bucket_weights': [0.40, 0.35, 0.25]}
    elif risk_score <= 35:
        return {'buckets': [1, 2, 3, 4], 'bucket_weights': [0.25, 0.30, 0.30, 0.15]}
    elif risk_score <= 50:
        return {'buckets': [2, 3, 4, 5], 'bucket_weights': [0.10, 0.25, 0.40, 0.25]}
    elif risk_score <= 70:
        return {'buckets': [3, 4, 5], 'bucket_weights': [0.15, 0.40, 0.45]}
    elif risk_score <= 85:
        return {'buckets': [4, 5], 'bucket_weights': [0.20, 0.80]}
    else:
        return {'buckets': [5], 'bucket_weights': [1.0]}


# Single source of truth for Equity / Bond / Cash glide path across CLI, GUI, and backtests
GLIDE_PATH_TABLE = [
    # (max_risk_score, category, equity_pct, bond_pct, cash_pct, bond_buckets)
    (20,  'Ultra Conservative', 0.25, 0.70, 0.05, ['SHY', 'VGSH', 'SCHO', 'VCSH', 'IGSB']),
    (35,  'Conservative',       0.45, 0.50, 0.05, ['SHY', 'IEF', 'VCIT', 'IGIB', 'AGG']),
    (50,  'Moderate',           0.65, 0.30, 0.05, ['IEF', 'AGG', 'LQD', 'VCIT', 'BOND']),
    (70,  'Growth',             0.80, 0.17, 0.03, ['AGG', 'LQD', 'HYG', 'JNK', 'BOND']),
    (85,  'Aggressive',         0.90, 0.08, 0.02, ['LQD', 'HYG', 'JNK', 'EMB', 'TLT']),
    (100, 'Ultra Aggressive',   0.95, 0.03, 0.02, ['HYG', 'JNK', 'EMB', 'TLT', 'LTPZ']),
]


def get_enhanced_params(risk_score: float) -> Dict:
    """Return unified glide-path parameters for a 0-100 investor risk score."""
    for max_score, category, eq_pct, bond_pct, cash_pct, bond_buckets in GLIDE_PATH_TABLE:
        if risk_score <= max_score:
            return {
                'category': category,
                'base_equity': eq_pct,
                'bond_allocation': bond_pct,
                'cash_reserve': cash_pct,
                'bond_buckets': list(bond_buckets),
            }
    _, category, eq_pct, bond_pct, cash_pct, bond_buckets = GLIDE_PATH_TABLE[-1]
    return {
        'category': category,
        'base_equity': eq_pct,
        'bond_allocation': bond_pct,
        'cash_reserve': cash_pct,
        'bond_buckets': list(bond_buckets),
    }


def load_bond_scores(base_path: Optional[Path] = None) -> pd.Series:
    """Load bond ETF scores from output_bond_ml/bond_scores.csv."""
    root = Path(base_path) if base_path is not None else Path(__file__).resolve().parent.parent
    bond_scores_path = root / 'output_bond_ml' / 'bond_scores.csv'
    if not bond_scores_path.exists():
        return pd.Series(dtype=float)
    try:
        bond_df = pd.read_csv(bond_scores_path)
        if 'ticker' in bond_df.columns and 'bond_score' in bond_df.columns:
            return bond_df.set_index('ticker')['bond_score'].dropna()
    except Exception:
        pass
    return pd.Series(dtype=float)


def _allocate_bond_sleeve(
    bond_scores: Optional[pd.Series],
    allowed_bond_etfs: List[str],
    bond_pct: float,
    capital: float,
) -> List[Dict]:
    """Allocate the fixed-income sleeve across allowed bond ETFs."""
    if bond_scores is None or bond_scores.empty or bond_pct <= 0:
        return []

    eligible = bond_scores[bond_scores.index.isin(allowed_bond_etfs)]
    if eligible.empty:
        eligible = bond_scores.sort_values(ascending=False).head(5)

    bond_pct_val = bond_pct * 100.0
    if bond_pct_val >= 30:
        n_bonds = 5
    elif bond_pct_val >= 15:
        n_bonds = 4
    elif bond_pct_val >= 5:
        n_bonds = 3
    else:
        n_bonds = 2 if bond_pct_val > 2 else 1

    eligible = eligible.sort_values(ascending=False).head(n_bonds)
    if eligible.empty:
        return []

    raw = np.power(np.maximum(eligible.values.astype(float), 1e-4), 1.5)
    weights = raw / raw.sum()

    return [
        {
            'ticker': str(ticker),
            'type': 'Bond',
            'sector': 'Fixed Income',
            'score': round(float(score), 2),
            'weight_pct': round(float(w * bond_pct * 100.0), 2),
            'capital_allocated': round(float(w * bond_pct * capital), 2),
        }
        for (ticker, score), w in zip(eligible.items(), weights)
    ]


def _optimize_weights_enhanced(
    portfolio_stocks: pd.DataFrame,
    min_weight: float = 0.02,
    max_weight: float = MAX_STOCK_WEIGHT,
    risk_free_rate: float = 0.04,
    sector_map: Dict[str, str] = None,
    max_sector_weight: float = MAX_SECTOR_WEIGHT,
    as_of_date: Optional[str] = None,
    tilt_power: float = 0.5,
) -> Optional[np.ndarray]:
    """Optimize weights with Hierarchical Risk Parity (HRP).

    Why HRP, not Max-Sharpe:
      The composite model produces a *rank* signal (test IC ≈ 0.1) — it
      cannot estimate dollar-level expected returns. Feeding it as
      `mu = score * 0.15` to Max-Sharpe (the prior approach) produced
      fictional optima driven by garbage `mu`. HRP needs only the
      covariance matrix and so doesn't lie about expected return.

      After HRP we tilt toward the composite score (sqrt) so high-ranked
      stocks still get more weight, then enforce min/max/sector caps.
    """
    try:
        import os
        os.environ['CVXPY_PRINT_SOLVER_STATUS'] = '0'

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                from pypfopt import HRPOpt
            except ImportError:
                HRPOpt = None
            from pypfopt import risk_models

        tickers = portfolio_stocks['ticker'].tolist()
        final_scores = portfolio_stocks['final_score'].values

        prices = _fetch_historical_prices(tickers,as_of_date=as_of_date)

        if prices.empty or len(prices) < 60:
            return None

        available = [t for t in tickers if t in prices.columns]
        if len(available) < 3:
            return None

        prices = prices[available]

        if HRPOpt is None:
            print("      WARNING: HRPOpt not available, falling back to score-based weights")
            return None

        returns = prices.pct_change().dropna(how='all')
        if returns.empty or returns.shape[0] < 30:
            return None

        hrp = HRPOpt(returns=returns)
        hrp.optimize()
        hrp_weights = hrp.clean_weights()
        hrp_arr = np.array([hrp_weights.get(t, 0.0) for t in available])

        # Tilt toward composite score: w_i ∝ hrp_i * sqrt(score_i).
        # sqrt softens the tilt — pure score-weighting was the old fallback.
        score_lookup = {t: final_scores[tickers.index(t)] for t in available}
        scores_arr = np.maximum(np.array([score_lookup[t] for t in available]), 1e-6)
        # Normalize scores around their cross-sectional mean before raising to tilt_power
        norm_scores = scores_arr / max(float(scores_arr.mean()), 1e-6)
        tilt = np.power(norm_scores, tilt_power)
        tilted = hrp_arr * tilt
        if tilted.sum() <= 0:
            return None
        tilted = tilted / tilted.sum()

        # Drop dust below min_weight first
        below_min = (tilted > 0) & (tilted < min_weight)
        tilted[below_min] = 0.0
        if tilted.sum() <= 0:
            return None
        tilted = tilted / tilted.sum()

        # Re-expand back to the original `tickers` ordering used downstream.
        weight_array = np.array([
            tilted[available.index(t)] if t in available else 0.0
            for t in tickers
        ])
        if weight_array.sum() <= 0:
            return None
        weight_array = weight_array / weight_array.sum()

        # Jointly enforce sector cap and per-stock cap via alternating projection
        for _ in range(10):
            if sector_map:
                weight_array = _apply_sector_constraints(
                    weight_array, tickers, sector_map, max_sector_weight
                )

            # Iterative water-filling for per-stock max_weight
            for _ in range(20):
                excess = np.maximum(weight_array - max_weight, 0.0)
                if excess.sum() < 1e-10:
                    break
                weight_array = np.minimum(weight_array, max_weight)
                under_cap = (weight_array > 0) & (weight_array < max_weight)
                if under_cap.sum() == 0:
                    break
                weight_array[under_cap] += excess.sum() * (
                    weight_array[under_cap] / weight_array[under_cap].sum()
                )
            weight_array = weight_array / weight_array.sum()

            if not sector_map:
                break

            sector_totals = {}
            for w, t in zip(weight_array, tickers):
                s = sector_map.get(t, 'Unknown')
                sector_totals[s] = sector_totals.get(s, 0.0) + w
            if max(sector_totals.values(), default=0.0) <= max_sector_weight + 1e-6:
                break

        # Diagnostic: estimate ex-ante vol from the sample cov for logging only.
        try:
            S = risk_models.sample_cov(prices, frequency=252)
            if not (np.isnan(S.values).any() or np.isinf(S.values).any()):
                w_av = np.array([weight_array[tickers.index(t)] for t in available])
                if w_av.sum() > 0:
                    w_av = w_av / w_av.sum()
                    ex_ante_vol = float(np.sqrt(w_av @ S.values @ w_av))
                    print(f"      HRP-tilt: ex-ante vol={ex_ante_vol:.1%} "
                          f"(no return estimate — HRP needs none)")
        except Exception:
            pass

        return weight_array

    except ImportError:
        print("      WARNING: PyPortfolioOpt not installed, using score-based weights")
        return None
    except Exception as e:
        print(f"      WARNING: HRP optimization failed ({e}), using score-based weights")
        return None


def _weight_by_scores_enhanced(
    portfolio_stocks: pd.DataFrame,
    gamma: float = 1.5,
    min_weight: float = 0.02,
    max_weight: float = MAX_STOCK_WEIGHT,
    sector_map: Dict[str, str] = None,
    max_sector_weight: float = MAX_SECTOR_WEIGHT,
) -> np.ndarray:
    """Weight stocks by exponential score weighting with sector constraints."""
    scores = portfolio_stocks['final_score'].values
    raw_weights = np.power(scores, gamma)
    weights = raw_weights / raw_weights.sum()

    if 'bucket_weight' in portfolio_stocks.columns:
        bucket_weight_mult = portfolio_stocks['bucket_weight'].values
        weights = weights * bucket_weight_mult
        weights = weights / weights.sum()

    for _ in range(10):
        excess = np.maximum(weights - max_weight, 0)
        if excess.sum() < 1e-10:
            break
        weights = np.minimum(weights, max_weight)
        remaining = weights < max_weight
        if remaining.sum() > 0 and excess.sum() > 0:
            weights[remaining] += excess.sum() * (weights[remaining] / weights[remaining].sum())

    mask = weights >= min_weight
    weights = weights * mask
    if weights.sum() > 0:
        weights /= weights.sum()

    if sector_map:
        weights = _apply_sector_constraints(weights, portfolio_stocks['ticker'].tolist(), sector_map, max_sector_weight)

    return weights


def _select_diversified_stocks(
    eligible: pd.DataFrame,
    allowed_buckets: List[int],
    bucket_weights: List[float],
    top_n: int = 25,
    max_stocks: int = MIN_HOLDINGS,
    max_per_sector: int = 2,
) -> pd.DataFrame:
    """Select stocks from buckets while maintaining sector diversity."""
    selected_stocks = []
    sector_counts = {}
    
    for bucket, weight in zip(allowed_buckets, bucket_weights):
        bucket_stocks = eligible[eligible['risk_bucket'] == bucket].copy()
        bucket_stocks = bucket_stocks.sort_values('final_score', ascending=False)
        n_from_bucket = max(3, int(top_n * weight))
        bucket_stocks = bucket_stocks.head(n_from_bucket * 2)
        bucket_stocks['bucket_weight'] = weight
        
        selected_from_bucket = []
        for _, row in bucket_stocks.iterrows():
            sector = row.get('sector', 'Unknown')
            if sector_counts.get(sector, 0) < max_per_sector:
                selected_from_bucket.append(row)
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
                if len(selected_from_bucket) >= n_from_bucket:
                    break
        
        if selected_from_bucket:
            selected_stocks.extend(selected_from_bucket)
    
    if not selected_stocks:
        for bucket, weight in zip(allowed_buckets, bucket_weights):
            bucket_stocks = eligible[eligible['risk_bucket'] == bucket].copy()
            bucket_stocks = bucket_stocks.sort_values('final_score', ascending=False)
            n_from_bucket = max(3, int(top_n * weight))
            bucket_stocks = bucket_stocks.head(n_from_bucket)
            bucket_stocks['bucket_weight'] = weight
            selected_stocks.extend(bucket_stocks.to_dict('records'))
    
    portfolio_stocks = pd.DataFrame(selected_stocks)
    portfolio_stocks = portfolio_stocks.sort_values('final_score', ascending=False).head(max_stocks * 2)
    portfolio_stocks = portfolio_stocks.drop_duplicates(subset='ticker')
    
    return portfolio_stocks


def build_portfolio_enhanced(
    composite_df: pd.DataFrame,
    stock_risk_df: pd.DataFrame,
    investor_risk_score: float,
    capital: float = 100_000,
    fundamental_df: pd.DataFrame = None,
    daily_prices: pd.DataFrame = None,
    spy_daily: pd.DataFrame = None,
    top_n: int = 25,
    max_stocks: int = MIN_HOLDINGS,
    use_optimization: bool = True,
    as_of_date: Optional[str] = None,
    bond_scores: Optional[pd.Series] = None,
    equity_exposure: float = 1.0,
) -> Dict:
    """
    Build an enhanced portfolio using composite rankings and PyPortfolioOpt.
    
    Key features:
    1. Dynamic bucket weights - all profiles can beat S&P
    2. Fundamental quality and momentum diagnostics
    3. PyPortfolioOpt optimization for optimal Sharpe
    4. Proper risk controls per profile
    5. Sector diversification - no single sector exceeds 25%
    """
    params = get_enhanced_params(investor_risk_score)
    bucket_config = calculate_bucket_weights(investor_risk_score)

    sector_map = get_sector_mapping(fundamental_df) if fundamental_df is not None else {}

    momentum_scores = {}
    if daily_prices is not None:
        momentum_scores = compute_momentum_scores(daily_prices)

    quality_scores, quality_confidence = compute_quality_scores(fundamental_df)

    merged = composite_df.merge(
        stock_risk_df[['ticker', 'stock_risk_score', 'risk_bucket']],
        on='ticker',
        how='inner'
    )

    if sector_map:
        merged['sector'] = merged['ticker'].map(sector_map).fillna('Unknown')
    else:
        merged['sector'] = 'Unknown'

    if momentum_scores:
        merged['momentum_score'] = merged['ticker'].map(momentum_scores).fillna(0.5)
    else:
        merged['momentum_score'] = 0.5

    if quality_scores:
        merged['quality_score'] = merged['ticker'].map(quality_scores).fillna(0.5)
    else:
        merged['quality_score'] = 0.5

    if quality_confidence:
        merged['quality_confidence'] = merged['ticker'].map(quality_confidence).fillna(0.0)
    else:
        merged['quality_confidence'] = 0.0

    allowed_buckets = bucket_config['buckets']
    bucket_weights = bucket_config['bucket_weights']

    eligible = merged[merged['risk_bucket'].isin(allowed_buckets)].copy()

    if len(eligible) == 0:
        return {
            'error': 'No eligible stocks',
            'investor_risk_score': investor_risk_score,
        }

    eligible['final_score'] = eligible['composite_score']

    eligible = _select_diversified_stocks(eligible, allowed_buckets, bucket_weights, top_n, max_stocks)

    portfolio_stocks = eligible.head(max_stocks).reset_index(drop=True)

    if len(portfolio_stocks) < MIN_HOLDINGS:
        remaining = eligible[~eligible['ticker'].isin(portfolio_stocks['ticker'])]
        remaining = remaining.sort_values('final_score', ascending=False)
        additional = remaining.head(MIN_HOLDINGS - len(portfolio_stocks))
        additional['bucket_weight'] = 0.1
        portfolio_stocks = pd.concat([portfolio_stocks, additional], ignore_index=True)

    portfolio_stocks = portfolio_stocks.reset_index(drop=True)

    max_weight = MAX_STOCK_WEIGHT
    min_weight = 0.02

    tilt_power = 0.5 + 1.5 * (np.clip(investor_risk_score, 0.0, 100.0) / 100.0)

    if use_optimization and sector_map:
        weights = _optimize_weights_enhanced(
            portfolio_stocks,
            min_weight=min_weight,
            max_weight=max_weight,
            risk_free_rate=0.04,
            sector_map=sector_map,
            max_sector_weight=MAX_SECTOR_WEIGHT,
            as_of_date=as_of_date,
            tilt_power=float(tilt_power),
        )
    else:
        weights = None

    if weights is None:
        weights = _weight_by_scores_enhanced(
            portfolio_stocks,
            gamma=1.5,
            min_weight=min_weight,
            max_weight=max_weight,
            sector_map=sector_map if sector_map else None,
            max_sector_weight=MAX_SECTOR_WEIGHT,
        )

    mask = weights > 1e-6
    weights = weights * mask
    if weights.sum() > 0:
        weights /= weights.sum()
    portfolio_stocks = portfolio_stocks[mask].reset_index(drop=True)
    weights = weights[mask]

    equity_allocation = params['base_equity']
    bond_allocation = params['bond_allocation']
    cash_allocation = params['cash_reserve']

    # Apply macro regime equity tilt (trimmed equity moves to cash)
    if equity_exposure < 1.0:
        trimmed = equity_allocation * (1.0 - equity_exposure)
        equity_allocation = equity_allocation * equity_exposure
        cash_allocation = cash_allocation + trimmed

    bond_allocations = _allocate_bond_sleeve(
        bond_scores, params['bond_buckets'], bond_allocation, capital
    )
    if not bond_allocations:
        # If no bond scores are supplied (e.g. equity-only backtest), keep total = 100%
        cash_allocation += bond_allocation
        bond_allocation = 0.0

    stock_allocations = []
    portfolio_sectors = {}
    for i, (_, row) in enumerate(portfolio_stocks.iterrows()):
        sector = row.get('sector', 'Unknown')
        sw = weights[i] * equity_allocation
        sa = capital * sw
        stock_allocations.append({
            'ticker': row['ticker'],
            'type': 'Equity',
            'sector': sector,
            'composite_score': round(float(row['composite_score']), 4),
            'momentum_score': round(float(row['momentum_score']), 4),
            'quality_score': round(float(row['quality_score']), 4),
            'quality_confidence': round(float(row.get('quality_confidence', 0.5)), 4),
            'final_score': round(float(row['final_score']), 4),
            'stock_risk_score': round(float(row['stock_risk_score']), 2),
            'risk_bucket': int(row['risk_bucket']),
            'weight_pct': round(sw * 100, 2),
            'capital_allocated': round(sa, 2),
        })
        portfolio_sectors[sector] = portfolio_sectors.get(sector, 0.0) + sw * 100

    all_allocations = stock_allocations + bond_allocations
    all_allocations.sort(key=lambda x: x['weight_pct'], reverse=True)

    eq_amt = sum(a['capital_allocated'] for a in stock_allocations)
    bond_amt = sum(a['capital_allocated'] for a in bond_allocations)
    cash_amt = max(0.0, capital - eq_amt - bond_amt)

    return {
        'investor_risk_score': investor_risk_score,
        'category': params['category'],
        'equity_weight': round(equity_allocation * 100, 2),
        'equity_amount': round(eq_amt, 2),
        'bond_weight': round(bond_allocation * 100, 2),
        'bond_amount': round(bond_amt, 2),
        'cash_weight': round(cash_allocation * 100, 2),
        'cash_amount': round(cash_amt, 2),
        'n_holdings': len(all_allocations),
        'n_stocks': len(stock_allocations),
        'n_bonds': len(bond_allocations),
        'n_sectors': len(portfolio_sectors),
        'sector_allocation': {s: round(w, 2) for s, w in portfolio_sectors.items()},
        'buckets': allowed_buckets,
        'bucket_weights': bucket_weights,
        'max_weight_per_stock': max_weight * 100,
        'min_holdings': MIN_HOLDINGS,
        'max_sector_weight': MAX_SECTOR_WEIGHT * 100,
        'composite_weight': 1.0,
        'momentum_weight': 0.0,
        'quality_weight': 0.0,
        'allocations': all_allocations,
    }


def print_enhanced_report(portfolio: Dict, capital: float = 100_000):
    """Print enhanced portfolio report."""
    if 'error' in portfolio:
        print(f"\n  ERROR: {portfolio['error']}")
        return

    print("\n" + "=" * 95)
    print(" ENHANCED PORTFOLIO REPORT - Designed to Beat S&P 500")
    print("=" * 95)

    print(f"\n  Investor Risk Score: {portfolio['investor_risk_score']:.0f}/100")
    print(f"  Category: {portfolio['category']}")
    print(f"  Allowed Buckets: {portfolio['buckets']}")
    print(f"  Bucket Weights: {[round(w, 2) for w in portfolio['bucket_weights']]}")
    print(f"  Score Weights: Composite={portfolio['composite_weight']:.0%}, Momentum={portfolio['momentum_weight']:.0%}, Quality={portfolio['quality_weight']:.0%}")

    print(f"\n  Capital: ${capital:,.0f}")
    print(f"  Equity: {portfolio['equity_weight']:.1f}% (${portfolio['equity_amount']:,.0f})")
    print(f"  Bonds:  {portfolio.get('bond_weight', 0.0):.1f}% (${portfolio.get('bond_amount', 0.0):,.0f})")
    print(f"  Cash:   {portfolio['cash_weight']:.1f}% (${portfolio['cash_amount']:,.0f})")
    print(f"  Holdings: {portfolio['n_holdings']} | Sectors: {portfolio.get('n_sectors', 'N/A')}")
    print(f"  Max Weight/Stock: {portfolio['max_weight_per_stock']:.0f}% | Max Sector: {portfolio.get('max_sector_weight', 25):.0f}%")

    if 'sector_allocation' in portfolio:
        print(f"\n  Sector Allocation:")
        for sector, weight in sorted(portfolio['sector_allocation'].items(), key=lambda x: -x[1]):
            print(f"    {sector}: {weight:.1f}%")

    if portfolio['allocations']:
        print(f"\n  {'#':>2} {'Type':<6} {'Ticker':<8} {'Sector':<32} {'Score':>6} {'Risk':>6} {'Bkt':>4} {'Wt%':>6}")
        print("  " + "-" * 95)
        for i, a in enumerate(portfolio['allocations'], 1):
            asset_type = a.get('type', 'Equity')[:6]
            sector = a.get('sector', 'Unknown')[:30]
            score = a.get('final_score', a.get('score', 0.0))
            risk_str = f"{a['stock_risk_score']:>6.1f}" if 'stock_risk_score' in a else f"{'—':>6}"
            bkt_str = f"{a['risk_bucket']:>4}" if 'risk_bucket' in a else f"{'—':>4}"
            print(f"  {i:>2} {asset_type:<6} {a['ticker']:<8} {sector:<32} {score:>6.3f} {risk_str} {bkt_str} {a['weight_pct']:>5.1f}%")

    print("\n" + "=" * 95)
