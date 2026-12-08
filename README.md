# 📊 Predictive Asset Allocation System

An end-to-end investment research and portfolio construction platform that orchestrates SEC EDGAR financial data ingestion, walk-forward machine learning, risk-matched portfolio optimization, rules-based bond scoring, sector diversification, and three-tier Monte Carlo simulations for the S&P 500 universe.

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph "Data Sources"
        SEC[SEC EDGAR API]
        YF[Yahoo Finance API]
        SCF[SCF 2022 Survey Data]
        BD[Bond ETF Data]
    end

    subgraph "Pipeline Layer"
        Pipe[sp500_pipeline]
        BondPipe[Bond Scoring Pipeline]
        SentPipe[Sentiment Pipeline]
    end

    subgraph "ML Models"
        FundML[Fundamental Model<br/>LightGBM Walk-Forward]
        TechML[Technical Model<br/>LightGBM Walk-Forward]
        RiskML[Risk Tolerance Model<br/>Random Forest/XGBoost]
        BondScorer[Rules-Based Bond Scorer]
        SentML[FinBERT Sentiment<br/>Optional / 0% Default]
    end

    subgraph "Composite Layer"
        Comp[Composite Scorer<br/>25% Fund + 75% Tech + 0% Sentiment]
        Port[Portfolio Builder<br/>PyPortfolioOpt / HRP + Sector Constraints]
        Sector[Sector Constraints<br/>Max 25% per sector<br/>Max 20% per stock]
    end

    subgraph "Monte Carlo Engine"
        MC[Three-Tier Monte Carlo<br/>Optimistic / Base / Conservative]
        Bayesian[Bayesian Shrinkage]
        BeatS&P[Beat S&P Comparison<br/>Conservative + Historical]
        Corr[Correlation from Backtest<br/>Floored at 0.3]
    end

    subgraph "Presentation"
        GUI[Streamlit Dashboard]
    end

    SEC --> Pipe
    YF --> Pipe
    YF --> SentPipe
    Pipe --> FundML
    Pipe --> TechML
    SCF --> RiskML
    BD --> BondPipe
    SentPipe --> SentML
    BondPipe --> BondScorer
    FundML --> Comp
    TechML --> Comp
    SentML --> Comp
    RiskML --> Comp
    BondScorer --> Port
    Comp --> Port
    Port --> Sector
    Sector --> MC
    MC --> GUI

    style Pipe fill:#1a1a2e,color:#fff
    style BondPipe fill:#1a1a2e,color:#fff
    style SentPipe fill:#1a1a2e,color:#fff
    style FundML fill:#16213e,color:#fff
    style TechML fill:#16213e,color:#fff
    style RiskML fill:#16213e,color:#fff
    style BondScorer fill:#16213e,color:#fff
    style SentML fill:#16213e,color:#fff
    style Comp fill:#0f3460,color:#fff
    style Port fill:#0f3460,color:#fff
    style Sector fill:#0f3460,color:#fff
    style MC fill:#7b2cbf,color:#fff
    style GUI fill:#e94560,color:#fff
```

---

## 📂 Project Structure

```text
.
├── sp500_pipeline/            # Point-in-time data ingestion & ETL from SEC EDGAR
├── sp500_ml/                  # Fundamental analysis ML model & stock risk scorer
├── sp500_technical/           # Technical analysis ML model
├── risk prediction/           # Investor risk tolerance model (SCF 2022)
├── bond_ml/                   # Rules-based bond scoring pipeline
├── sentiment/                 # Optional FinBERT news sentiment module
├── composite/                 # Portfolio construction, HRP/Max-Sharpe & backtesting
│   └── portfolio_enhanced.py  # Portfolio builder with sector constraints
├── gui/                       # Streamlit web interface
│   ├── components/            # UI components (charts, tables, metrics)
│   ├── core/                  # Business logic (portfolio, backtest, rebalance, MC)
│   └── styles/                # Custom CSS theming
├── output/                    # Fundamental model artifacts & metrics
├── output_technical/          # Technical model artifacts & metrics
├── output_bond_ml/            # Bond scores & pipeline metrics
├── output_composite/          # Portfolio outputs
└── daily_prices_all.csv       # Cached historical daily price data
```

---

## 🔄 How It Works

### 1. Data Pipeline (`sp500_pipeline`)

- Fetches S&P 500 constituent data and SEC EDGAR XBRL financial statements (Balance Sheet, Income Statement, Cash Flow) across Q1–Q4 (with Q4 derived from annual 10-K minus Q1–Q3).
- Aligns every filing to its point-in-time `available_date` (`filing_date`) before merging with daily prices to prevent look-ahead bias.
- Computes 50+ financial ratios and forward-looking 1-year and 3-year excess returns relative to SPY.

### 2. ML & Scoring Models

#### 2.1 Fundamental Model (`sp500_ml`)
- **Preprocessing:** Outlier clipping, point-in-time sector z-scoring, temporal lag features, and strict feature allow-listing (no price-derived valuation leaks).
- **Training:** LightGBM trained with purged walk-forward cross-validation (5 folds, 4-quarter embargo gap).
- **Stock Risk Scorer:** Computes 0–100 stock risk scores from leverage, liquidity, profitability, earnings volatility, and model uncertainty. Validated as strictly monotonic across risk quartiles (`Q1 std = 0.85` → `Q4 std = 1.52`).

#### 2.2 Technical Model (`sp500_technical`)
- Computes 24 vectorized price/volume indicators (RSI, MACD, Bollinger Bands, momentum windows, downside deviation, beta, ATR, relative volume) from `daily_prices_all.csv`.
- Trained with purged walk-forward LightGBM cross-validation.

#### 2.3 Risk Tolerance Model (`risk prediction`)
- Trained on the 2022 Survey of Consumer Finances (SCF) dataset (~30,000 households) using Random Forest / XGBoost.
- Maps demographic and financial inputs (Age, Education, Occupation, Income, Net Worth, Asset Mix) to a 0–100 Investor Risk Score.

#### 2.4 Bond Scoring System (`bond_ml`)
Uses a deterministic **rules-based** four-factor model (an exploratory LightGBM bond model was evaluated and overfit out of sample, so production scoring uses the rules-based engine):

| Factor | Weight | Description |
|--------|--------|-------------|
| **Duration Score** | 35% | Inverse of bond duration (shorter duration = higher score) |
| **Credit Score** | 25% | Credit quality tier (investment grade = higher) |
| **Momentum Score** | 25% | 6-month price momentum |
| **Yield Score** | 15% | Yield relative to duration |

```text
bond_score = 0.35 * duration_score + 0.25 * credit_score + 0.25 * momentum_score + 0.15 * yield_score
```

#### 2.5 Sentiment Analysis (`sentiment` — Optional)
- Supports Yahoo Finance headlines + local FinBERT (`ProsusAI/finbert`) scoring on a 0–100 scale.
- **Default weight is 0%** in the composite scorer (`25% Fundamental + 75% Technical + 0% Sentiment`) so historical backtests remain free of look-ahead news leakage.

---

### 3. Unified Portfolio Construction (`composite` & `gui`)

#### Dynamic Asset Allocation Glide Path

| Risk Score | Category | Stocks | Bonds | Cash |
|------------|----------|--------|-------|------|
| 0–20 | Ultra Conservative | 25% | 70% | 5% |
| 21–35 | Conservative | 45% | 50% | 5% |
| 36–50 | Moderate | 65% | 30% | 5% |
| 51–70 | Growth | 80% | 17% | 3% |
| 71–85 | Aggressive | 90% | 8% | 2% |
| 86–100 | Ultra Aggressive | 95% | 3% | 2% |

#### Diversification Constraints
- **Max Sector Weight:** 25% per sector
- **Max Stock Weight:** 20% per position
- **Optimization:** PyPortfolioOpt (Max Sharpe / HRP-tilted) with local `daily_prices_all.csv` covariance slicing and real share-price rebalancing (including full liquidation of dropped holdings).

---

### 4. Three-Tier Monte Carlo Simulations (`gui/core/monte_carlo.py`)

Uses monthly Geometric Brownian Motion (GBM) with Student's $t$ ($\text{df}=5$) fat-tailed shocks and empirical portfolio–SPY correlation floored at `0.30`.

| Tier | Formula | Description |
|------|---------|-------------|
| **Optimistic** | $\mu_{\text{opt}} = \mu_{\text{backtest}}$ | Full backtest return (historical ceiling) |
| **Base** | $\mu_{\text{base}} = \frac{n}{n+k}\mu_{\text{bt}} + \frac{k}{n+k}\mu_{\text{market}}$ | Bayesian shrinkage toward 10% market return ($k=36$ months) |
| **Conservative** | $\mu_{\text{cons}} = \min(\mu_{\text{base}},\ 0.75\,\mu_{\text{base}} + 0.25 \times 0.04)$ | 25% haircut from Base toward 4% risk-free rate (strictly $\le$ Base) |

**Stress Scenarios Included:** 2008 Financial Crisis (`-37%`), COVID-19 Crash (`-34%`), Dot-com Crash (`-49%`), and 2022 Inflation Crisis (`-19%`).

---

## 📈 Performance — Honest Post-Fix Numbers

The portfolio metrics below were regenerated **after** removing look-ahead bias (point-in-time `available_date` alignment, Q1–Q4 derivation, strict feature allow-listing, and 4-quarter purged walk-forward splits) and anchoring fundamental labels to quarter-end.

### 1. Model Signal Accuracy (2006–2026 Walk-Forward & 2022–2025 OOS Test)

| Model | Walk-Forward Val IC | Walk-Forward Test IC | Single-Train OOS Test IC (2022–2025) | OOS Test Raw $R^2$ | Status |
|-------|---------------------|----------------------|--------------------------------------|--------------------|--------|
| **Fundamental ML** | `0.0127 ± 0.0143` | `0.0107 ± 0.0070` | `-0.0140` (Mean Rank IC `-0.0153`) | `-0.2173` | Weak signal (see limitations) |
| **Technical ML** | `0.0588 ± 0.0416` | `-0.0070 ± 0.0243` | `+0.0575` (Mean Rank IC `+0.0851`) | `-0.4417` | Regime-dependent |
| **Stock Risk Scorer** | — | — | Quartile Monotonic: **True** (`Q1 std = 0.85` → `Q4 std = 1.52`) | — | **Validated** |
| **Bond ML (LGBM)** | `-0.0632` (Val) | — | Train IC `0.6274` (Overfit; replaced by rules-based scorer) | `-0.0356` | Rules-based used in prod |

### 2. Out-of-Sample Portfolio Backtest (2022–2026)

**Rolling 1-year total returns** — 15 fully matured 1-year windows, overlapping, equity + cash, gross of transaction costs:

| Profile | Avg 1Y Total Return | Std of 1Y Returns | Return / Vol (1Y) | % Positive 1Y |
|---------|--------------------|-------------------|-------------------|---------------|
| **Conservative** | `+9.80%` | `4.56%` | `2.15` | `93%` |
| **Moderate** | `+15.71%` | `9.40%` | `1.67` | `100%` |
| **Aggressive** | `+49.05%` | `24.62%` | `1.99` | `93%` |
| **S&P 500 (SPY)** | `+19.22%` | `9.67%` | `1.99` | `93%` |

**Quarterly rebalanced path** — non-overlapping quarters, net of 10 bps/side:

| Profile | CAGR | Vol | Sharpe | Max Drawdown |
|---------|------|-----|--------|--------------|
| **Conservative** | `+6.84%` | `6.66%` | `1.03` | `-4.75%` |
| **Moderate** | `+13.22%` | `7.89%` | `1.64` | `-5.54%` |
| **Aggressive** | `+31.41%` | `23.86%` | `1.29` | `-16.79%` |
| **S&P 500 (SPY)** | `+11.99%` | `15.47%` | `0.82` | `-20.25%` |

The backtest uses the `composite/portfolio.py` glide path: 55% / 70% / 90% equity, with the remainder held as cash at ~3%/yr. The bond sleeve in the production glide path above is not modeled in `run_backtest.py`, so non-equity is proxied by cash.

### ⚠️ Known Limitations & Honest Caveats
1. **ML Stock-Picking Alpha Is Currently Weak:** Walk-forward Test IC remains modest (`output/walk_forward_metrics.json`); a large share of realized performance still comes from **risk bucketing, diversification, and beta exposure** rather than ML stock selection.
2. **Missing YTD Cash Flows & Value Ratios:** SEC 10-Q cash flows are reported Year-to-Date (180d/270d), causing ~92.5% missingness in cash-flow features under the 120-day quarterly duration filter. Adding YTD differencing and leak-free point-in-time Value ratios (`earnings_yield`, `book_to_market`, `fcf_yield`) is the primary roadmap item to improve Fundamental IC.
3. **Backtest Realism:** The rolling 1-year table is **gross** of costs; the quarterly rebalanced table is **net of 10 bps/side**. Both use current S&P 500 constituents, so survivorship bias still applies. The 20-quarter window only contributes 15 fully matured 1-year observations (2022Q1–2025Q3); newer quarters are excluded until their window matures.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10–3.12
- `.env` in the repository root:
  ```env
  SEC_USER_AGENT="SP500Pipeline your_email@example.com"
  FRED_API_KEY="your_fred_api_key"
  ```
- `gui/.env` for MongoDB portfolio persistence:
  ```env
  MONGO_URI="your_mongodb_connection_string"
  ```

### Installation

```bash
git clone <repository-url>
cd Predictive_Asset_Allocation_System
pip install -r requirements.txt
pip install -r gui/requirements.txt
```

### Running the Full Pipeline

```bash
# 1. Build point-in-time Q1-Q4 fundamental dataset
python run_pipeline.py

# 2. Train purged walk-forward fundamental model
python run_ml.py --walk-forward

# 3. Train purged walk-forward technical model
python run_technical.py --walk-forward

# 4. Generate rules-based bond scores
python run_bond_ml.py

# 5. Build composite scores & portfolios
python run_composite.py

# 6. Run out-of-sample backtest (2022-2026)
python run_backtest.py

# 7. Launch Streamlit dashboard
streamlit run gui/app.py
```

---

## ⚠️ Disclaimer

This software is for educational and research purposes only. It does not constitute financial advice. Always consult with a certified financial advisor before making investment decisions.

---

## 🛠️ Technology Stack

- **Data Processing:** `pandas`, `numpy`, `pyarrow`
- **ML Models:** `lightgbm`, `xgboost`, `scikit-learn`
- **Optimization:** `PyPortfolioOpt`, `scipy`
- **Visualization & UI:** `streamlit`, `plotly`
- **Data Sources:** SEC EDGAR API, Yahoo Finance (`yfinance`), FRED, SCF 2022