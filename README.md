# 📊 Predictive Asset Allocation System (PAAS)

[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Tests: 11 Passed](https://img.shields.io/badge/pytest-11%20invariants%20passing-brightgreen.svg)](#testing--cicd)
[![ML: LightGBM](https://img.shields.io/badge/ML-LightGBM%20Walk--Forward-orange.svg)](#2-purged-walk-forward-ml-ensembles-sp500_ml--sp500_technical)
[![UI: Streamlit](https://img.shields.io/badge/UI-Streamlit%20Dashboard-ff4b4b.svg)](#streamlit-web-dashboard-gui)

An end-to-end quantitative investment research, backtesting, and portfolio construction platform for the S&P 500 universe. PAAS orchestrates point-in-time SEC EDGAR financial ingestion, purged walk-forward LightGBM ensembles, macro regime tilting, Hierarchical Risk Parity (HRP)-tilted risk-bucketed portfolio optimization, SHAP explainability, rules-based bond scoring, and empirically calibrated Monte Carlo scenario analysis.

---

## 📑 Table of Contents

1. [System Architecture](#-system-architecture)
2. [End-to-End Data & Validation Flow](#-end-to-end-data--validation-flow)
3. [Portfolio Construction & Risk-Matching Flow](#-portfolio-construction--risk-matching-flow)
4. [Project Structure](#-project-structure)
5. [Core Methodology & Engineering](#-core-methodology--engineering)
6. [Out-of-Sample Performance (2022–2026)](#-out-of-sample-performance-20222026)
7. [CLI Reference](#-cli-reference)
8. [Streamlit Web Dashboard (`gui/`)](#-streamlit-web-dashboard-gui)
9. [Testing & CI/CD](#-testing--cicd)
10. [Getting Started](#-getting-started)
11. [Technology Stack & Disclaimer](#-technology-stack--disclaimer)

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph "Data Sources"
        SEC[SEC EDGAR XBRL API]
        YF[Yahoo Finance OHLCV]
        SCF[SCF 2022 Survey Data]
        BD[Bond ETF Data]
    end

    subgraph "Data & Shared I/O Layer"
        Pipe[sp500_pipeline<br/>Point-in-Time Q1–Q4 ETL]
        Loaders[composite/loaders.py<br/>Shared Unpickler & Price Loader]
        BondPipe[bond_ml<br/>Bond Scoring Pipeline]
        SentPipe[sentiment<br/>Optional FinBERT]
    end

    subgraph "ML & Scoring Layer"
        FundML[Fundamental Ensemble<br/>Purged Walk-Forward LightGBM]
        TechML[Technical Ensemble<br/>Purged Walk-Forward LightGBM]
        RiskML[Investor Risk Model<br/>SCF 2022 RF / XGBoost]
        StockRisk[Empirical Stock Risk Scorer<br/>5 Risk Buckets]
        BondScorer[Rules-Based Bond Scorer]
    end

    subgraph "Portfolio & Regime Engine"
        Regime[Macro Regime Detector<br/>SPY/200-SMA · 63d Vol · Drawdown]
        Comp[Composite Scorer<br/>50% Fund + 50% Tech · Regime-Tilted]
        Port[HRP-Tilted Portfolio Builder<br/>Sector ≤ 25% · Stock ≤ 20% · Cash Sleeve]
        Explain[SHAP Explainability<br/>Per-Stock Feature Drivers]
    end

    subgraph "Analytics, Validation & UI"
        BT[Out-of-Sample Backtester<br/>Quarterly Net + Factor Attribution]
        MC[Illustrative Scenario Engine<br/>Calibrated Student-t · Bayesian Shrinkage]
        Tests[Pytest Suite + CI/CD<br/>11 Core Invariants · Rank IC Gate]
        GUI[Streamlit Terminal Dashboard<br/>Auth + MongoDB Persistence]
    end

    SEC --> Pipe
    YF --> Pipe
    YF --> Loaders
    YF --> SentPipe
    BD --> BondPipe
    SCF --> RiskML

    Pipe --> FundML
    Loaders --> TechML
    Loaders --> StockRisk
    Loaders --> Regime
    Loaders --> RiskML
    BondPipe --> BondScorer

    FundML --> Comp
    TechML --> Comp
    SentPipe -.->|0% backtest / 10% live| Comp
    Regime --> Comp
    Regime --> Port

    Comp --> Port
    StockRisk --> Port
    RiskML --> Port
    BondScorer --> Port

    Port --> Explain
    Port --> BT
    BT --> MC
    Explain --> GUI
    MC --> GUI
    BT --> GUI
    Tests -.->|Validates| BT
    Tests -.->|Validates| Port

    style Pipe fill:#1a1a2e,color:#fff
    style Loaders fill:#1a1a2e,color:#fff
    style BondPipe fill:#1a1a2e,color:#fff
    style SentPipe fill:#1a1a2e,color:#fff
    style FundML fill:#16213e,color:#fff
    style TechML fill:#16213e,color:#fff
    style RiskML fill:#16213e,color:#fff
    style StockRisk fill:#16213e,color:#fff
    style BondScorer fill:#16213e,color:#fff
    style Regime fill:#0f3460,color:#fff
    style Comp fill:#0f3460,color:#fff
    style Port fill:#0f3460,color:#fff
    style Explain fill:#0f3460,color:#fff
    style BT fill:#533483,color:#fff
    style MC fill:#7b2cbf,color:#fff
    style Tests fill:#2b9348,color:#fff
    style GUI fill:#e94560,color:#fff
```

---

## 🔁 End-to-End Data & Validation Flow

```mermaid
flowchart LR
    A[Raw SEC Filings + Daily Prices] --> B[Point-in-Time Alignment<br/>available_date <= as_of]
    B --> C[Purged Walk-Forward CV<br/>label_end_date < val_start<br/>+ True Quarter Gap]
    C --> D[Walk-Forward Ensembles<br/>Fundamental + Technical]
    D --> E[Quarterly OOS Backtest<br/>2022–2026 · 10 bps/side]
    E --> F[Mark-to-Market Metrics<br/>CAGR · Sharpe · Sortino · MaxDD]
    E --> G[Factor Attribution<br/>OLS Alpha · t-stat · Market Beta]
    E --> H[Calibrated Monte Carlo<br/>Empirical Kurtosis -> Student-t df]
```

---

## 🎯 Portfolio Construction & Risk-Matching Flow

```mermaid
flowchart TD
    Inv[Investor Demographics & Financials] --> RiskModel[SCF Risk Tolerance Model]
    RiskModel --> Score[Investor Risk Score: 0–100]
    Score --> Glide[Dynamic Glide Path<br/>Equity / Bond / Cash Targets]
    Score --> Buckets[Target Stock Risk Buckets<br/>Buckets 1–5]

    CompScore[Composite Alpha Scores<br/>Fund + Tech + Optional Regime Tilt] --> Filter[Filter Universe by Assigned Risk Buckets]
    Buckets --> Filter
    Filter --> TopN[Select Top-N Candidates]
    TopN --> HRP[HRP-Tilted Weighting<br/>Historical Covariance Slice]
    HRP --> Caps[Enforce Diversification Caps<br/>Max 25% Sector · Max 20% Single Stock]
    Glide --> Assemble[Assemble Final Portfolio<br/>Equities + Rules-Based Bonds + Cash Sleeve]
    Caps --> Assemble
    Assemble --> Outputs[Rebalance Orders · SHAP Drivers · OOS Backtest · Monte Carlo]
```

---

## 📂 Project Structure

```text
.
├── sp500_pipeline/                # Point-in-time data ingestion & ETL from SEC EDGAR
├── sp500_ml/                      # Fundamental LightGBM ensemble, purged splitter & stock risk
│   ├── splitting.py               # Exact label-end-date purging & true quarter-gap walk-forward CV
│   ├── ensemble.py                # WalkForwardEnsemble with fold-local imputation
│   └── model_lgbm.py              # LightGBM wrapper & feature importance
├── sp500_technical/               # Technical feature engineering & walk-forward LightGBM
├── risk prediction/               # Investor risk tolerance model trained on SCF 2022
├── bond_ml/                       # Deterministic rules-based bond ETF scoring pipeline
├── sentiment/                     # Optional FinBERT news sentiment module (0% backtest / 10% live)
├── composite/                     # Core portfolio construction & shared infrastructure
│   ├── loaders.py                 # Centralized risk-model unpickler & daily price panel loader
│   ├── scorer.py                  # Composite Fundamental/Technical/Sentiment scorer
│   ├── stock_risk.py              # Empirical 5-bucket stock risk scorer
│   ├── regime.py                  # Point-in-time macro regime detector (Risk-On/Neutral/Off)
│   ├── explain.py                 # Per-stock SHAP feature driver explanations
│   ├── portfolio.py               # Baseline risk-bucketed portfolio builder
│   └── portfolio_enhanced.py      # HRP-tilted portfolio builder with sector/stock caps
├── gui/                           # Multi-page Streamlit terminal dashboard
│   ├── app.py                     # Landing & authentication router
│   ├── pages/                     # 1_Sign_In, 2_Sign_Up, 3_Create_Portfolio, 4_My_Portfolios
│   ├── components/                # Plotly charts, metrics cards, holdings tables
│   ├── core/                      # portfolio, backtest, rebalance, data_loader, monte_carlo
│   └── styles/                    # Custom terminal CSS theme
├── tests/                         # Pytest suite (11 deterministic invariants)
│   ├── test_backtest_returns.py
│   ├── test_point_in_time_backtest.py
│   ├── test_portfolio_invariants.py
│   ├── test_rebalance.py
│   └── test_target_labels.py
├── .github/workflows/             # Automated quarterly retraining & CI pipelines
├── run_pipeline.py                # SEC EDGAR + Yahoo Finance point-in-time ETL entry point
├── run_ml.py                      # Fundamental model training & walk-forward CV
├── run_technical.py               # Technical feature generation & walk-forward CV
├── run_bond_ml.py                 # Rules-based bond scoring entry point
├── run_composite.py               # CLI portfolio generator (--profile, --compare, --backtest)
├── run_backtest.py                # Out-of-sample quarterly backtester & factor attribution
├── output/                        # Fundamental model artifacts & preprocessed data
├── output_technical/              # Technical model artifacts & preprocessed features
├── output_bond_ml/                # Bond scores & pipeline metrics
├── output_composite/              # Generated portfolio JSONs & risk score CSVs
└── daily_prices_all.csv           # Cached historical daily OHLCV panel (~2.3M rows)
```

---

## 🔄 Core Methodology & Engineering

### 1. Point-in-Time Data Pipeline (`sp500_pipeline`)
- **SEC EDGAR XBRL Ingestion:** Extracts Balance Sheet, Income Statement, and Cash Flow statements across Q1–Q4 (deriving Q4 from annual 10-K filings minus Q1–Q3).
- **Zero Filing-Date Leakage:** Aligns every financial statement to its public `available_date` (`filing_date`) rather than fiscal `quarter_end`, ensuring backtests never consume financials before they were publicly filed.
- **Feature & Label Generation:** Computes 50+ fundamental ratios and forward 1-year excess returns relative to SPY.

### 2. Purged Walk-Forward ML Ensembles (`sp500_ml` & `sp500_technical`)
- **Exact Label-End Purging & True Quarter Gap (`sp500_ml/splitting.py`):**
  - Reserves `obs_date >= 2022-01-01` as a single untouched final holdout.
  - Purges development rows whose `label_end_date >= holdout_start_dt`.
  - Splits post-warmup development quarters into strictly disjoint validation folds. Every fold's training set enforces both exact label-end purging (`label_end_date < val_start_dt`) and a true quarter-level separation (`dev_period <= val_start_period - gap`).
  - Fits winsorization bounds (1st/99th percentiles) and imputation medians strictly on `X_train` inside each fold.
- **Fundamental Ensemble (`sp500_ml`):** `WalkForwardEnsemble` averaging predictions across all purged folds, using strict feature allow-listing and point-in-time sector z-scoring.
- **Technical Ensemble (`sp500_technical`):** 24 vectorized price/volume indicators (RSI, Bollinger Bands, multi-horizon momentum, downside deviation, beta, ATR, relative volume) trained under the same purged walk-forward protocol.

### 3. Shared Loading Infrastructure (`composite/loaders.py`)
- **Custom Unpickler (`_RiskModelUnpickler`):** Resolves legacy `__main__` pickle stubs (`PCABasedRiskScorer`, `EmpiricalCorrelationScorer`) in a single shared module, eliminating duplicated stub classes across CLI entry points and Streamlit pages.
- **Centralized Price Panel Loader (`load_daily_prices_panel`):** Loads `daily_prices_all.csv` and cleanly separates equity OHLCV from the `SPY` benchmark.
- **Zero Redundant Loop I/O:** `run_backtest.py` loads `technical_features.csv` once before the quarterly loop and slices point-in-time per quarter, eliminating ~600 MB of redundant CSV parsing per run.

### 4. Investor Risk Profiling & Empirical Stock Risk (`risk prediction` & `composite/stock_risk.py`)
- **Investor Risk Model:** Trained on the 2022 Survey of Consumer Finances (SCF, 22,975 records) using Random Forest / XGBoost to map demographic and financial inputs to a 0–100 Investor Risk Score.
- **Empirical Stock Risk Scorer:** Scores every S&P 500 stock (0–100) from realized volatility, market beta, maximum drawdown, and fundamental risk, assigning stocks into 5 risk buckets used for risk matching.

### 5. Macro Regime Tilting, HRP-Tilted Optimization & Explainability (`composite/`)
- **Macro Regime Detector (`composite/regime.py`):** Evaluates SPY vs. 200-day SMA, 63-day realized volatility, and 126-day drawdown to classify `Risk-On`, `Neutral`, and `Risk-Off` regimes, dynamically tilting Fundamental/Technical weights and scaling defensive cash exposure.
- **HRP-Tilted Portfolio Builder (`composite/portfolio_enhanced.py`):** Combines Hierarchical Risk Parity (HRP) covariance clustering with composite score tilting while enforcing hard diversification limits (**max 25% per sector**, **max 20% per stock**).
- **SHAP Explainability (`composite/explain.py`):** Computes per-stock Fundamental and Technical SHAP feature contributions so users can inspect *why* each holding was selected.
- **Rules-Based Bond Scoring (`bond_ml`):** Deterministic 4-factor engine (`35% Duration + 25% Credit + 25% Momentum + 15% Yield`), replacing an overfit exploratory LightGBM bond model.
- **Optional News Sentiment (`sentiment`):** FinBERT (`ProsusAI/finbert`) integration uses **0% weight in historical backtests** so they remain free of look-ahead news bias; the live GUI applies **10%** when real-time sentiment is available.

#### Dynamic Asset Allocation Glide Path

| Risk Score | Category | Stocks | Bonds | Cash |
| :--- | :--- | :---: | :---: | :---: |
| 0–20 | Ultra Conservative | 25% | 70% | 5% |
| 21–35 | Conservative | 45% | 50% | 5% |
| 36–50 | Moderate | 65% | 30% | 5% |
| 51–70 | Growth | 80% | 17% | 3% |
| 71–85 | Aggressive | 90% | 8% | 2% |
| 86–100 | Ultra Aggressive | 95% | 3% | 2% |

### 6. Empirically Calibrated Monte Carlo Engine (`gui/core/monte_carlo.py`)
- **Calibrated Fat Tails:** Student-$t$ degrees of freedom ($\nu$) are calibrated directly from realized portfolio excess kurtosis:
  $$\nu = \text{clip}\left(4 + \frac{6}{\kappa_{\text{excess}}},\ 4.5,\ 30.0\right)$$
- **Mature Window Gate:** Scenario ranges require at least 1 full year (`n_periods >= 252` trading days) of cash- and cost-adjusted backtest history, using realized SPY volatility and empirical portfolio–SPY correlation (floored at `0.30`).
- **Three-Tier Bayesian Shrinkage:**

| Tier | Formula | Description |
| :--- | :--- | :--- |
| **Optimistic** | $\mu_{\text{opt}} = \mu_{\text{backtest}}$ | Full backtest return (historical ceiling) |
| **Base** | $\mu_{\text{base}} = \frac{n}{n+k}\mu_{\text{bt}} + \frac{k}{n+k}\mu_{\text{market}}$ | Bayesian shrinkage toward 10% market return ($k=36$ months) |
| **Conservative** | $\mu_{\text{cons}} = \min(\mu_{\text{base}},\ 0.75\,\mu_{\text{base}} + 0.25 \times 0.04)$ | 25% haircut from Base toward 4% risk-free rate (default) |

- **Historical Stress Scenarios:** 2008 Financial Crisis (`-37%`), COVID-19 Crash (`-34%`), Dot-com Crash (`-49%`), and 2022 Inflation Drawdown (`-19%`).

---

## 📈 Out-of-Sample Performance (2022–2026)

All metrics below are generated strictly out-of-sample (`2022-03-31` to `2026-09-30`) using purged walk-forward ensembles, point-in-time `available_date` alignment, HRP-tilted weighting, and the non-equity sleeve (`55% / 35% / 10%` combined bonds + cash for Conservative / Moderate / Aggressive) proxied at a 4%/yr T-bill rate rather than historical bond ETF returns.

### 1. Institutional Mark-to-Market Summary (Non-Overlapping Quarterly, Net of 10 bps/side)

| Profile | Net CAGR | Ann. Vol | Sharpe | Sortino | Max Drawdown | Calmar | Avg. Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conservative** | `+8.19%` | `6.71%` | `0.62` | **`1.00`** | **`-3.74%`** | **`2.19`** | `23.2%` |
| **Moderate** | `+10.67%` | `9.41%` | `0.71` | **`0.88`** | **`-7.04%`** | **`1.51`** | `33.3%` |
| **Aggressive** | **`+22.73%`** | `25.15%` | **`0.79`** | **`0.86`** | **`-14.78%`** | **`1.54`** | `46.2%` |
| **S&P 500 (SPY)** | `+13.86%` | `15.45%` | `0.67` | `0.58` | `-20.25%` | `0.68` | `0.0%` |

### 2. Factor Attribution Summary (Quarterly Net Returns)

| Profile | Ann. Alpha | $t$-stat | $R^2$ | Market Beta (`Mkt-RF`) |
| :--- | :---: | :---: | :---: | :---: |
| **Conservative** | `+5.14%` | `1.61` | `0.25` | `+0.22` |
| **Moderate** | `+4.88%` | `1.28` | `0.45` | `+0.41` |
| **Aggressive** | `+5.70%` | `0.66` | `0.61` | `+1.27` |

### 3. Rolling 1-Year Total Returns (15 Matured Overlapping Windows, Gross of Costs)

| Profile | Matured Windows | Avg. 1Y Total Return | Std of 1Y Returns | Return / Vol (1Y) | % Positive 1Y |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Conservative** | 15 | `+9.86%` | `5.65%` | `1.75` | `93%` |
| **Moderate** | 15 | `+14.78%` | `9.75%` | `1.52` | `93%` |
| **Aggressive** | 15 | `+41.21%` | `17.91%` | `2.30` | `100%` |
| **S&P 500 (SPY)** | 15 | `+19.22%` | `9.67%` | `1.99` | `93%` |

### ⚠️ Known Limitations & Honest Caveats
1. **Survivorship Bias:** Backtests use current S&P 500 constituents; historically delisted constituents are not yet modeled.
2. **Non-Equity Proxy in Backtest:** `run_backtest.py` proxies the combined bond + cash sleeve with a 4% annualized T-bill/cash rate rather than historical bond ETF total returns.
3. **Illustrative Projections:** Monte Carlo outputs are scenario ranges conditioned on realized return/volatility/kurtosis estimates, not predictive probabilities.
4. **Risk-Bucket Validation:** Current out-of-sample diagnostics show near-zero correlation with forward returns (`0.0006`) and volatility (`0.0158`) and non-monotonic quartiles; the 5 buckets are used for risk matching and diversification, not as a validated return signal.

---

## 💻 CLI Reference

| Command | Description |
| :--- | :--- |
| `python run_pipeline.py` | Fetch SEC EDGAR XBRL filings and Yahoo Finance prices; build point-in-time Q1–Q4 dataset. |
| `python run_ml.py --walk-forward` | Train purged walk-forward LightGBM fundamental ensemble (`output/model_1y_ensemble.pkl`). |
| `python run_technical.py --walk-forward` | Compute 24 technical indicators and train purged walk-forward technical ensemble. |
| `python run_bond_ml.py` | Generate deterministic rules-based bond ETF scores (`output_bond_ml/`). |
| `python run_composite.py --profile moderate --capital 100000` | Generate a risk-matched portfolio for a named investor profile. |
| `python run_composite.py --risk-score 42 --capital 50000` | Generate a portfolio for a custom 0–100 risk score. |
| `python run_composite.py --compare` | Compare Conservative, Moderate, and Aggressive portfolios side by side. |
| `python run_composite.py --backtest` | Delegate directly to `run_backtest.py` for the full 2022–2026 out-of-sample backtest. |
| `python run_backtest.py --cost-bps 10 --use-regime` | Run out-of-sample backtest with custom transaction costs and macro regime tilting. |
| `python run_backtest.py --ablation-constant` | Run constant-score ablation (`0.5`) to isolate risk-bucketing & HRP optimizer contribution. |

---

## 🖥️ Streamlit Web Dashboard (`gui/`)

Launch the interactive terminal-styled dashboard with `streamlit run gui/app.py`:

- **Authentication & Persistence (`1_Sign_In.py`, `2_Sign_Up.py`, `4_My_Portfolios.py`):** User accounts and saved portfolio snapshots backed by MongoDB (`gui/.env`).
- **Portfolio Builder (`3_Create_Portfolio.py`):**
  - Interactive SCF-compatible risk tolerance questionnaire predicting a live 0–100 score.
  - Real-time HRP-tilted equity + bond + cash allocation with sector and single-stock caps.
  - **Real Historical Backtest Tab:** Cash- and cost-adjusted equity + bond + cash backtest aligned to a common end date vs. SPY.
  - **SHAP Explainability Panel:** Per-stock top Fundamental and Technical feature drivers.
  - **Rebalancing Engine:** Computes exact share-level buy/sell orders (including full liquidation of dropped positions) using real share prices.
  - **Illustrative Scenario Ranges:** Empirically calibrated Student-$t$ Monte Carlo projections and historical crash stress tests.

---

## 🧪 Testing & CI/CD

### Pytest Invariant Suite (`tests/`)
The repository maintains **11 deterministic `pytest` invariants** replacing legacy assertion-free scripts:

| Test Module | Invariants Verified |
| :--- | :--- |
| `tests/test_backtest_returns.py` | Total return blending (equity + cash sleeve), 1-year maturity tolerance, and edge cases. |
| `tests/test_point_in_time_backtest.py` | Point-in-time `available_date` filtering ensuring zero future SEC filing leakage. |
| `tests/test_portfolio_invariants.py` | Weight normalization, 25% sector caps, and 20% single-stock concentration limits. |
| `tests/test_rebalance.py` | Real share-price trade sizing and full liquidation of dropped holdings. |
| `tests/test_target_labels.py` | Forward excess return label alignment and integrity. |

```bash
pytest -v
```

### Automated Quarterly Retraining (`.github/workflows/`)
- Secret-gated data fetching and quarterly expanding-window retraining.
- Enforces **Rank IC quality gates** before publishing updated model artifacts via GitHub Actions Artifacts / Releases.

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

### Quickstart

```bash
# 1. Run test suite to verify environment
pytest -v

# 2. Generate a Moderate portfolio ($100k)
python run_composite.py --profile moderate --capital 100000

# 3. Run the 2022–2026 out-of-sample backtest
python run_backtest.py

# 4. Launch the Streamlit dashboard
streamlit run gui/app.py
```

---

## 🛠️ Technology Stack & Disclaimer

- **Data & Numerics:** `pandas`, `numpy`, `scipy`, `pyarrow`
- **Machine Learning & Explainability:** `lightgbm`, `xgboost`, `scikit-learn`, `shap`
- **Portfolio Optimization:** `PyPortfolioOpt`, HRP-tilted allocation
- **Testing & Automation:** `pytest`, GitHub Actions
- **Visualization & UI:** `streamlit`, `plotly`, MongoDB
- **Data Sources:** SEC EDGAR API, Yahoo Finance (`yfinance`), FRED, SCF 2022

> **Disclaimer:** This software is for educational and research purposes only. It does not constitute financial advice. Always consult with a certified financial advisor before making investment decisions.