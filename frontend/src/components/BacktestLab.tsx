import { useEffect, useRef, useState } from "react";
import { Loader2, TrendingUp, TrendingDown, AlertCircle } from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { apiFetch } from "../lib/api";
import { useChartTheme } from "../context/ThemeContext";
export interface BacktestResult {
  annual_return: number;
  annual_volatility: number;
  sharpe_ratio: number;
  alpha: number;
  beta: number;
  max_drawdown: number;
  spy_annual_return: number;
  spy_annual_volatility: number;
  spy_sharpe: number;
  spy_max_drawdown: number;
  beat_spy: boolean;
  outperformance: number;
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
  n_rebalances?: number;
  benchmark_label?: string;
  benchmark_annual_return?: number;
  benchmark_annual_volatility?: number;
  benchmark_sharpe?: number;
  benchmark_max_drawdown?: number;
  beat_benchmark?: boolean;
  benchmark_outperformance?: number;
  start_date: string;
  end_date: string;
  n_periods: number;
  cash_weight: number;
  dynamic_regime_applied?: boolean;
  regime_risk_off_pct?: number;
  series: {
    dates: string[];
    portfolio: number[];
    spy: number[];
    benchmark?: number[];
    portfolio_drawdown: number[];
    spy_drawdown: number[];
    benchmark_drawdown?: number[];
  };
}

export function BacktestLab({
  portfolio,
  useRegime,
  cachedResult,
  onComplete,
  riskScore,
  capital,
}: {
  portfolio: Record<string, unknown>;
  useRegime: boolean;
  cachedResult: BacktestResult | null;
  onComplete: (res: BacktestResult) => void;
  riskScore: number;
  capital: number;
}) {
  const [status, setStatus] = useState<"idle" | "running" | "done" | "error">(
    cachedResult ? "done" : "running"
  );
  const [mode, setMode] = useState<"pit" | "static">(
    cachedResult?.mode === "static" ? "static" : "pit"
  );
  const [error, setError] = useState<string | null>(null);
  const ct = useChartTheme();
  const modelEquity = Math.round(
    Number((portfolio as { equity_weight?: number }).equity_weight ?? 50)
  );
  const [equityTarget, setEquityTarget] = useState<number>(
    cachedResult?.equity_target ?? modelEquity
  );
  const didMount = useRef(false);
  const hadCached = useRef(Boolean(cachedResult));

  useEffect(() => {
    setEquityTarget(cachedResult?.equity_target ?? modelEquity);
  }, [portfolio, cachedResult?.equity_target, modelEquity]);

  useEffect(() => {
    if (!didMount.current) {
      didMount.current = true;
      if (hadCached.current) {
        setStatus("done");
        return;
      }
    }

    let cancelled = false;
    setStatus("running");
    setError(null);

    const timer = setTimeout(() => {
      async function run() {
        try {
          const body =
            mode === "pit"
              ? {
                  risk_score: riskScore,
                  capital,
                  start_date: "2024-01-01",
                  use_regime: useRegime,
                  equity_target: equityTarget === modelEquity ? null : equityTarget,
                }
              : {
                  portfolio,
                  start_date: "2024-01-01",
                  use_dynamic_regime: useRegime,
                  equity_target: equityTarget === modelEquity ? null : equityTarget,
                };
          const start = await apiFetch<{ job_id: string }>(
            mode === "pit"
              ? "/api/analytics/backtest/pit"
              : "/api/analytics/backtest",
            { method: "POST", body: JSON.stringify(body) }
          );

          while (!cancelled) {
            const poll = await apiFetch<{
              status: string;
              result?: BacktestResult;
              error?: string;
            }>(`/api/analytics/jobs/${start.job_id}`);

            if (poll.status === "completed" && poll.result) {
              if (!cancelled) {
                onComplete(poll.result);
                setStatus("done");
              }
              return;
            }
            if (poll.status === "failed") {
              throw new Error(poll.error || "Backtest job failed");
            }
            await new Promise((r) => setTimeout(r, 700));
          }
        } catch (err) {
          if (!cancelled) {
            setError(err instanceof Error ? err.message : "Backtest failed");
            setStatus("error");
          }
        }
      }

      run();
    }, 600);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [portfolio, useRegime, equityTarget, modelEquity, onComplete, mode, riskScore, capital]);

  if (status === "running") {
    return (
      <div className="panel p-14 flex flex-col items-center justify-center gap-3 text-slate-400">
        <Loader2 className="w-6 h-6 animate-spin text-blue-500" />
        <div className="text-sm font-medium text-slate-200">
          {mode === "pit"
            ? "Running Point-in-Time Backtest..."
            : "Running Historical Backtest..."}
        </div>
        <div className="text-xs text-slate-500">
          {mode === "pit"
            ? "Rebuilding holdings at each quarter-end (about 30–60 seconds), then compounding segment returns."
            : "Aligning equity, bond ETF, cash sleeve, Matched Policy Benchmark, and S&P 500 returns."}
        </div>
      </div>
    );
  }

  if (status === "error" || !cachedResult) {
    return (
      <div className="panel p-6 flex flex-wrap items-center gap-3 text-xs text-rose-300">
        <AlertCircle className="w-4 h-4 shrink-0" />
        <span>{error || "Backtest data unavailable."}</span>
        {mode === "pit" && (
          <button
            onClick={() => setMode("static")}
            className="text-[11px] text-blue-300 hover:text-blue-200 cursor-pointer"
          >
            Try today&apos;s holdings instead
          </button>
        )}
      </div>
    );
  }

  const bt = cachedResult;
  const hasBm =
    bt.benchmark_annual_return !== undefined &&
    Array.isArray(bt.series.benchmark) &&
    bt.series.benchmark.length === bt.series.dates.length;

  const bmLabel = bt.benchmark_label || "Matched Benchmark";
  const bmRet = bt.benchmark_annual_return ?? bt.spy_annual_return;
  const bmVol = bt.benchmark_annual_volatility ?? bt.spy_annual_volatility;
  const bmSharpe = bt.benchmark_sharpe ?? bt.spy_sharpe;
  const bmMaxDD = bt.benchmark_max_drawdown ?? bt.spy_max_drawdown;
  const bmSpread = bt.benchmark_outperformance ?? bt.outperformance;

  const totalGap = bt.annual_return - bt.spy_annual_return;
  const policyGap = hasBm ? bmRet - bt.spy_annual_return : 0;
  const selectionGap = hasBm ? bt.annual_return - bmRet : 0;
  const hasAttribution =
    bt.equity_sleeve_weight !== undefined &&
    bt.equity_sleeve_return !== undefined &&
    bt.cash_sleeve_return !== undefined;

  const fmtGap = (v: number) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}% / yr`;
  const fmtSleeve = (v: number) => `${(v * 100).toFixed(1)}%`;

  const chartData = bt.series.dates.map((date, i) => ({
    date,
    portfolio: Number(((bt.series.portfolio[i] - 1) * 100).toFixed(2)),
    benchmark: hasBm ? Number(((bt.series.benchmark![i] - 1) * 100).toFixed(2)) : undefined,
    spy: Number(((bt.series.spy[i] - 1) * 100).toFixed(2)),
    portDD: Number((bt.series.portfolio_drawdown[i] * 100).toFixed(2)),
    spyDD: Number((bt.series.spy_drawdown[i] * 100).toFixed(2)),
  }));

  const comparisonRows = [
    {
      label: "Annualized Return (Net)",
      port: `${(bt.annual_return * 100).toFixed(1)}%`,
      bm: `${(bmRet * 100).toFixed(1)}%`,
      spy: `${(bt.spy_annual_return * 100).toFixed(1)}%`,
      diff: `${bmSpread >= 0 ? "+" : ""}${(bmSpread * 100).toFixed(1)}%`,
      good: bmSpread >= 0,
    },
    {
      label: "Annualized Volatility",
      port: `${(bt.annual_volatility * 100).toFixed(1)}%`,
      bm: `${(bmVol * 100).toFixed(1)}%`,
      spy: `${(bt.spy_annual_volatility * 100).toFixed(1)}%`,
      diff: `${bt.annual_volatility - bmVol >= 0 ? "+" : ""}${((bt.annual_volatility - bmVol) * 100).toFixed(1)}%`,
      good: bt.annual_volatility <= bmVol,
    },
    {
      label: "Sharpe Ratio",
      port: bt.sharpe_ratio.toFixed(2),
      bm: bmSharpe.toFixed(2),
      spy: bt.spy_sharpe.toFixed(2),
      diff: `${bt.sharpe_ratio - bmSharpe >= 0 ? "+" : ""}${(bt.sharpe_ratio - bmSharpe).toFixed(2)}`,
      good: bt.sharpe_ratio >= bmSharpe,
    },
    {
      label: "Max Drawdown",
      port: `${(bt.max_drawdown * 100).toFixed(1)}%`,
      bm: `${(bmMaxDD * 100).toFixed(1)}%`,
      spy: `${(bt.spy_max_drawdown * 100).toFixed(1)}%`,
      diff: `${bt.max_drawdown - bmMaxDD >= 0 ? "+" : ""}${((bt.max_drawdown - bmMaxDD) * 100).toFixed(1)}%`,
      good: bt.max_drawdown >= bmMaxDD,
    },
    {
      label: "Alpha (CAPM)",
      port: `${bt.alpha >= 0 ? "+" : ""}${(bt.alpha * 100).toFixed(2)}%`,
      bm: "0.00%",
      spy: "0.00%",
      diff: `${bt.alpha >= 0 ? "+" : ""}${(bt.alpha * 100).toFixed(2)}%`,
      good: bt.alpha >= 0,
    },
    {
      label: "Beta vs S&P 500",
      port: bt.beta.toFixed(2),
      bm: "—",
      spy: "1.00",
      diff: `${bt.beta - 1 >= 0 ? "+" : ""}${(bt.beta - 1).toFixed(2)}`,
      good: bt.beta <= 1,
    },
  ];

  // Primary headline verdict graded against the Matched Policy Benchmark
  let verdictNode;
  if (hasBm && bt.beat_benchmark) {
    verdictNode = (
      <span className="px-2.5 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/25 text-emerald-400 text-xs font-medium flex items-center gap-1.5">
        <TrendingUp className="w-3.5 h-3.5" />
        Beats Matched {bmLabel} by +{(bmSpread * 100).toFixed(1)}% / yr
      </span>
    );
  } else if (hasBm) {
    verdictNode = (
      <span className="px-2.5 py-1 rounded-full bg-rose-500/10 border border-rose-500/25 text-rose-400 text-xs font-medium flex items-center gap-1.5">
        <TrendingDown className="w-3.5 h-3.5" />
        Trails Matched {bmLabel} by {(Math.abs(bmSpread) * 100).toFixed(1)}% / yr
      </span>
    );
  } else {
    verdictNode = (
      <span className="px-2.5 py-1 rounded-full bg-slate-500/10 border border-white/10 text-slate-300 text-xs font-medium">
        vs S&amp;P 500: {bt.outperformance >= 0 ? "+" : ""}
        {(bt.outperformance * 100).toFixed(1)}% / yr
      </span>
    );
  }

  return (
    <div className="space-y-5">
      {/* Status Banner */}
      <div className="panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {verdictNode}
          {hasBm && (
            <span className="px-2.5 py-1 rounded-full bg-white/[0.04] border border-white/[0.1] text-slate-300 text-xs font-mono-num">
              vs S&amp;P 500: {bt.outperformance >= 0 ? "+" : ""}
              {(bt.outperformance * 100).toFixed(1)}% / yr
            </span>
          )}
          <span className="text-[11px] text-slate-500">
            S&amp;P 500 is 100% equity, not risk-matched.
          </span>
          {bt.mode === "point_in_time" && (
            <span className="px-2.5 py-1 rounded-full bg-blue-500/10 border border-blue-500/25 text-blue-300 text-xs font-mono-num">
              PIT · {bt.n_rebalances ?? 0} quarterly rebalances · model trained in-sample
            </span>
          )}
          {bt.dynamic_regime_applied &&
            (bt.mode === "point_in_time" ? (
              <span className="px-2.5 py-1 rounded-full bg-blue-500/10 border border-blue-500/25 text-blue-300 text-xs font-mono-num">
                Regime applied at each quarterly rebalance
              </span>
            ) : (
              <span className="px-2.5 py-1 rounded-full bg-blue-500/10 border border-blue-500/25 text-blue-300 text-xs font-mono-num">
                Dynamic Regime · Risk-Off {bt.regime_risk_off_pct ?? 0}% of days
              </span>
            ))}
        </div>
        <div className="flex items-center gap-3">
          <div className="flex rounded-lg border border-white/[0.1] overflow-hidden text-[11px]">
            <button
              onClick={() => setMode("pit")}
              className={`px-2.5 py-1 cursor-pointer transition-colors ${
                mode === "pit"
                  ? "bg-blue-500/15 text-blue-200"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Point-in-time
            </button>
            <button
              onClick={() => setMode("static")}
              className={`px-2.5 py-1 cursor-pointer transition-colors ${
                mode === "static"
                  ? "bg-blue-500/15 text-blue-200"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Today&apos;s holdings
            </button>
          </div>
          <div className="text-xs font-mono-num text-slate-400">
            {bt.start_date} → {bt.end_date} ({bt.n_periods} trading days)
          </div>
        </div>
      </div>

      {/* Equity Exposure What-If */}
      <div className="panel p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-slate-200">
            Equity exposure what-if
          </div>
          <button
            onClick={() => setEquityTarget(modelEquity)}
            className="text-[11px] text-blue-300 hover:text-blue-200 cursor-pointer"
          >
            Reset to model
          </button>
        </div>
        <div className="mt-2 flex items-center gap-3">
          <input
            type="range"
            min={5}
            max={95}
            step={5}
            value={equityTarget}
            onChange={(e) => setEquityTarget(Number(e.target.value))}
            className="w-full accent-blue-500"
          />
          <span className="text-xs font-mono-num text-slate-200 w-12 text-right">
            {equityTarget}%
          </span>
        </div>
        <div className="mt-1 text-[11px] text-slate-400">
          {mode === "pit" ? (
            equityTarget === modelEquity ? (
              <>
                No override · each rebalance uses its own as-of model/regime equity
                (today&apos;s model: {modelEquity}%). Move the slider to force a fixed
                equity weight instead.
              </>
            ) : (
              <>
                Override · force {equityTarget}% equity at every quarterly rebalance;
                the rest fills bonds then cash.
              </>
            )
          ) : (
            <>
              Model {modelEquity}% · What-if {equityTarget}% · the rest fills bonds
              then cash.
            </>
          )}{" "}
          This changes the tested portfolio only; the saved portfolio is unchanged.
        </div>
      </div>

      {/* Methodology Disclosure */}
      {bt.mode === "point_in_time" ? (
        <div className="px-4 py-2.5 rounded-lg bg-blue-500/[0.06] border border-blue-500/20 text-[11px] text-blue-200/85 flex items-start gap-2">
          <AlertCircle className="w-3.5 h-3.5 text-blue-400 shrink-0 mt-0.5" />
          <span>
            <strong className="text-blue-300">
              Point-in-Time Holdings (Quarterly Rebalance):
            </strong>{" "}
            Holdings, prices, and regime are rebuilt at each quarter-end from data
            available on that date, then compounded across segments. Model parameters
            remain trained through today (in-sample parameter bias). Sentiment is
            neutral; bond scores use the current list.
          </span>
        </div>
      ) : (
        <div className="px-4 py-2.5 rounded-lg bg-amber-500/[0.06] border border-amber-500/20 text-[11px] text-amber-200/85 flex items-start gap-2">
          <AlertCircle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
          <span>
            <strong className="text-amber-300">In-Sample Holdings Backtest (Look-Ahead Biased):</strong>{" "}
            Applies today&apos;s model-selected holdings retroactively from {bt.start_date} to {bt.end_date}.
            When Dynamic Regime is on, it also applies the historical 200-day SMA overlay.
            Useful for historical behavior inspection, <strong>not</strong> an out-of-sample strategy test.
          </span>
        </div>
      )}

      {/* Headline Risk-Adjusted KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="panel p-4">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            Excess vs {bmLabel}
          </div>
          <div
            className={`mt-1 text-xl font-semibold font-mono-num ${
              bmSpread >= 0 ? "text-emerald-400" : "text-rose-400"
            }`}
          >
            {bmSpread >= 0 ? "+" : ""}
            {(bmSpread * 100).toFixed(1)}% / yr
          </div>
          <div className="text-[11px] font-mono-num text-slate-500 mt-0.5">
            {(bt.annual_return * 100).toFixed(1)}% vs {(bmRet * 100).toFixed(1)}%
          </div>
        </div>

        <div className="panel p-4">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Sharpe Ratio</div>
          <div className="mt-1 text-xl font-semibold font-mono-num text-slate-100">
            {bt.sharpe_ratio.toFixed(2)}
          </div>
          <div className="text-[11px] font-mono-num text-slate-500 mt-0.5">
            Policy {bmSharpe.toFixed(2)} · SPY {bt.spy_sharpe.toFixed(2)}
          </div>
        </div>

        <div className="panel p-4">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Max Drawdown</div>
          <div className="mt-1 text-xl font-semibold font-mono-num text-slate-100">
            {(bt.max_drawdown * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] font-mono-num text-emerald-400/90 mt-0.5">
            vs SPY {(bt.spy_max_drawdown * 100).toFixed(1)}%
          </div>
        </div>

        <div className="panel p-4">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Beta · CAPM Alpha</div>
          <div className="mt-1 text-xl font-semibold font-mono-num text-slate-100">
            {bt.beta.toFixed(2)}
            <span
              className={`text-xs ml-2 ${
                bt.alpha >= 0 ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              {bt.alpha >= 0 ? "+" : ""}
              {(bt.alpha * 100).toFixed(2)}%
            </span>
          </div>
          <div className="text-[11px] font-mono-num text-slate-500 mt-0.5">
            Vol {(bt.annual_volatility * 100).toFixed(1)}% vs SPY {(bt.spy_annual_volatility * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Why the gap? */}
      <div className="panel p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Why the gap vs S&amp;P 500?
          </h3>
          <span className="text-[11px] text-slate-500">
            S&amp;P 500 is 100% equity, not risk-matched.
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <div>
            <div className="text-slate-400">Total gap</div>
            <div
              className={`mt-0.5 font-mono-num font-medium ${
                totalGap >= 0 ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              {fmtGap(totalGap)}
            </div>
          </div>
          <div>
            <div className="text-slate-400">
              Policy mix ({hasBm ? "matched benchmark vs S&amp;P 500" : "no benchmark"})
            </div>
            <div
              className={`mt-0.5 font-mono-num font-medium ${
                policyGap >= 0 ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              {hasBm ? fmtGap(policyGap) : "—"}
            </div>
          </div>
          <div>
            <div className="text-slate-400">
              Selection + timing (portfolio vs matched benchmark)
            </div>
            <div
              className={`mt-0.5 font-mono-num font-medium ${
                selectionGap >= 0 ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              {hasBm ? fmtGap(selectionGap) : "—"}
            </div>
          </div>
        </div>
        {hasAttribution && (
          <div className="mt-3 border-t border-white/[0.06] pt-3 flex flex-wrap gap-x-5 gap-y-1 text-[11px] font-mono-num text-slate-300">
            <span>
              Equity {Math.round((bt.equity_sleeve_weight ?? 0) * 100)}% →{" "}
              {fmtSleeve(bt.equity_sleeve_return ?? 0)}/yr
            </span>
            <span>
              Bond {Math.round((bt.bond_sleeve_weight ?? 0) * 100)}% →{" "}
              {fmtSleeve(bt.bond_sleeve_return ?? 0)}/yr
            </span>
            <span>
              Cash {Math.round((bt.cash_sleeve_weight ?? 0) * 100)}% →{" "}
              {fmtSleeve(bt.cash_sleeve_return ?? 0)}/yr
            </span>
            <span className="text-slate-500">
              Gross sleeve returns; net cost drag{" "}
              {((bt.cost_drag_annualised ?? 0) * 100).toFixed(2)}%/yr.
            </span>
          </div>
        )}
      </div>

      {/* Cumulative Return Chart */}
      <div className="panel p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Cumulative Return (%)
          </h3>
          <div className="flex items-center gap-4 text-[11px] text-slate-400">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 inline-block" style={{ backgroundColor: ct.primary }} />{" "}
              Portfolio
            </span>
            {hasBm && (
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-0.5 inline-block" style={{ backgroundColor: ct.brass }} />{" "}
                {bmLabel}
              </span>
            )}
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 inline-block" style={{ backgroundColor: ct.muted }} />{" "}
              S&amp;P 500
            </span>
          </div>
        </div>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={chartData}>
              <CartesianGrid stroke={ct.grid} vertical={false} />
              <XAxis dataKey="date" tick={{ fill: ct.axis, fontSize: 10 }} minTickGap={40} />
              <YAxis tick={{ fill: ct.axis, fontSize: 10 }} tickFormatter={(v) => `${v}%`} />
              <Tooltip
                contentStyle={{
                  backgroundColor: ct.tooltipBg,
                  border: `1px solid ${ct.tooltipBorder}`,
                  borderRadius: "4px",
                  fontSize: "12px",
                  color: ct.tooltipText,
                }}
                formatter={(val) => [`${val}%`]}
              />
              <Area
                type="monotone"
                dataKey="portfolio"
                name="Portfolio"
                stroke={ct.primary}
                strokeWidth={2}
                fill={ct.primaryFill}
              />
              {hasBm && (
                <Area
                  type="monotone"
                  dataKey="benchmark"
                  name={bmLabel}
                  stroke={ct.brass}
                  strokeWidth={1.6}
                  strokeDasharray="5 3"
                  fill="transparent"
                />
              )}
              <Area
                type="monotone"
                dataKey="spy"
                name="S&P 500"
                stroke={ct.muted}
                strokeWidth={1.3}
                strokeDasharray="3 3"
                fill="transparent"
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Drawdown Chart */}
      <div className="panel p-4">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
          Underwater Drawdown (%)
        </h3>
        <div className="h-44">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={chartData}>
              <CartesianGrid stroke={ct.grid} vertical={false} />
              <XAxis dataKey="date" tick={{ fill: ct.axis, fontSize: 10 }} minTickGap={40} />
              <YAxis tick={{ fill: ct.axis, fontSize: 10 }} tickFormatter={(v) => `${v}%`} />
              <Tooltip
                contentStyle={{
                  backgroundColor: ct.tooltipBg,
                  border: `1px solid ${ct.tooltipBorder}`,
                  borderRadius: "4px",
                  fontSize: "12px",
                  color: ct.tooltipText,
                }}
                formatter={(val) => [`${val}%`]}
              />
              <Area
                type="monotone"
                dataKey="portDD"
                name="Portfolio DD"
                stroke={ct.danger}
                strokeWidth={1.5}
                fill={ct.dangerFill}
              />
              <Area
                type="monotone"
                dataKey="spyDD"
                name="S&P 500 DD"
                stroke={ct.muted}
                strokeWidth={1.2}
                strokeDasharray="3 3"
                fill="transparent"
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
      {/* Metrics Comparison Table */}
      <div className="panel overflow-hidden">
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Performance Attribution
          </h3>
          <span className="text-[11px] text-slate-400 font-mono-num">
            Spread measured vs {bmLabel}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-white/[0.02] text-slate-400 uppercase tracking-wider text-[10px]">
              <tr>
                <th className="px-4 py-2.5">Metric</th>
                <th className="px-4 py-2.5 text-right">Portfolio</th>
                <th className="px-4 py-2.5 text-right text-amber-300/90">{bmLabel}</th>
                <th className="px-4 py-2.5 text-right">S&amp;P 500 (100% equity)</th>
                <th className="px-4 py-2.5 text-right">Spread</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {comparisonRows.map((r) => (
                <tr key={r.label} className="hover:bg-white/[0.02]">
                  <td className="px-4 py-2.5 text-slate-300">{r.label}</td>
                  <td className="px-4 py-2.5 text-right font-mono-num font-medium text-slate-100">
                    {r.port}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono-num text-amber-300/90">{r.bm}</td>
                  <td className="px-4 py-2.5 text-right font-mono-num text-slate-400">{r.spy}</td>
                  <td
                    className={`px-4 py-2.5 text-right font-mono-num font-medium ${
                      r.good ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {r.diff}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}