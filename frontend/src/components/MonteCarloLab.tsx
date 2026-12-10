import { useEffect, useState } from "react";
import { Loader2, AlertCircle, ShieldAlert } from "lucide-react";
import {
  AreaChart,
  Area,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { apiFetch, formatUsd } from "../lib/api";
import type { BacktestResult } from "./BacktestLab";
import { useChartTheme } from "../context/ThemeContext";
interface TierData {
  assumed_returns: { portfolio: number; benchmark: number; spy: number };
  beat_spy_prob: number;
  beat_benchmark_prob: number;
  var_95?: { var_dollar: number; var_pct: number; cvar_dollar: number; cvar_pct: number };
  var_99?: { var_dollar: number; var_pct: number };
  actual: { percentiles: Record<string, Record<string, number>> };
  benchmark_baseline: { percentiles: Record<string, Record<string, number>> };
  spy_baseline: { percentiles: Record<string, Record<string, number>> };
}

interface McResult {
  initial_capital: number;
  benchmark_label: string;
  tiers: Record<"conservative" | "base" | "optimistic", TierData>;
  stress: Record<
    string,
    {
      name: string;
      description: string;
      annual_return: number;
      volatility: number;
      percentiles: Record<string, Record<string, number>>;
    }
  >;
}

export function MonteCarloLab({
  capital,
  backtest,
}: {
  capital: number;
  backtest: BacktestResult | null;
}) {
  const [tier, setTier] = useState<"conservative" | "base" | "optimistic">("base");
  const [mc, setMc] = useState<McResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ct = useChartTheme()

  useEffect(() => {
    if (!backtest || backtest.n_periods < 30) return;

    let cancelled = false;
    setLoading(true);
    setError(null);

    async function run() {
      try {
        const nMonths = Math.min(Math.max(Math.floor(backtest!.n_periods / 21), 1), 120);
        const start = await apiFetch<{ job_id: string }>("/api/analytics/monte-carlo", {
          method: "POST",
          body: JSON.stringify({
            initial_capital: capital,
            annual_return: backtest!.annual_return,
            annual_vol: Math.max(backtest!.annual_volatility, 0.04),
            spy_return: backtest!.spy_annual_return,
            spy_vol: Math.max(backtest!.spy_annual_volatility, 0.12),
            benchmark_return: backtest!.benchmark_annual_return ?? backtest!.spy_annual_return,
            benchmark_vol: Math.max(
              backtest!.benchmark_annual_volatility ?? backtest!.spy_annual_volatility,
              0.04
            ),
            benchmark_label: backtest!.benchmark_label || "Matched Benchmark",
            n_months: nMonths,
            tier: "base",
            n_simulations: 5000,
          }),
        });

        while (!cancelled) {
          const poll = await apiFetch<{ status: string; result?: McResult; error?: string }>(
            `/api/analytics/jobs/${start.job_id}`
          );
          if (poll.status === "completed" && poll.result) {
            if (!cancelled) {
              setMc(poll.result);
              setLoading(false);
            }
            return;
          }
          if (poll.status === "failed") {
            throw new Error(poll.error || "Monte Carlo simulation failed");
          }
          await new Promise((r) => setTimeout(r, 500));
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Simulation failed");
          setLoading(false);
        }
      }
    }

    run();
    return () => {
      cancelled = true;
    };
  }, [capital, backtest]);

  if (!backtest) {
    return (
      <div className="panel p-10 text-center text-xs text-slate-400">
        Open the <strong className="text-slate-200">Backtest</strong> tab first to calibrate
        symmetric Monte Carlo return &amp; volatility parameters.
      </div>
    );
  }

  const activeTier = mc?.tiers?.[tier];
  const bmLabel = mc?.benchmark_label || "Matched Benchmark";

  const fanData = activeTier
    ? [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((yr) => {
        if (yr === 0) {
          return {
            year: "Now",
            p10: capital,
            p50: capital,
            p90: capital,
            bm: capital,
            spy: capital,
          };
        }
        const p = activeTier.actual.percentiles[String(yr)] || {};
        const b = activeTier.benchmark_baseline.percentiles[String(yr)] || {};
        const s = activeTier.spy_baseline.percentiles[String(yr)] || {};
        return {
          year: `+${yr}Y`,
          p10: Math.round(p.p10 ?? capital),
          p50: Math.round(p.p50 ?? capital),
          p90: Math.round(p.p90 ?? capital),
          bm: Math.round(b.p50 ?? capital),
          spy: Math.round(s.p50 ?? capital),
        };
      })
    : [];

  return (
    <div className="space-y-5">
      {/* Tier Selector & Symmetric Assumption Transparency */}
      <div className="panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-xs font-semibold text-slate-200">
            Symmetric Return Assumption Tier
          </div>
          <div className="text-[11px] text-slate-400">
            Identical Bayesian shrinkage &amp; symmetric scenario band applied to Portfolio, {bmLabel}, and S&amp;P 500.
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <span
              className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${
                backtest.mode === "point_in_time"
                  ? "bg-blue-500/10 border-blue-500/25 text-blue-300"
                  : "bg-amber-500/10 border-amber-500/25 text-amber-300"
              }`}
            >
              {backtest.mode === "point_in_time"
                ? "PIT · quarterly rebalance"
                : "Today's holdings · in-sample"}
            </span>
            <span className="text-[11px] text-slate-400">
              {backtest.mode === "point_in_time"
                ? "Calibrated from the point-in-time rebalanced backtest. Model parameters remain trained in-sample."
                : "Calibrated from the in-sample holdings backtest; projections inherit its look-ahead bias."}
            </span>
          </div>
          {activeTier && (
            <div className="mt-1.5 flex flex-wrap items-center gap-3 text-[11px] font-mono-num text-slate-300">
              <span>Portfolio: {(activeTier.assumed_returns.portfolio * 100).toFixed(1)}%/yr</span>
              <span className="text-amber-300">
                {bmLabel}: {(activeTier.assumed_returns.benchmark * 100).toFixed(1)}%/yr
              </span>
              <span className="text-slate-400">
                S&amp;P 500: {(activeTier.assumed_returns.spy * 100).toFixed(1)}%/yr
              </span>
            </div>
          )}
          {backtest.benchmark_weights &&
            backtest.benchmark_weights.bond + backtest.benchmark_weights.cash > 0.05 && (
              <div className="text-[11px] text-slate-400 mt-1">
                The portfolio assumption reflects a{" "}
                {Math.round(backtest.benchmark_weights.equity * 100)}/
                {Math.round(backtest.benchmark_weights.bond * 100)}/
                {Math.round(backtest.benchmark_weights.cash * 100)} equity/bond/cash mix,
                not a simulation penalty.
              </div>
            )}
        </div>
        <div className="inline-flex p-1 rounded-lg bg-[#0B0E14] border border-white/[0.08]">
          {(["conservative", "base", "optimistic"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTier(t)}
              className={`px-3 py-1 rounded-md text-xs font-medium capitalize transition-colors cursor-pointer ${
                tier === t ? "bg-blue-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      {loading && (
        <div className="panel p-14 flex flex-col items-center justify-center gap-2 text-slate-400">
          <Loader2 className="w-5 h-5 animate-spin text-blue-500" />
          <span className="text-xs">Simulating 5,000 fat-tailed paths across all 3 tiers...</span>
        </div>
      )}

      {error && (
        <div className="panel p-4 flex items-center gap-2 text-xs text-rose-300">
          <AlertCircle className="w-4 h-4" />
          <span>{error}</span>
        </div>
      )}

      {!loading && mc && activeTier && (
        <>
          {/* Horizon, Beat Prob & Tail KPIs */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            <div className="panel p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">5Y Median</div>
              <div className="mt-1 text-xl font-semibold font-mono-num text-slate-100">
                {formatUsd(activeTier.actual.percentiles["5"]?.p50 ?? capital)}
              </div>
            </div>
            <div className="panel p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">10Y Median</div>
              <div className="mt-1 text-xl font-semibold font-mono-num text-emerald-400">
                {formatUsd(activeTier.actual.percentiles["10"]?.p50 ?? capital)}
              </div>
            </div>
            <div className="panel p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">
                Beat {bmLabel} (10Y)
              </div>
              <div
                className={`mt-1 text-xl font-semibold font-mono-num ${
                  activeTier.beat_benchmark_prob >= 0.5 ? "text-emerald-400" : "text-amber-400"
                }`}
              >
                {(activeTier.beat_benchmark_prob * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] font-mono-num text-slate-500 mt-0.5">
                vs SPY: {(activeTier.beat_spy_prob * 100).toFixed(1)}%
              </div>
            </div>
            <div className="panel p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">
                10Y 5th Pct Return
              </div>
              <div
                className={`mt-1 text-xl font-semibold font-mono-num ${
                  (activeTier.var_95?.var_pct ?? 0) >= 0 ? "text-emerald-400" : "text-amber-400"
                }`}
              >
                {activeTier.var_95
                  ? `${activeTier.var_95.var_pct >= 0 ? "+" : ""}${(
                      activeTier.var_95.var_pct * 100
                    ).toFixed(1)}%`
                  : "—"}
              </div>
            </div>
            <div className="panel p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">
                10Y Tail Mean (CVaR)
              </div>
              <div
                className={`mt-1 text-xl font-semibold font-mono-num ${
                  (activeTier.var_95?.cvar_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {activeTier.var_95
                  ? `${activeTier.var_95.cvar_pct >= 0 ? "+" : ""}${(
                      activeTier.var_95.cvar_pct * 100
                    ).toFixed(1)}%`
                  : "—"}
              </div>
            </div>
          </div>

          {/* Fan Chart */}
          <div className="panel p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                10-Year Wealth Trajectory (10th / Median / 90th Percentile)
              </h3>
              <div className="flex items-center gap-4 text-[11px] text-slate-400">
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 inline-block" style={{ backgroundColor: ct.primary }} />{" "}
                  Portfolio Median
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 inline-block" style={{ backgroundColor: ct.brass }} />{" "}
                  {bmLabel}
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 inline-block" style={{ backgroundColor: ct.muted }} />{" "}
                  S&amp;P 500
                </span>
              </div>
            </div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={fanData}>
                  <CartesianGrid stroke={ct.grid} vertical={false} />
                  <XAxis dataKey="year" tick={{ fill: ct.axis, fontSize: 10 }} />
                  <YAxis
                    tick={{ fill: ct.axis, fontSize: 10 }}
                    tickFormatter={(v) =>
                      v >= 1_000_000
                        ? `$${(v / 1_000_000).toFixed(1)}M`
                        : `$${Math.round(v / 1000)}k`
                    }
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: ct.tooltipBg,
                      border: `1px solid ${ct.tooltipBorder}`,
                      borderRadius: "4px",
                      fontSize: "12px",
                      color: ct.tooltipText,
                    }}
                    formatter={(val) => [formatUsd(Number(val))]}
                  />
                  <Area
                    type="monotone"
                    dataKey="p90"
                    name="90th Percentile"
                    stroke={ct.bandStroke}
                    fill={ct.bandFill}
                  />
                  <Area
                    type="monotone"
                    dataKey="p50"
                    name="Portfolio Median"
                    stroke={ct.primary}
                    strokeWidth={2.2}
                    fill={ct.primaryFill}
                  />
                  <Area
                    type="monotone"
                    dataKey="p10"
                    name="10th Percentile"
                    stroke={ct.floorStroke}
                    fill="transparent"
                  />
                  <Line
                    type="monotone"
                    dataKey="bm"
                    name={`${bmLabel} Median`}
                    stroke={ct.brass}
                    strokeWidth={1.8}
                    strokeDasharray="5 3"
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="spy"
                    name="S&P 500 Median"
                    stroke={ct.muted}
                    strokeWidth={1.3}
                    strokeDasharray="3 3"
                    dot={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Stress Scenarios Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {Object.entries(mc.stress || {}).map(([key, sc]) => (
              <div key={key} className="panel p-4">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
                    <ShieldAlert className="w-3.5 h-3.5 text-rose-400" />
                    {sc.name}
                  </span>
                  <span className="text-xs font-mono-num text-rose-400">
                    Yr 1: {(sc.annual_return * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 mb-2">{sc.description}</p>
                <div className="text-xs font-mono-num text-slate-300">
                  10Y Recovery Median:{" "}
                  <span className="text-slate-100 font-semibold">
                    {formatUsd(sc.percentiles?.["10"]?.p50 ?? capital)}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}