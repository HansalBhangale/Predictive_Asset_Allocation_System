import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertCircle,
  ArrowRightLeft,
  CheckCircle2,
  Clock,
  Loader2,
  Lock,
  RefreshCw,
  ShieldAlert,
  X,
} from "lucide-react";
import { apiFetch, formatUsd } from "../lib/api";

export interface SavedAllocation {
  ticker: string;
  type?: string;
  weight_pct: number;
  capital_allocated: number;
  final_score?: number;
  composite_score?: number;
  score?: number;
  risk_bucket?: number | string;
  sentiment_score?: number;
}

export interface RebalanceHistoryEntry {
  date: string;
  reason?: string;
  stocks_replaced?: Array<Record<string, unknown>>;
  stocks_added?: Array<Record<string, unknown>>;
}

export interface SavedPortfolio {
  _id: string;
  name?: string;
  created_at?: string;
  risk_score: number;
  risk_category: string;
  capital: number;
  allocations: SavedAllocation[];
  backtest?: {
    annual_return?: number;
    sharpe_ratio?: number;
    max_drawdown?: number;
    benchmark_label?: string;
    benchmark_outperformance?: number;
  };
  rebalance_settings?: {
    auto_rebalance?: boolean;
    rebalance_frequency?: "manual" | "monthly" | "quarterly";
    rebalance_threshold?: number;
    last_rebalanced?: string;
  };
  rebalance_history?: RebalanceHistoryEntry[];
}

interface RawAction {
  ticker: string;
  action: string;
  current_weight?: number;
  current_weight_pct?: number;
  target_weight?: number;
  target_weight_pct?: number;
  drift?: number;
  drift_pct?: number;
  trade_amount?: number;
  dollar_change?: number;
  capital_change?: number;
  shares?: number;
  shares_to_trade?: number;
  price?: number;
  latest_price?: number;
}

interface CalcResponse {
  locked: boolean;
  portfolio_age_days: number;
  days_remaining: number;
  needs_rebalance?: boolean;
  actions?: RawAction[];
  target_allocations?: SavedAllocation[];
  stocks_replaced?: Array<Record<string, unknown>>;
  stocks_added?: Array<Record<string, unknown>>;
  summary?: Record<string, unknown> | null;
}

function toPct(val: number | undefined): number {
  if (val === undefined || Number.isNaN(val)) return 0;
  return Math.abs(val) <= 1.0 && val !== 0 ? val * 100 : val;
}

export function RebalanceModal({
  portfolio,
  onClose,
  onApplied,
}: {
  portfolio: SavedPortfolio | null;
  onClose: () => void;
  onApplied: () => void;
}) {
  const [threshold, setThreshold] = useState(0.05);
  const [overrideProfile, setOverrideProfile] = useState(false);
  const [frequency, setFrequency] = useState<"manual" | "monthly" | "quarterly">("quarterly");
  const [autoRebalance, setAutoRebalance] = useState(false);

  const [calc, setCalc] = useState<CalcResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [applying, setApplying] = useState(false);
  const [applied, setApplied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!portfolio) return;
    setThreshold(portfolio.rebalance_settings?.rebalance_threshold ?? 0.05);
    setFrequency(portfolio.rebalance_settings?.rebalance_frequency ?? "quarterly");
    setAutoRebalance(portfolio.rebalance_settings?.auto_rebalance ?? false);
    setOverrideProfile(false);
    setApplied(false);
    setError(null);
  }, [portfolio]);

  const runCalculation = useCallback(async () => {
    if (!portfolio) return;
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch<CalcResponse>(
        `/api/portfolios/${portfolio._id}/rebalance/calculate`,
        {
          method: "POST",
          body: JSON.stringify({
            threshold,
            risk_profile_changed: overrideProfile,
          }),
        }
      );
      setCalc(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to calculate rebalance plan");
    } finally {
      setLoading(false);
    }
  }, [portfolio, threshold, overrideProfile]);

  useEffect(() => {
    if (portfolio) {
      runCalculation();
    }
  }, [portfolio, runCalculation]);

  const handleApply = async () => {
    if (!portfolio || !calc || calc.locked) return;
    setApplying(true);
    setError(null);

    const nextAllocations: SavedAllocation[] =
      calc.target_allocations && calc.target_allocations.length > 0
        ? calc.target_allocations
        : (calc.actions || [])
            .filter((a) => toPct(a.target_weight_pct ?? a.target_weight) > 0)
            .map((a) => {
              const wPct = toPct(a.target_weight_pct ?? a.target_weight);
              return {
                ticker: a.ticker,
                type: "Equity",
                weight_pct: Number(wPct.toFixed(2)),
                capital_allocated: Number(((wPct / 100) * portfolio.capital).toFixed(2)),
              };
            });

    try {
      await apiFetch(`/api/portfolios/${portfolio._id}/rebalance/apply`, {
        method: "POST",
        body: JSON.stringify({
          allocations: nextAllocations.length > 0 ? nextAllocations : portfolio.allocations,
          stocks_replaced: calc.stocks_replaced ?? [],
          stocks_added: calc.stocks_added ?? [],
          reason: overrideProfile ? "risk_profile_change" : "scheduled",
          auto_rebalance: autoRebalance,
          rebalance_frequency: frequency,
          rebalance_threshold: threshold,
        }),
      });
      setApplied(true);
      onApplied();
      setTimeout(() => onClose(), 850);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply rebalance");
    } finally {
      setApplying(false);
    }
  };

  const actions = calc?.actions ?? [];
  const activeTrades = actions.filter((a) => a.action?.toUpperCase() !== "HOLD");
  const agePct = calc ? Math.min(100, Math.round((calc.portfolio_age_days / 90) * 100)) : 0;

  return (
    <AnimatePresence>
      {portfolio && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 bg-black/70 backdrop-blur-xs z-40"
          />
          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: 12 }}
            transition={{ duration: 0.18 }}
            className="fixed inset-0 z-50 flex items-center justify-center p-4 pointer-events-none"
          >
            <div className="w-full max-w-3xl max-h-[88vh] bg-[#0E121B] border border-white/[0.1] rounded-xl shadow-2xl flex flex-col overflow-hidden pointer-events-auto">
              {/* Header */}
              <div className="px-5 py-4 border-b border-white/[0.08] flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded-lg bg-blue-600/15 border border-blue-500/25 flex items-center justify-center">
                    <ArrowRightLeft className="w-4 h-4 text-blue-400" />
                  </div>
                  <div>
                    <h3 className="text-sm font-semibold text-slate-100">
                      Rebalance Engine — {portfolio.name || `${portfolio.risk_category} Portfolio`}
                    </h3>
                    <p className="text-[11px] text-slate-400 font-mono-num">
                      Risk {portfolio.risk_score.toFixed(0)} · {formatUsd(portfolio.capital)} ·{" "}
                      {portfolio.allocations.length} Holdings
                    </p>
                  </div>
                </div>
                <button
                  onClick={onClose}
                  className="p-1.5 rounded-md text-slate-400 hover:text-slate-100 hover:bg-white/[0.06] cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {/* Body */}
              <div className="flex-1 overflow-y-auto p-5 space-y-5">
                {/* Controls Bar */}
                <div className="panel-elevated p-4 flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <span className="text-xs font-medium text-slate-300">Drift Threshold</span>
                    <div className="inline-flex p-0.5 rounded-lg bg-[#0B0E14] border border-white/[0.08]">
                      {[0.03, 0.05, 0.08, 0.1].map((t) => (
                        <button
                          key={t}
                          type="button"
                          onClick={() => setThreshold(t)}
                          className={`px-2.5 py-1 rounded-md text-xs font-mono-num transition-colors cursor-pointer ${
                            threshold === t
                              ? "bg-blue-600 text-white"
                              : "text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          {Math.round(t * 100)}%
                        </button>
                      ))}
                    </div>
                  </div>

                  <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={overrideProfile}
                      onChange={(e) => setOverrideProfile(e.target.checked)}
                      className="accent-blue-600 rounded"
                    />
                    <span>Risk profile changed (bypass 90-day lock)</span>
                  </label>
                </div>

                {loading && (
                  <div className="py-12 flex flex-col items-center justify-center gap-2 text-slate-400">
                    <Loader2 className="w-5 h-5 animate-spin text-blue-500" />
                    <span className="text-xs">Computing target weights &amp; drift blotter...</span>
                  </div>
                )}

                {error && (
                  <div className="p-3.5 rounded-lg bg-rose-500/10 border border-rose-500/25 flex items-center gap-2 text-xs text-rose-300">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    <span>{error}</span>
                  </div>
                )}

                {/* 90-Day Cooldown Locked State */}
                {!loading && calc?.locked && (
                  <div className="panel p-6 space-y-4">
                    <div className="flex items-start gap-3">
                      <div className="w-9 h-9 rounded-lg bg-amber-500/10 border border-amber-500/25 flex items-center justify-center shrink-0">
                        <Lock className="w-4 h-4 text-amber-400" />
                      </div>
                      <div>
                        <h4 className="text-sm font-semibold text-slate-100">
                          90-Day Anti-Churn Cooldown Active
                        </h4>
                        <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                          To prevent unnecessary turnover, slippage, and short-term tax drag,
                          scheduled rebalances unlock after 90 days. This portfolio is{" "}
                          <strong className="text-slate-200 font-mono-num">
                            {calc.portfolio_age_days} days
                          </strong>{" "}
                          old ({calc.days_remaining} days remaining).
                        </p>
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between text-[11px] font-mono-num text-slate-400 mb-1.5">
                        <span>Holding Period Progress</span>
                        <span>{calc.portfolio_age_days} / 90 days ({agePct}%)</span>
                      </div>
                      <div className="h-2 w-full rounded-full bg-white/[0.06] overflow-hidden">
                        <div
                          className="h-full bg-amber-500 rounded-full transition-all"
                          style={{ width: `${agePct}%` }}
                        />
                      </div>
                    </div>

                    <div className="pt-2 flex items-center justify-between text-xs text-slate-400">
                      <span className="flex items-center gap-1.5">
                        <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
                        Need to rebalance early due to a life or risk-tolerance change?
                      </span>
                      <button
                        type="button"
                        onClick={() => setOverrideProfile(true)}
                        className="px-3 py-1.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.1] border border-white/[0.1] text-slate-200 font-medium cursor-pointer"
                      >
                        Unlock Override
                      </button>
                    </div>
                  </div>
                )}

                {/* Unlocked Trade Blotter */}
                {!loading && calc && !calc.locked && (
                  <>
                    <div className="grid grid-cols-3 gap-3">
                      <div className="panel p-3.5">
                        <div className="text-[10px] uppercase tracking-wider text-slate-400">
                          Portfolio Age
                        </div>
                        <div className="mt-1 text-base font-semibold font-mono-num text-slate-100 flex items-center gap-1.5">
                          <Clock className="w-3.5 h-3.5 text-blue-400" />
                          {calc.portfolio_age_days} days
                        </div>
                      </div>
                      <div className="panel p-3.5">
                        <div className="text-[10px] uppercase tracking-wider text-slate-400">
                          Trades Triggered
                        </div>
                        <div className="mt-1 text-base font-semibold font-mono-num text-slate-100">
                          {activeTrades.length}{" "}
                          <span className="text-xs font-normal text-slate-400">
                            of {actions.length} positions
                          </span>
                        </div>
                      </div>
                      <div className="panel p-3.5">
                        <div className="text-[10px] uppercase tracking-wider text-slate-400">
                          Trigger Reason
                        </div>
                        <div className="mt-1 text-xs font-medium text-blue-300 mt-1.5">
                          {overrideProfile ? "Risk Profile Override" : "Scheduled Drift Check"}
                        </div>
                      </div>
                    </div>

                    {/* Actions Table */}
                    <div className="panel overflow-hidden">
                      <div className="px-4 py-2.5 border-b border-white/[0.08] flex items-center justify-between">
                        <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                          Proposed Trade Blotter
                        </span>
                        <span className="text-[11px] font-mono-num text-slate-400">
                          Threshold ±{Math.round(threshold * 100)}%
                        </span>
                      </div>
                      {actions.length === 0 ? (
                        <div className="p-8 text-center text-xs text-slate-400">
                          All positions are within your ±{Math.round(threshold * 100)}% drift band.
                          No trades required.
                        </div>
                      ) : (
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-white/[0.02] text-slate-400 uppercase tracking-wider text-[10px]">
                              <tr>
                                <th className="px-4 py-2.5">Ticker</th>
                                <th className="px-4 py-2.5">Action</th>
                                <th className="px-4 py-2.5 text-right">Current</th>
                                <th className="px-4 py-2.5 text-right">Target</th>
                                <th className="px-4 py-2.5 text-right">Drift</th>
                                <th className="px-4 py-2.5 text-right">Est. Trade</th>
                                <th className="px-4 py-2.5 text-right">Shares</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-white/[0.06]">
                              {actions.map((a) => {
                                const act = (a.action || "HOLD").toUpperCase();
                                const curW = toPct(a.current_weight_pct ?? a.current_weight);
                                const tgtW = toPct(a.target_weight_pct ?? a.target_weight);
                                const drift =
                                  a.drift_pct !== undefined || a.drift !== undefined
                                    ? toPct(a.drift_pct ?? a.drift)
                                    : tgtW - curW;
                                const tradeAmt =
                                  a.trade_amount ??
                                  a.dollar_change ??
                                  a.capital_change ??
                                  ((tgtW - curW) / 100) * portfolio.capital;
                                const shares = a.shares_to_trade ?? a.shares;

                                const badgeClass =
                                  act === "BUY"
                                    ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/30"
                                    : act === "SELL"
                                    ? "bg-rose-500/15 text-rose-400 border-rose-500/30"
                                    : "bg-white/[0.05] text-slate-400 border-white/[0.1]";

                                return (
                                  <tr key={a.ticker} className="hover:bg-white/[0.02]">
                                    <td className="px-4 py-2.5 font-mono-num font-semibold text-slate-100">
                                      {a.ticker}
                                    </td>
                                    <td className="px-4 py-2.5">
                                      <span
                                        className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold tracking-wide ${badgeClass}`}
                                      >
                                        {act}
                                      </span>
                                    </td>
                                    <td className="px-4 py-2.5 text-right font-mono-num text-slate-400">
                                      {curW.toFixed(1)}%
                                    </td>
                                    <td className="px-4 py-2.5 text-right font-mono-num text-slate-100">
                                      {tgtW.toFixed(1)}%
                                    </td>
                                    <td
                                      className={`px-4 py-2.5 text-right font-mono-num ${
                                        drift > 0.1
                                          ? "text-emerald-400"
                                          : drift < -0.1
                                          ? "text-rose-400"
                                          : "text-slate-500"
                                      }`}
                                    >
                                      {drift >= 0 ? "+" : ""}
                                      {drift.toFixed(1)}%
                                    </td>
                                    <td className="px-4 py-2.5 text-right font-mono-num text-slate-200">
                                      {act === "HOLD"
                                        ? "—"
                                        : `${tradeAmt >= 0 ? "+" : "-"}${formatUsd(
                                            Math.abs(tradeAmt)
                                          )}`}
                                    </td>
                                    <td className="px-4 py-2.5 text-right font-mono-num text-slate-400">
                                      {act === "HOLD" || shares === undefined
                                        ? "—"
                                        : `${shares >= 0 ? "+" : ""}${Number(shares).toFixed(1)}`}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>

                    {/* Schedule Preferences */}
                    <div className="panel-elevated p-4 flex flex-wrap items-center justify-between gap-4 text-xs">
                      <div className="flex items-center gap-3">
                        <span className="text-slate-300 font-medium">Review Cadence</span>
                        <select
                          value={frequency}
                          onChange={(e) =>
                            setFrequency(e.target.value as "manual" | "monthly" | "quarterly")
                          }
                          className="px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/[0.1] text-slate-200"
                        >
                          <option value="manual">Manual</option>
                          <option value="monthly">Monthly</option>
                          <option value="quarterly">Quarterly</option>
                        </select>
                      </div>

                      <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={autoRebalance}
                          onChange={(e) => setAutoRebalance(e.target.checked)}
                          className="accent-blue-600 rounded"
                        />
                        <span>Enable scheduled rebalance alerts</span>
                      </label>
                    </div>
                  </>
                )}
              </div>

              {/* Footer */}
              <div className="px-5 py-3.5 border-t border-white/[0.08] bg-[#0B0E14]/60 flex items-center justify-between">
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3.5 py-2 rounded-lg text-xs font-medium text-slate-400 hover:text-slate-100 cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={loading || applying || applied || !calc || calc.locked}
                  onClick={handleApply}
                  className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-45 text-xs font-medium text-white flex items-center gap-1.5 transition-colors cursor-pointer"
                >
                  {applied ? (
                    <>
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Rebalance Recorded
                    </>
                  ) : applying ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      Applying...
                    </>
                  ) : (
                    <>
                      <RefreshCw className="w-3.5 h-3.5" />
                      Confirm &amp; Apply Rebalance
                    </>
                  )}
                </button>
              </div>
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}