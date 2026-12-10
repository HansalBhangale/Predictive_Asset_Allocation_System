import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import {
  AlertCircle,
  ArrowRightLeft,
  Briefcase,
  ChevronDown,
  ChevronUp,
  Clock,
  Download,
  History,
  Loader2,
  PlusCircle,
  Sparkles,
  Trash2,
} from "lucide-react";
import { apiFetch, formatUsd } from "../lib/api";
import { RebalanceModal, type SavedPortfolio } from "../components/RebalanceModal";
import { ShapDrawer } from "../components/ShapDrawer";

const COOLDOWN_DAYS = 90;

function getAgeDays(isoDate?: string): number {
  if (!isoDate) return 0;
  const created = new Date(isoDate).getTime();
  if (Number.isNaN(created)) return 0;
  return Math.max(0, Math.floor((Date.now() - created) / 86_400_000));
}

function formatDate(isoDate?: string): string {
  if (!isoDate) return "—";
  const d = new Date(isoDate);
  if (Number.isNaN(d.getTime())) return isoDate;
  return d.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" });
}

export function PortfoliosPage() {
  const [portfolios, setPortfolios] = useState<SavedPortfolio[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [cardTab, setCardTab] = useState<Record<string, "holdings" | "history">>({});
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [rebalanceTarget, setRebalanceTarget] = useState<SavedPortfolio | null>(null);
  const [inspectTicker, setInspectTicker] = useState<string | null>(null);

  const loadPortfolios = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch<{ portfolios: SavedPortfolio[] }>("/api/portfolios");
      setPortfolios(res.portfolios || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load saved portfolios");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadPortfolios();
  }, [loadPortfolios]);

  const handleDelete = async (id: string) => {
    setDeletingId(id);
    try {
      await apiFetch(`/api/portfolios/${id}`, { method: "DELETE" });
      setPortfolios((prev) => prev.filter((p) => p._id !== id));
      setConfirmDeleteId(null);
      if (expandedId === id) setExpandedId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete portfolio");
    } finally {
      setDeletingId(null);
    }
  };

  const handleExportCsv = (p: SavedPortfolio) => {
    const headers = ["Ticker", "Type", "RiskBucket", "WeightPct", "CapitalUSD"];
    const rows = p.allocations.map((a) => [
      a.ticker,
      a.type || "Equity",
      a.risk_bucket ?? "-",
      a.weight_pct.toFixed(2),
      a.capital_allocated.toFixed(2),
    ]);
    const csv = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${(p.name || p.risk_category).replace(/\s+/g, "_").toLowerCase()}_holdings.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const totalCapital = portfolios.reduce((sum, p) => sum + (p.capital || 0), 0);
  const eligibleCount = portfolios.filter((p) => getAgeDays(p.created_at) >= COOLDOWN_DAYS).length;

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold text-slate-100 tracking-tight">
            Saved Portfolios &amp; Rebalancing Hub
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Monitor drift, enforce 90-day anti-churn discipline, and execute scheduled rebalances.
          </p>
        </div>

        <Link
          to="/builder"
          className="px-3.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-medium text-white flex items-center gap-1.5 transition-colors"
        >
          <PlusCircle className="w-3.5 h-3.5" />
          New Portfolio
        </Link>
      </div>

      {/* Summary KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="panel p-4">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            Active Portfolios
          </div>
          <div className="mt-1 text-2xl font-semibold font-mono-num text-slate-100">
            {portfolios.length}
          </div>
        </div>
        <div className="panel p-4">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            Total Tracked Capital
          </div>
          <div className="mt-1 text-2xl font-semibold font-mono-num text-slate-100">
            {formatUsd(totalCapital)}
          </div>
        </div>
        <div className="panel p-4">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            Rebalance Eligible (≥ 90D)
          </div>
          <div className="mt-1 text-2xl font-semibold font-mono-num text-emerald-400">
            {eligibleCount}
            <span className="text-xs font-normal text-slate-400 ml-1.5">
              / {portfolios.length}
            </span>
          </div>
        </div>
      </div>

      {error && (
        <div className="panel p-4 flex items-center gap-2 text-xs text-rose-300 border-rose-500/30">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <div className="panel p-14 flex flex-col items-center justify-center gap-2 text-slate-400">
          <Loader2 className="w-5 h-5 animate-spin text-blue-500" />
          <span className="text-xs">Loading saved portfolios from MongoDB...</span>
        </div>
      ) : portfolios.length === 0 ? (
        <div className="panel p-14 text-center space-y-3">
          <Briefcase className="w-8 h-8 text-slate-600 mx-auto" />
          <h3 className="text-sm font-semibold text-slate-200">No Saved Portfolios Yet</h3>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            Generate a portfolio in the Portfolio Builder and click{" "}
            <strong className="text-slate-200">Save Portfolio</strong> to track it here and unlock
            drift monitoring and rebalancing.
          </p>
          <div className="pt-1">
            <Link
              to="/builder"
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-medium text-white"
            >
              <PlusCircle className="w-3.5 h-3.5" />
              Open Portfolio Builder
            </Link>
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          {portfolios.map((p) => {
            const ageDays = getAgeDays(p.created_at);
            const daysLeft = Math.max(0, COOLDOWN_DAYS - ageDays);
            const cooldownPct = Math.min(100, Math.round((ageDays / COOLDOWN_DAYS) * 100));
            const isExpanded = expandedId === p._id;
            const activeSubTab = cardTab[p._id] || "holdings";
            const history = p.rebalance_history || [];

            return (
              <motion.div
                key={p._id}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                className="panel overflow-hidden"
              >
                {/* Card Summary Row */}
                <div className="p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                  <div className="space-y-1.5 min-w-0">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <h3 className="text-sm font-semibold text-slate-100 truncate">
                        {p.name || `${p.risk_category} Portfolio`}
                      </h3>
                      <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-blue-500/10 text-blue-400 border border-blue-500/20 font-mono-num">
                        Risk {p.risk_score.toFixed(0)} · {p.risk_category}
                      </span>
                      <span className="text-[11px] text-slate-500 font-mono-num">
                        Created {formatDate(p.created_at)}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs font-mono-num text-slate-300">
                      <span>Capital: {formatUsd(p.capital)}</span>
                      <span>Holdings: {p.allocations.length}</span>
                      {p.backtest?.annual_return !== undefined && (
                        <span className="text-emerald-400">
                          Backtest: {(p.backtest.annual_return * 100).toFixed(1)}%/yr
                        </span>
                      )}
                      {p.backtest?.sharpe_ratio !== undefined && (
                        <span>Sharpe: {p.backtest.sharpe_ratio.toFixed(2)}</span>
                      )}
                      {p.backtest?.max_drawdown !== undefined && (
                        <span className="text-slate-400">
                          Max DD: {(p.backtest.max_drawdown * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Action Buttons */}
                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <button
                      onClick={() => setRebalanceTarget(p)}
                      className="px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-medium text-white flex items-center gap-1.5 transition-colors cursor-pointer"
                    >
                      <ArrowRightLeft className="w-3.5 h-3.5" />
                      Rebalance
                    </button>

                    <button
                      onClick={() => handleExportCsv(p)}
                      className="px-2.5 py-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-xs text-slate-300 flex items-center gap-1.5 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      CSV
                    </button>

                    {confirmDeleteId === p._id ? (
                      <div className="inline-flex items-center gap-1.5 bg-rose-500/10 border border-rose-500/30 rounded-lg px-2 py-1">
                        <button
                          onClick={() => handleDelete(p._id)}
                          disabled={deletingId === p._id}
                          className="text-[11px] font-medium text-rose-400 hover:text-rose-300 cursor-pointer"
                        >
                          {deletingId === p._id ? "Deleting..." : "Confirm"}
                        </button>
                        <span className="text-slate-600">|</span>
                        <button
                          onClick={() => setConfirmDeleteId(null)}
                          className="text-[11px] text-slate-400 hover:text-slate-200 cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <button
                        onClick={() => setConfirmDeleteId(p._id)}
                        title="Delete portfolio"
                        className="p-1.5 rounded-lg bg-white/[0.04] hover:bg-rose-500/15 border border-white/[0.08] text-slate-400 hover:text-rose-400 transition-colors cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}

                    <button
                      onClick={() => setExpandedId(isExpanded ? null : p._id)}
                      className="px-2.5 py-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-xs text-slate-300 flex items-center gap-1 cursor-pointer"
                    >
                      {isExpanded ? (
                        <>
                          Hide <ChevronUp className="w-3.5 h-3.5" />
                        </>
                      ) : (
                        <>
                          Details <ChevronDown className="w-3.5 h-3.5" />
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* 90-Day Cooldown Status Strip */}
                <div className="px-5 pb-4">
                  <div className="flex items-center justify-between text-[11px] font-mono-num text-slate-400 mb-1">
                    <span className="flex items-center gap-1.5">
                      <Clock className="w-3 h-3 text-slate-500" />
                      {daysLeft === 0 ? (
                        <span className="text-emerald-400">
                          Eligible for scheduled rebalance ({ageDays}d held)
                        </span>
                      ) : (
                        <span>
                          90-day anti-churn window: {ageDays} / {COOLDOWN_DAYS} days ({daysLeft}d left)
                        </span>
                      )}
                    </span>
                    <span>
                      {p.rebalance_settings?.last_rebalanced
                        ? `Last rebalanced ${formatDate(p.rebalance_settings.last_rebalanced)}`
                        : `${history.length} rebalance${history.length === 1 ? "" : "s"}`}
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-white/[0.05] overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        daysLeft === 0 ? "bg-emerald-500" : "bg-blue-500/70"
                      }`}
                      style={{ width: `${cooldownPct}%` }}
                    />
                  </div>
                </div>

                {/* Expanded Holdings & History Drawer */}
                {isExpanded && (
                  <div className="border-t border-white/[0.08] bg-[#0B0E14]/50">
                    <div className="px-5 py-2.5 border-b border-white/[0.06] flex items-center justify-between">
                      <div className="inline-flex p-0.5 rounded-lg bg-[#111620] border border-white/[0.08]">
                        <button
                          onClick={() => setCardTab((m) => ({ ...m, [p._id]: "holdings" }))}
                          className={`px-3 py-1 rounded-md text-xs font-medium cursor-pointer ${
                            activeSubTab === "holdings"
                              ? "bg-blue-600 text-white"
                              : "text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          Holdings ({p.allocations.length})
                        </button>
                        <button
                          onClick={() => setCardTab((m) => ({ ...m, [p._id]: "history" }))}
                          className={`px-3 py-1 rounded-md text-xs font-medium flex items-center gap-1 cursor-pointer ${
                            activeSubTab === "history"
                              ? "bg-blue-600 text-white"
                              : "text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          <History className="w-3 h-3" />
                          History ({history.length})
                        </button>
                      </div>

                      {activeSubTab === "holdings" && (
                        <span className="text-[11px] text-slate-400 flex items-center gap-1">
                          <Sparkles className="w-3 h-3 text-blue-400" />
                          Click any equity to inspect SHAP drivers
                        </span>
                      )}
                    </div>

                    {activeSubTab === "holdings" ? (
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs">
                          <thead className="bg-white/[0.02] text-slate-400 uppercase tracking-wider text-[10px]">
                            <tr>
                              <th className="px-5 py-2.5">Ticker</th>
                              <th className="px-4 py-2.5">Type</th>
                              <th className="px-4 py-2.5 text-center">Bucket</th>
                              <th className="px-4 py-2.5 text-right">Weight</th>
                              <th className="px-5 py-2.5 text-right">Capital</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-white/[0.05]">
                            {p.allocations.map((a) => {
                              const isEquity = (a.type || "Equity") === "Equity";
                              return (
                                <tr
                                  key={a.ticker}
                                  onClick={() => isEquity && setInspectTicker(a.ticker)}
                                  className={
                                    isEquity
                                      ? "hover:bg-blue-600/10 cursor-pointer"
                                      : "hover:bg-white/[0.02]"
                                  }
                                >
                                  <td className="px-5 py-2 font-mono-num font-semibold text-slate-100">
                                    {a.ticker}
                                  </td>
                                  <td className="px-4 py-2 text-slate-400">{a.type || "Equity"}</td>
                                  <td className="px-4 py-2 text-center font-mono-num text-slate-400">
                                    {a.risk_bucket ?? "—"}
                                  </td>
                                  <td className="px-4 py-2 text-right font-mono-num text-slate-200">
                                    {a.weight_pct.toFixed(1)}%
                                  </td>
                                  <td className="px-5 py-2 text-right font-mono-num text-slate-200">
                                    {formatUsd(a.capital_allocated)}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    ) : history.length === 0 ? (
                      <div className="p-8 text-center text-xs text-slate-500">
                        No rebalance events recorded yet for this portfolio.
                      </div>
                    ) : (
                      <div className="p-5 space-y-3">
                        {history.map((h, idx) => (
                          <div
                            key={idx}
                            className="panel-elevated p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs"
                          >
                            <div className="flex items-center gap-2.5">
                              <span className="font-mono-num text-slate-200 font-medium">
                                {formatDate(h.date)}
                              </span>
                              <span className="px-2 py-0.5 rounded-full bg-blue-500/10 border border-blue-500/20 text-blue-300 text-[10px] uppercase">
                                {h.reason === "risk_profile_change"
                                  ? "Risk Profile Change"
                                  : "Scheduled"}
                              </span>
                            </div>
                            <div className="text-[11px] font-mono-num text-slate-400">
                              Replaced: {h.stocks_replaced?.length ?? 0} · Added:{" "}
                              {h.stocks_added?.length ?? 0}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </motion.div>
            );
          })}
        </div>
      )}

      {/* Rebalance Modal & SHAP Drawer */}
      <RebalanceModal
        portfolio={rebalanceTarget}
        onClose={() => setRebalanceTarget(null)}
        onApplied={loadPortfolios}
      />
      <ShapDrawer ticker={inspectTicker} onClose={() => setInspectTicker(null)} />
    </div>
  );
}