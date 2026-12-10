import { useState } from "react";
import { motion } from "framer-motion";
import {
  Download,
  Loader2,
  Play,
  Save,
  Check,
  Sparkles,
  TrendingUp,
  BarChart3,
  PieChart as PieIcon,
} from "lucide-react";
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer } from "recharts";
import { apiFetch, type RegimeInfo } from "../lib/api";
import { ShapDrawer } from "../components/ShapDrawer";
import { BacktestLab, type BacktestResult } from "../components/BacktestLab";
import { MonteCarloLab } from "../components/MonteCarloLab";

export interface AllocationRow {
  ticker: string;
  type?: "Equity" | "Bond" | string;
  weight_pct: number;
  capital_allocated: number;
  final_score?: number;
  composite_score?: number;
  score?: number;
  risk_bucket?: number | string;
  sentiment_score?: number;
}

export interface GeneratedResult {
  risk_score: number;
  risk_category: string;
  buckets: number[];
  bucket_weights: number[];
  regime: RegimeInfo;
  portfolio: {
    allocations: AllocationRow[];
    equity_weight: number;
    bond_weight?: number;
    cash_weight: number;
    n_holdings: number;
    n_stocks?: number;
    n_bonds?: number;
    sector_allocation?: Record<string, number>;
    signal_weights?: { fundamental: number; technical: number; sentiment: number };
  };
}

const CHART_COLORS = [
  "#2563EB", "#10B981", "#F59E0B", "#06B6D4", "#6366F1",
  "#EC4899", "#14B8A6", "#F97316", "#84CC16", "#64748B",
];

const PRESETS = [
  {
    label: "Conservative",
    values: { age: 62, education: "Master's", occupation: "Retired", income: "$55K-$90K", networth: "$700K-$2M", assets: "$500K-$1M", capital: 250000 },
  },
  {
    label: "Balanced",
    values: { age: 40, education: "Bachelor's", occupation: "Employee/Salaried", income: "$90K-$150K", networth: "$200K-$700K", assets: "$200K-$500K", capital: 100000 },
  },
  {
    label: "Growth",
    values: { age: 29, education: "Master's", occupation: "Employee/Salaried", income: "$150K-$250K", networth: "$200K-$700K", assets: "$200K-$500K", capital: 150000 },
  },
  {
    label: "Aggressive",
    values: { age: 24, education: "Bachelor's", occupation: "Self-Employed", income: "Over $250K", networth: "$700K-$2M", assets: "$1M-$2M", capital: 500000 },
  },
];

export function BuilderPage() {
  const [form, setForm] = useState({
    age: 35,
    education: "Bachelor's",
    occupation: "Employee/Salaried",
    income: "$90K-$150K",
    networth: "$200K-$700K",
    assets: "$200K-$500K",
    has_emergency: true,
    has_savings: true,
    has_mutual: true,
    has_retirement: true,
    capital: 100000,
    use_regime: true,
    use_sentiment: true,
  });

  const [result, setResult] = useState<GeneratedResult | null>(null);
  const [backtestResult, setBacktestResult] = useState<BacktestResult | null>(null);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"allocation" | "backtest" | "montecarlo">("allocation");
  const [inspectTicker, setInspectTicker] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);

  const handleGenerate = async () => {
    setGenerating(true);
    setError(null);
    setSaved(false);
    setBacktestResult(null);
    try {
      const res = await apiFetch<GeneratedResult>("/api/portfolio/generate", {
        method: "POST",
        body: JSON.stringify(form),
      });
      setResult(res);
      setActiveTab("allocation");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate portfolio");
    } finally {
      setGenerating(false);
    }
  };

  const handleSave = async () => {
    if (!result) return;
    setSaving(true);
    try {
      await apiFetch("/api/portfolios", {
        method: "POST",
        body: JSON.stringify({
          portfolio: result.portfolio,
          risk_score: result.risk_score,
          risk_category: result.risk_category,
          capital: form.capital,
          backtest: backtestResult ?? {},
        }),
      });
      setSaved(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save portfolio");
    } finally {
      setSaving(false);
    }
  };
  const handleExportCsv = () => {
    if (!result) return;
    const headers = ["Ticker", "Type", "Score", "Sentiment", "RiskBucket", "WeightPct", "CapitalUSD"];
    const rows = result.portfolio.allocations.map((a) => [
      a.ticker,
      a.type || "Equity",
      (a.final_score ?? a.composite_score ?? a.score ?? 0).toFixed(3),
      Math.round(a.sentiment_score ?? 50),
      a.risk_bucket ?? "-",
      a.weight_pct.toFixed(2),
      a.capital_allocated.toFixed(2),
    ]);
    const csv = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `paas_portfolio_${new Date().toISOString().slice(0, 10)}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const holdingsChartData = result
    ? [
        ...result.portfolio.allocations.slice(0, 10).map((a) => ({
          name: a.ticker,
          value: Number(a.weight_pct.toFixed(2)),
        })),
        ...(result.portfolio.cash_weight > 0
          ? [{ name: "Cash", value: Number(result.portfolio.cash_weight.toFixed(2)) }]
          : []),
      ]
    : [];

  const sectorChartData = result?.portfolio.sector_allocation
    ? Object.entries(result.portfolio.sector_allocation).map(([name, value]) => ({
        name,
        value: Number(value.toFixed(2)),
      }))
    : [];

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
      {/* Left Column: Investor Profiling Form */}
      <section className="xl:col-span-4 panel p-5 space-y-5">
        <div>
          <h2 className="text-base font-semibold text-slate-100">Investor Profile</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Select a preset or customize parameters to calibrate risk tolerance.
          </p>
        </div>

        {/* Preset Chips */}
        <div className="grid grid-cols-4 gap-1.5">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => setForm((f) => ({ ...f, ...p.values }))}
              className="py-1.5 px-2 rounded-md text-[11px] font-medium bg-white/[0.04] hover:bg-blue-600/20 hover:text-blue-300 border border-white/[0.08] text-slate-300 transition-colors cursor-pointer"
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="space-y-3.5 text-xs">
          <div>
            <div className="flex justify-between mb-1">
              <label className="text-slate-300 font-medium">Age</label>
              <span className="font-mono-num text-blue-400 font-semibold">{form.age}</span>
            </div>
            <input
              type="range"
              min={18}
              max={85}
              value={form.age}
              onChange={(e) => setForm({ ...form, age: Number(e.target.value) })}
              className="w-full accent-blue-600"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-slate-400 mb-1">Education</label>
              <select
                value={form.education}
                onChange={(e) => setForm({ ...form, education: e.target.value })}
                className="w-full px-2.5 py-2 rounded-lg bg-[#0B0E14] border border-white/[0.1] text-slate-100"
              >
                {["Less than High School", "High School/GED", "Some College", "Bachelor's", "Master's", "Doctoral"].map(
                  (o) => <option key={o}>{o}</option>
                )}
              </select>
            </div>

            <div>
              <label className="block text-slate-400 mb-1">Occupation</label>
              <select
                value={form.occupation}
                onChange={(e) => setForm({ ...form, occupation: e.target.value })}
                className="w-full px-2.5 py-2 rounded-lg bg-[#0B0E14] border border-white/[0.1] text-slate-100"
              >
                {["Employee/Salaried", "Self-Employed", "Retired", "Not Working/Student"].map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-slate-400 mb-1">Annual Income</label>
              <select
                value={form.income}
                onChange={(e) => setForm({ ...form, income: e.target.value })}
                className="w-full px-2.5 py-2 rounded-lg bg-[#0B0E14] border border-white/[0.1] text-slate-100"
              >
                {["Under $30K", "$30K-$55K", "$55K-$90K", "$90K-$150K", "$150K-$250K", "Over $250K"].map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-slate-400 mb-1">Net Worth</label>
              <select
                value={form.networth}
                onChange={(e) => setForm({ ...form, networth: e.target.value })}
                className="w-full px-2.5 py-2 rounded-lg bg-[#0B0E14] border border-white/[0.1] text-slate-100"
              >
                {["Under $30K", "$30K-$200K", "$200K-$700K", "$700K-$2M", "Over $2M"].map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-slate-400 mb-1">Total Assets</label>
              <select
                value={form.assets}
                onChange={(e) => setForm({ ...form, assets: e.target.value })}
                className="w-full px-2.5 py-2 rounded-lg bg-[#0B0E14] border border-white/[0.1] text-slate-100"
              >
                {["Under $30K", "$30K-$200K", "$200K-$500K", "$500K-$1M", "$1M-$2M", "Over $2M"].map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-slate-400 mb-1">Capital (USD)</label>
              <input
                type="number"
                min={1000}
                step={5000}
                value={form.capital}
                onChange={(e) => setForm({ ...form, capital: Number(e.target.value) })}
                className="w-full px-2.5 py-2 rounded-lg bg-[#0B0E14] border border-white/[0.1] text-slate-100 font-mono-num"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 pt-1">
            {[
              { key: "has_emergency", label: "Emergency Fund" },
              { key: "has_savings", label: "Savings Account" },
              { key: "has_mutual", label: "Mutual Funds" },
              { key: "has_retirement", label: "Retirement Acct" },
            ].map((item) => (
              <label key={item.key} className="flex items-center gap-2 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={form[item.key as keyof typeof form] as boolean}
                  onChange={(e) => setForm({ ...form, [item.key]: e.target.checked })}
                  className="accent-blue-600 rounded"
                />
                {item.label}
              </label>
            ))}
          </div>

          <div className="pt-2 border-t border-white/[0.08] space-y-2">
            <label className="flex items-center justify-between text-slate-300 cursor-pointer">
              <span>Macro Regime Tilting</span>
              <input
                type="checkbox"
                checked={form.use_regime}
                onChange={(e) => setForm({ ...form, use_regime: e.target.checked })}
                className="accent-blue-600"
              />
            </label>
            <label className="flex items-center justify-between text-slate-300 cursor-pointer">
              <span>Active 10% News Sentiment</span>
              <input
                type="checkbox"
                checked={form.use_sentiment}
                onChange={(e) => setForm({ ...form, use_sentiment: e.target.checked })}
                className="accent-blue-600"
              />
            </label>
          </div>
        </div>

        <button
          onClick={handleGenerate}
          disabled={generating}
          className="w-full py-2.5 px-4 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-sm font-medium text-white flex items-center justify-center gap-2 transition-colors cursor-pointer"
        >
          {generating ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              Running ML Pipeline...
            </>
          ) : (
            <>
              <Play className="w-4 h-4" />
              Generate Portfolio
            </>
          )}
        </button>

        {error && (
          <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/25 text-xs text-rose-300">
            {error}
          </div>
        )}
      </section>

      {/* Right Column: Tabbed Institutional Results Workspace */}
      <section className="xl:col-span-8 space-y-5">
        {!result ? (
          <div className="panel p-14 text-center">
            <PieIcon className="w-8 h-8 text-slate-600 mx-auto mb-3" />
            <h3 className="text-sm font-semibold text-slate-200">No Portfolio Generated Yet</h3>
            <p className="text-xs text-slate-400 mt-1 max-w-md mx-auto">
              Configure your investor profile on the left or pick a preset, then click{" "}
              <strong className="text-slate-200">Generate Portfolio</strong> to run the ensemble
              scoring and HRP optimizer.
            </p>
          </div>
        ) : (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            className="space-y-5"
          >
            {/* Top Action & Tab Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="inline-flex p-1 rounded-lg bg-[#111620] border border-white/[0.08]">
                {[
                  { id: "allocation", label: "Allocation", icon: PieIcon },
                  { id: "backtest", label: "Backtest vs S&P 500", icon: TrendingUp },
                  { id: "montecarlo", label: "Monte Carlo Lab", icon: BarChart3 },
                ].map((t) => (
                  <button
                    key={t.id}
                    onClick={() => setActiveTab(t.id as typeof activeTab)}
                    className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                      activeTab === t.id
                        ? "bg-blue-600 text-white"
                        : "text-slate-400 hover:text-slate-100"
                    }`}
                  >
                    <t.icon className="w-3.5 h-3.5" />
                    {t.label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={handleExportCsv}
                  className="px-3 py-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-xs font-medium text-slate-200 flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export CSV
                </button>
                <button
                  onClick={handleSave}
                  disabled={saving || saved}
                  className="px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-xs font-medium text-white flex items-center gap-1.5 cursor-pointer"
                >
                  {saved ? <Check className="w-3.5 h-3.5" /> : <Save className="w-3.5 h-3.5" />}
                  {saved ? "Saved" : saving ? "Saving..." : "Save Portfolio"}
                </button>
              </div>
            </div>

            {/* KPI Strip */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <div className="panel p-4">
                <div className="text-[11px] uppercase tracking-wider text-slate-400">Risk Score</div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-2xl font-semibold font-mono-num text-slate-100">
                    {result.risk_score.toFixed(0)}
                  </span>
                  <span className="text-xs text-blue-400 font-medium">{result.risk_category}</span>
                </div>
              </div>
              <div className="panel p-4">
                <div className="text-[11px] uppercase tracking-wider text-slate-400">Capital</div>
                <div className="mt-1 text-2xl font-semibold font-mono-num text-slate-100">
                  ${form.capital.toLocaleString()}
                </div>
              </div>
              <div className="panel p-4">
                <div className="text-[11px] uppercase tracking-wider text-slate-400">Holdings</div>
                <div className="mt-1 text-2xl font-semibold font-mono-num text-slate-100">
                  {result.portfolio.n_holdings}
                  <span className="text-xs text-slate-400 font-normal ml-1.5">
                    ({result.portfolio.n_stocks ?? 0} Eq / {result.portfolio.n_bonds ?? 0} Bond)
                  </span>
                </div>
              </div>
              <div className="panel p-4">
                <div className="text-[11px] uppercase tracking-wider text-slate-400">Signal Blend</div>
                <div className="mt-1 text-sm font-mono-num text-slate-200">
                  {result.portfolio.signal_weights
                    ? `F ${Math.round(result.portfolio.signal_weights.fundamental * 100)}% · T ${Math.round(
                        result.portfolio.signal_weights.technical * 100
                      )}% · S ${Math.round(result.portfolio.signal_weights.sentiment * 100)}%`
                    : "50% / 50%"}
                </div>
              </div>
            </div>

            {activeTab === "allocation" && (
              <div className="space-y-5">
                {/* Asset Class Glide Path Bar */}
                <div className="panel p-4">
                  <div className="flex justify-between text-xs mb-2">
                    <span className="font-medium text-slate-300">Asset Class Mix</span>
                    <span className="font-mono-num text-slate-400">
                      Equity {result.portfolio.equity_weight.toFixed(1)}% · Bonds{" "}
                      {(result.portfolio.bond_weight ?? 0).toFixed(1)}% · Cash{" "}
                      {result.portfolio.cash_weight.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2.5 w-full rounded-full overflow-hidden flex bg-white/[0.06]">
                    <div
                      className="bg-blue-600 h-full"
                      style={{ width: `${result.portfolio.equity_weight}%` }}
                    />
                    <div
                      className="bg-teal-500 h-full"
                      style={{ width: `${result.portfolio.bond_weight ?? 0}%` }}
                    />
                    <div
                      className="bg-slate-500 h-full"
                      style={{ width: `${result.portfolio.cash_weight}%` }}
                    />
                  </div>
                </div>

                {/* Donut Charts */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="panel p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                      Top Holdings Weight
                    </h3>
                    <div className="h-56">
                      <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                          <Pie
                            data={holdingsChartData}
                            dataKey="value"
                            nameKey="name"
                            innerRadius={55}
                            outerRadius={82}
                            paddingAngle={2}
                          >
                            {holdingsChartData.map((_, idx) => (
                              <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                            ))}
                          </Pie>
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#111620",
                              border: "1px solid rgba(255,255,255,0.1)",
                              borderRadius: "8px",
                              fontSize: "12px",
                            }}
                            formatter={(val) => [`${val}%`, "Weight"]}
                          />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="panel p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                      Sector Diversification
                    </h3>
                    <div className="h-56">
                      <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                          <Pie
                            data={sectorChartData}
                            dataKey="value"
                            nameKey="name"
                            innerRadius={55}
                            outerRadius={82}
                            paddingAngle={2}
                          >
                            {sectorChartData.map((_, idx) => (
                              <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                            ))}
                          </Pie>
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#111620",
                              border: "1px solid rgba(255,255,255,0.1)",
                              borderRadius: "8px",
                              fontSize: "12px",
                            }}
                            formatter={(val) => [`${val}%`, "Sector"]}
                          />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>

                {/* Holdings Table */}
                <div className="panel overflow-hidden">
                  <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                      Holdings Breakdown
                    </h3>
                    <span className="text-[11px] text-slate-400 flex items-center gap-1">
                      <Sparkles className="w-3 h-3 text-blue-400" />
                      Click any equity row to inspect SHAP drivers
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-white/[0.02] text-slate-400 uppercase tracking-wider text-[10px]">
                        <tr>
                          <th className="px-4 py-2.5">Ticker</th>
                          <th className="px-4 py-2.5">Type</th>
                          <th className="px-4 py-2.5 text-right">Score</th>
                          <th className="px-4 py-2.5 text-center">Sentiment</th>
                          <th className="px-4 py-2.5 text-center">Bucket</th>
                          <th className="px-4 py-2.5 text-right">Weight</th>
                          <th className="px-4 py-2.5 text-right">Capital</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.06]">
                        {result.portfolio.allocations.map((row) => {
                          const isEquity = (row.type || "Equity") === "Equity";
                          const sent = Math.round(row.sentiment_score ?? 50);
                          const sentColor =
                            sent > 55
                              ? "text-emerald-400 bg-emerald-500/10"
                              : sent < 45
                              ? "text-rose-400 bg-rose-500/10"
                              : "text-slate-300 bg-white/[0.05]";
                          return (
                            <tr
                              key={row.ticker}
                              onClick={() => isEquity && setInspectTicker(row.ticker)}
                              className={`transition-colors ${
                                isEquity ? "hover:bg-blue-600/10 cursor-pointer" : "hover:bg-white/[0.02]"
                              }`}
                            >
                              <td className="px-4 py-2.5 font-mono-num font-semibold text-slate-100">
                                {row.ticker}
                              </td>
                              <td className="px-4 py-2.5 text-slate-400">{row.type || "Equity"}</td>
                              <td className="px-4 py-2.5 text-right font-mono-num text-slate-200">
                                {(row.final_score ?? row.composite_score ?? row.score ?? 0).toFixed(3)}
                              </td>
                              <td className="px-4 py-2.5 text-center">
                                <span className={`px-2 py-0.5 rounded-full font-mono-num text-[11px] ${sentColor}`}>
                                  {sent}
                                </span>
                              </td>
                              <td className="px-4 py-2.5 text-center font-mono-num text-slate-400">
                                {row.risk_bucket ?? "—"}
                              </td>
                              <td className="px-4 py-2.5 text-right font-mono-num text-slate-100">
                                {row.weight_pct.toFixed(1)}%
                              </td>
                              <td className="px-4 py-2.5 text-right font-mono-num text-slate-200">
                                ${Math.round(row.capital_allocated).toLocaleString()}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {activeTab === "backtest" && (
              <BacktestLab
                portfolio={result.portfolio}
                useRegime={form.use_regime}
                cachedResult={backtestResult}
                onComplete={setBacktestResult}
                riskScore={result.risk_score}
                capital={form.capital}
              />
            )}

            {activeTab === "montecarlo" && (
                <MonteCarloLab capital={form.capital} backtest={backtestResult} />
            )}
          </motion.div>
        )}
      </section>

      {/* Interactive SHAP Slide-Over Drawer */}
      <ShapDrawer ticker={inspectTicker} onClose={() => setInspectTicker(null)} />
    </div>
  );
}