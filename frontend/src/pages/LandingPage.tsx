import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { ArrowRight, ArrowUpRight, Moon, Sun } from "lucide-react";
import { useTheme } from "../context/ThemeContext";
type ProfileKey = "conservative" | "growth" | "aggressive";

interface SpecimenProfile {
  key: ProfileKey;
  score: number;
  label: string;
  mix: { equity: number; bond: number; cash: number };
  policyLabel: string;
  netReturn: string;
  policyReturn: string;
  alpha: string;
  sharpe: string;
  maxDD: string;
  spyDD: string;
  beta: string;
  note: string;
  // Normalized SVG path points (x: 0..320, y: 120..12)
  portPath: string;
  policyPath: string;
}

const SPECIMENS: Record<ProfileKey, SpecimenProfile> = {
  conservative: {
    key: "conservative",
    score: 25,
    label: "Conservative",
    mix: { equity: 45, bond: 50, cash: 5 },
    policyLabel: "45/50/5 SPY/AGG/Cash",
    netReturn: "8.4%",
    policyReturn: "8.1%",
    alpha: "+1.12%",
    sharpe: "0.73",
    maxDD: "-4.9%",
    spyDD: "-18.8%",
    beta: "0.23",
    note: "Capital-preservation mandate. Cuts equity drawdown by nearly three-quarters while edging out its risk-matched bond/equity policy.",
    portPath:
      "M 0 104 L 32 100 L 64 97 L 96 93 L 128 95 L 160 88 L 192 84 L 224 80 L 256 77 L 288 72 L 320 68",
    policyPath:
      "M 0 104 L 32 101 L 64 99 L 96 96 L 128 98 L 160 92 L 192 89 L 224 86 L 256 83 L 288 79 L 320 75",
  },
  growth: {
    key: "growth",
    score: 61,
    label: "Growth",
    mix: { equity: 80, bond: 17, cash: 3 },
    policyLabel: "80/17/3 SPY/AGG/Cash",
    netReturn: "13.9%",
    policyReturn: "13.2%",
    alpha: "+3.03%",
    sharpe: "0.72",
    maxDD: "-10.7%",
    spyDD: "-18.8%",
    beta: "0.52",
    note: "Risk-calibrated HRP conviction tilt across buckets 3–5. Captures 81% of bull-market upside on 52% of market beta.",
    portPath:
      "M 0 106 L 32 98 L 64 91 L 96 82 L 128 90 L 160 74 L 192 65 L 224 58 L 256 62 L 288 47 L 320 40",
    policyPath:
      "M 0 106 L 32 100 L 64 94 L 96 86 L 128 96 L 160 80 L 192 72 L 224 67 L 256 70 L 288 55 L 320 49",
  },
  aggressive: {
    key: "aggressive",
    score: 81,
    label: "Aggressive",
    mix: { equity: 90, bond: 8, cash: 2 },
    policyLabel: "90/8/2 SPY/AGG/Cash",
    netReturn: "18.7%",
    policyReturn: "15.9%",
    alpha: "+0.54%",
    sharpe: "0.66",
    maxDD: "-23.4%",
    spyDD: "-18.8%",
    beta: "1.07",
    note: "High-conviction equity sleeve concentrated in top-ranked buckets 4–5 with strict 20% single-name and 25% sector caps.",
    portPath:
      "M 0 108 L 32 95 L 64 81 L 96 63 L 128 84 L 160 56 L 192 46 L 224 38 L 256 49 L 288 26 L 320 18",
    policyPath:
      "M 0 108 L 32 99 L 64 90 L 96 79 L 128 92 L 160 72 L 192 63 L 224 56 L 256 61 L 288 42 L 320 35",
  },
};

const PILLARS = [
  {
    num: "01",
    tag: "ALLOCATION ENGINE",
    title: "HRP with Risk-Scaled Conviction",
    body: "Hierarchical Risk Parity builds the covariance backbone without fabricating expected-return inputs. A score-normalized tilt scales smoothly with investor risk tolerance while enforcing strict 20% stock and 25% sector caps.",
    stat: "0% Unconstrained Weights",
  },
  {
    num: "02",
    tag: "ATTRIBUTION LEDGER",
    title: "Matched-Policy Benchmarking",
    body: "Grading a 45% equity portfolio against 100% S&P 500 is bad math. Every backtest computes a matched SPY / AGG / Cash policy curve alongside S&P 500 and explicitly flags in-sample look-ahead boundaries.",
    stat: "Net of Slippage & BPS",
  },
  {
    num: "03",
    tag: "STRESS ARCHITECTURE",
    title: "Symmetric Fat-Tail Monte Carlo",
    body: "5,000 monthly Student-t (df = 5) paths apply identical Bayesian shrinkage across Portfolio, Policy, and SPY. Conservative, Base, and Optimistic tiers swap instantly with transparent assumed CAGRs and 10Y CVaR.",
    stat: "5,000 Paths · 4 Crisis Regimes",
  },
  {
    num: "04",
    tag: "GOVERNANCE & AUDIT",
    title: "90-Day Anti-Churn Discipline",
    body: "Saved portfolios enforce a 90-day holding window before scheduled drift rebalances unlock—preventing tax drag and signal whipsaw—with per-holding SHAP driver attribution and full trade blotters.",
    stat: "MongoDB Audit Trail",
  },
];

const AUDIT_COMPARISON = [
  {
    dimension: "Primary Benchmark",
    retail: "100% S&P 500 regardless of bond/cash weight",
    desk: "Risk-matched SPY / AGG / Cash policy + SPY reference",
  },
  {
    dimension: "Monte Carlo Shrinkage",
    retail: "Shrinks portfolio; projects raw bull SPY forever",
    desk: "Identical Bayesian shrinkage across all three curves",
  },
  {
    dimension: "Tail Distribution",
    retail: "Gaussian normal shocks (understates crashes)",
    desk: "Student-t (df = 5) fat tails + 2008 / 2020 / 2000 / 2022 replay",
  },
  {
    dimension: "Backtest Honesty",
    retail: "Presents static holdings as live strategy returns",
    desk: "Explicit in-sample look-ahead disclosure + net fee drag",
  },
  {
    dimension: "Regime Switching",
    retail: "Applies today's cash weight retroactively to all years",
    desk: "Point-in-time 200-SMA toggle shifted 1 day (zero lookahead)",
  },
];

export function LandingPage() {
  const [activeKey, setActiveKey] = useState<ProfileKey>("growth");
  const [regimeLabel, setRegimeLabel] = useState<string>("MACRO REGIME · 200-SMA MONITOR");
  const { isPaper, toggleTheme } = useTheme();
  useEffect(() => {
    let active = true;
    fetch("/api/regime")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!active || !data?.regime) return;
        const ratio =
          typeof data.sma200_ratio === "number" ? ` · SMA200 ${data.sma200_ratio.toFixed(3)}` : "";
        setRegimeLabel(`REGIME: ${String(data.regime).toUpperCase()}${ratio}`);
      })
      .catch(() => {
        /* Stay on neutral desk label if API is offline or auth-gated */
      });
    return () => {
      active = false;
    };
  }, []);

  const spec = SPECIMENS[activeKey];
  const hasToken = typeof window !== "undefined" && Boolean(localStorage.getItem("paas_token"));

  return (
    <div className="min-h-screen bg-[#0A0A09] text-[#F2EFE9]">
      {/* Editorial Top Masthead */}
      <header className="sticky top-0 z-30 bg-[#0A0A09]/95 backdrop-blur-sm border-b border-[#262622]">
        <div className="max-w-[1280px] mx-auto px-6 h-14 flex items-center justify-between">
          <Link to="/" className="flex items-center gap-3">
            <span className="w-2 h-2 bg-[#C8A96E] inline-block" />
            <span className="font-serif-display text-xl tracking-tight text-[#F2EFE9]">
              Meridian <span className="italic text-[#C8A96E]">Allocation</span>
            </span>
          </Link>

          <nav className="hidden md:flex items-center gap-7 text-xs tracking-wide text-[#A19E95]">
            <a href="#architecture" className="hover:text-[#F2EFE9] transition-colors">
              Architecture
            </a>
            <a href="#methodology" className="hover:text-[#F2EFE9] transition-colors">
              Audit Standard
            </a>
            <span className="h-3 w-px bg-[#262622]" />
            <span className="font-mono-num text-[10px] tracking-[0.14em] text-[#C8A96E]">
              {regimeLabel}
            </span>
          </nav>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={toggleTheme}
              title={isPaper ? "Switch to Matte Obsidian" : "Switch to Warm Paper"}
              className="px-2.5 py-1.5 border border-[var(--border-hairline)] hover:border-[var(--accent-brass)] rounded-[3px] text-[11px] font-mono-num text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] flex items-center gap-1.5 transition-colors cursor-pointer"
            >
              {isPaper ? <Moon className="w-3.5 h-3.5" /> : <Sun className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">{isPaper ? "Obsidian" : "Paper"}</span>
            </button>

            {!hasToken && (
              <Link
                to="/signin"
                className="px-3 py-1.5 text-xs text-[#A19E95] hover:text-[#F2EFE9] transition-colors"
              >
                Sign In
              </Link>
            )}
            <Link
              to={hasToken ? "/builder" : "/signin"}
              className="px-4 py-1.5 bg-[#F2EFE9] hover:bg-[#DEDAD0] text-[#0A0A09] text-xs font-medium rounded-[3px] flex items-center gap-1.5 transition-colors"
            >
              {hasToken ? "Open Desk" : "Launch Desk"}
              <ArrowUpRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>
      </header>

      {/* Asymmetric Editorial Hero */}
      <section className="border-b border-[#262622]">
        <div className="max-w-[1280px] mx-auto grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[#262622]">
          {/* Left Column: Thesis */}
          <div className="lg:col-span-7 px-6 py-16 lg:py-24 lg:pr-12 flex flex-col justify-between gap-12">
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35 }}
              className="space-y-6"
            >
              <div className="font-mono-num text-[11px] uppercase tracking-[0.18em] text-[#C8A96E]">
                Quantitative Portfolio Construction · v4.0
              </div>

              <h1 className="font-serif-display text-5xl sm:text-6xl lg:text-[68px] leading-[1.02] text-[#F2EFE9]">
                Disciplined capital allocation,{" "}
                <span className="italic text-[#A19E95]">graded honestly.</span>
              </h1>

              <p className="text-sm sm:text-[15px] leading-relaxed text-[#A19E95] max-w-xl">
                An institutional risk-allocation desk combining fundamental, technical, and
                macro-regime signals with Hierarchical Risk Parity, matched policy benchmarks, and
                symmetric fat-tailed stress testing.
              </p>

              <div className="pt-2 flex flex-wrap items-center gap-3">
                <Link
                  to={hasToken ? "/builder" : "/login"}
                  className="px-5 py-2.5 bg-[#F2EFE9] hover:bg-[#DEDAD0] text-[#0A0A09] text-xs font-medium tracking-wide rounded-[3px] inline-flex items-center gap-2 transition-colors"
                >
                  Build a Portfolio
                  <ArrowRight className="w-3.5 h-3.5" />
                </Link>
                <a
                  href="#methodology"
                  className="px-5 py-2.5 border border-[#3A3934] hover:border-[#C8A96E] text-[#F2EFE9] text-xs font-medium tracking-wide rounded-[3px] transition-colors"
                >
                  Inspect Audit Standard
                </a>
              </div>
            </motion.div>

            {/* Bottom Masthead Figures */}
            <div className="pt-8 border-t border-[#262622] grid grid-cols-3 gap-6">
              <div>
                <div className="font-mono-num text-xl text-[#F2EFE9]">20% / 25%</div>
                <div className="text-[11px] text-[#6F6D66] mt-0.5">Hard Stock &amp; Sector Caps</div>
              </div>
              <div>
                <div className="font-mono-num text-xl text-[#F2EFE9]">5,000</div>
                <div className="text-[11px] text-[#6F6D66] mt-0.5">Student-t Monte Carlo Paths</div>
              </div>
              <div>
                <div className="font-mono-num text-xl text-[#F2EFE9]">90 Days</div>
                <div className="text-[11px] text-[#6F6D66] mt-0.5">Anti-Churn Cooldown Lock</div>
              </div>
            </div>
          </div>

          {/* Right Column: Live Interactive Desk Specimen */}
          <div className="lg:col-span-5 bg-[#0E0E0D] px-6 py-10 lg:py-12 flex flex-col justify-between gap-6">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono-num text-[10px] uppercase tracking-[0.16em] text-[#6F6D66]">
                Desk Specimen · 2024–2026 Window
              </span>
              <div className="inline-flex border border-[#262622] rounded-[3px] p-0.5 bg-[#0A0A09]">
                {(["conservative", "growth", "aggressive"] as const).map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => setActiveKey(k)}
                    className={`px-2.5 py-1 text-[11px] capitalize rounded-[2px] transition-colors cursor-pointer ${
                      activeKey === k
                        ? "bg-[#F2EFE9] text-[#0A0A09] font-medium"
                        : "text-[#A19E95] hover:text-[#F2EFE9]"
                    }`}
                  >
                    {k}
                  </button>
                ))}
              </div>
            </div>

            {/* Profile Readout Header */}
            <div className="border border-[#262622] bg-[#111110] p-4 space-y-4 rounded-[3px]">
              <div className="flex items-baseline justify-between border-b border-[#262622] pb-3">
                <div>
                  <div className="font-mono-num text-[10px] uppercase tracking-[0.14em] text-[#C8A96E]">
                    Risk Score {spec.score}
                  </div>
                  <div className="font-serif-display text-2xl text-[#F2EFE9]">
                    {spec.label} Mandate
                  </div>
                </div>
                <div className="text-right">
                  <div className="font-mono-num text-2xl text-[#F2EFE9]">{spec.netReturn}</div>
                  <div className="font-mono-num text-[10px] text-[#34A875]">
                    CAPM Alpha {spec.alpha}
                  </div>
                </div>
              </div>

              {/* Minimal SVG Trajectory Preview */}
              <div>
                <div className="flex items-center justify-between text-[10px] font-mono-num text-[#6F6D66] mb-2">
                  <span>CUMULATIVE TRAJECTORY</span>
                  <div className="flex items-center gap-3">
                    <span className="flex items-center gap-1 text-[#F2EFE9]">
                      <span className="w-2.5 h-[1.5px] bg-[#F2EFE9] inline-block" /> Portfolio
                    </span>
                    <span className="flex items-center gap-1 text-[#C8A96E]">
                      <span className="w-2.5 h-[1.5px] bg-[#C8A96E] inline-block" /> Policy
                    </span>
                  </div>
                </div>
                <svg
                  viewBox="0 0 320 120"
                  className="w-full h-28 overflow-visible"
                  aria-label="Specimen cumulative curve"
                >
                  {[24, 56, 88].map((y) => (
                    <line
                      key={y}
                      x1="0"
                      y1={y}
                      x2="320"
                      y2={y}
                      stroke="#22221E"
                      strokeWidth="1"
                    />
                  ))}
                  <path
                    d={spec.policyPath}
                    fill="none"
                    stroke="#C8A96E"
                    strokeWidth="1.5"
                    strokeDasharray="4 3"
                  />
                  <path d={spec.portPath} fill="none" stroke="#F2EFE9" strokeWidth="2" />
                </svg>
              </div>

              {/* Sleeve Mix Bar */}
              <div className="space-y-1.5">
                <div className="flex justify-between font-mono-num text-[10px] text-[#A19E95]">
                  <span>EQ {spec.mix.equity}%</span>
                  <span>BOND {spec.mix.bond}%</span>
                  <span>CASH {spec.mix.cash}%</span>
                </div>
                <div className="h-1.5 w-full flex overflow-hidden bg-[#1D1D1A]">
                  <div className="bg-[#F2EFE9]" style={{ width: `${spec.mix.equity}%` }} />
                  <div className="bg-[#C8A96E]" style={{ width: `${spec.mix.bond}%` }} />
                  <div className="bg-[#4B4A44]" style={{ width: `${spec.mix.cash}%` }} />
                </div>
              </div>

              {/* Tabular Attribution Row */}
              <div className="grid grid-cols-3 gap-2 pt-2 border-t border-[#262622] font-mono-num">
                <div>
                  <div className="text-[10px] text-[#6F6D66]">POLICY</div>
                  <div className="text-xs text-[#C8A96E] mt-0.5">{spec.policyReturn}</div>
                </div>
                <div>
                  <div className="text-[10px] text-[#6F6D66]">MAX DD</div>
                  <div className="text-xs text-[#F2EFE9] mt-0.5">
                    {spec.maxDD} <span className="text-[#6F6D66]">/ {spec.spyDD}</span>
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-[#6F6D66]">BETA · SHARPE</div>
                  <div className="text-xs text-[#F2EFE9] mt-0.5">
                    {spec.beta} · {spec.sharpe}
                  </div>
                </div>
              </div>
            </div>

            <p className="text-xs leading-relaxed text-[#A19E95]">
              {spec.note}{" "}
              <span className="text-[#6F6D66]">
                (Policy: {spec.policyLabel}. Illustrative in-sample holdings specimen.)
              </span>
            </p>
          </div>
        </div>
      </section>

      {/* Monospace Specification Band */}
      <div className="border-b border-[#262622] bg-[#0E0E0D]">
        <div className="max-w-[1280px] mx-auto px-6 py-3.5 flex flex-wrap items-center justify-between gap-4 font-mono-num text-[10px] tracking-[0.16em] text-[#A19E95]">
          <span>01 · HRP + SCORE CONVICTION</span>
          <span className="text-[#3A3934]">/</span>
          <span>02 · MATCHED SPY/AGG POLICY</span>
          <span className="text-[#3A3934]">/</span>
          <span>03 · SYMMETRIC BAYESIAN MONTE CARLO</span>
          <span className="text-[#3A3934]">/</span>
          <span>04 · SHAP EXPLAINABILITY</span>
        </div>
      </div>

      {/* Architectural 2x2 Grid (No floating cards) */}
      <section id="architecture" className="border-b border-[#262622]">
        <div className="max-w-[1280px] mx-auto px-6 pt-16 pb-8">
          <div className="font-mono-num text-[11px] uppercase tracking-[0.16em] text-[#C8A96E]">
            System Architecture
          </div>
          <h2 className="font-serif-display text-4xl sm:text-5xl text-[#F2EFE9] mt-2">
            Built as a risk allocator, not a hype demo.
          </h2>
        </div>

        <div className="max-w-[1280px] mx-auto border-t border-[#262622] grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 divide-[#262622]">
          {PILLARS.map((p, idx) => (
            <div
              key={p.num}
              className={`p-8 lg:p-10 flex flex-col justify-between gap-6 ${
                idx % 2 === 1 ? "md:border-l border-[#262622]" : ""
              } ${idx >= 2 ? "md:border-t border-[#262622]" : ""}`}
            >
              <div className="space-y-3">
                <div className="flex items-center justify-between font-mono-num text-[11px]">
                  <span className="text-[#C8A96E]">{p.num}</span>
                  <span className="tracking-[0.14em] text-[#6F6D66]">{p.tag}</span>
                </div>
                <h3 className="font-serif-display text-3xl text-[#F2EFE9]">{p.title}</h3>
                <p className="text-sm leading-relaxed text-[#A19E95]">{p.body}</p>
              </div>
              <div className="pt-4 border-t border-[#262622] font-mono-num text-[11px] text-[#F2EFE9]">
                {p.stat}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Audit Comparison Ledger */}
      <section id="methodology" className="border-b border-[#262622]">
        <div className="max-w-[1280px] mx-auto px-6 py-16 lg:py-20 space-y-8">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
            <div>
              <div className="font-mono-num text-[11px] uppercase tracking-[0.16em] text-[#C8A96E]">
                Reporting Standard
              </div>
              <h2 className="font-serif-display text-4xl text-[#F2EFE9] mt-2">
                Why most portfolio dashboards mislead—and how this desk doesn&apos;t.
              </h2>
            </div>
            <p className="text-xs text-[#A19E95] max-w-sm">
              Every reporting flaw surfaced during quantitative auditing is enforced directly in the
              FastAPI analytics engine.
            </p>
          </div>

          <div className="border border-[#262622] bg-[#111110] overflow-x-auto rounded-[3px]">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#262622] font-mono-num text-[10px] uppercase tracking-[0.14em] text-[#6F6D66]">
                <tr>
                  <th className="px-5 py-3.5">Dimension</th>
                  <th className="px-5 py-3.5">Typical Retail Prototype</th>
                  <th className="px-5 py-3.5 text-[#C8A96E]">Meridian Desk Standard</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#262622]">
                {AUDIT_COMPARISON.map((row) => (
                  <tr key={row.dimension} className="hover:bg-[#171715] transition-colors">
                    <td className="px-5 py-4 font-mono-num font-medium text-[#F2EFE9]">
                      {row.dimension}
                    </td>
                    <td className="px-5 py-4 text-[#6F6D66]">{row.retail}</td>
                    <td className="px-5 py-4 text-[#F2EFE9]">{row.desk}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Closing CTA Band */}
      <section>
        <div className="max-w-[1280px] mx-auto px-6 py-16 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div>
            <h2 className="font-serif-display text-4xl text-[#F2EFE9]">
              Ready to construct and stress-test a mandate?
            </h2>
            <p className="text-sm text-[#A19E95] mt-1">
              Generate an allocation, inspect SHAP drivers, and track drift with 90-day governance.
            </p>
          </div>
          <Link
            to={hasToken ? "/builder" : "/login"}
            className="px-6 py-3 bg-[#F2EFE9] hover:bg-[#DEDAD0] text-[#0A0A09] text-xs font-medium tracking-wide rounded-[3px] inline-flex items-center gap-2 shrink-0 transition-colors"
          >
            Enter Allocation Desk
            <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        <footer className="border-t border-[#262622]">
          <div className="max-w-[1280px] mx-auto px-6 py-6 flex flex-wrap items-center justify-between gap-4 text-[11px] font-mono-num text-[#6F6D66]">
            <span>MERIDIAN ALLOCATION · QUANTITATIVE PORTFOLIO SYSTEM</span>
            <span>EDUCATIONAL &amp; RESEARCH USE ONLY · NOT INVESTMENT ADVICE</span>
          </div>
        </footer>
      </section>
    </div>
  );
}