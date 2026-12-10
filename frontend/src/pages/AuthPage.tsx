import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertCircle, ArrowLeft, ArrowRight, Moon, Sun } from "lucide-react";
import { motion } from "framer-motion";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";

const DESK_SPECS = [
  {
    code: "01",
    label: "Portfolio Construction",
    detail: "HRP covariance backbone with risk-scaled score conviction and 20% / 25% hard caps.",
  },
  {
    code: "02",
    label: "Honest Attribution",
    detail: "Matched SPY / AGG / Cash policy benchmarks alongside S&P 500 and explicit look-ahead flags.",
  },
  {
    code: "03",
    label: "Governance & Drift",
    detail: "Symmetric Student-t Monte Carlo projections and 90-day anti-churn rebalance discipline.",
  },
];

export function AuthPage({ mode }: { mode: "signin" | "signup" }) {
  const { login, register } = useAuth();
  const { isPaper, toggleTheme } = useTheme();
  const navigate = useNavigate();

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const isSignUp = mode === "signup";

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (isSignUp) {
        await register(name.trim(), email.trim(), password);
      } else {
        await login(email.trim(), password);
      }
      navigate("/builder");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--ink-primary)] grid grid-cols-1 lg:grid-cols-12">
      {/* Left Column: Editorial Desk Dossier */}
      <div className="hidden lg:flex lg:col-span-6 xl:col-span-7 border-r border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-12 flex-col justify-between">
        <div className="flex items-center justify-between">
          <Link to="/" className="flex items-center gap-2.5">
            <span className="w-2 h-2 bg-[var(--accent-brass)]" />
            <span className="font-serif-display text-2xl text-[var(--ink-primary)]">
              Meridian <span className="italic text-[var(--accent-brass)]">Allocation</span>
            </span>
          </Link>

          <Link
            to="/"
            className="inline-flex items-center gap-1.5 font-mono-num text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] transition-colors"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Overview
          </Link>
        </div>

        <div className="max-w-lg space-y-8">
          <div className="space-y-4">
            <div className="font-mono-num text-[10px] uppercase tracking-[0.18em] text-[var(--accent-brass)]">
              Institutional Workspace Access
            </div>
            <h2 className="font-serif-display text-5xl leading-[1.04] text-[var(--ink-primary)]">
              Construct mandates with{" "}
              <span className="italic text-[var(--ink-secondary)]">verifiable risk math.</span>
            </h2>
          </div>

          <div className="border-t border-[var(--border-hairline)] divide-y divide-[var(--border-hairline)]">
            {DESK_SPECS.map((item) => (
              <div key={item.code} className="py-4 flex items-start gap-4">
                <span className="font-mono-num text-xs text-[var(--accent-brass)] pt-0.5">
                  {item.code}
                </span>
                <div>
                  <div className="text-xs font-medium text-[var(--ink-primary)]">{item.label}</div>
                  <p className="text-xs text-[var(--ink-secondary)] mt-1 leading-relaxed">
                    {item.detail}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="font-mono-num text-[10px] uppercase tracking-[0.14em] text-[var(--ink-muted)]">
          MERIDIAN QUANT DESK · RESEARCH &amp; ANALYTICS ENVIRONMENT
        </div>
      </div>

      {/* Right Column: Credential Form */}
      <div className="lg:col-span-6 xl:col-span-5 flex flex-col justify-between p-6 sm:p-10">
        {/* Top Utility Strip */}
        <div className="flex items-center justify-between">
          <Link to="/" className="lg:hidden flex items-center gap-2">
            <span className="w-2 h-2 bg-[var(--accent-brass)]" />
            <span className="font-serif-display text-xl text-[var(--ink-primary)]">
              Meridian <span className="italic text-[var(--accent-brass)]">Allocation</span>
            </span>
          </Link>
          <div className="hidden lg:block" />

          <button
            type="button"
            onClick={toggleTheme}
            title={isPaper ? "Switch to Matte Obsidian" : "Switch to Warm Paper"}
            className="px-2.5 py-1.5 border border-[var(--border-hairline)] hover:border-[var(--accent-brass)] rounded-[3px] text-[11px] font-mono-num text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] flex items-center gap-1.5 transition-colors cursor-pointer"
          >
            {isPaper ? <Moon className="w-3.5 h-3.5" /> : <Sun className="w-3.5 h-3.5" />}
            <span>{isPaper ? "Obsidian" : "Paper"}</span>
          </button>
        </div>

        {/* Form Container */}
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.22 }}
          className="w-full max-w-sm mx-auto my-12"
        >
          <div className="font-mono-num text-[10px] uppercase tracking-[0.18em] text-[var(--accent-brass)]">
            {isSignUp ? "Operator Onboarding" : "Desk Authentication"}
          </div>
          <h1 className="font-serif-display text-4xl text-[var(--ink-primary)] mt-1.5">
            {isSignUp ? "Open a desk account" : "Sign in to your desk"}
          </h1>
          <p className="text-xs text-[var(--ink-secondary)] mt-2 mb-7 leading-relaxed">
            {isSignUp
              ? "Save calibrated mandates, run matched-policy backtests, and track 90-day rebalance drift."
              : "Enter your credentials to resume portfolio construction and rebalance monitoring."}
          </p>

          {error && (
            <div className="mb-5 p-3 rounded-[3px] border border-[var(--accent-crimson)]/40 bg-[var(--bg-elevated)] flex items-center gap-2 text-xs text-[var(--accent-crimson)]">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {isSignUp && (
              <div>
                <label className="block font-mono-num text-[10px] uppercase tracking-[0.14em] text-[var(--ink-secondary)] mb-1.5">
                  Full Name
                </label>
                <input
                  type="text"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Jane Smith"
                  className="w-full px-3.5 py-2.5 rounded-[3px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none focus:border-[var(--accent-brass)] transition-colors"
                />
              </div>
            )}

            <div>
              <label className="block font-mono-num text-[10px] uppercase tracking-[0.14em] text-[var(--ink-secondary)] mb-1.5">
                Email Address
              </label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@institution.com"
                className="w-full px-3.5 py-2.5 rounded-[3px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none focus:border-[var(--accent-brass)] transition-colors"
              />
            </div>

            <div>
              <label className="block font-mono-num text-[10px] uppercase tracking-[0.14em] text-[var(--ink-secondary)] mb-1.5">
                Password
              </label>
              <input
                type="password"
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Minimum 6 characters"
                className="w-full px-3.5 py-2.5 rounded-[3px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none focus:border-[var(--accent-brass)] transition-colors"
              />
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="w-full mt-2 py-2.5 px-4 rounded-[3px] bg-[var(--cta-bg)] hover:bg-[var(--cta-hover)] disabled:opacity-50 text-xs font-medium tracking-wide text-[var(--cta-ink)] flex items-center justify-center gap-2 transition-colors cursor-pointer"
            >
              {submitting ? "Authenticating..." : isSignUp ? "Create Account" : "Enter Workspace"}
              {!submitting && <ArrowRight className="w-3.5 h-3.5" />}
            </button>
          </form>

          <div className="mt-7 pt-5 border-t border-[var(--border-hairline)] text-center text-xs text-[var(--ink-secondary)]">
            {isSignUp ? (
              <>
                Already registered?{" "}
                <Link
                  to="/signin"
                  className="text-[var(--accent-brass)] hover:underline font-medium"
                >
                  Sign in
                </Link>
              </>
            ) : (
              <>
                Need workspace credentials?{" "}
                <Link
                  to="/signup"
                  className="text-[var(--accent-brass)] hover:underline font-medium"
                >
                  Create an account
                </Link>
              </>
            )}
          </div>
        </motion.div>

        <div className="text-center lg:text-right font-mono-num text-[10px] text-[var(--ink-muted)]">
          JWT SESSION · MONGODB PERSISTENCE
        </div>
      </div>
    </div>
  );
}