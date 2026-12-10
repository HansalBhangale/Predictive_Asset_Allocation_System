import React, { useEffect, useState } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import {
  Briefcase,
  ChevronLeft,
  ChevronRight,
  LogOut,
  Moon,
  PlusCircle,
  Sun,
} from "lucide-react";
import { apiFetch, type RegimeInfo } from "../lib/api";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";

export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, logout } = useAuth();
  const { isPaper, toggleTheme } = useTheme();
  const navigate = useNavigate();

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [regime, setRegime] = useState<RegimeInfo | null>(null);

  useEffect(() => {
    apiFetch<RegimeInfo>("/api/regime/current").then(setRegime).catch(() => {});
  }, []);

  // Optional shortcut: Ctrl/Cmd + B to toggle sidebar
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        setSidebarOpen((open) => !open);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleLogout = async () => {
    await logout();
    navigate("/signin");
  };

  const regimeDotColor =
    regime?.regime === "Risk-On"
      ? "var(--accent-forest)"
      : regime?.regime === "Risk-Off"
      ? "var(--accent-crimson)"
      : "var(--accent-brass)";

  return (
    <div className="min-h-screen flex bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      {/* Docked Collapsible Sidebar (Pushes layout, never overlaps) */}
      <aside
        className={`sticky top-0 h-screen shrink-0 bg-[var(--bg-subtle)] overflow-hidden transition-[width] duration-200 ease-out ${
          sidebarOpen ? "w-60 border-r border-[var(--border-hairline)]" : "w-0 border-r-0"
        }`}
      >
        <div className="w-60 h-full flex flex-col justify-between">
          <div>
            {/* Brand Masthead + Collapse Arrow */}
            <div className="h-14 px-4 flex items-center justify-between border-b border-[var(--border-hairline)]">
              <Link to="/" className="flex items-center gap-2.5 min-w-0">
                <span className="w-2 h-2 bg-[var(--accent-brass)] shrink-0" />
                <div className="min-w-0">
                  <div className="font-serif-display text-lg leading-none text-[var(--ink-primary)]">
                    Meridian <span className="italic text-[var(--accent-brass)]">Desk</span>
                  </div>
                  <div className="font-mono-num text-[9px] uppercase tracking-[0.16em] text-[var(--ink-muted)] mt-1">
                    Quant Allocation
                  </div>
                </div>
              </Link>

              <button
                type="button"
                onClick={() => setSidebarOpen(false)}
                title="Collapse sidebar (Ctrl+B)"
                aria-label="Collapse sidebar"
                className="p-1 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--accent-brass)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] transition-colors cursor-pointer shrink-0"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
            </div>

            {/* Navigation */}
            <div className="px-3 pt-5 pb-2 font-mono-num text-[10px] uppercase tracking-[0.16em] text-[var(--ink-muted)]">
              Workspace
            </div>
            <nav className="px-3 space-y-1">
              <NavLink
                to="/builder"
                className={({ isActive }) =>
                  `flex items-center gap-2.5 px-3 py-2 rounded-[3px] text-xs font-medium border transition-colors ${
                    isActive
                      ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] border-[var(--border-strong)] border-l-2 border-l-[var(--accent-brass)]"
                      : "border-transparent text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-elevated)]"
                  }`
                }
              >
                <PlusCircle className="w-3.5 h-3.5" />
                Portfolio Builder
              </NavLink>

              <NavLink
                to="/portfolios"
                className={({ isActive }) =>
                  `flex items-center gap-2.5 px-3 py-2 rounded-[3px] text-xs font-medium border transition-colors ${
                    isActive
                      ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] border-[var(--border-strong)] border-l-2 border-l-[var(--accent-brass)]"
                      : "border-transparent text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-elevated)]"
                  }`
                }
              >
                <Briefcase className="w-3.5 h-3.5" />
                My Portfolios
              </NavLink>
            </nav>
          </div>

          {/* User Ledger Footer */}
          <div className="p-3 border-t border-[var(--border-hairline)] space-y-2">
            <div className="px-3 py-2.5 rounded-[3px] bg-[var(--bg-surface)] border border-[var(--border-hairline)]">
              <div className="text-xs font-medium text-[var(--ink-primary)] truncate">
                {user?.name || "Desk Operator"}
              </div>
              <div className="font-mono-num text-[10px] text-[var(--ink-muted)] truncate mt-0.5">
                {user?.email}
              </div>
            </div>

            <button
              type="button"
              onClick={handleLogout}
              className="w-full flex items-center gap-2 px-3 py-2 rounded-[3px] text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--accent-crimson)] hover:bg-[var(--bg-elevated)] transition-colors cursor-pointer"
            >
              <LogOut className="w-3.5 h-3.5" />
              Sign out
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content Area (Automatically expands when sidebar collapses) */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Live Macro Regime Top Bar */}
        <header className="sticky top-0 z-30 h-14 px-5 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 text-xs min-w-0">
            {!sidebarOpen && (
              <>
                <button
                  type="button"
                  onClick={() => setSidebarOpen(true)}
                  title="Open sidebar (Ctrl+B)"
                  aria-label="Open sidebar"
                  className="p-1 rounded-[3px] border border-[var(--border-hairline)] hover:border-[var(--accent-brass)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] transition-colors cursor-pointer shrink-0"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
                <span className="h-4 w-px bg-[var(--border-hairline)] shrink-0" />
              </>
            )}

            <span className="font-mono-num text-[10px] uppercase tracking-[0.16em] text-[var(--ink-muted)] shrink-0">
              Macro Regime
            </span>

            {regime ? (
              <div className="flex items-center gap-3 min-w-0">
                <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-[3px] border border-[var(--border-strong)] bg-[var(--bg-elevated)] font-mono-num text-[11px] font-medium text-[var(--ink-primary)] shrink-0">
                  <span
                    className="w-1.5 h-1.5 rounded-full"
                    style={{ backgroundColor: regimeDotColor }}
                  />
                  {regime.regime}
                </span>

                <span className="hidden sm:inline font-mono-num text-[11px] text-[var(--ink-secondary)]">
                  SPY/SMA200{" "}
                  <strong className="font-medium text-[var(--ink-primary)]">
                    {regime.sma200_ratio.toFixed(2)}x
                  </strong>
                </span>

                <span className="hidden md:inline text-[var(--border-strong)]">|</span>

                <span className="hidden md:inline font-mono-num text-[11px] text-[var(--ink-secondary)]">
                  63D Vol{" "}
                  <strong className="font-medium text-[var(--ink-primary)]">
                    {(regime.vol_63d * 100).toFixed(1)}%
                  </strong>
                </span>

                <span className="hidden lg:inline text-[var(--border-strong)]">|</span>

                <span className="hidden lg:inline font-mono-num text-[11px] text-[var(--ink-muted)]">
                  Blend {Math.round(regime.fund_weight * 100)}/{Math.round(regime.tech_weight * 100)} · Eq{" "}
                  {Math.round(regime.equity_exposure * 100)}%
                </span>
              </div>
            ) : (
              <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                Syncing market state...
              </span>
            )}
          </div>

          {/* Obsidian / Warm Paper Toggle */}
          <button
            type="button"
            onClick={toggleTheme}
            title={isPaper ? "Switch to Matte Obsidian" : "Switch to Warm Paper"}
            className="px-2.5 py-1.5 border border-[var(--border-hairline)] hover:border-[var(--accent-brass)] rounded-[3px] text-[11px] font-mono-num text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] flex items-center gap-1.5 transition-colors cursor-pointer shrink-0"
          >
            {isPaper ? <Moon className="w-3.5 h-3.5" /> : <Sun className="w-3.5 h-3.5" />}
            <span className="hidden sm:inline">{isPaper ? "Obsidian" : "Paper"}</span>
          </button>
        </header>

        <main className="flex-1 p-6 max-w-[1440px] w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}