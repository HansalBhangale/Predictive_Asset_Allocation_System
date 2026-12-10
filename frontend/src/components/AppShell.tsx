import React, { useEffect, useState } from "react";
import { NavLink, useNavigate } from "react-router-dom";
import { Activity, Briefcase, Layers, LogOut, PlusCircle } from "lucide-react";
import { apiFetch, type RegimeInfo } from "../lib/api";
import { useAuth } from "../context/AuthContext";

export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [regime, setRegime] = useState<RegimeInfo | null>(null);

  useEffect(() => {
    apiFetch<RegimeInfo>("/api/regime/current").then(setRegime).catch(() => {});
  }, []);

  const handleLogout = async () => {
    await logout();
    navigate("/signin");
  };

  const regimeBadgeClass =
    regime?.regime === "Risk-On"
      ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/25"
      : regime?.regime === "Risk-Off"
      ? "bg-rose-500/10 text-rose-400 border-rose-500/25"
      : "bg-amber-500/10 text-amber-400 border-amber-500/25";

  return (
    <div className="min-h-screen flex bg-[#0B0E14] text-slate-100">
      {/* Persistent Slim Sidebar */}
      <aside className="w-60 shrink-0 border-r border-white/[0.08] bg-[#0E121B] flex flex-col justify-between">
        <div>
          <div className="h-14 px-5 flex items-center gap-2.5 border-b border-white/[0.08]">
            <div className="w-7 h-7 rounded-md bg-blue-600 flex items-center justify-center">
              <Layers className="w-4 h-4 text-white" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight leading-none">PAAS</div>
              <div className="text-[11px] text-slate-400 mt-0.5">Quant Allocation</div>
            </div>
          </div>

          <nav className="p-3 space-y-1">
            <NavLink
              to="/builder"
              className={({ isActive }) =>
                `flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-blue-600/15 text-blue-400 border border-blue-500/20"
                    : "text-slate-400 hover:text-slate-100 hover:bg-white/[0.04]"
                }`
              }
            >
              <PlusCircle className="w-4 h-4" />
              Portfolio Builder
            </NavLink>

            <NavLink
              to="/portfolios"
              className={({ isActive }) =>
                `flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-blue-600/15 text-blue-400 border border-blue-500/20"
                    : "text-slate-400 hover:text-slate-100 hover:bg-white/[0.04]"
                }`
              }
            >
              <Briefcase className="w-4 h-4" />
              My Portfolios
            </NavLink>
          </nav>
        </div>

        {/* User Footer */}
        <div className="p-3 border-t border-white/[0.08]">
          <div className="px-3 py-2 rounded-lg bg-white/[0.03] mb-2">
            <div className="text-xs font-medium text-slate-200 truncate">{user?.name}</div>
            <div className="text-[11px] text-slate-400 truncate">{user?.email}</div>
          </div>
          <button
            onClick={handleLogout}
            className="w-full flex items-center gap-2 px-3 py-2 rounded-lg text-xs font-medium text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 transition-colors cursor-pointer"
          >
            <LogOut className="w-3.5 h-3.5" />
            Sign out
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Live Macro Regime Top Bar */}
        <header className="h-14 px-6 border-b border-white/[0.08] bg-[#0E121B]/80 backdrop-blur flex items-center justify-between">
          <div className="flex items-center gap-3 text-xs text-slate-400">
            <Activity className="w-3.5 h-3.5 text-slate-500" />
            <span className="uppercase tracking-wider font-medium text-slate-500">Macro Regime</span>
            {regime ? (
              <>
                <span className={`px-2 py-0.5 rounded-full border font-medium ${regimeBadgeClass}`}>
                  {regime.regime}
                </span>
                <span className="hidden sm:inline font-mono-num text-slate-300">
                  SPY/SMA200: {regime.sma200_ratio.toFixed(2)}x
                </span>
                <span className="hidden md:inline font-mono-num text-slate-300">
                  63D Vol: {(regime.vol_63d * 100).toFixed(1)}%
                </span>
                <span className="hidden lg:inline font-mono-num text-slate-400">
                  Blend {Math.round(regime.fund_weight * 100)}/{Math.round(regime.tech_weight * 100)} · Eq{" "}
                  {Math.round(regime.equity_exposure * 100)}%
                </span>
              </>
            ) : (
              <span className="text-slate-500">Loading market state...</span>
            )}
          </div>
        </header>

        <main className="flex-1 p-6 max-w-[1440px] w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}