import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { X, Sparkles, Loader2 } from "lucide-react";
import { apiFetch } from "../lib/api";

interface Driver {
  feature: string;
  shap: number;
}

interface ExplanationData {
  fundamental?: Driver[];
  technical?: Driver[];
}

export function ShapDrawer({
  ticker,
  onClose,
}: {
  ticker: string | null;
  onClose: () => void;
}) {
  const [data, setData] = useState<ExplanationData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!ticker) return;
    setLoading(true);
    setError(null);
    setData(null);

    apiFetch<{ explanations: Record<string, ExplanationData> }>("/api/portfolio/explain", {
      method: "POST",
      body: JSON.stringify({ tickers: [ticker], top_k: 5 }),
    })
      .then((res) => setData(res.explanations?.[ticker] || {}))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load SHAP drivers"))
      .finally(() => setLoading(false));
  }, [ticker]);

  const renderDriverList = (title: string, drivers: Driver[] = []) => {
    const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.shap)), 0.0001);
    return (
      <div className="panel-elevated p-4">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
          {title}
        </h4>
        {drivers.length === 0 ? (
          <p className="text-xs text-slate-500">No feature drivers available.</p>
        ) : (
          <div className="space-y-3">
            {drivers.map((d) => {
              const positive = d.shap >= 0;
              const widthPct = Math.min(100, (Math.abs(d.shap) / maxAbs) * 100);
              return (
                <div key={d.feature}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-200 font-medium truncate pr-2">{d.feature}</span>
                    <span
                      className={`font-mono-num font-medium ${
                        positive ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      {positive ? "+" : ""}
                      {d.shap.toFixed(4)}
                    </span>
                  </div>
                  <div className="h-1.5 w-full bg-white/[0.06] rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        positive ? "bg-emerald-500" : "bg-rose-500"
                      }`}
                      style={{ width: `${widthPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  return (
    <AnimatePresence>
      {ticker && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 bg-black/60 backdrop-blur-xs z-40"
          />
          <motion.aside
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", damping: 28, stiffness: 300 }}
            className="fixed right-0 top-0 bottom-0 w-full max-w-md bg-[#0E121B] border-l border-white/[0.08] z-50 flex flex-col"
          >
            <div className="h-14 px-5 border-b border-white/[0.08] flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-blue-400" />
                <span className="text-sm font-semibold text-slate-100">
                  ML Feature Drivers — <span className="font-mono-num text-blue-400">{ticker}</span>
                </span>
              </div>
              <button
                onClick={onClose}
                className="p-1.5 rounded-md text-slate-400 hover:text-slate-100 hover:bg-white/[0.06] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-4">
              <p className="text-xs text-slate-400 leading-relaxed">
                SHAP (SHapley Additive exPlanations) values show which fundamental and technical
                signals pushed the ensemble model to select <strong className="text-slate-200">{ticker}</strong>.
              </p>

              {loading && (
                <div className="py-12 flex flex-col items-center justify-center text-slate-400 gap-2">
                  <Loader2 className="w-5 h-5 animate-spin text-blue-400" />
                  <span className="text-xs">Computing SHAP attributions...</span>
                </div>
              )}

              {error && (
                <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/25 text-xs text-rose-300">
                  {error}
                </div>
              )}

              {!loading && !error && data && (
                <>
                  {renderDriverList("Fundamental Drivers", data.fundamental)}
                  {renderDriverList("Technical Drivers", data.technical)}
                </>
              )}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}