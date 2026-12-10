import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

export type ThemeMode = "obsidian" | "paper";

interface ThemeContextValue {
  theme: ThemeMode;
  isPaper: boolean;
  toggleTheme: () => void;
  setTheme: (mode: ThemeMode) => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);
const STORAGE_KEY = "meridian_theme";

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<ThemeMode>(() => {
    if (typeof window === "undefined") return "obsidian";
    const saved = localStorage.getItem(STORAGE_KEY);
    return saved === "paper" ? "paper" : "obsidian";
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(STORAGE_KEY, theme);
  }, [theme]);

  const setTheme = (mode: ThemeMode) => setThemeState(mode);
  const toggleTheme = () => setThemeState((t) => (t === "obsidian" ? "paper" : "obsidian"));

  return (
    <ThemeContext.Provider
      value={{ theme, isPaper: theme === "paper", toggleTheme, setTheme }}
    >
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used inside <ThemeProvider>");
  }
  return ctx;
}

export function useChartTheme() {
  const { isPaper } = useTheme();
  if (isPaper) {
    return {
      primary: "#143A2B",       // Deep forest ink
      primaryFill: "rgba(20, 58, 43, 0.10)",
      brass: "#9A7432",         // Burnished brass (Matched Policy)
      muted: "#8C877C",         // Warm taupe (S&P 500)
      danger: "#B53D3D",        // Oxblood (Drawdown)
      dangerFill: "rgba(181, 61, 61, 0.12)",
      bandStroke: "rgba(20, 58, 43, 0.35)",
      bandFill: "rgba(20, 58, 43, 0.08)",
      floorStroke: "rgba(181, 61, 61, 0.45)",
      grid: "#E2DDD2",
      axis: "#6B665C",
      tooltipBg: "#FAF8F3",
      tooltipBorder: "#D4CEC1",
      tooltipText: "#1A1916",
    };
  }
  return {
    primary: "#F2EFE9",         // Warm chalk
    primaryFill: "rgba(242, 239, 233, 0.09)",
    brass: "#C8A96E",           // Muted brass (Matched Policy)
    muted: "#78756C",           // Stone (S&P 500)
    danger: "#D95D5D",          // Muted crimson (Drawdown)
    dangerFill: "rgba(217, 93, 93, 0.14)",
    bandStroke: "rgba(200, 169, 110, 0.40)",
    bandFill: "rgba(200, 169, 110, 0.10)",
    floorStroke: "rgba(217, 93, 93, 0.45)",
    grid: "#22221E",
    axis: "#78756C",
    tooltipBg: "#111110",
    tooltipBorder: "#2E2D28",
    tooltipText: "#F2EFE9",
  };
}