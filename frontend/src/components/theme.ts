"use client";

import { useEffect, useState } from "react";

export const THEME_KEY = "hc-theme";
export const THEME_EVENT = "hc-theme";

export type ThemeName = "light" | "dark";

export interface ChartPalette {
  grid: string;
  tick: string;
  label: string;
  cursor: string;
  surface: string;
  brand: string;
  warn: string;
  line: string;
  barUp: string;
  barDown: string;
  errorBar: string;
}

const FALLBACK: ChartPalette = {
  grid: "#E4EEEC",
  tick: "#5C6B73",
  label: "#14202B",
  cursor: "#F4F7F6",
  surface: "#FFFFFF",
  brand: "#0F6E56",
  warn: "#7A4E00",
  line: "#D5DEE0",
  barUp: "#9B2335",
  barDown: "#0F6E56",
  errorBar: "#3D4C57",
};

export function applyTheme(theme: ThemeName) {
  document.documentElement.classList.toggle("dark", theme === "dark");
  localStorage.setItem(THEME_KEY, theme);
  window.dispatchEvent(new Event(THEME_EVENT));
}

export function useChartPalette(): ChartPalette {
  const [palette, setPalette] = useState<ChartPalette>(FALLBACK);

  useEffect(() => {
    const read = () => setPalette(readPalette());
    read();
    window.addEventListener(THEME_EVENT, read);
    return () => window.removeEventListener(THEME_EVENT, read);
  }, []);

  return palette;
}

function readPalette(): ChartPalette {
  const style = getComputedStyle(document.documentElement);
  const pick = (name: string, fallback: string) => style.getPropertyValue(name).trim() || fallback;
  return {
    grid: pick("--chart-grid", FALLBACK.grid),
    tick: pick("--chart-tick", FALLBACK.tick),
    label: pick("--chart-label", FALLBACK.label),
    cursor: pick("--chart-cursor", FALLBACK.cursor),
    surface: pick("--surface", FALLBACK.surface),
    brand: pick("--bar-down", FALLBACK.barDown),
    warn: pick("--warn", FALLBACK.warn),
    line: pick("--line", FALLBACK.line),
    barUp: pick("--bar-up", FALLBACK.barUp),
    barDown: pick("--bar-down", FALLBACK.barDown),
    errorBar: pick("--chart-error", FALLBACK.errorBar),
  };
}
