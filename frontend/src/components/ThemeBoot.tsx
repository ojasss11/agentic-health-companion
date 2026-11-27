"use client";

import { useLayoutEffect } from "react";

import { THEME_KEY } from "@/components/theme";

export function ThemeBoot() {
  useLayoutEffect(() => {
    const saved = localStorage.getItem(THEME_KEY);
    document.documentElement.classList.toggle("dark", saved === "dark");
  }, []);
  return null;
}
