"use client";

import { useChartPalette } from "@/components/theme";
import type { FeatureContribution, HeadPrediction } from "@/lib/types";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export function ContributionChart({
  contributions,
}: {
  contributions: FeatureContribution[];
}) {
  const palette = useChartPalette();
  const rows = contributions.map((item) => ({
    feature: featureLabel(item.feature),
    impact: item.impact,
    fill: item.impact > 0 ? palette.barUp : palette.barDown,
  }));
  return (
    <div className="h-64 min-w-0 w-full sm:h-80">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 16, top: 8, bottom: 8 }}>
          <CartesianGrid stroke={palette.grid} horizontal={false} />
          <XAxis type="number" tick={{ fill: palette.tick, fontSize: 12 }} />
          <YAxis
            type="category"
            dataKey="feature"
            width={92}
            tick={{ fill: palette.label, fontSize: 12 }}
          />
          <Tooltip
            formatter={(value) => [Number(value).toFixed(3), "Impact"]}
            cursor={{ fill: palette.cursor }}
            contentStyle={{ background: palette.surface, borderColor: palette.line, color: palette.label }}
            itemStyle={{ color: palette.label }}
          />
          <ReferenceLine x={0} stroke={palette.line} />
          <Bar dataKey="impact" radius={[0, 4, 4, 0]}>
            {rows.map((row) => (
              <Cell key={row.feature} fill={row.fill} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function RiskHeadChart({ heads }: { heads: HeadPrediction[] }) {
  const palette = useChartPalette();
  const rows = heads.map((head) => ({
    label: head.label,
    probability: head.probability,
    uncertainty_std: head.uncertainty_std,
    fill: head.is_elevated ? palette.barUp : palette.barDown,
  }));
  return (
    <div className="h-56 min-w-0 w-full sm:h-72">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ left: 0, right: 8, top: 16, bottom: 0 }}>
          <CartesianGrid stroke={palette.grid} vertical={false} />
          <XAxis dataKey="label" tick={{ fill: palette.label, fontSize: 12 }} />
          <YAxis domain={[0, 1]} tick={{ fill: palette.tick, fontSize: 12 }} />
          <Tooltip
            formatter={(value, name) => [
              Number(value).toFixed(3),
              name === "uncertainty_std" ? "SD" : "Probability",
            ]}
            contentStyle={{ background: palette.surface, borderColor: palette.line, color: palette.label }}
            itemStyle={{ color: palette.label }}
          />
          <ReferenceLine
            y={0.5}
            stroke={palette.warn}
            strokeDasharray="5 5"
            label={{ value: "Threshold 0.50", fill: palette.warn, fontSize: 12 }}
          />
          <Bar dataKey="probability" radius={[6, 6, 0, 0]}>
            {rows.map((row) => (
              <Cell key={row.label} fill={row.fill} />
            ))}
            <ErrorBar dataKey="uncertainty_std" width={6} stroke={palette.errorBar} strokeWidth={1.5} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function featureLabel(feature: string): string {
  const stripped = feature.startsWith("symptom_tfidf__")
    ? feature.slice("symptom_tfidf__".length)
    : feature;
  return stripped.replaceAll("_", " ");
}
