import type { HeadPrediction } from "@/lib/types";

export function RiskCard({ head }: { head: HeadPrediction }) {
  const percent = Math.round(head.probability * 100);
  const bar = head.is_elevated ? "var(--bar-up)" : "var(--bar-down)";
  return (
    <article className="animate-fade-rise rounded-2xl border border-line bg-surface p-4 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md">
      <div className="flex items-start justify-between gap-2">
        <h3 className="text-sm font-semibold text-foreground">{head.label}</h3>
        <span
          className={`rounded-full px-2 py-0.5 text-xs font-medium ${
            head.is_uncertain ? "bg-warn-soft text-warn" : "bg-line-soft text-ink-soft"
          }`}
        >
          {head.is_uncertain ? "Uncertain" : "SD"} {head.uncertainty_std.toFixed(2)}
        </span>
      </div>
      <p className="mt-3 text-3xl font-semibold text-foreground">{percent}%</p>
      <div className="mt-3 h-2 overflow-hidden rounded-full bg-line-soft">
        <div
          className="h-full rounded-full"
          style={{ width: `${Math.min(100, Math.max(0, percent))}%`, background: bar }}
        />
      </div>
      <p className="mt-2 text-xs text-muted">
        {head.is_elevated ? "Elevated" : "Below 0.50"}
      </p>
    </article>
  );
}
