"use client";

import { useEffect, useState, type FormEvent } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { FairnessSkeleton, HistorySkeleton } from "@/components/LoadingSkeleton";
import { useChartPalette } from "@/components/theme";
import { getFairness, getHistory, retrainFromFeedback, runFederatedRound } from "@/lib/api";
import type {
  AgeBucket,
  ConditionId,
  FairnessDemographic,
  FederatedRoundMetrics,
  Gender,
  PredictionRecord,
  RetrainMetrics,
  TriageLevel,
} from "@/lib/types";

const DAY_MS = 86_400_000;
const GENDERS: Gender[] = ["female", "male", "other", "unknown"];
const AGE_BUCKETS: AgeBucket[] = ["0-17", "18-39", "40-64", "65-120"];

const TRIAGE_BADGE: Record<TriageLevel, string> = {
  "Self-Care": "bg-brand-soft text-brand",
  "Consult Doctor": "bg-warn-soft text-warn",
  Emergency: "bg-danger-soft text-danger",
};

interface TimelinePoint {
  time: number;
  label: string;
  observed: number | null;
  projected: number | null;
}

export default function HistoryPage() {
  const [draft, setDraft] = useState("demo-low");
  const [userId, setUserId] = useState("demo-low");
  const [reloadKey, setReloadKey] = useState(0);
  const [records, setRecords] = useState<PredictionRecord[] | null>(null);
  const [fairness, setFairness] = useState<FairnessDemographic[] | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [fairnessError, setFairnessError] = useState<string | null>(null);
  const [pending, setPending] = useState(true);
  const palette = useChartPalette();

  useEffect(() => {
    let cancelled = false;
    const id = userId.trim();

    const historyPromise = id
      ? getHistory(id)
      : Promise.resolve([] as PredictionRecord[]);

    Promise.allSettled([historyPromise, getFairness()]).then(([history, summary]) => {
      if (cancelled) {
        return;
      }
      if (!id) {
        setRecords([]);
        setHistoryError("Enter a user id to load visit history.");
      } else if (history.status === "fulfilled") {
        setRecords(history.value);
      } else {
        setRecords(null);
        setHistoryError(errorText(history.reason));
      }
      if (summary.status === "fulfilled") {
        setFairness(summary.value);
      } else {
        setFairness(null);
        setFairnessError(errorText(summary.reason));
      }
      setPending(false);
    });

    return () => {
      cancelled = true;
    };
  }, [userId, reloadKey]);

  function loadVisits(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const next = draft.trim();
    setPending(true);
    setHistoryError(null);
    setFairnessError(null);
    if (next === userId) {
      setReloadKey((current) => current + 1);
      return;
    }
    setUserId(next);
  }

  const anomalies = (records ?? []).filter((record) => record.explainability.anomaly_detected);
  const points = records && records.length > 0 ? timelinePoints(records) : [];

  return (
    <main className="mx-auto w-full min-w-0 max-w-6xl space-y-6 px-4 py-6 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold tracking-[0.16em] text-brand uppercase">
          Monitoring
        </p>
        <h1 className="mt-1 text-3xl font-semibold">History & Monitoring</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-muted">
          Saved maximum risk for one person, anomaly flags, prior visits, and the fairness summary.
        </p>
      </header>

      <form
        onSubmit={loadVisits}
        className="flex flex-col gap-3 rounded-2xl border border-line bg-surface p-4 sm:flex-row sm:items-end"
      >
        <label className="block flex-1 text-sm">
          <span className="mb-1 block font-medium">User ID</span>
          <input
            className="w-full rounded-lg border border-line bg-surface px-3 py-2 text-foreground outline-none focus:border-brand focus:ring-2 focus:ring-brand/20"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            autoComplete="off"
            spellCheck={false}
          />
        </label>
        <button
          type="submit"
          disabled={pending}
          className="rounded-xl bg-brand-strong px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-60"
        >
          {pending ? "Loading…" : "Load"}
        </button>
      </form>

      {historyError && !pending ? (
        <p className="rounded-xl border border-danger-line bg-danger-soft px-4 py-3 text-sm text-danger" role="alert">
          {historyError}
        </p>
      ) : null}

      {pending ? <HistorySkeleton /> : null}

      {!pending && records && records.length === 0 && !historyError ? (
        <p className="rounded-2xl border border-dashed border-line bg-surface px-5 py-8 text-sm text-muted">
          No saved visits for this user yet. Analyze a symptom visit to start the timeline.
        </p>
      ) : null}

      {!pending && records && records.length > 0 ? (
        <>
          <section className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(260px,0.8fr)]">
            <section className="animate-fade-rise min-w-0 rounded-2xl border border-line bg-surface p-4 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md">
              <h2 className="text-sm font-semibold">Maximum risk</h2>
              <p className="mt-1 text-xs text-muted">
                The solid line is saved maximum risk. The dashed line is the 7-day projection from the latest visit.
              </p>
              <div className="mt-3 h-64 min-w-0 w-full sm:h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={points} margin={{ left: 0, right: 12, top: 12, bottom: 0 }}>
                    <CartesianGrid stroke={palette.grid} vertical={false} />
                    <XAxis
                      dataKey="time"
                      type="number"
                      domain={["dataMin", "dataMax"]}
                      scale="time"
                      tickFormatter={(value) => axisLabel(Number(value))}
                      tick={{ fill: palette.tick, fontSize: 12 }}
                      minTickGap={28}
                    />
                    <YAxis
                      domain={[0, 1]}
                      tickFormatter={(value) => `${Math.round(Number(value) * 100)}%`}
                      tick={{ fill: palette.tick, fontSize: 12 }}
                      width={48}
                    />
                    <Tooltip content={<TimelineTooltip />} />
                    <Legend wrapperStyle={{ color: palette.label }} />
                    <Line
                      type="linear"
                      dataKey="observed"
                      name="Saved max risk"
                      stroke={palette.brand}
                      strokeWidth={2.5}
                      connectNulls
                      dot={{ r: 4, fill: palette.brand }}
                      isAnimationActive={false}
                    />
                    <Line
                      type="linear"
                      dataKey="projected"
                      name="7-day projection"
                      stroke={palette.warn}
                      strokeWidth={2.5}
                      strokeDasharray="6 4"
                      connectNulls
                      dot={{ r: 3, fill: palette.warn }}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="animate-fade-rise min-w-0 rounded-2xl border border-line bg-surface p-4 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md">
              <h2 className="text-sm font-semibold">Anomaly alerts</h2>
              {anomalies.length === 0 ? (
                <p className="mt-3 text-sm text-muted">No anomaly flags in these saved visits.</p>
              ) : (
                <div className="mt-3 space-y-2">
                  {anomalies.map((record) => (
                    <article
                      key={record.record_id}
                      className="animate-fade-rise rounded-xl border border-danger-line bg-danger-soft px-3 py-3 text-danger transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md"
                    >
                      <p className="text-xs font-semibold tracking-[0.12em] uppercase">Anomaly</p>
                      <p className="mt-1 text-xs">
                        {formatStamp(record.timestamp)} · {record.guidance.triage_level}
                      </p>
                      <p className="mt-2 text-sm leading-6">
                        {record.explainability.anomaly_reason ?? "Anomaly flagged."}
                      </p>
                    </article>
                  ))}
                </div>
              )}
            </section>
          </section>

          <details open className="animate-fade-rise rounded-2xl border border-line bg-surface transition-shadow duration-200 hover:shadow-md">
            <summary className="cursor-pointer px-4 py-3 text-sm font-semibold [&::-webkit-details-marker]:hidden">
              Prior visits ({records.length})
            </summary>
            <div className="overflow-x-auto border-t border-line">
              <table className="w-full min-w-[720px] text-left text-sm">
                <thead className="bg-background text-xs tracking-wide text-muted uppercase">
                  <tr>
                    <th className="px-4 py-2 font-semibold" scope="col">Timestamp</th>
                    <th className="px-4 py-2 font-semibold" scope="col">Triage</th>
                    <th className="px-4 py-2 font-semibold" scope="col">Max risk</th>
                    <th className="px-4 py-2 font-semibold" scope="col">Top conditions</th>
                    <th className="px-4 py-2 font-semibold" scope="col">Care pathway</th>
                  </tr>
                </thead>
                <tbody>
                  {records.map((record) => (
                    <tr key={record.record_id} className="border-t border-line-soft align-top">
                      <td className="px-4 py-3 whitespace-nowrap">{formatStamp(record.timestamp)}</td>
                      <td className="px-4 py-3">
                        <span
                          className={`inline-flex rounded-full px-2.5 py-1 text-xs font-semibold ${TRIAGE_BADGE[record.guidance.triage_level]}`}
                        >
                          {record.guidance.triage_level}
                        </span>
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap">{percent(record.max_risk)}</td>
                      <td className="px-4 py-3">{conditionSummary(record)}</td>
                      <td className="px-4 py-3 leading-6">{record.guidance.care_pathway}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      ) : null}

      <section className="animate-fade-rise rounded-2xl border border-line bg-surface p-4 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md">
        <h2 className="text-sm font-semibold">Fairness & Bias</h2>
        <p className="mt-1 text-xs leading-5 text-muted">
          Prediction counts and average maximum risk for every gender and age bucket. A dash means that group has no saved visits. Age and gender follow each profile&apos;s current values.
        </p>
        {pending ? <FairnessSkeleton /> : null}
        {!pending && fairnessError ? (
          <p className="mt-3 rounded-xl border border-danger-line bg-danger-soft px-4 py-3 text-sm text-danger" role="alert">
            {fairnessError}
          </p>
        ) : null}
        {!pending && fairness ? <FairnessGrid rows={fairness} /> : null}
      </section>

      <MlopsCard />
    </main>
  );
}

function MlopsCard() {
  const [federated, setFederated] = useState<FederatedRoundMetrics | null>(null);
  const [retrain, setRetrain] = useState<RetrainMetrics | null>(null);
  const [pending, setPending] = useState<"federated" | "retrain" | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function runFederated() {
    setPending("federated");
    setError(null);
    try {
      setFederated(await runFederatedRound());
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setPending(null);
    }
  }

  async function runRetrain() {
    setPending("retrain");
    setError(null);
    try {
      setRetrain(await retrainFromFeedback());
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setPending(null);
    }
  }

  return (
    <section className="animate-fade-rise rounded-2xl border border-line bg-surface p-4 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md">
      <h2 className="text-sm font-semibold">MLOps: Incremental & Federated Learning</h2>
      <p className="mt-1 text-xs leading-5 text-muted">
        A federated round averages head-weight deltas from synthetic client cohorts and leaves the checkpoint in place. Retrain fine-tunes the task heads on stored visits whose feedback is confirmed.
      </p>
      <div className="mt-3 flex flex-col gap-2 sm:flex-row">
        <button
          type="button"
          onClick={() => void runFederated()}
          disabled={pending !== null}
          className="rounded-xl bg-brand-strong px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-60"
        >
          {pending === "federated" ? "Running…" : "Federated round"}
        </button>
        <button
          type="button"
          onClick={() => void runRetrain()}
          disabled={pending !== null}
          className="rounded-xl border border-line bg-surface px-4 py-2 text-sm font-semibold text-foreground disabled:cursor-not-allowed disabled:opacity-60"
        >
          {pending === "retrain" ? "Running…" : "Retrain on feedback"}
        </button>
      </div>
      {error ? (
        <p className="mt-3 rounded-xl border border-danger-line bg-danger-soft px-4 py-3 text-sm text-danger" role="alert">
          {error}
        </p>
      ) : null}
      {federated ? <MetricBlock title="Federated round" value={federated} /> : null}
      {retrain ? <MetricBlock title="Incremental retrain" value={retrain} /> : null}
    </section>
  );
}

function MetricBlock({ title, value }: { title: string; value: object }) {
  return (
    <div className="mt-3">
      <h3 className="text-xs font-semibold tracking-wide text-muted uppercase">{title}</h3>
      <pre className="mt-1 overflow-x-auto rounded-xl bg-background p-3 text-xs leading-5 text-foreground">
        {JSON.stringify(value, null, 2)}
      </pre>
    </div>
  );
}

function FairnessGrid({ rows }: { rows: FairnessDemographic[] }) {
  const lookup = new Map(rows.map((row) => [`${row.gender}|${row.age_bucket}`, row]));
  return (
    <div className="mt-3 overflow-x-auto">
      <table className="w-full min-w-[640px] text-left text-sm">
        <thead className="bg-background text-xs tracking-wide text-muted uppercase">
          <tr>
            <th className="px-3 py-2 font-semibold" scope="col">Gender</th>
            {AGE_BUCKETS.map((bucket) => (
              <th key={bucket} className="px-3 py-2 font-semibold" scope="col">
                {bucket}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {GENDERS.map((gender) => (
            <tr key={gender} className="border-t border-line-soft">
              <th className="px-3 py-3 font-medium capitalize" scope="row">
                {gender}
              </th>
              {AGE_BUCKETS.map((bucket) => {
                const cell = lookup.get(`${gender}|${bucket}`);
                const empty = !cell || cell.prediction_count === 0 || cell.avg_max_risk === null;
                return (
                  <td key={bucket} className="px-3 py-3">
                    {empty || !cell || cell.avg_max_risk === null ? (
                      <span className="text-muted">—</span>
                    ) : (
                      <span>
                        <span className="block font-semibold">{cell.prediction_count}</span>
                        <span className="text-xs text-muted">{percent(cell.avg_max_risk)}</span>
                      </span>
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TimelineTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: Array<{
    name?: string;
    value?: number | string | null;
    payload?: TimelinePoint;
  }>;
}) {
  if (!active || !payload?.length) {
    return null;
  }
  const point = payload[0]?.payload;
  const rows = payload.filter((item) => item.value != null && item.value !== "");
  return (
    <div className="rounded-lg border border-line bg-surface px-3 py-2 text-xs shadow-sm">
      <p className="font-medium text-foreground">{point?.label}</p>
      {rows.map((item) => (
        <p key={String(item.name)} className="mt-1 text-muted">
          {item.name}: {percent(Number(item.value))}
        </p>
      ))}
    </div>
  );
}

function timelinePoints(records: PredictionRecord[]): TimelinePoint[] {
  const ordered = [...records].sort(
    (left, right) => Date.parse(left.timestamp) - Date.parse(right.timestamp),
  );
  const byTime = new Map<number, TimelinePoint>();
  for (const record of ordered) {
    const time = Date.parse(record.timestamp);
    if (Number.isNaN(time)) {
      continue;
    }
    byTime.set(time, {
      time,
      label: formatStamp(record.timestamp),
      observed: record.max_risk,
      projected: null,
    });
  }
  const latest = ordered[ordered.length - 1];
  if (!latest) {
    return [];
  }
  const anchor = Date.parse(latest.timestamp);
  if (!Number.isNaN(anchor)) {
    const existing = byTime.get(anchor);
    byTime.set(anchor, {
      time: anchor,
      label: existing?.label ?? formatStamp(latest.timestamp),
      observed: existing?.observed ?? latest.max_risk,
      projected: latest.max_risk,
    });
    latest.explainability.forecast_7d.forEach((value, index) => {
      const time = anchor + (index + 1) * DAY_MS;
      const prior = byTime.get(time);
      byTime.set(time, {
        time,
        label: formatStamp(new Date(time).toISOString()),
        observed: prior?.observed ?? null,
        projected: value,
      });
    });
  }
  return [...byTime.values()].sort((left, right) => left.time - right.time);
}

function conditionSummary(record: PredictionRecord): string {
  const ranked = Object.entries(record.condition_probabilities)
    .map(([id, probability]) => ({ id: id as ConditionId, probability }))
    .sort((left, right) => right.probability - left.probability);
  const elevated = ranked.filter((item) => item.probability >= 0.5);
  const chosen = elevated.length > 0 ? elevated : ranked.slice(0, 1);
  return chosen
    .map((item) => `${titleCase(item.id)} ${percent(item.probability)}`)
    .join(", ");
}

function formatStamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  const month = String(date.getUTCMonth() + 1).padStart(2, "0");
  const day = String(date.getUTCDate()).padStart(2, "0");
  const hours = String(date.getUTCHours()).padStart(2, "0");
  const minutes = String(date.getUTCMinutes()).padStart(2, "0");
  return `${date.getUTCFullYear()}-${month}-${day} ${hours}:${minutes} UTC`;
}

function axisLabel(time: number): string {
  const date = new Date(time);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  const month = date.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  return `${month} ${date.getUTCDate()}`;
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function titleCase(value: string): string {
  return value
    .replaceAll("_", " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

function errorText(reason: unknown): string {
  return reason instanceof Error ? reason.message : "The request failed.";
}
