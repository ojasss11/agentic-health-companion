"use client";

import { useState, type ReactNode } from "react";

import { ContributionChart, RiskHeadChart } from "@/components/ContributionChart";
import { FeedbackButtons } from "@/components/FeedbackButtons";
import { AnalysisSkeleton } from "@/components/LoadingSkeleton";
import { NearbyHospitals } from "@/components/NearbyHospitals";
import { ProfileSidebar } from "@/components/ProfileSidebar";
import { RiskCard } from "@/components/RiskCard";
import { TriageBanner } from "@/components/TriageBanner";
import { VoiceInput } from "@/components/VoiceInput";
import { analyzeSymptoms } from "@/lib/api";
import type { ConditionId, PredictionRecord } from "@/lib/types";
import { EMPTY_FORM, PRESETS, toSymptomInput, type PresetName, type VisitForm } from "@/lib/visit-form";

const DISCLAIMER =
  "This guidance is decision support, not a diagnosis or a treatment plan. Seek in-person care for severe, worsening, or new red-flag symptoms.";

export default function Home() {
  const [form, setForm] = useState<VisitForm>(EMPTY_FORM);
  const [answer, setAnswer] = useState("");
  const [record, setRecord] = useState<PredictionRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  function applyPreset(name: PresetName) {
    setForm(PRESETS[name]);
    setAnswer("");
    setRecord(null);
    setError(null);
  }

  async function analyze(symptoms: string) {
    const built = toSymptomInput({ ...form, symptoms });
    if (!built.ok) {
      setError(built.error);
      return;
    }
    setPending(true);
    setError(null);
    try {
      const next = await analyzeSymptoms(built.input);
      setForm((current) => ({ ...current, symptoms }));
      setRecord(next);
      setAnswer("");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The visit could not be scored.");
    } finally {
      setPending(false);
    }
  }

  function reanalyze() {
    const note = answer.trim();
    if (!note) {
      setError("Enter an answer before re-analyzing.");
      return;
    }
    const symptoms = form.symptoms.trim();
    const combined = symptoms ? `${symptoms}\n${note}` : note;
    void analyze(combined);
  }

  const conditions = record ? rankedConditions(record.condition_probabilities) : [];
  const tests = record?.guidance.recommended_tests ?? [];
  const flags = record?.explainability.med_interaction_flags ?? [];
  const question = record?.guidance.clarifying_question;

  return (
    <div className="min-h-screen bg-background text-foreground lg:grid lg:grid-cols-[minmax(0,320px)_minmax(0,1fr)]">
      <ProfileSidebar form={form} onChange={setForm} onPreset={applyPreset} />
      <main className="mx-auto w-full min-w-0 max-w-6xl space-y-6 px-4 py-6 sm:px-6 lg:px-8">
        <header>
          <p className="text-xs font-semibold tracking-[0.16em] text-brand uppercase">
            Clinical decision support
          </p>
          <h1 className="mt-1 text-3xl font-semibold">Agentic Health Companion</h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-muted">
            Score one visit, review the four risk heads, and record whether the guidance helped.
          </p>
        </header>

        <section className="grid gap-4 rounded-2xl border border-line bg-surface p-5 lg:grid-cols-[minmax(0,1.4fr)_minmax(220px,0.8fr)]">
          <div className="text-sm">
            <div className="mb-1 flex items-start justify-between gap-3">
              <label htmlFor="symptoms" className="pt-1.5 font-medium">
                Symptoms
              </label>
              <VoiceInput
                value={form.symptoms}
                disabled={pending}
                onChange={(symptoms) => setForm((current) => ({ ...current, symptoms }))}
              />
            </div>
            <textarea
              id="symptoms"
              className="min-h-36 w-full rounded-xl border border-line bg-surface px-3 py-2 text-sm text-foreground outline-none placeholder:text-muted focus:border-brand focus:ring-2 focus:ring-brand/20"
              placeholder="Describe what the person is feeling."
              value={form.symptoms}
              onChange={(event) => setForm({ ...form, symptoms: event.target.value })}
            />
          </div>
          <div className="space-y-4">
            <label className="block text-sm">
              <span className="mb-1 flex justify-between font-medium">
                Severity <span>{form.severity}</span>
              </span>
              <input
                type="range"
                min={1}
                max={10}
                value={form.severity}
                onChange={(event) =>
                  setForm({ ...form, severity: Number(event.target.value) })
                }
                className="w-full accent-brand"
              />
            </label>
            <label className="block text-sm">
              <span className="mb-1 block font-medium">Duration (days)</span>
              <input
                className="w-full rounded-lg border border-line bg-surface px-3 py-2 text-foreground outline-none focus:border-brand"
                inputMode="numeric"
                value={form.durationDays}
                onChange={(event) => setForm({ ...form, durationDays: event.target.value })}
              />
            </label>
            <button
              type="button"
              disabled={pending}
              onClick={() => void analyze(form.symptoms)}
              className="w-full rounded-xl bg-brand-strong px-4 py-3 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-60"
            >
              {pending ? "Analyzing…" : "Analyze"}
            </button>
          </div>
        </section>

        {error ? (
          <p className="rounded-xl border border-danger-line bg-danger-soft px-4 py-3 text-sm text-danger" role="alert">
            {error}
          </p>
        ) : null}

        {pending ? (
          <AnalysisSkeleton />
        ) : record ? (
          <section className="animate-fade-rise space-y-4">
            <TriageBanner guidance={record.guidance} />
            {record.guidance.triage_level === "Emergency" ||
            record.guidance.triage_level === "Consult Doctor" ? (
              <NearbyHospitals />
            ) : null}
            {record.explainability.anomaly_detected && record.explainability.anomaly_reason ? (
              <p className="rounded-xl border border-warn-line bg-warn-soft px-4 py-3 text-sm text-warn">
                {record.explainability.anomaly_reason}
              </p>
            ) : null}
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {record.head_predictions.map((head) => (
                <RiskCard key={head.head} head={head} />
              ))}
            </div>
            <div className="grid min-w-0 gap-4 lg:grid-cols-2">
              <Card title="Risk heads" caption="Error bars are the Monte Carlo standard deviation.">
                <RiskHeadChart heads={record.head_predictions} />
              </Card>
              <Card title="Conditions">
                <div className="flex flex-wrap gap-2">
                  {conditions.map((item) => (
                    <span
                      key={item.id}
                      className={`rounded-full px-3 py-1 text-sm ${
                        item.probability >= 0.5
                          ? "bg-danger-soft text-danger"
                          : "bg-brand-soft text-brand"
                      }`}
                    >
                      {labelize(item.id)} {Math.round(item.probability * 100)}%
                    </span>
                  ))}
                </div>
                <h3 className="mt-5 text-sm font-semibold">Recommended tests</h3>
                {tests.length > 0 ? (
                  <div className="mt-2 flex flex-wrap gap-2">
                    {tests.map((test) => (
                      <span key={test} className="rounded-full bg-line-soft px-3 py-1 text-sm text-foreground">
                        {test}
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="mt-2 text-sm text-muted">No confirmatory tests suggested.</p>
                )}
              </Card>
            </div>
            <div className="grid min-w-0 gap-4 lg:grid-cols-2">
              <Card title="What moved the risk" caption="Positive bars increase the leading risk head.">
                <ContributionChart contributions={record.explainability.top_contributions} />
              </Card>
              <div className="space-y-4">
                <Card title="Counterfactual">
                  <p className="text-sm leading-6">{record.explainability.counterfactual_text}</p>
                </Card>
                {flags.length > 0 ? (
                  <div className="space-y-2">
                    {flags.map((flag) => (
                      <p
                        key={flag}
                        className="rounded-xl border border-warn-line bg-warn-soft px-4 py-3 text-sm text-warn"
                      >
                        {flag}
                      </p>
                    ))}
                  </div>
                ) : null}
                {question ? (
                  <Card title="Clarifying question">
                    <p className="text-sm leading-6">{question}</p>
                    <label className="mt-3 block text-sm">
                      <span className="mb-1 block font-medium">Your answer</span>
                      <input
                        className="w-full rounded-lg border border-line bg-surface px-3 py-2 text-foreground outline-none focus:border-brand"
                        value={answer}
                        placeholder="Add the missing detail"
                        onChange={(event) => setAnswer(event.target.value)}
                      />
                    </label>
                    <button
                      type="button"
                      disabled={pending}
                      onClick={reanalyze}
                      className="mt-3 rounded-xl bg-brand-strong px-4 py-2 text-sm font-semibold text-white disabled:opacity-60"
                    >
                      Re-analyze
                    </button>
                  </Card>
                ) : null}
                <Card title="Feedback">
                  <FeedbackButtons key={record.record_id} recordId={record.record_id} />
                </Card>
              </div>
            </div>
          </section>
        ) : (
          <p className="rounded-2xl border border-dashed border-line bg-surface px-5 py-8 text-sm text-muted">
            Choose a demo preset or describe the symptoms, then analyze the visit.
          </p>
        )}

        <footer className="border-t border-line pt-4 text-sm leading-6 text-muted">
          {record?.guidance.disclaimer ?? DISCLAIMER}
        </footer>
      </main>
    </div>
  );
}

function Card({
  title,
  caption,
  children,
}: {
  title: string;
  caption?: string;
  children: ReactNode;
}) {
  return (
    <section className="animate-fade-rise min-w-0 rounded-2xl border border-line bg-surface p-4 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md">
      <h2 className="text-sm font-semibold">{title}</h2>
      {caption ? <p className="mt-1 text-xs text-muted">{caption}</p> : null}
      <div className="mt-3">{children}</div>
    </section>
  );
}

function rankedConditions(probabilities: Record<ConditionId, number>) {
  return Object.entries(probabilities)
    .map(([id, probability]) => ({ id: id as ConditionId, probability }))
    .sort((left, right) => right.probability - left.probability);
}

function labelize(value: string): string {
  return value.replaceAll("_", " ");
}
