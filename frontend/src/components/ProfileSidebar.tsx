"use client";

import { useState, type ReactNode } from "react";

import type { Gender } from "@/lib/types";
import { PRESETS, type PresetName, type VisitForm } from "@/lib/visit-form";

const GENDERS: Gender[] = ["female", "male", "other", "unknown"];

const INPUT =
  "w-full rounded-lg border border-line bg-surface px-3 py-2 text-sm text-foreground outline-none placeholder:text-muted focus:border-brand focus:ring-2 focus:ring-brand/20";

type Props = {
  form: VisitForm;
  onChange: (form: VisitForm) => void;
  onPreset: (name: PresetName) => void;
};

export function ProfileSidebar({ form, onChange, onPreset }: Props) {
  const [open, setOpen] = useState(false);

  function update<K extends keyof VisitForm>(key: K, value: VisitForm[K]) {
    onChange({ ...form, [key]: value });
  }

  return (
    <aside className="border-b border-line bg-surface lg:sticky lg:top-0 lg:max-h-screen lg:overflow-y-auto lg:border-r lg:border-b-0">
      <button
        type="button"
        className="flex w-full items-center justify-between gap-3 px-5 py-4 text-left lg:hidden"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
      >
        <span>
          <span className="block text-xs font-semibold tracking-[0.16em] text-brand uppercase">
            Profile
          </span>
          <span className="mt-1 block text-lg font-semibold text-foreground">Visit context</span>
        </span>
        <span className="text-sm font-medium text-brand">{open ? "Hide" : "Show"}</span>
      </button>
      <div className={`${open ? "block" : "hidden"} space-y-6 p-5 lg:block`}>
        <div className="hidden lg:block">
          <p className="text-xs font-semibold tracking-[0.16em] text-brand uppercase">
            Profile
          </p>
          <h2 className="mt-1 text-lg font-semibold text-foreground">Visit context</h2>
        </div>

        <Field label="User ID">
          <input
            className={INPUT}
            value={form.userId}
            onChange={(event) => update("userId", event.target.value)}
            autoComplete="off"
          />
        </Field>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Age">
            <input
              className={INPUT}
              inputMode="numeric"
              value={form.age}
              onChange={(event) => update("age", event.target.value)}
            />
          </Field>
          <Field label="Gender">
            <select
              className={INPUT}
              value={form.gender}
              onChange={(event) => update("gender", event.target.value as Gender)}
            >
              {GENDERS.map((gender) => (
                <option key={gender} value={gender}>
                  {gender}
                </option>
              ))}
            </select>
          </Field>
        </div>
        <Field label="Chronic conditions">
          <input
            className={INPUT}
            value={form.chronicConditions}
            placeholder="Comma-separated"
            onChange={(event) => update("chronicConditions", event.target.value)}
          />
        </Field>
        <Field label="Medications">
          <input
            className={INPUT}
            value={form.medications}
            placeholder="Comma-separated"
            onChange={(event) => update("medications", event.target.value)}
          />
        </Field>
        <label className="flex items-center gap-2 text-sm text-foreground">
          <input
            type="checkbox"
            className="size-4 accent-brand"
            checked={form.localAdaptation}
            onChange={(event) => update("localAdaptation", event.target.checked)}
          />
          Local adaptation enabled
        </label>

        <section className="space-y-3 border-t border-line-soft pt-4">
          <label className="flex items-center gap-2 text-sm font-medium text-foreground">
            <input
              type="checkbox"
              className="size-4 accent-brand"
              checked={form.labsEnabled}
              onChange={(event) => update("labsEnabled", event.target.checked)}
            />
            Include lab values
          </label>
          <p className="text-xs text-muted">
            Labs stay omitted until this is turned on. Blank fields are not sent.
          </p>
          {form.labsEnabled ? (
            <div className="grid grid-cols-2 gap-3">
              <Field label="Glucose mg/dL">
                <input className={INPUT} inputMode="decimal" value={form.glucose} onChange={(event) => update("glucose", event.target.value)} />
              </Field>
              <Field label="Systolic BP">
                <input className={INPUT} inputMode="numeric" value={form.systolic} onChange={(event) => update("systolic", event.target.value)} />
              </Field>
              <Field label="Diastolic BP">
                <input className={INPUT} inputMode="numeric" value={form.diastolic} onChange={(event) => update("diastolic", event.target.value)} />
              </Field>
              <Field label="Heart rate">
                <input className={INPUT} inputMode="numeric" value={form.heartRate} onChange={(event) => update("heartRate", event.target.value)} />
              </Field>
              <Field label="SpO2 %">
                <input className={INPUT} inputMode="decimal" value={form.spo2} onChange={(event) => update("spo2", event.target.value)} />
              </Field>
              <Field label="CRP mg/L">
                <input className={INPUT} inputMode="decimal" value={form.crp} onChange={(event) => update("crp", event.target.value)} />
              </Field>
            </div>
          ) : null}
        </section>

        <section className="space-y-3 border-t border-line-soft pt-4">
          <h3 className="text-sm font-semibold text-foreground">Demo presets</h3>
          <p className="text-xs text-muted">Presets fill the form. Analyze scores the visit.</p>
          <div className="grid gap-2">
            <PresetButton label="Low Risk" onClick={() => onPreset("low")} active={sameVisit(form, PRESETS.low)} />
            <PresetButton label="High Uncertainty" onClick={() => onPreset("uncertain")} active={sameVisit(form, PRESETS.uncertain)} />
            <PresetButton label="Emergency Cardio" onClick={() => onPreset("emergency")} active={sameVisit(form, PRESETS.emergency)} />
          </div>
        </section>
      </div>
    </aside>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="block text-sm">
      <span className="mb-1 block font-medium text-ink-soft">{label}</span>
      {children}
    </label>
  );
}

function PresetButton({
  label,
  onClick,
  active,
}: {
  label: string;
  onClick: () => void;
  active: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`rounded-lg border px-3 py-2 text-left text-sm font-medium ${
        active
          ? "border-brand bg-brand-soft text-brand"
          : "border-line bg-surface text-foreground hover:border-brand"
      }`}
    >
      {label}
    </button>
  );
}

function sameVisit(form: VisitForm, preset: VisitForm): boolean {
  return form.userId === preset.userId && form.symptoms === preset.symptoms;
}
