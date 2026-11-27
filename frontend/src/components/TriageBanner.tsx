import type { AgentGuidance, TriageLevel } from "@/lib/types";

const STYLES: Record<TriageLevel, { background: string; color: string; border: string }> = {
  "Self-Care": {
    background: "var(--brand-soft)",
    color: "var(--brand)",
    border: "var(--brand-line)",
  },
  "Consult Doctor": {
    background: "var(--warn-soft)",
    color: "var(--warn)",
    border: "var(--warn-line)",
  },
  Emergency: {
    background: "var(--danger-soft)",
    color: "var(--danger)",
    border: "var(--danger-line)",
  },
};

export function TriageBanner({ guidance }: { guidance: AgentGuidance }) {
  const tone = STYLES[guidance.triage_level];
  return (
    <section
      className="animate-fade-rise rounded-2xl border px-5 py-4 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md"
      style={{ background: tone.background, color: tone.color, borderColor: tone.border }}
    >
      <p className="text-xs font-semibold tracking-[0.14em] uppercase">Triage</p>
      <h2 className="mt-1 text-2xl font-semibold">{guidance.triage_level}</h2>
      <p className="mt-2 text-sm leading-6">{guidance.confidence_note}</p>
      <p className="mt-2 text-sm leading-6">
        <span className="font-semibold">Next step. </span>
        {guidance.care_pathway}
      </p>
    </section>
  );
}
