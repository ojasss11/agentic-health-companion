import type { Gender, LabValues, SymptomInput, UserProfile } from "./types";

export type VisitForm = {
  userId: string;
  age: string;
  gender: Gender;
  chronicConditions: string;
  medications: string;
  localAdaptation: boolean;
  labsEnabled: boolean;
  glucose: string;
  systolic: string;
  diastolic: string;
  heartRate: string;
  spo2: string;
  crp: string;
  symptoms: string;
  severity: number;
  durationDays: string;
};

export type PresetName = "low" | "uncertain" | "emergency";

export const EMPTY_FORM: VisitForm = {
  userId: "demo-user",
  age: "40",
  gender: "female",
  chronicConditions: "",
  medications: "",
  localAdaptation: false,
  labsEnabled: false,
  glucose: "",
  systolic: "",
  diastolic: "",
  heartRate: "",
  spo2: "",
  crp: "",
  symptoms: "",
  severity: 3,
  durationDays: "1",
};

export const PRESETS: Record<PresetName, VisitForm> = {
  low: {
    ...EMPTY_FORM,
    userId: "demo-low",
    age: "34",
    gender: "female",
    symptoms: "mild headache after a long workday",
    severity: 2,
    durationDays: "1",
  },
  uncertain: {
    ...EMPTY_FORM,
    userId: "demo-uncertain",
    age: "48",
    gender: "male",
    medications: "acetaminophen",
    symptoms:
      "brief lightheadedness when standing up too fast and increased thirst with fatigue after meals",
    severity: 5,
    durationDays: "4",
  },
  emergency: {
    ...EMPTY_FORM,
    userId: "demo-emergency",
    age: "67",
    gender: "male",
    chronicConditions: "atrial fibrillation",
    medications: "metoprolol",
    labsEnabled: true,
    systolic: "168",
    diastolic: "98",
    heartRate: "112",
    symptoms: "crushing chest pain radiating to the left arm with sweating",
    severity: 8,
    durationDays: "1",
  },
};

const ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;

export function toSymptomInput(
  form: VisitForm,
): { ok: true; input: SymptomInput } | { ok: false; error: string } {
  const userId = form.userId.trim();
  if (!ID_PATTERN.test(userId)) {
    return {
      ok: false,
      error: "User ID must start with a letter or digit and stay within 64 characters.",
    };
  }
  const age = wholeNumber(form.age, "Age");
  if (typeof age !== "number") return { ok: false, error: age };
  if (age < 0 || age > 120) {
    return { ok: false, error: "Age must be between 0 and 120." };
  }
  const symptoms = form.symptoms.trim();
  if (!symptoms) return { ok: false, error: "Enter a symptom description." };
  if (symptoms.length > 4000) {
    return { ok: false, error: "Symptoms must be 4000 characters or fewer." };
  }
  if (!Number.isInteger(form.severity) || form.severity < 1 || form.severity > 10) {
    return { ok: false, error: "Severity must be a whole number from 1 to 10." };
  }
  const duration = wholeNumber(form.durationDays, "Duration");
  if (typeof duration !== "number") return { ok: false, error: duration };
  if (duration < 0 || duration > 120 * 365) {
    return { ok: false, error: "Duration must be between 0 and 43800 days." };
  }

  const profile: UserProfile = {
    user_id: userId,
    age,
    gender: form.gender,
    chronic_conditions: splitTerms(form.chronicConditions),
    medications: splitTerms(form.medications),
    local_adaptation_enabled: form.localAdaptation,
  };

  let labs: LabValues | undefined;
  if (form.labsEnabled) {
    const parsed = parseLabs(form);
    if ("error" in parsed) return { ok: false, error: parsed.error };
    labs = parsed.labs;
  }

  return {
    ok: true,
    input: {
      user_profile: profile,
      symptoms_text: symptoms,
      severity: form.severity,
      duration_days: duration,
      ...(labs ? { labs } : {}),
      timestamp: new Date().toISOString(),
    },
  };
}

function splitTerms(value: string): string[] {
  const seen = new Set<string>();
  const terms: string[] = [];
  for (const raw of value.split(",")) {
    const item = raw.trim();
    if (!item) continue;
    const key = item.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    terms.push(item);
  }
  return terms;
}

function wholeNumber(value: string, label: string): number | string {
  const cleaned = value.trim();
  if (!/^\d+$/.test(cleaned)) return `${label} must be a whole number.`;
  return Number(cleaned);
}

function parseLabs(form: VisitForm): { labs: LabValues } | { error: string } {
  const labs: LabValues = {};
  const glucose = optionalDecimal(form.glucose, "Glucose", 0, 1500);
  if (typeof glucose === "string") return { error: glucose };
  if (glucose !== null) labs.glucose_mg_dl = glucose;

  const systolic = optionalInteger(form.systolic, "Systolic blood pressure", 40, 300);
  if (typeof systolic === "string") return { error: systolic };
  if (systolic !== null) labs.systolic_bp = systolic;

  const diastolic = optionalInteger(form.diastolic, "Diastolic blood pressure", 20, 200);
  if (typeof diastolic === "string") return { error: diastolic };
  if (diastolic !== null) labs.diastolic_bp = diastolic;

  if (systolic !== null && diastolic !== null && systolic <= diastolic) {
    return { error: "Systolic blood pressure must be greater than diastolic." };
  }

  const heartRate = optionalInteger(form.heartRate, "Heart rate", 20, 300);
  if (typeof heartRate === "string") return { error: heartRate };
  if (heartRate !== null) labs.heart_rate_bpm = heartRate;

  const spo2 = optionalDecimal(form.spo2, "Oxygen saturation", 0, 100);
  if (typeof spo2 === "string") return { error: spo2 };
  if (spo2 !== null) labs.spo2_pct = spo2;

  const crp = optionalDecimal(form.crp, "CRP", 0, 500);
  if (typeof crp === "string") return { error: crp };
  if (crp !== null) labs.crp_mg_l = crp;

  return { labs };
}

function optionalInteger(
  value: string,
  label: string,
  min: number,
  max: number,
): number | null | string {
  const cleaned = value.trim();
  if (!cleaned) return null;
  if (!/^\d+$/.test(cleaned)) return `${label} must be a whole number.`;
  const number = Number(cleaned);
  if (number < min || number > max) return `${label} must be between ${min} and ${max}.`;
  return number;
}

function optionalDecimal(
  value: string,
  label: string,
  min: number,
  max: number,
): number | null | string {
  const cleaned = value.trim();
  if (!cleaned) return null;
  const number = Number(cleaned);
  if (!Number.isFinite(number)) return `${label} must be a number.`;
  if (number < min || number > max) return `${label} must be between ${min} and ${max}.`;
  return number;
}
