/** Wire types for the FastAPI health companion.

These names and fields match `core/schemas.py`. Timestamps are timezone-aware
ISO-8601 strings. Fields with Python defaults are optional on the way in.
*/

export type Gender = "female" | "male" | "other" | "unknown";

export type RiskHead = "cardio" | "metabolic" | "respiratory" | "general";

export type ConditionId =
  | "arrhythmia_ischemia"
  | "hypertensive_crisis"
  | "glycemic_dysregulation"
  | "atherogenic_dyslipidemia"
  | "bronchospasm_asthma"
  | "acute_respiratory_infection"
  | "systemic_inflammation"
  | "fluid_electrolyte_imbalance";

export type TriageLevel = "Self-Care" | "Consult Doctor" | "Emergency";

export type ContributionDirection = "increases_risk" | "decreases_risk";

export type FeedbackRating = -1 | 1;

export type AgeBucket = "0-17" | "18-39" | "40-64" | "65-120";

export interface UserProfile {
  user_id: string;
  age: number;
  gender: Gender;
  chronic_conditions?: string[];
  medications?: string[];
  local_adaptation_enabled: boolean;
}

export interface LabValues {
  glucose_mg_dl?: number | null;
  systolic_bp?: number | null;
  diastolic_bp?: number | null;
  heart_rate_bpm?: number | null;
  spo2_pct?: number | null;
  crp_mg_l?: number | null;
}

export interface SymptomInput {
  user_profile: UserProfile;
  symptoms_text: string;
  severity: number;
  duration_days: number;
  labs?: LabValues;
  timestamp: string;
}

export interface HeadPrediction {
  head: RiskHead;
  label: string;
  probability: number;
  uncertainty_std: number;
  is_elevated: boolean;
  is_uncertain: boolean;
}

export interface FeatureContribution {
  feature: string;
  impact: number;
  direction: ContributionDirection;
}

export interface ExplainabilityResult {
  top_contributions: FeatureContribution[];
  counterfactual_text: string;
  med_interaction_flags?: string[];
  anomaly_detected: boolean;
  anomaly_reason: string | null;
  forecast_7d: number[];
}

export interface AgentGuidance {
  triage_level: TriageLevel;
  confidence_note: string;
  clarifying_question?: string | null;
  recommended_tests?: string[];
  care_pathway: string;
  disclaimer: string;
}

export interface PredictionRecord {
  record_id: string;
  user_id: string;
  timestamp: string;
  symptoms_text: string;
  severity: number;
  head_predictions: HeadPrediction[];
  condition_probabilities: Record<ConditionId, number>;
  max_risk: number;
  mean_uncertainty: number;
  explainability: ExplainabilityResult;
  guidance: AgentGuidance;
}

export interface FeedbackCreate {
  record_id: string;
  rating: FeedbackRating;
  comment?: string | null;
}

export interface FederatedRoundMetrics {
  clients_participated: number;
  avg_local_loss: number;
  weight_delta_norm: number;
  privacy_preserved: true;
}

export interface RetrainMetrics {
  updated: boolean;
  epochs: number;
  n_confirmed: number;
  n_rejected: number;
  n_records: number;
  n_feedback: number;
  train_loss: number | null;
  model_path: string;
}

export interface FairnessDemographic {
  gender: Gender;
  age_bucket: AgeBucket;
  prediction_count: number;
  avg_max_risk: number | null;
}

export interface NearbyHospital {
  name: string;
  lat: number;
  lng: number;
  distance_km: number;
  type: "hospital" | "clinic";
}

export interface EmergencyContact {
  name: string;
  phone?: string;
  url?: string;
}

export type HospitalLookup = NearbyHospital | EmergencyContact;
