/** Typed calls to the FastAPI routes.

Paths are relative, so the browser hits this Next.js app and
`next.config.ts` forwards `/api/**` to `API_URL` or `http://127.0.0.1:8000`.
*/

import type {
  FairnessDemographic,
  FederatedRoundMetrics,
  FeedbackCreate,
  RetrainMetrics,
  HospitalLookup,
  PredictionRecord,
  SymptomInput,
} from "./types";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
  return (await response.json()) as T;
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === "string") {
        return `${response.status} ${detail}`;
      }
      return `${response.status} ${JSON.stringify(detail)}`;
    }
  } catch {
    // The body was not JSON.
  }
  return `${response.status} ${response.statusText}`;
}

export function analyzeSymptoms(
  input: SymptomInput,
): Promise<PredictionRecord> {
  return requestJson<PredictionRecord>("/api/analyze", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export function getHistory(userId: string): Promise<PredictionRecord[]> {
  return requestJson<PredictionRecord[]>(
    `/api/history/${encodeURIComponent(userId)}`,
  );
}

export function getPrediction(recordId: string): Promise<PredictionRecord> {
  return requestJson<PredictionRecord>(
    `/api/prediction/${encodeURIComponent(recordId)}`,
  );
}

export function submitFeedback(
  feedback: FeedbackCreate,
): Promise<FeedbackCreate> {
  return requestJson<FeedbackCreate>("/api/feedback", {
    method: "POST",
    body: JSON.stringify(feedback),
  });
}

export function runFederatedRound(
  numClients = 3,
): Promise<FederatedRoundMetrics> {
  const query = new URLSearchParams({ num_clients: String(numClients) });
  return requestJson<FederatedRoundMetrics>(`/api/federated-round?${query}`, {
    method: "POST",
  });
}

export function retrainFromFeedback(): Promise<RetrainMetrics> {
  return requestJson<RetrainMetrics>("/api/retrain", { method: "POST" });
}

export function getFairness(): Promise<FairnessDemographic[]> {
  return requestJson<FairnessDemographic[]>("/api/fairness");
}

export function getNearbyHospitals(
  lat: number,
  lng: number,
  radius = 5000,
): Promise<HospitalLookup[]> {
  const params = new URLSearchParams({
    lat: String(lat),
    lng: String(lng),
    radius: String(radius),
  });
  return requestJson<HospitalLookup[]>(`/api/hospitals?${params}`);
}
