import type {
  HealthResponse,
  ModelInfoResponse,
  PredictResponse,
  SymptomsResponse,
} from "../types/api";

const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "http://localhost:8000";

export class ApiClientError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // Keep generic error message if response body is not JSON
    }
    throw new ApiClientError(detail, response.status);
  }

  return (await response.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/health"),
  getSymptoms: () => requestJson<SymptomsResponse>("/api/v1/symptoms"),
  predict: (symptoms: string[], topK = 5) =>
    requestJson<PredictResponse>("/api/v1/predict", {
      method: "POST",
      body: JSON.stringify({ symptoms, top_k: topK }),
    }),
  getModelInfo: () => requestJson<ModelInfoResponse>("/api/v1/model-info"),
};
