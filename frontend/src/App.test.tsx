import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "./App";
import { apiClient } from "./api/client";
import { AboutLimitationsPage } from "./pages/AboutLimitationsPage";
import { ModelInfoPage } from "./pages/ModelInfoPage";
import { ResultsPage } from "./pages/ResultsPage";
import { ReviewPage } from "./pages/ReviewPage";
import type { PredictResponse } from "./types/api";

vi.mock("./api/client", () => ({
  apiClient: {
    getSymptoms: vi.fn(),
    predict: vi.fn(),
    getModelInfo: vi.fn(),
    getHealth: vi.fn(),
  },
}));

describe("Intelligent Disease Prediction System Frontend", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders landing page with visible educational disclaimer", () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(screen.getByText(/Educational Research Prototype Only/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Start Symptom Assessment/i })).toBeInTheDocument();
  });

  it("searches, selects, and removes symptom chips on assessment page", async () => {
    vi.mocked(apiClient.getSymptoms).mockResolvedValue({
      total: 2,
      disclaimer: "Research only",
      symptoms: [
        { id: "itching", label: "Itching", is_emergency_red_flag: false },
        { id: "skin_rash", label: "Skin Rash", is_emergency_red_flag: false },
      ],
    });

    render(
      <MemoryRouter initialEntries={["/assess"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Itching/i })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/Search symptoms/i), {
      target: { value: "skin" },
    });
    expect(screen.queryByRole("button", { name: /Itching/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Skin Rash/i }));
    expect(screen.getByRole("button", { name: /Remove Skin Rash/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Remove Skin Rash/i }));
    expect(screen.queryByRole("button", { name: /Remove Skin Rash/i })).not.toBeInTheDocument();
  });

  it("renders emergency notice without classification candidates", () => {
    const emergencyRes: PredictResponse = {
      status: "emergency_notice",
      message: "Seek immediate emergency medical help.",
      disclaimer: "Educational only",
      normalized_symptoms: ["chest_pain"],
      known_symptoms: [],
      unknown_symptoms: [],
      emergency_symptoms_detected: ["chest_pain"],
      candidates: [],
      uncertainty_note: "Suppressed due to red flag.",
      explanation: null,
      model_version: "1.0.0",
      model_name: "Random Forest",
      dataset_fingerprint: "abc",
    };

    render(
      <MemoryRouter>
        <ResultsPage result={emergencyRes} />
      </MemoryRouter>
    );

    expect(screen.getByRole("alert")).toHaveTextContent(/Immediate Emergency Medical Attention/i);
    expect(screen.getByText(/Seek immediate emergency medical help/i)).toBeInTheDocument();
  });

  it("renders abstained state clearly", () => {
    const abstainedRes: PredictResponse = {
      status: "abstained",
      message: "unable to provide a reliable model result",
      disclaimer: "Educational only",
      normalized_symptoms: ["itching"],
      known_symptoms: ["itching"],
      unknown_symptoms: [],
      emergency_symptoms_detected: [],
      candidates: [],
      uncertainty_note: "Insufficient recognized symptoms.",
      explanation: null,
      model_version: "1.0.0",
      model_name: "Random Forest",
      dataset_fingerprint: "abc",
    };

    render(
      <MemoryRouter>
        <ResultsPage result={abstainedRes} />
      </MemoryRouter>
    );

    expect(screen.getByRole("status")).toHaveTextContent(/unable to provide a reliable model result/i);
  });

  it("validates empty symptom submission on assessment page", async () => {
    vi.mocked(apiClient.getSymptoms).mockResolvedValue({
      total: 1,
      disclaimer: "Research only",
      symptoms: [{ id: "itching", label: "Itching", is_emergency_red_flag: false }],
    });

    render(
      <MemoryRouter initialEntries={["/assess"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Itching/i })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Review Selected \(0\)/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      /Select at least one symptom before continuing/i
    );
  });

  it("renders experimental candidates and SHAP table on results page", () => {
    const expRes: PredictResponse = {
      status: "experimental_result",
      message: "Experimental model ranking generated.",
      disclaimer: "Educational research only.",
      normalized_symptoms: ["itching", "skin_rash", "nodal_skin_eruptions"],
      known_symptoms: ["itching", "skin_rash", "nodal_skin_eruptions"],
      unknown_symptoms: [],
      emergency_symptoms_detected: [],
      candidates: [{ disease_label: "Fungal infection", experimental_score: 0.785 }],
      uncertainty_note: "Experimental scores only.",
      explanation: {
        target_class: "Fungal infection",
        contributions: [{ symptom: "itching", is_present: true, shap_value: 0.114 }],
        disclaimer: "Explains model behavior only, not medical causation.",
      },
      model_version: "1.0.0",
      model_name: "Random Forest",
      dataset_fingerprint: "abc",
    };

    render(
      <MemoryRouter>
        <ResultsPage result={expRes} />
      </MemoryRouter>
    );

    expect(screen.getByText(/1\. Fungal infection/i)).toBeInTheDocument();
    expect(screen.getByText(/Score: 78\.5%/i)).toBeInTheDocument();
    expect(screen.getByText(/SHAP Feature Attributions/i)).toBeInTheDocument();
  });

  it("submits selected symptoms from review page and handles API errors", async () => {
    vi.mocked(apiClient.predict).mockRejectedValueOnce(new Error("Backend unavailable"));
    const onResult = vi.fn();

    render(
      <MemoryRouter>
        <ReviewPage
          selectedSymptoms={["itching", "skin_rash"]}
          onRemoveSymptom={vi.fn()}
          onResult={onResult}
        />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole("button", { name: /Run Experimental Model/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Backend unavailable/i);
    });
    expect(onResult).not.toHaveBeenCalled();
  });

  it("loads and renders model metadata and limitations pages", async () => {
    vi.mocked(apiClient.getModelInfo).mockResolvedValue({
      model_version: "1.0.0",
      model_name: "Random Forest",
      n_classes: 41,
      vocabulary_size: 131,
      dataset_fingerprint: "sha256-sample",
      trained_at_utc: "2026-12-08T00:00:00Z",
      evaluation_metrics: {
        validation: { macro_f1: 1.0, log_loss: 0.3001 },
        test: { macro_f1: 1.0 },
      },
      package_versions: { python: "3.11" },
      global_shap_importance: [{ symptom: "loss_of_appetite", mean_abs_shap: 0.004 }],
      limitations_notice: "Synthetic benchmark only.",
      disclaimer: "Educational only.",
    });

    render(
      <MemoryRouter>
        <ModelInfoPage />
        <AboutLimitationsPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/Random Forest/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/41 classes \/ 131 features/i)).toBeInTheDocument();
    expect(screen.getByText(/Dataset & Benchmark Limitations/i)).toBeInTheDocument();
    expect(screen.getByText(/Medical Safety Rules/i)).toBeInTheDocument();
  });

  it("toggles light and dark theme class on documentElement", () => {
    document.documentElement.classList.remove("dark");
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    const toggle = screen.getByRole("button", { name: /Switch to dark theme/i });
    fireEvent.click(toggle);
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    const toggleBack = screen.getByRole("button", { name: /Switch to light theme/i });
    fireEvent.click(toggleBack);
    expect(document.documentElement.classList.contains("dark")).toBe(false);
  });
});
