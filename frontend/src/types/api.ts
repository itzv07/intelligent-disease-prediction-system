export interface SymptomItem {
  id: string;
  label: string;
  is_emergency_red_flag: boolean;
}

export interface SymptomsResponse {
  total: number;
  symptoms: SymptomItem[];
  disclaimer: string;
}

export interface CandidateOutput {
  disease_label: string;
  experimental_score: number;
}

export interface FeatureContribution {
  symptom: string;
  is_present: boolean;
  shap_value: number;
}

export interface Explanation {
  target_class: string;
  contributions: FeatureContribution[];
  disclaimer: string;
}

export type PredictionStatus = "experimental_result" | "abstained" | "emergency_notice";

export interface PredictResponse {
  status: PredictionStatus;
  message: string;
  disclaimer: string;
  normalized_symptoms: string[];
  known_symptoms: string[];
  unknown_symptoms: string[];
  emergency_symptoms_detected: string[];
  candidates: CandidateOutput[];
  uncertainty_note: string;
  explanation: Explanation | null;
  model_version: string;
  model_name: string;
  dataset_fingerprint: string;
}

export interface GlobalShapItem {
  symptom: string;
  mean_abs_shap: number;
}

export interface ModelInfoResponse {
  model_version: string;
  model_name: string;
  n_classes: number;
  vocabulary_size: number;
  dataset_fingerprint: string;
  trained_at_utc: string;
  evaluation_metrics: {
    validation?: Record<string, number>;
    test?: Record<string, number>;
  };
  package_versions: Record<string, string>;
  global_shap_importance: GlobalShapItem[];
  limitations_notice: string;
  disclaimer: string;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_version: string | null;
  app_env: string;
  disclaimer: string;
}
