import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertCircle, ArrowLeft, Play, X } from "lucide-react";
import { apiClient } from "../api/client";
import type { PredictResponse } from "../types/api";

interface ReviewPageProps {
  selectedSymptoms: string[];
  onRemoveSymptom: (id: string) => void;
  onResult: (result: PredictResponse) => void;
}

export function ReviewPage({ selectedSymptoms, onRemoveSymptom, onResult }: ReviewPageProps) {
  const navigate = useNavigate();
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleRunModel = async () => {
    if (selectedSymptoms.length === 0) {
      setError("Please select at least one symptom before running the model.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const response = await apiClient.predict(selectedSymptoms, 5);
      onResult(response);
      navigate("/results");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Prediction request failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <div className="border-b border-[var(--color-border)] pb-5">
        <p className="text-xs font-semibold uppercase tracking-widest text-[var(--color-muted-fg)]">
          Step 02 / Verification
        </p>
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--color-fg)] mt-1">
          Review Selected Symptoms
        </h1>
        <p className="text-sm text-[var(--color-muted-fg)] mt-1">
          Verify your symptom selections before sending them to the experimental classifier.
          Selections are processed in-memory and are not saved to any database.
        </p>
      </div>

      {error && (
        <div
          role="alert"
          className="border border-[var(--color-danger-border)] bg-[var(--color-danger-bg)] p-4 text-sm text-[var(--color-danger-fg)] flex items-center gap-2.5"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <section className="border border-[var(--color-border)] bg-[var(--color-surface)] p-6 space-y-5">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-fg)]">
          Selected Input Vector (<span className="tabular-nums">{selectedSymptoms.length}</span>{" "}
          symptom{selectedSymptoms.length === 1 ? "" : "s"})
        </h2>

        {selectedSymptoms.length === 0 ? (
          <p className="text-sm text-[var(--color-muted-fg)]">
            Your selection is empty. Return to{" "}
            <Link to="/assess" className="text-[var(--color-fg)] font-semibold underline">
              Symptom Assessment
            </Link>{" "}
            to add symptoms.
          </p>
        ) : (
          <ul className="flex flex-wrap gap-2">
            {selectedSymptoms.map((sym) => (
              <li
                key={sym}
                className="inline-flex items-center gap-1.5 bg-[var(--color-surface-subtle)] border border-[var(--color-border)] px-3 py-1.5 text-xs font-medium text-[var(--color-fg)]"
              >
                <span>{sym.replace(/_/g, " ")}</span>
                <button
                  type="button"
                  onClick={() => onRemoveSymptom(sym)}
                  aria-label={`Remove ${sym}`}
                  className="p-0.5 hover:opacity-70"
                >
                  <X className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
        )}

        {selectedSymptoms.length === 1 && (
          <p className="text-xs text-[var(--color-warning-fg)] bg-[var(--color-warning-bg)] border border-[var(--color-warning-border)] p-3">
            Note: Only 1 symptom is selected. Because training patterns contain 3–17 symptoms, the
            model&apos;s uncertainty guardrail will abstain on single-symptom inputs.
          </p>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-[var(--color-border)]">
          <Link
            to="/assess"
            className="inline-flex min-h-[44px] items-center gap-1.5 border border-[var(--color-border)] bg-[var(--color-surface)] px-4 py-2.5 text-sm font-medium text-[var(--color-fg)] hover:bg-[var(--color-surface-subtle)] transition-colors"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            Edit Symptoms
          </Link>

          <button
            type="button"
            disabled={submitting || selectedSymptoms.length === 0}
            onClick={handleRunModel}
            className="inline-flex min-h-[44px] items-center gap-2 bg-[var(--color-primary)] px-6 py-2.5 text-sm font-semibold text-[var(--color-primary-fg)] hover:bg-[var(--color-primary-hover)] disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            <Play className="h-4 w-4" aria-hidden="true" />
            {submitting ? "Running Experimental Model..." : "Run Experimental Model"}
          </button>
        </div>
      </section>
    </div>
  );
}
