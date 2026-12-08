import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertCircle, ArrowRight, Plus, Search, ShieldAlert, X } from "lucide-react";
import { apiClient } from "../api/client";
import type { SymptomItem } from "../types/api";

interface SymptomAssessmentPageProps {
  selectedSymptoms: string[];
  onToggleSymptom: (id: string) => void;
  onClearSymptoms: () => void;
}

export function SymptomAssessmentPage({
  selectedSymptoms,
  onToggleSymptom,
  onClearSymptoms,
}: SymptomAssessmentPageProps) {
  const navigate = useNavigate();
  const [symptoms, setSymptoms] = useState<SymptomItem[]>([]);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    apiClient
      .getSymptoms()
      .then((res) => {
        if (!active) return;
        setSymptoms(res.symptoms);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load symptom vocabulary.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const selectedSet = useMemo(() => new Set(selectedSymptoms), [selectedSymptoms]);
  const symptomById = useMemo(
    () => new Map(symptoms.map((item) => [item.id, item])),
    [symptoms]
  );

  const filteredSymptoms = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return symptoms;
    return symptoms.filter(
      (item) => item.label.toLowerCase().includes(q) || item.id.toLowerCase().includes(q)
    );
  }, [symptoms, query]);

  const handleProceed = () => {
    if (selectedSymptoms.length === 0) {
      setValidationError("Select at least one symptom before continuing to review.");
      return;
    }
    setValidationError(null);
    navigate("/review");
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-[var(--color-border)] pb-5">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-[var(--color-muted-fg)]">
            Step 01 / Input Vector
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--color-fg)] mt-1">
            Symptom Assessment
          </h1>
          <p className="text-sm text-[var(--color-muted-fg)] mt-1">
            Search and select symptoms from the model&apos;s{" "}
            <span className="tabular-nums">{symptoms.length || 131}</span>-symptom research
            vocabulary. Training examples contain 3 to 17 symptoms.
          </p>
        </div>
        <button
          type="button"
          onClick={handleProceed}
          className="inline-flex min-h-[44px] items-center justify-center gap-2 bg-[var(--color-primary)] px-5 py-2.5 text-sm font-semibold tabular-nums text-[var(--color-primary-fg)] hover:bg-[var(--color-primary-hover)] transition-colors shrink-0"
        >
          Review Selected ({selectedSymptoms.length})
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      {validationError && (
        <div
          role="alert"
          className="border border-[var(--color-danger-border)] bg-[var(--color-danger-bg)] p-4 text-sm text-[var(--color-danger-fg)] flex items-center gap-2.5"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{validationError}</span>
        </div>
      )}

      {/* Selected Symptom Chips */}
      <section
        aria-label="Selected symptoms"
        className="border border-[var(--color-border)] bg-[var(--color-surface)] p-5 space-y-3"
      >
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-fg)]">
            Selected Symptoms (<span className="tabular-nums">{selectedSymptoms.length}</span>)
          </h2>
          {selectedSymptoms.length > 0 && (
            <button
              type="button"
              onClick={onClearSymptoms}
              className="text-xs font-medium text-[var(--color-muted-fg)] hover:text-[var(--color-fg)] underline"
            >
              Clear all
            </button>
          )}
        </div>

        {selectedSymptoms.length === 0 ? (
          <p className="text-sm text-[var(--color-muted-fg)]">No symptoms selected yet.</p>
        ) : (
          <div className="flex flex-wrap gap-2">
            {selectedSymptoms.map((id) => {
              const item = symptomById.get(id);
              const isRedFlag = item?.is_emergency_red_flag ?? false;
              return (
                <span
                  key={id}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border ${
                    isRedFlag
                      ? "bg-[var(--color-danger-bg)] text-[var(--color-danger-fg)] border-[var(--color-danger-border)]"
                      : "bg-[var(--color-accent-subtle)] text-[var(--color-accent-fg)] border-[var(--color-accent-border)]"
                  }`}
                >
                  {isRedFlag && <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />}
                  <span>{item?.label ?? id}</span>
                  <button
                    type="button"
                    onClick={() => onToggleSymptom(id)}
                    aria-label={`Remove ${item?.label ?? id}`}
                    className="p-0.5 hover:opacity-75"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </span>
              );
            })}
          </div>
        )}
      </section>

      {/* Searchable Vocabulary Grid */}
      <section className="border border-[var(--color-border)] bg-[var(--color-surface)] p-5 space-y-4">
        <div className="relative">
          <label htmlFor="symptom-search" className="sr-only">
            Search symptoms
          </label>
          <Search
            className="h-4 w-4 text-[var(--color-muted-fg)] absolute left-3.5 top-1/2 -translate-y-1/2"
            aria-hidden="true"
          />
          <input
            id="symptom-search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter symptoms (e.g. fatigue, skin rash, high fever)..."
            className="w-full min-h-[44px] border border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-fg)] pl-10 pr-4 py-2.5 text-sm placeholder:text-[var(--color-muted-fg)]"
          />
        </div>

        {loading && (
          <p className="text-sm text-[var(--color-muted-fg)] py-6 text-center">
            Loading symptoms...
          </p>
        )}

        {error && (
          <div
            role="alert"
            className="border border-[var(--color-danger-border)] bg-[var(--color-danger-bg)] p-4 text-sm text-[var(--color-danger-fg)]"
          >
            {error}
          </div>
        )}

        {!loading && !error && (
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3 max-h-[420px] overflow-y-auto pr-1">
            {filteredSymptoms.map((item) => {
              const isSelected = selectedSet.has(item.id);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setValidationError(null);
                    onToggleSymptom(item.id);
                  }}
                  aria-pressed={isSelected}
                  className={`flex min-h-[44px] items-center justify-between gap-2 border px-3 py-2.5 text-left text-sm transition-colors ${
                    isSelected
                      ? "border-[var(--color-border-strong)] bg-[var(--color-surface-subtle)] text-[var(--color-fg)] font-semibold"
                      : "border-[var(--color-border)] bg-[var(--color-surface)] text-[var(--color-fg)] hover:bg-[var(--color-surface-subtle)]"
                  }`}
                >
                  <span className="truncate">{item.label}</span>
                  <span className="flex items-center gap-1.5 shrink-0">
                    {item.is_emergency_red_flag && (
                      <span
                        title="Emergency red-flag symptom"
                        className="border border-[var(--color-danger-border)] bg-[var(--color-danger-bg)] px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-danger-fg)]"
                      >
                        Urgent
                      </span>
                    )}
                    {isSelected ? (
                      <X className="h-4 w-4 text-[var(--color-fg)]" aria-hidden="true" />
                    ) : (
                      <Plus className="h-4 w-4 text-[var(--color-muted-fg)]" aria-hidden="true" />
                    )}
                  </span>
                </button>
              );
            })}
            {filteredSymptoms.length === 0 && (
              <p className="col-span-full text-sm text-[var(--color-muted-fg)] py-6 text-center">
                No symptoms match &ldquo;{query}&rdquo;.
              </p>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
