import { useEffect, useState } from "react";
import { Cpu } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "../api/client";
import type { ModelInfoResponse } from "../types/api";

export function ModelInfoPage() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    apiClient
      .getModelInfo()
      .then((res) => {
        if (!active) return;
        setInfo(res);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load model metadata.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <p className="text-sm text-[var(--color-muted-fg)] py-8 text-center">
        Loading model metadata...
      </p>
    );
  }

  if (error || !info) {
    return (
      <div
        role="alert"
        className="border border-[var(--color-danger-border)] bg-[var(--color-danger-bg)] p-4 text-sm text-[var(--color-danger-fg)]"
      >
        {error ?? "Model metadata unavailable."}
      </div>
    );
  }

  const val = info.evaluation_metrics.validation ?? {};
  const test = info.evaluation_metrics.test ?? {};

  return (
    <div className="space-y-6">
      <div className="flex items-start gap-3 border-b border-[var(--color-border)] pb-5">
        <Cpu className="h-6 w-6 text-[var(--color-accent)] shrink-0 mt-1" aria-hidden="true" />
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--color-fg)]">
            Model Information &amp; Benchmarks
          </h1>
          <p className="text-sm text-[var(--color-muted-fg)] mt-1">{info.limitations_notice}</p>
        </div>
      </div>

      <section className="grid gap-px bg-[var(--color-border)] border border-[var(--color-border)] sm:grid-cols-2 lg:grid-cols-4">
        <div className="bg-[var(--color-surface)] p-5">
          <p className="text-xs uppercase tracking-wider text-[var(--color-muted-fg)]">
            Selected Estimator
          </p>
          <p className="text-lg font-bold text-[var(--color-fg)] mt-1">{info.model_name}</p>
          <p className="text-xs font-mono text-[var(--color-muted-fg)] mt-0.5">
            v{info.model_version}
          </p>
        </div>
        <div className="bg-[var(--color-surface)] p-5">
          <p className="text-xs uppercase tracking-wider text-[var(--color-muted-fg)]">
            Classes &amp; Vocabulary
          </p>
          <p className="text-lg font-bold tabular-nums text-[var(--color-fg)] mt-1">
            {info.n_classes} classes / {info.vocabulary_size} features
          </p>
        </div>
        <div className="bg-[var(--color-surface)] p-5">
          <p className="text-xs uppercase tracking-wider text-[var(--color-muted-fg)]">
            Validation Macro F1 / Log-Loss
          </p>
          <p className="text-lg font-bold font-mono tabular-nums text-[var(--color-fg)] mt-1">
            {(val.macro_f1 ?? 0).toFixed(4)} / {(val.log_loss ?? 0).toFixed(4)}
          </p>
        </div>
        <div className="bg-[var(--color-surface)] p-5">
          <p className="text-xs uppercase tracking-wider text-[var(--color-muted-fg)]">
            Untouched Test Macro F1
          </p>
          <p className="text-lg font-bold font-mono tabular-nums text-[var(--color-fg)] mt-1">
            {(test.macro_f1 ?? 0).toFixed(4)}
          </p>
        </div>
      </section>

      <section className="border border-[var(--color-border)] bg-[var(--color-surface)] p-6 space-y-4">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-[var(--color-fg)]">
          Global SHAP Feature Importance (Top 12 — Model Behavior Only)
        </h2>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={info.global_shap_importance.slice(0, 12)}
              layout="vertical"
              margin={{ top: 5, right: 20, left: 40, bottom: 5 }}
            >
              <CartesianGrid stroke="var(--color-chart-grid)" strokeDasharray="3 3" />
              <XAxis type="number" tick={{ fill: "var(--color-muted-fg)", fontSize: 11 }} />
              <YAxis
                type="category"
                dataKey="symptom"
                width={150}
                tick={{ fill: "var(--color-fg)", fontSize: 11 }}
              />
              <Tooltip />
              <Bar dataKey="mean_abs_shap" fill="var(--color-chart-primary)" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="border border-[var(--color-border)] bg-[var(--color-surface)] p-5 text-xs text-[var(--color-muted-fg)] space-y-1">
        <p>
          <strong className="text-[var(--color-fg)]">Dataset SHA-256:</strong>{" "}
          <span className="font-mono break-all">{info.dataset_fingerprint}</span>
        </p>
        <p>
          <strong className="text-[var(--color-fg)]">Trained At (UTC):</strong>{" "}
          <span className="font-mono">{info.trained_at_utc}</span>
        </p>
      </section>
    </div>
  );
}
