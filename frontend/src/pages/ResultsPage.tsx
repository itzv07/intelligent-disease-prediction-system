import { Link } from "react-router-dom";
import { AlertTriangle, HelpCircle, Microscope, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { PredictResponse } from "../types/api";

interface ResultsPageProps {
  result: PredictResponse | null;
}

export function ResultsPage({ result }: ResultsPageProps) {
  if (!result) {
    return (
      <div className="max-w-2xl mx-auto border border-[var(--color-border)] bg-[var(--color-surface)] p-8 text-center space-y-4">
        <HelpCircle className="h-9 w-9 text-[var(--color-muted-fg)] mx-auto" aria-hidden="true" />
        <h1 className="text-xl font-bold text-[var(--color-fg)]">No Experimental Run Yet</h1>
        <p className="text-sm text-[var(--color-muted-fg)]">
          Select symptoms and submit them from the review page to inspect experimental model
          outputs.
        </p>
        <Link
          to="/assess"
          className="inline-flex min-h-[44px] items-center justify-center bg-[var(--color-primary)] px-5 py-2.5 text-sm font-semibold text-[var(--color-primary-fg)] hover:bg-[var(--color-primary-hover)]"
        >
          Go to Symptom Assessment
        </Link>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3 border-b border-[var(--color-border)] pb-5">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-[var(--color-muted-fg)]">
            Step 03 / Model Output
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--color-fg)] mt-1">
            Experimental Prediction Results
          </h1>
          <p className="text-xs font-mono text-[var(--color-muted-fg)] mt-1">
            Model: {result.model_name} (v{result.model_version})
          </p>
        </div>
        <Link
          to="/assess"
          className="inline-flex min-h-[44px] items-center justify-center border border-[var(--color-border)] bg-[var(--color-surface)] px-4 py-2 text-sm font-medium text-[var(--color-fg)] hover:bg-[var(--color-surface-subtle)]"
        >
          New Assessment
        </Link>
      </div>

      {/* Emergency Notice State */}
      {result.status === "emergency_notice" && (
        <section
          role="alert"
          className="border-2 border-[var(--color-danger-border)] bg-[var(--color-danger-bg)] p-6 space-y-3"
        >
          <div className="flex items-center gap-3 text-[var(--color-danger-fg)]">
            <ShieldAlert className="h-6 w-6 shrink-0" aria-hidden="true" />
            <h2 className="text-lg font-bold">Immediate Emergency Medical Attention Recommended</h2>
          </div>
          <p className="text-sm text-[var(--color-danger-fg)] leading-relaxed">{result.message}</p>
          <p className="text-xs font-medium text-[var(--color-danger-fg)]">
            Detected urgent symptom token(s):{" "}
            {result.emergency_symptoms_detected.map((s) => s.replace(/_/g, " ")).join(", ")}
          </p>
          <p className="text-xs text-[var(--color-danger-fg)]">{result.uncertainty_note}</p>
        </section>
      )}

      {/* Abstained State */}
      {result.status === "abstained" && (
        <section
          role="status"
          className="border border-[var(--color-warning-border)] bg-[var(--color-warning-bg)] p-6 space-y-3"
        >
          <div className="flex items-center gap-2.5 text-[var(--color-warning-fg)]">
            <AlertTriangle className="h-5 w-5 shrink-0" aria-hidden="true" />
            <h2 className="text-lg font-bold capitalize">{result.message}</h2>
          </div>
          <p className="text-sm text-[var(--color-warning-fg)]">{result.uncertainty_note}</p>
          {result.unknown_symptoms.length > 0 && (
            <p className="text-xs text-[var(--color-warning-fg)]">
              Unrecognized symptom tokens: {result.unknown_symptoms.join(", ")}
            </p>
          )}
        </section>
      )}

      {/* Experimental Result State */}
      {result.status === "experimental_result" && (
        <>
          <div className="border border-[var(--color-border)] bg-[var(--color-surface-subtle)] p-4 text-xs text-[var(--color-muted-fg)]">
            {result.disclaimer}
          </div>

          <section className="grid gap-6 lg:grid-cols-2">
            <div className="border border-[var(--color-border)] bg-[var(--color-surface)] p-6 space-y-4">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-[var(--color-fg)]">
                Top Candidate Pattern Rankings (Experimental Scores)
              </h2>
              <p className="text-xs text-[var(--color-muted-fg)]">{result.uncertainty_note}</p>
              <ul className="divide-y divide-[var(--color-border)] border border-[var(--color-border)]">
                {result.candidates.map((cand, idx) => (
                  <li
                    key={cand.disease_label}
                    className="flex items-center justify-between px-4 py-3 text-sm"
                  >
                    <span className="font-medium text-[var(--color-fg)]">
                      {idx + 1}. {cand.disease_label}
                    </span>
                    <span className="font-mono text-xs font-semibold tabular-nums text-[var(--color-accent-fg)] bg-[var(--color-accent-subtle)] border border-[var(--color-accent-border)] px-2.5 py-1">
                      Score: {(cand.experimental_score * 100).toFixed(1)}%
                    </span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="border border-[var(--color-border)] bg-[var(--color-surface)] p-6 space-y-4">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-[var(--color-fg)]">
                Candidate Score Distribution
              </h2>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={result.candidates.map((c) => ({
                      name: c.disease_label,
                      score: Number((c.experimental_score * 100).toFixed(2)),
                    }))}
                    layout="vertical"
                    margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                  >
                    <CartesianGrid stroke="var(--color-chart-grid)" strokeDasharray="3 3" />
                    <XAxis
                      type="number"
                      domain={[0, 100]}
                      unit="%"
                      tick={{ fill: "var(--color-muted-fg)", fontSize: 11 }}
                    />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={130}
                      tick={{ fill: "var(--color-fg)", fontSize: 11 }}
                    />
                    <Tooltip />
                    <Bar dataKey="score" fill="var(--color-chart-secondary)" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Separate Technical Research Explainability Section */}
          {result.explanation && (
            <section className="border border-[var(--color-border-strong)] bg-[var(--color-surface)] p-6 space-y-4">
              <div className="flex items-center gap-2 text-[var(--color-fg)]">
                <Microscope className="h-5 w-5 text-[var(--color-accent)]" aria-hidden="true" />
                <h2 className="text-sm font-semibold uppercase tracking-wider">
                  Technical Research Section: SHAP Feature Attributions (
                  {result.explanation.target_class})
                </h2>
              </div>
              <p className="text-xs text-[var(--color-muted-fg)] bg-[var(--color-surface-subtle)] border border-[var(--color-border)] p-3">
                {result.explanation.disclaimer}
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs sm:text-sm">
                  <thead>
                    <tr className="border-b border-[var(--color-border-strong)] text-[var(--color-muted-fg)]">
                      <th className="py-2.5 pr-4 font-semibold uppercase tracking-wider text-xs">
                        Symptom Feature
                      </th>
                      <th className="py-2.5 pr-4 font-semibold uppercase tracking-wider text-xs">
                        Input State
                      </th>
                      <th className="py-2.5 text-right font-semibold uppercase tracking-wider text-xs">
                        SHAP Contribution
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--color-border)]">
                    {result.explanation.contributions.map((item) => (
                      <tr key={item.symptom}>
                        <td className="py-2.5 pr-4 font-mono text-xs text-[var(--color-fg)]">
                          {item.symptom}
                        </td>
                        <td className="py-2.5 pr-4 text-[var(--color-muted-fg)]">
                          {item.is_present ? "Present (1)" : "Absent (0)"}
                        </td>
                        <td
                          className={`py-2.5 text-right font-mono font-semibold tabular-nums ${
                            item.shap_value >= 0
                              ? "text-[var(--color-accent-fg)]"
                              : "text-[var(--color-danger-fg)]"
                          }`}
                        >
                          {item.shap_value >= 0 ? "+" : ""}
                          {item.shap_value.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
