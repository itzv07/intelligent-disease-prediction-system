import { Link } from "react-router-dom";
import { ArrowRight, BarChart3, Brain, Database, ShieldCheck } from "lucide-react";

export function LandingPage() {
  return (
    <div className="space-y-12">
      <section className="border border-[var(--color-border-strong)] bg-[var(--color-surface)] p-6 sm:p-12">
        <div className="max-w-3xl space-y-6">
          <span className="inline-block border border-[var(--color-border-strong)] px-2.5 py-1 text-[11px] font-semibold uppercase tracking-widest text-[var(--color-fg)]">
            ML Research &amp; Educational Prototype
          </span>
          <h1 className="text-3xl sm:text-5xl font-bold tracking-tight text-[var(--color-fg)] leading-[1.1]">
            Explore How Classical Machine Learning Classifies Symptom Patterns
          </h1>
          <p className="text-base sm:text-lg text-[var(--color-muted-fg)] leading-relaxed">
            This interactive research workspace demonstrates end-to-end tabular machine learning:
            canonical symptom encoding, leak-free pattern splitting, scikit-learn model comparison,
            SHAP feature attributions, and safety-first abstention guardrails.
          </p>
          <div className="flex flex-wrap gap-3 pt-2">
            <Link
              to="/assess"
              className="inline-flex min-h-[44px] items-center gap-2 bg-[var(--color-primary)] px-6 py-3 text-sm font-semibold text-[var(--color-primary-fg)] hover:bg-[var(--color-primary-hover)] transition-colors"
            >
              Start Symptom Assessment
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Link>
            <Link
              to="/model-info"
              className="inline-flex min-h-[44px] items-center gap-2 border border-[var(--color-border-strong)] bg-[var(--color-surface)] px-6 py-3 text-sm font-semibold text-[var(--color-fg)] hover:bg-[var(--color-surface-subtle)] transition-colors"
            >
              Inspect Model Metrics &amp; SHAP
            </Link>
          </div>
        </div>
      </section>

      <section
        aria-label="System Architecture Highlights"
        className="grid gap-px bg-[var(--color-border)] border border-[var(--color-border)] sm:grid-cols-2 lg:grid-cols-4"
      >
        <div className="bg-[var(--color-surface)] p-6 space-y-3">
          <Database className="h-5 w-5 text-[var(--color-accent)]" aria-hidden="true" />
          <h2 className="font-semibold text-[var(--color-fg)] tracking-tight">
            Leak-Free Splitting
          </h2>
          <p className="text-sm text-[var(--color-muted-fg)]">
            Deduplicates 4,920 raw rows into 304 unique symptom patterns before splitting train,
            validation, and untouched test sets.
          </p>
        </div>

        <div className="bg-[var(--color-surface)] p-6 space-y-3">
          <Brain className="h-5 w-5 text-[var(--color-accent)]" aria-hidden="true" />
          <h2 className="font-semibold text-[var(--color-fg)] tracking-tight">
            6 Classical Algorithms
          </h2>
          <p className="text-sm text-[var(--color-muted-fg)]">
            Compares Logistic Regression, Decision Tree, Random Forest, Extra Trees, SVM, and
            Bernoulli Naive Bayes on validation metrics.
          </p>
        </div>

        <div className="bg-[var(--color-surface)] p-6 space-y-3">
          <BarChart3 className="h-5 w-5 text-[var(--color-accent)]" aria-hidden="true" />
          <h2 className="font-semibold text-[var(--color-fg)] tracking-tight">
            SHAP Explainability
          </h2>
          <p className="text-sm text-[var(--color-muted-fg)]">
            Visualizes global and per-prediction feature contributions as mathematical model
            behavior, never medical causation.
          </p>
        </div>

        <div className="bg-[var(--color-surface)] p-6 space-y-3">
          <ShieldCheck className="h-5 w-5 text-[var(--color-accent)]" aria-hidden="true" />
          <h2 className="font-semibold text-[var(--color-fg)] tracking-tight">
            Safety &amp; Privacy
          </h2>
          <p className="text-sm text-[var(--color-muted-fg)]">
            Abstains on sparse evidence, suppresses predictions on emergency red-flag terms, and
            stores zero personal health histories.
          </p>
        </div>
      </section>
    </div>
  );
}
