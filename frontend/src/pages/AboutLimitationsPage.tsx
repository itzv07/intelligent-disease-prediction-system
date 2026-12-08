import { AlertTriangle, Lock, Scale } from "lucide-react";

export function AboutLimitationsPage() {
  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="border-b border-[var(--color-border)] pb-5">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[var(--color-fg)]">
          About, Limitations &amp; Safety Policy
        </h1>
        <p className="text-sm text-[var(--color-muted-fg)] mt-1">
          Transparent documentation of dataset constraints, model uncertainty, and privacy
          boundaries.
        </p>
      </div>

      <section className="border border-[var(--color-border)] bg-[var(--color-surface)] p-6 space-y-3">
        <div className="flex items-center gap-2 text-[var(--color-fg)]">
          <AlertTriangle className="h-5 w-5 text-[var(--color-accent)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold uppercase tracking-wider">
            Dataset &amp; Benchmark Limitations
          </h2>
        </div>
        <ul className="list-disc pl-5 text-sm text-[var(--color-muted-fg)] space-y-1.5">
          <li>
            The public Kaggle dataset contains 4,920 raw rows, but 4,616 (93.82%) are exact
            duplicates of 304 unique synthetic symptom patterns across 41 diseases.
          </li>
          <li>
            Even after deduplicated pattern-grouped splitting (182 train / 61 validation / 61 test),
            high benchmark F1 reflects separation of synthetic templates—not clinical accuracy.
          </li>
          <li>
            Model scores are mathematical rankings over 131 binary symptom indicators and must never
            be interpreted as clinical probabilities.
          </li>
        </ul>
      </section>

      <section className="border border-[var(--color-border)] bg-[var(--color-surface)] p-6 space-y-3">
        <div className="flex items-center gap-2 text-[var(--color-fg)]">
          <Scale className="h-5 w-5 text-[var(--color-accent)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold uppercase tracking-wider">Medical Safety Rules</h2>
        </div>
        <ul className="list-disc pl-5 text-sm text-[var(--color-muted-fg)] space-y-1.5">
          <li>
            This application never diagnoses, confirms, rules out, or treats any medical condition.
          </li>
          <li>
            Unvalidated precaution/medication text from raw auxiliary CSVs is intentionally excluded.
          </li>
          <li>
            Emergency red-flag symptoms suppress classification output and instruct immediate
            professional emergency care.
          </li>
        </ul>
      </section>

      <section className="border border-[var(--color-border)] bg-[var(--color-surface)] p-6 space-y-3">
        <div className="flex items-center gap-2 text-[var(--color-fg)]">
          <Lock className="h-5 w-5 text-[var(--color-accent)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold uppercase tracking-wider">
            Privacy &amp; Data Handling
          </h2>
        </div>
        <p className="text-sm text-[var(--color-muted-fg)]">
          User-selected symptoms are processed strictly in-memory for experimental inference and are
          never logged or stored in SQLite. SQLite stores only offline model provenance and
          evaluation metrics.
        </p>
      </section>
    </div>
  );
}
