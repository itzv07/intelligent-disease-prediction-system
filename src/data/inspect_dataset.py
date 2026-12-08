"""Automated raw dataset inspection and Markdown report generator."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import CONFIG

EXPECTED_FILES = (
    "dataset.csv",
    "Symptom-severity.csv",
    "symptom_Description.csv",
    "symptom_precaution.csv",
)


@dataclass(frozen=True)
class CsvSummary:
    """Summary statistics for a single raw CSV file."""

    filename: str
    size_bytes: int
    sha256: str
    rows: int
    columns: int
    column_names: list[str]
    total_nulls: int
    exact_duplicates: int


def canonicalize_symptom(value: str) -> str:
    """Normalize a raw symptom token into a canonical snake_case identifier."""
    cleaned = value.strip().lower().replace(" _", "_").replace("_ ", "_")
    return "_".join(cleaned.split())


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_csv_files(raw_dir: Path) -> list[CsvSummary]:
    """Inspect all expected CSV files in raw_dir and return structured summaries."""
    missing = [name for name in EXPECTED_FILES if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing expected dataset files in {raw_dir}: {', '.join(missing)}. "
            "Download the Kaggle 'Disease Symptom Description Dataset' and place all 4 CSVs there."
        )

    summaries: list[CsvSummary] = []
    for name in EXPECTED_FILES:
        path = raw_dir / name
        df = pd.read_csv(path)
        summaries.append(
            CsvSummary(
                filename=name,
                size_bytes=path.stat().st_size,
                sha256=compute_sha256(path),
                rows=int(df.shape[0]),
                columns=int(df.shape[1]),
                column_names=list(df.columns),
                total_nulls=int(df.isna().sum().sum()),
                exact_duplicates=int(df.duplicated().sum()),
            )
        )
    return summaries


def generate_inspection_report(
    raw_dir: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Run automated inspection across all raw CSVs and write reports/dataset_inspection.md."""
    src_dir = raw_dir or CONFIG.raw_data_dir
    out_file = output_path or (CONFIG.reports_dir / "dataset_inspection.md")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    summaries = inspect_csv_files(src_dir)
    ds = pd.read_csv(src_dir / "dataset.csv")
    sev = pd.read_csv(src_dir / "Symptom-severity.csv")
    desc = pd.read_csv(src_dir / "symptom_Description.csv")

    target_col = CONFIG.target_column
    sym_cols = [c for c in ds.columns if c != target_col]

    # Collect raw vs stripped vs canonical symptom stats
    raw_symptoms: set[str] = set()
    stripped_symptoms: set[str] = set()
    canonical_symptoms: set[str] = set()
    symptom_freq: Counter[str] = Counter()
    row_patterns: list[frozenset[str]] = []
    per_row_counts: list[int] = []

    for _, row in ds.iterrows():
        row_canon: list[str] = []
        for col in sym_cols:
            val = row[col]
            if pd.notna(val):
                raw_str = str(val)
                raw_symptoms.add(raw_str)
                stripped_symptoms.add(raw_str.strip())
                canon = canonicalize_symptom(raw_str)
                canonical_symptoms.add(canon)
                row_canon.append(canon)
        unique_row_syms = frozenset(row_canon)
        row_patterns.append(unique_row_syms)
        per_row_counts.append(len(unique_row_syms))
        for sym in unique_row_syms:
            symptom_freq[sym] += 1

    ds_analysis = pd.DataFrame(
        {
            "disease": ds[target_col].astype(str).str.strip(),
            "pattern": row_patterns,
        }
    )
    unique_pairs = ds_analysis.drop_duplicates()
    conflicts = ds_analysis.groupby("pattern")["disease"].nunique()
    conflicting_patterns = int((conflicts > 1).sum())
    patterns_per_disease = unique_pairs.groupby("disease")["pattern"].nunique()

    ds_diseases_strip = set(ds_analysis["disease"].unique())
    desc_diseases_strip = set(desc["Disease"].astype(str).str.strip().unique())
    sev_dup_rows = sev[sev["Symptom"].duplicated(keep=False)]

    lines = [
        "# Automated Dataset Inspection Report",
        "",
        f"> **Source Directory**: `{src_dir.name}/` (raw files remain unmodified)",
        "> **Disclaimer**: Public Kaggle benchmark data is not clinically validated.",
        "",
        "## 1. File Inventory & Integrity",
        "",
        "| File | Rows | Columns | Size (bytes) | Total Nulls "
        "| Exact Duplicate Rows | SHA-256 (prefix) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.filename}` | {s.rows:,} | {s.columns} | {s.size_bytes:,} | "
            f"{s.total_nulls:,} | {s.exact_duplicates:,} | `{s.sha256[:12]}...` |"
        )

    lines.extend(
        [
            "",
            "## 2. Target & Feature Structure (`dataset.csv`)",
            "",
            f"- **Target Column**: `{target_col}` ({ds[target_col].nunique()} unique classes; "
            f"120 raw rows per class = {len(ds):,} total rows).",
            f"- **Symptom Columns**: `{sym_cols[0]}` to `{sym_cols[-1]}` "
            f"({len(sym_cols)} positional slots).",
            f"- **Symptoms per Record**: min={min(per_row_counts)}, max={max(per_row_counts)}, "
            f"mean={sum(per_row_counts) / len(per_row_counts):.2f}.",
            f"- **Symptom Vocabulary**: {len(raw_symptoms)} raw strings -> "
            f"{len(stripped_symptoms)} stripped -> {len(canonical_symptoms)} canonical tokens.",
            f"- **Leading Whitespace Anomaly**: "
            f"{sum(1 for v in raw_symptoms if v != v.lstrip())} of {len(raw_symptoms)} "
            "raw strings have leading spaces.",
            "",
            "## 3. Duplication, Leakage & Conflict Audit",
            "",
            f"- **Exact Duplicate Rows**: {int(ds.duplicated().sum()):,} of {len(ds):,} "
            f"({100.0 * ds.duplicated().sum() / len(ds):.2f}%).",
            f"- **Unique `(Disease, symptom_set)` Patterns**: {len(unique_pairs)} "
            f"(min {int(patterns_per_disease.min())}, "
            f"max {int(patterns_per_disease.max())} per disease).",
            f"- **Conflicting Patterns (same symptom set -> >1 disease)**: "
            f"{conflicting_patterns}.",
            "- **Leakage Implication**: Naive row-level splitting leaks identical "
            "patterns between train and test splits. "
            "Pattern-grouped / deduplicated splitting is mandatory for honest evaluation.",
            "",
            "## 4. Cross-File Consistency & Safety Audit",
            "",
            f"- **Disease Label Mismatch (`dataset.csv` vs `symptom_Description.csv`)**: "
            f"{sorted(ds_diseases_strip - desc_diseases_strip)} vs "
            f"{sorted(desc_diseases_strip - ds_diseases_strip)}.",
            f"- **Duplicate Symptoms in `Symptom-severity.csv`**: "
            f"{sorted(sev_dup_rows['Symptom'].unique().tolist())} (conflicting weights).",
            f"- **Leaked Header Token in `Symptom-severity.csv`**: "
            f"{'prognosis' in set(sev['Symptom'].astype(str).str.strip())}.",
            "- **Safety Exclusion**: `symptom_precaution.csv` contains unvalidated "
            "medication/treatment directives "
            "and is excluded from API/UI outputs.",
            "",
            "## 5. Top 10 Most Frequent & 10 Least Frequent Symptoms (Raw Rows)",
            "",
            "| Rank | Most Frequent Symptom | Row Count | Least Frequent Symptom | Row Count |",
            "| ---: | :--- | ---: | :--- | ---: |",
        ]
    )

    most_common = symptom_freq.most_common(10)
    least_common = sorted(symptom_freq.items(), key=lambda x: (x[1], x[0]))[:10]
    for idx in range(10):
        hi_sym, hi_cnt = most_common[idx]
        lo_sym, lo_cnt = least_common[idx]
        lines.append(f"| {idx + 1} | `{hi_sym}` | {hi_cnt:,} | `{lo_sym}` | {lo_cnt:,} |")

    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file


if __name__ == "__main__":
    report_path = generate_inspection_report()
    print(f"Generated inspection report at: {report_path}")
