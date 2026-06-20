from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.metrics import evaluate_binary, population_stability_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor score stability for a scored batch.")
    parser.add_argument("--baseline", default="reports/baseline_scores.csv")
    parser.add_argument("--current", default="reports/batch_scores.csv")
    parser.add_argument("--output-dir", default="reports/monitoring")
    parser.add_argument("--batch-name", default="current_batch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = pd.read_csv(args.baseline)
    current = pd.read_csv(args.current)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary, tables = build_monitoring_outputs(
        baseline=baseline,
        current=current,
        batch_name=args.batch_name,
    )

    tables["score_psi"].to_csv(output_dir / "score_psi.csv", index=False)
    tables["grade_distribution"].to_csv(output_dir / "grade_distribution.csv", index=False)
    tables["decision_distribution"].to_csv(output_dir / "decision_distribution.csv", index=False)
    (output_dir / "monitoring_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "monitoring_report.md").write_text(
        build_monitoring_report(summary, tables),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_monitoring_outputs(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    batch_name: str,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    require_columns(baseline, ["score"], "baseline")
    require_columns(current, ["score"], "current")

    psi_value, psi_table = population_stability_index(baseline["score"], current["score"])
    grade_distribution = compare_distribution(baseline, current, "grade")
    decision_distribution = compare_distribution(baseline, current, "decision")

    summary = {
        "batch_name": batch_name,
        "baseline_rows": int(len(baseline)),
        "current_rows": int(len(current)),
        "score_psi": round(float(psi_value), 6),
        "psi_status": psi_status(psi_value),
        "baseline_avg_score": round(float(baseline["score"].mean()), 4),
        "current_avg_score": round(float(current["score"].mean()), 4),
        "baseline_bad_rate": optional_rate(baseline),
        "current_bad_rate": optional_rate(current),
    }

    if {"SeriousDlqin2yrs", "pd"}.issubset(current.columns):
        metrics = evaluate_binary(current["SeriousDlqin2yrs"], current["pd"])
        summary["current_auc"] = round(metrics["auc"], 6)
        summary["current_ks"] = round(metrics["ks"], 6)

    return summary, {
        "score_psi": psi_table,
        "grade_distribution": grade_distribution,
        "decision_distribution": decision_distribution,
    }


def require_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} file is missing required columns: {missing}")


def compare_distribution(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    column: str,
) -> pd.DataFrame:
    if column not in baseline.columns or column not in current.columns:
        return pd.DataFrame(columns=[column, "baseline_pct", "current_pct", "pct_diff"])

    baseline_pct = baseline[column].value_counts(normalize=True, dropna=False)
    current_pct = current[column].value_counts(normalize=True, dropna=False)
    index = baseline_pct.index.union(current_pct.index)
    table = pd.DataFrame(
        {
            column: index.astype(str),
            "baseline_pct": baseline_pct.reindex(index, fill_value=0).to_numpy(),
            "current_pct": current_pct.reindex(index, fill_value=0).to_numpy(),
        }
    )
    table["pct_diff"] = table["current_pct"] - table["baseline_pct"]
    return table.sort_values(column).reset_index(drop=True)


def optional_rate(frame: pd.DataFrame) -> float | None:
    target = "SeriousDlqin2yrs"
    if target not in frame.columns:
        return None
    return round(float(frame[target].mean()), 6)


def psi_status(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "watch"
    return "drift"


def build_monitoring_report(summary: dict, tables: dict[str, pd.DataFrame]) -> str:
    grade_md = to_markdown(tables["grade_distribution"])
    decision_md = to_markdown(tables["decision_distribution"])
    score_psi_md = to_markdown(tables["score_psi"])
    metrics_lines = [
        f"- Batch: {summary['batch_name']}",
        f"- Baseline rows: {summary['baseline_rows']}",
        f"- Current rows: {summary['current_rows']}",
        f"- Score PSI: {summary['score_psi']:.6f} ({summary['psi_status']})",
        f"- Baseline average score: {summary['baseline_avg_score']:.4f}",
        f"- Current average score: {summary['current_avg_score']:.4f}",
    ]
    if summary.get("current_auc") is not None:
        metrics_lines.append(f"- Current AUC: {summary['current_auc']:.6f}")
    if summary.get("current_ks") is not None:
        metrics_lines.append(f"- Current KS: {summary['current_ks']:.6f}")

    return f"""# Score Monitoring Report

## Summary

{chr(10).join(metrics_lines)}

## Grade Distribution

{grade_md}

## Decision Distribution

{decision_md}

## Score PSI Buckets

{score_psi_md}
"""


def to_markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No columns available in both baseline and current files._"
    return frame.round(6).to_markdown(index=False)


if __name__ == "__main__":
    main()

