from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import TARGET


DEFAULT_SCORE_BINS = [-np.inf, 520, 560, 580, 600, 620, 650, 680, np.inf]
DEFAULT_CUTOFFS = [520, 540, 560, 580, 600, 620, 650, 680, 700]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run score cutoff and approval strategy analysis.")
    parser.add_argument("--scores", default="reports/batch_scores.csv")
    parser.add_argument("--output-dir", default="reports/strategy")
    parser.add_argument("--batch-name", default="current_batch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scored = pd.read_csv(args.scores)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary, tables = build_strategy_outputs(scored, args.batch_name)
    tables["score_band"].to_csv(output_dir / "score_band_table.csv", index=False)
    tables["cutoff"].to_csv(output_dir / "cutoff_simulation.csv", index=False)
    (output_dir / "strategy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "strategy_report.md").write_text(
        build_strategy_report(summary, tables),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_strategy_outputs(scored: pd.DataFrame, batch_name: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    require_columns(scored, ["score", "pd"], "scores")
    band_table = score_band_table(scored)
    cutoff_table = cutoff_simulation(scored)
    best_cutoff = choose_balanced_cutoff(cutoff_table)
    summary = {
        "batch_name": batch_name,
        "rows": int(len(scored)),
        "avg_pd": round(float(scored["pd"].mean()), 6),
        "avg_score": round(float(scored["score"].mean()), 4),
        "best_balanced_cutoff": int(best_cutoff["cutoff"]),
        "best_cutoff_approve_rate": round(float(best_cutoff["approve_rate"]), 6),
        "best_cutoff_reject_bad_capture": nullable_round(best_cutoff.get("reject_bad_capture")),
    }
    if TARGET in scored.columns:
        summary["bad_rate"] = round(float(scored[TARGET].mean()), 6)
    return summary, {"score_band": band_table, "cutoff": cutoff_table}


def score_band_table(
    scored: pd.DataFrame,
    bins: list[float] | None = None,
    score_col: str = "score",
    pd_col: str = "pd",
    target_col: str = TARGET,
) -> pd.DataFrame:
    require_columns(scored, [score_col, pd_col], "scores")
    bins = bins or DEFAULT_SCORE_BINS
    frame = scored.copy()
    frame["score_band"] = pd.cut(frame[score_col], bins=bins, include_lowest=True)
    grouped = frame.groupby("score_band", observed=False).agg(
        total=(score_col, "size"),
        avg_score=(score_col, "mean"),
        avg_pd=(pd_col, "mean"),
    )
    grouped["total_pct"] = grouped["total"] / max(len(frame), 1)
    if target_col in frame.columns:
        grouped["bad_count"] = frame.groupby("score_band", observed=False)[target_col].sum()
        grouped["bad_rate"] = grouped["bad_count"] / grouped["total"].replace(0, np.nan)
    return grouped.reset_index().assign(score_band=lambda df: df["score_band"].astype(str))


def cutoff_simulation(
    scored: pd.DataFrame,
    cutoffs: list[int] | None = None,
    score_col: str = "score",
    pd_col: str = "pd",
    target_col: str = TARGET,
) -> pd.DataFrame:
    require_columns(scored, [score_col, pd_col], "scores")
    cutoffs = cutoffs or DEFAULT_CUTOFFS
    total = max(len(scored), 1)
    total_bad = float(scored[target_col].sum()) if target_col in scored.columns else np.nan
    rows = []
    for cutoff in cutoffs:
        approved = scored[score_col] >= cutoff
        rejected = ~approved
        row = {
            "cutoff": int(cutoff),
            "approve_count": int(approved.sum()),
            "reject_count": int(rejected.sum()),
            "approve_rate": float(approved.mean()),
            "reject_rate": float(rejected.mean()),
            "approved_avg_pd": safe_mean(scored.loc[approved, pd_col]),
            "rejected_avg_pd": safe_mean(scored.loc[rejected, pd_col]),
        }
        if target_col in scored.columns:
            approved_bad = float(scored.loc[approved, target_col].sum())
            rejected_bad = float(scored.loc[rejected, target_col].sum())
            row.update(
                {
                    "approved_bad_rate": approved_bad / max(float(approved.sum()), 1.0),
                    "rejected_bad_rate": rejected_bad / max(float(rejected.sum()), 1.0),
                    "reject_bad_capture": rejected_bad / total_bad if total_bad > 0 else 0.0,
                    "portfolio_bad_rate": float(scored[target_col].sum()) / total,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def choose_balanced_cutoff(cutoff_table: pd.DataFrame) -> pd.Series:
    table = cutoff_table.copy()
    target_approve_rate = 0.65
    if "reject_bad_capture" in table.columns:
        table["objective"] = table["reject_bad_capture"] - (
            table["approve_rate"] - target_approve_rate
        ).abs()
    else:
        table["objective"] = -(table["approve_rate"] - target_approve_rate).abs()
    return table.sort_values(["objective", "approve_rate"], ascending=[False, False]).iloc[0]


def build_strategy_report(summary: dict, tables: dict[str, pd.DataFrame]) -> str:
    return f"""# Approval Strategy Report

## Summary

- Batch: {summary['batch_name']}
- Rows: {summary['rows']}
- Average PD: {summary['avg_pd']:.6f}
- Average score: {summary['avg_score']:.4f}
- Best balanced cutoff: {summary['best_balanced_cutoff']}
- Best cutoff approve rate: {summary['best_cutoff_approve_rate']:.6f}
- Best cutoff reject bad capture: {format_optional(summary.get('best_cutoff_reject_bad_capture'))}

## Score Band Table

{tables['score_band'].round(6).to_markdown(index=False)}

## Cutoff Simulation

{tables['cutoff'].round(6).to_markdown(index=False)}
"""


def require_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} file is missing required columns: {missing}")


def safe_mean(series: pd.Series) -> float:
    if series.empty:
        return float("nan")
    return float(series.mean())


def nullable_round(value: object, digits: int = 6) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def format_optional(value: object) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.6f}"


if __name__ == "__main__":
    main()
