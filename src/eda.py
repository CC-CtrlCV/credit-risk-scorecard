from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import FEATURE_COLUMNS, TARGET


DEFAULT_EDA_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]


def build_eda_outputs(
    df: pd.DataFrame,
    output_dir: Path,
    figure_dir: Path,
    data_source: str,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    overview = dataset_overview(df, data_source)
    feature_summary = numeric_feature_summary(df)
    missing_summary = missing_value_summary(df)
    bad_rate_tables = {
        feature: bad_rate_by_feature_bin(df, feature)
        for feature in DEFAULT_EDA_FEATURES
        if feature in df.columns
    }

    overview.to_csv(output_dir / "eda_overview.csv", index=False)
    feature_summary.to_csv(output_dir / "eda_feature_summary.csv", index=False)
    missing_summary.to_csv(output_dir / "eda_missing_summary.csv", index=False)
    for feature, table in bad_rate_tables.items():
        table.to_csv(output_dir / f"eda_bad_rate_{safe_name(feature)}.csv", index=False)

    save_target_distribution(df, figure_dir / "eda_target_distribution.png")
    save_missing_rate_plot(missing_summary, figure_dir / "eda_missing_rates.png")
    for feature, table in bad_rate_tables.items():
        save_bad_rate_plot(table, feature, figure_dir / f"eda_bad_rate_{safe_name(feature)}.png")

    report = build_eda_report(
        overview=overview,
        feature_summary=feature_summary,
        missing_summary=missing_summary,
        bad_rate_tables=bad_rate_tables,
    )
    (output_dir / "eda_report.md").write_text(report, encoding="utf-8")

    return {
        "overview": overview,
        "feature_summary": feature_summary,
        "missing_summary": missing_summary,
        **{f"bad_rate_{feature}": table for feature, table in bad_rate_tables.items()},
    }


def dataset_overview(df: pd.DataFrame, data_source: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metric": "data_source", "value": data_source},
            {"metric": "rows", "value": len(df)},
            {"metric": "columns", "value": len(df.columns)},
            {"metric": "target", "value": TARGET},
            {"metric": "bad_count", "value": int(df[TARGET].sum())},
            {"metric": "good_count", "value": int((1 - df[TARGET]).sum())},
            {"metric": "bad_rate", "value": float(df[TARGET].mean())},
        ]
    )


def numeric_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURE_COLUMNS:
        series = pd.to_numeric(df[feature], errors="coerce")
        rows.append(
            {
                "feature": feature,
                "count": int(series.count()),
                "missing_rate": float(series.isna().mean()),
                "mean": float(series.mean()) if series.count() else np.nan,
                "std": float(series.std()) if series.count() else np.nan,
                "min": float(series.min()) if series.count() else np.nan,
                "p25": float(series.quantile(0.25)) if series.count() else np.nan,
                "p50": float(series.quantile(0.50)) if series.count() else np.nan,
                "p75": float(series.quantile(0.75)) if series.count() else np.nan,
                "p95": float(series.quantile(0.95)) if series.count() else np.nan,
                "max": float(series.max()) if series.count() else np.nan,
                "unique_count": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in [TARGET, *FEATURE_COLUMNS]:
        rows.append(
            {
                "column": column,
                "missing_count": int(df[column].isna().sum()),
                "missing_rate": float(df[column].isna().mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("missing_rate", ascending=False)


def bad_rate_by_feature_bin(
    df: pd.DataFrame,
    feature: str,
    max_bins: int = 8,
) -> pd.DataFrame:
    series = pd.to_numeric(df[feature], errors="coerce")
    frame = pd.DataFrame({feature: series, TARGET: df[TARGET]})
    non_missing = frame.dropna(subset=[feature]).copy()
    if non_missing.empty:
        return pd.DataFrame(columns=["bin", "total", "bad", "bad_rate", "sample_pct"])

    unique_count = non_missing[feature].nunique()
    if unique_count <= max_bins:
        non_missing["bin"] = non_missing[feature].map(format_discrete_bin)
        non_missing["_bin_order"] = non_missing[feature].rank(method="dense").astype(int)
    else:
        try:
            qcut = pd.qcut(
                non_missing[feature],
                q=max_bins,
                duplicates="drop",
            )
            non_missing["bin"] = qcut.map(format_interval_bin).astype(str)
            non_missing["_bin_order"] = qcut.cat.codes
        except ValueError:
            non_missing["bin"] = "ALL"
            non_missing["_bin_order"] = 0

    missing = frame.loc[frame[feature].isna(), [TARGET]].copy()
    if not missing.empty:
        missing["bin"] = "MISSING"
        missing["_bin_order"] = int(non_missing["_bin_order"].max()) + 1
        combined = pd.concat(
            [non_missing[["bin", "_bin_order", TARGET]], missing],
            ignore_index=True,
        )
    else:
        combined = non_missing[["bin", "_bin_order", TARGET]]

    grouped = combined.groupby("bin", dropna=False).agg(
        total=(TARGET, "size"),
        bad=(TARGET, "sum"),
        _bin_order=("_bin_order", "min"),
    )
    grouped["bad_rate"] = grouped["bad"] / grouped["total"]
    grouped["sample_pct"] = grouped["total"] / len(df)
    return grouped.sort_values("_bin_order").drop(columns="_bin_order").reset_index()


def save_target_distribution(df: pd.DataFrame, output_path: Path) -> None:
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4), dpi=140)
    ax.bar(["Good", "Bad"], [counts.get(0, 0), counts.get(1, 0)], color=["#2563eb", "#dc2626"])
    ax.set_title("Target Distribution")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_missing_rate_plot(missing_summary: pd.DataFrame, output_path: Path) -> None:
    plot_df = missing_summary[missing_summary["missing_rate"] > 0].copy()
    fig, ax = plt.subplots(figsize=(8, 4), dpi=140)
    if plot_df.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center")
        ax.set_axis_off()
    else:
        plot_df = plot_df.sort_values("missing_rate")
        ax.barh(plot_df["column"], plot_df["missing_rate"], color="#f59e0b")
        ax.set_xlabel("Missing rate")
        ax.set_title("Missing Rate by Column")
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_bad_rate_plot(table: pd.DataFrame, feature: str, output_path: Path) -> None:
    plot_df = table.copy()
    fig, ax = plt.subplots(figsize=(8, 4), dpi=140)
    ax.bar(plot_df["bin"].astype(str), plot_df["bad_rate"], color="#0f766e")
    ax.set_title(f"Bad Rate by {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Bad rate")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def build_eda_report(
    overview: pd.DataFrame,
    feature_summary: pd.DataFrame,
    missing_summary: pd.DataFrame,
    bad_rate_tables: dict[str, pd.DataFrame],
) -> str:
    overview_md = overview.to_markdown(index=False)
    top_missing = missing_summary.head(8).round(6).to_markdown(index=False)
    feature_md = feature_summary[
        ["feature", "missing_rate", "mean", "p50", "p95", "max", "unique_count"]
    ].round(6).to_markdown(index=False)

    sections = []
    for feature, table in bad_rate_tables.items():
        sections.append(
            f"### {feature}\n\n"
            f"{table.round(6).to_markdown(index=False)}"
        )
    sections_md = "\n\n".join(sections)

    return f"""# EDA Report

## Dataset Overview

{overview_md}

## Missing Values

{top_missing}

## Numeric Feature Summary

{feature_md}

## Bad Rate by Feature Bin

{sections_md}
"""


def format_discrete_bin(value: object) -> str:
    if pd.isna(value):
        return "MISSING"
    value_float = float(value)
    if np.isfinite(value_float) and value_float.is_integer():
        return str(int(value_float))
    return str(value)


def format_interval_bin(value: object) -> str:
    if not isinstance(value, pd.Interval):
        return str(value)
    left = "-inf" if np.isneginf(value.left) else f"{value.left:.3g}"
    right = "inf" if np.isposinf(value.right) else f"{value.right:.3g}"
    return f"({left}, {right}]"


def safe_name(name: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in name)
