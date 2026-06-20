from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ks_curve(y_true: pd.Series | np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"target": np.asarray(y_true).astype(int), "prob": y_prob})
    frame = frame.sort_values("prob", ascending=False).reset_index(drop=True)
    total_bad = max(frame["target"].sum(), 1)
    total_good = max((1 - frame["target"]).sum(), 1)
    frame["cum_bad_rate"] = frame["target"].cumsum() / total_bad
    frame["cum_good_rate"] = (1 - frame["target"]).cumsum() / total_good
    frame["ks"] = (frame["cum_bad_rate"] - frame["cum_good_rate"]).abs()
    frame["sample_rate"] = (np.arange(len(frame)) + 1) / len(frame)
    return frame


def ks_statistic(y_true: pd.Series | np.ndarray, y_prob: np.ndarray) -> float:
    curve = ks_curve(y_true, y_prob)
    return float(curve["ks"].max())


def best_ks_threshold(y_true: pd.Series | np.ndarray, y_prob: np.ndarray) -> float:
    curve = ks_curve(y_true, y_prob)
    idx = curve["ks"].idxmax()
    return float(curve.loc[idx, "prob"])


def evaluate_binary(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    y_true_arr = np.asarray(y_true).astype(int)
    if threshold is None:
        threshold = best_ks_threshold(y_true_arr, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auc": float(roc_auc_score(y_true_arr, y_prob)),
        "average_precision": float(average_precision_score(y_true_arr, y_prob)),
        "ks": ks_statistic(y_true_arr, y_prob),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
    }


def lift_table(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    frame = pd.DataFrame({"target": np.asarray(y_true).astype(int), "prob": y_prob})
    frame = frame.sort_values("prob", ascending=False).reset_index(drop=True)
    frame["bucket"] = pd.qcut(frame.index + 1, q=n_bins, labels=False, duplicates="drop") + 1
    grouped = frame.groupby("bucket").agg(
        total=("target", "size"),
        bad=("target", "sum"),
        avg_prob=("prob", "mean"),
    )
    grouped["bad_rate"] = grouped["bad"] / grouped["total"]
    grouped["cum_bad"] = grouped["bad"].cumsum()
    grouped["cum_total"] = grouped["total"].cumsum()
    grouped["cum_bad_capture"] = grouped["cum_bad"] / max(grouped["bad"].sum(), 1)
    base_bad_rate = frame["target"].mean()
    grouped["lift"] = grouped["bad_rate"] / base_bad_rate if base_bad_rate > 0 else 0
    return grouped.reset_index()


def population_stability_index(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    buckets: int = 10,
) -> tuple[float, pd.DataFrame]:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.quantile(expected, quantiles)
    edges = np.unique(edges)
    if len(edges) < 3:
        edges = np.linspace(np.nanmin(expected), np.nanmax(expected), buckets + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_bins = pd.Series(pd.cut(expected, bins=edges, include_lowest=True))
    actual_bins = pd.Series(pd.cut(actual, bins=edges, include_lowest=True))
    expected_pct = expected_bins.value_counts(sort=False, normalize=True)
    actual_pct = actual_bins.value_counts(sort=False, normalize=True)

    table = pd.DataFrame(
        {
            "bucket": expected_pct.index.astype(str),
            "expected_pct": expected_pct.to_numpy(),
            "actual_pct": actual_pct.reindex(expected_pct.index, fill_value=0).to_numpy(),
        }
    )
    eps = 1e-6
    table["psi_component"] = (table["actual_pct"] - table["expected_pct"]) * np.log(
        (table["actual_pct"] + eps) / (table["expected_pct"] + eps)
    )
    return float(table["psi_component"].sum()), table
