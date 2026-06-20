from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BinningRule:
    feature: str
    kind: str
    edges: list[float] | None
    categories: list[str] | None
    woe_map: dict[str, float]
    default_woe: float
    iv: float
    table: list[dict]


class WOETransformer:
    def __init__(
        self,
        max_bins: int = 5,
        min_category_rate: float = 0.01,
        smoothing: float = 0.5,
        missing_label: str = "MISSING",
        other_label: str = "OTHER",
    ) -> None:
        self.max_bins = max_bins
        self.min_category_rate = min_category_rate
        self.smoothing = smoothing
        self.missing_label = missing_label
        self.other_label = other_label
        self.rules_: dict[str, BinningRule] = {}
        self.iv_table_: pd.DataFrame | None = None
        self.feature_names_out_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WOETransformer":
        y = pd.Series(y).astype(int).reset_index(drop=True)
        if y.nunique() != 2:
            raise ValueError("WOETransformer expects a binary target with both classes.")

        self.rules_ = {}
        iv_rows = []
        for feature in X.columns:
            series = X[feature].reset_index(drop=True)
            kind = self._infer_kind(series)
            labels, edges, categories = self._fit_bins(series, kind)
            rule = self._fit_woe_table(feature, kind, labels, y, edges, categories)
            self.rules_[feature] = rule
            iv_rows.append({"feature": feature, "iv": rule.iv, "kind": kind})

        self.iv_table_ = pd.DataFrame(iv_rows).sort_values("iv", ascending=False)
        self.feature_names_out_ = [f"{feature}_woe" for feature in X.columns]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.rules_:
            raise RuntimeError("WOETransformer has not been fitted.")

        transformed = {}
        for feature, rule in self.rules_.items():
            labels = self._apply_bins(X[feature], rule)
            values = labels.map(rule.woe_map).fillna(rule.default_woe).astype(float)
            transformed[f"{feature}_woe"] = values.to_numpy()
        return pd.DataFrame(transformed, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def bin_labels(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.rules_:
            raise RuntimeError("WOETransformer has not been fitted.")

        labels = {}
        for feature, rule in self.rules_.items():
            labels[feature] = self._apply_bins(X[feature], rule).to_numpy()
        return pd.DataFrame(labels, index=X.index)

    def _infer_kind(self, series: pd.Series) -> str:
        numeric = pd.api.types.is_numeric_dtype(series)
        non_missing_unique = series.dropna().nunique()
        if numeric and non_missing_unique > max(10, self.max_bins * 2):
            return "numeric"
        return "categorical"

    def _fit_bins(
        self,
        series: pd.Series,
        kind: str,
    ) -> tuple[pd.Series, list[float] | None, list[str] | None]:
        if kind == "numeric":
            numeric = pd.to_numeric(series, errors="coerce")
            non_missing = numeric.dropna()
            if non_missing.nunique() <= 1:
                edges = [-np.inf, np.inf]
            else:
                quantiles = min(self.max_bins, int(non_missing.nunique()))
                try:
                    _, raw_edges = pd.qcut(
                        non_missing,
                        q=quantiles,
                        retbins=True,
                        duplicates="drop",
                    )
                    edges = np.unique(raw_edges).astype(float).tolist()
                except ValueError:
                    edges = [float(non_missing.min()), float(non_missing.max())]

                if len(edges) <= 2:
                    edges = [-np.inf, np.inf]
                else:
                    edges[0] = -np.inf
                    edges[-1] = np.inf

            return self._cut_numeric(numeric, edges), edges, None

        labels = self._clean_categorical(series)
        min_count = max(1, int(len(series) * self.min_category_rate))
        counts = labels.value_counts(dropna=False)
        categories = counts[counts >= min_count].index.astype(str).tolist()
        if len(categories) > self.max_bins:
            categories = counts.head(self.max_bins - 1).index.astype(str).tolist()
        if self.missing_label not in categories and (labels == self.missing_label).any():
            categories.append(self.missing_label)

        labels = labels.where(labels.isin(categories), self.other_label)
        return labels.astype(str), categories, categories

    def _fit_woe_table(
        self,
        feature: str,
        kind: str,
        labels: pd.Series,
        y: pd.Series,
        edges: list[float] | None,
        categories: list[str] | None,
    ) -> BinningRule:
        frame = pd.DataFrame({"bin": labels.astype(str), "target": y})
        grouped = frame.groupby("bin", dropna=False)["target"].agg(["count", "sum"])
        grouped = grouped.rename(columns={"count": "total", "sum": "bad"})
        grouped["good"] = grouped["total"] - grouped["bad"]
        grouped["bad_rate"] = grouped["bad"] / grouped["total"]

        total_good = grouped["good"].sum()
        total_bad = grouped["bad"].sum()
        n_bins = len(grouped)
        grouped["good_dist"] = (grouped["good"] + self.smoothing) / (
            total_good + self.smoothing * n_bins
        )
        grouped["bad_dist"] = (grouped["bad"] + self.smoothing) / (
            total_bad + self.smoothing * n_bins
        )
        grouped["woe"] = np.log(grouped["good_dist"] / grouped["bad_dist"])
        grouped["iv_component"] = (
            grouped["good_dist"] - grouped["bad_dist"]
        ) * grouped["woe"]
        grouped = grouped.reset_index()

        if kind == "numeric" and edges:
            grouped["_order"] = grouped["bin"].map(self._numeric_bin_order(edges))
            grouped = grouped.sort_values(["_order", "bin"]).drop(columns="_order")
        else:
            grouped = grouped.sort_values("bad_rate")

        woe_map = dict(zip(grouped["bin"], grouped["woe"].astype(float)))
        default_woe = float(grouped["woe"].mean())
        iv = float(grouped["iv_component"].sum())
        table = grouped.to_dict(orient="records")
        return BinningRule(
            feature=feature,
            kind=kind,
            edges=edges,
            categories=categories,
            woe_map=woe_map,
            default_woe=default_woe,
            iv=iv,
            table=table,
        )

    def _apply_bins(self, series: pd.Series, rule: BinningRule) -> pd.Series:
        if rule.kind == "numeric":
            numeric = pd.to_numeric(series, errors="coerce")
            return self._cut_numeric(numeric, rule.edges or [-np.inf, np.inf])

        labels = self._clean_categorical(series)
        categories = set(rule.categories or [])
        labels = labels.where(labels.isin(categories), self.other_label)
        return labels.astype(str)

    def _cut_numeric(self, series: pd.Series, edges: list[float]) -> pd.Series:
        cut = pd.cut(series, bins=edges, include_lowest=True, duplicates="drop")
        labels = cut.astype("object").where(cut.notna(), self.missing_label)
        return labels.astype(str)

    def _clean_categorical(self, series: pd.Series) -> pd.Series:
        def normalize(value: object) -> str:
            if pd.isna(value):
                return self.missing_label
            if isinstance(value, (int, float, np.integer, np.floating)):
                value_float = float(value)
                if np.isfinite(value_float) and value_float.is_integer():
                    return str(int(value_float))
            return str(value)

        return series.map(normalize).astype(str)

    def _numeric_bin_order(self, edges: list[float]) -> dict[str, int]:
        order = {}
        probe = pd.Series(
            [
                -1e12 if np.isneginf(left) else (1e12 if np.isposinf(right) else (left + right) / 2)
                for left, right in zip(edges[:-1], edges[1:])
            ]
        )
        labels = self._cut_numeric(probe, edges)
        for idx, label in enumerate(labels):
            order[label] = idx
        order[self.missing_label] = len(edges) + 1
        return order


def flatten_woe_tables(transformer: WOETransformer) -> pd.DataFrame:
    rows = []
    for feature, rule in transformer.rules_.items():
        for row in rule.table:
            rows.append(
                {
                    "feature": feature,
                    "bin": row["bin"],
                    "total": int(row["total"]),
                    "bad": int(row["bad"]),
                    "good": int(row["good"]),
                    "bad_rate": float(row["bad_rate"]),
                    "woe": float(row["woe"]),
                    "iv_component": float(row["iv_component"]),
                    "iv": rule.iv,
                }
            )
    return pd.DataFrame(rows)
