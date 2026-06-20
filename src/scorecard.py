from __future__ import annotations

import numpy as np
import pandas as pd

from src.woe import WOETransformer


def score_factor(pdo: float = 50.0) -> float:
    return float(pdo / np.log(2))


def probability_to_score(
    probability: np.ndarray,
    base_score: float = 600.0,
    pdo: float = 50.0,
    base_bad_odds: float = 1 / 20,
) -> np.ndarray:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    log_bad_odds = np.log(probability / (1 - probability))
    factor = score_factor(pdo)
    return base_score - factor * (log_bad_odds - np.log(base_bad_odds))


def decision_to_score(
    log_bad_odds: np.ndarray,
    base_score: float = 600.0,
    pdo: float = 50.0,
    base_bad_odds: float = 1 / 20,
) -> np.ndarray:
    factor = score_factor(pdo)
    return base_score - factor * (np.asarray(log_bad_odds) - np.log(base_bad_odds))


def assign_grade(score: pd.Series | np.ndarray) -> pd.Series:
    values = pd.Series(score)
    return pd.cut(
        values,
        bins=[-np.inf, 550, 600, 650, 700, np.inf],
        labels=["E", "D", "C", "B", "A"],
        right=False,
    ).astype(str)


def scorecard_base_points(
    intercept: float,
    base_score: float = 600.0,
    pdo: float = 50.0,
    base_bad_odds: float = 1 / 20,
) -> float:
    factor = score_factor(pdo)
    return float(base_score + factor * np.log(base_bad_odds) - factor * intercept)


def build_scorecard_table(
    transformer: WOETransformer,
    model,
    selected_features: list[str],
    base_score: float = 600.0,
    pdo: float = 50.0,
    base_bad_odds: float = 1 / 20,
) -> pd.DataFrame:
    feature_names = [f"{feature}_woe" for feature in selected_features]
    coef_map = dict(zip(feature_names, model.coef_[0]))
    factor = score_factor(pdo)
    base_points = scorecard_base_points(
        float(model.intercept_[0]),
        base_score=base_score,
        pdo=pdo,
        base_bad_odds=base_bad_odds,
    )

    rows = [
        {
            "feature": "BASE",
            "bin": "intercept",
            "woe": np.nan,
            "coef": np.nan,
            "points": base_points,
            "bad_rate": np.nan,
            "iv": np.nan,
            "total": np.nan,
        }
    ]

    for feature in selected_features:
        rule = transformer.rules_[feature]
        coef = float(coef_map[f"{feature}_woe"])
        for item in rule.table:
            woe = float(item["woe"])
            rows.append(
                {
                    "feature": feature,
                    "bin": item["bin"],
                    "woe": woe,
                    "coef": coef,
                    "points": float(-factor * coef * woe),
                    "bad_rate": float(item["bad_rate"]),
                    "iv": rule.iv,
                    "total": int(item["total"]),
                }
            )
    return pd.DataFrame(rows)


def score_contributions(
    transformer: WOETransformer,
    model,
    X: pd.DataFrame,
    selected_features: list[str],
    base_score: float = 600.0,
    pdo: float = 50.0,
    base_bad_odds: float = 1 / 20,
) -> pd.DataFrame:
    labels = transformer.bin_labels(X)
    coef_map = dict(zip([f"{f}_woe" for f in selected_features], model.coef_[0]))
    factor = score_factor(pdo)
    rows = []
    for idx in X.index:
        base_points = scorecard_base_points(
            float(model.intercept_[0]),
            base_score=base_score,
            pdo=pdo,
            base_bad_odds=base_bad_odds,
        )
        rows.append({"row_id": idx, "feature": "BASE", "bin": "intercept", "points": base_points})
        for feature in selected_features:
            rule = transformer.rules_[feature]
            label = str(labels.loc[idx, feature])
            woe = float(rule.woe_map.get(label, rule.default_woe))
            coef = float(coef_map[f"{feature}_woe"])
            rows.append(
                {
                    "row_id": idx,
                    "feature": feature,
                    "bin": label,
                    "points": float(-factor * coef * woe),
                }
            )
    return pd.DataFrame(rows)

