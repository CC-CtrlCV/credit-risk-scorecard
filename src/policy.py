from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_POLICY = {
    "approve_min_score": 650,
    "manual_review_min_score": 580,
    "labels": {
        "approve": "approve",
        "manual_review": "manual_review",
        "reject": "reject",
    },
}


def load_decision_policy(policy_path: str | Path | None = None) -> dict:
    if policy_path is None:
        policy_path = Path("config/decision_policy.json")
    path = Path(policy_path)
    if not path.exists():
        return DEFAULT_POLICY.copy()

    with path.open("r", encoding="utf-8") as file:
        policy = json.load(file)

    merged = DEFAULT_POLICY.copy()
    merged.update(policy)
    merged["labels"] = {**DEFAULT_POLICY["labels"], **policy.get("labels", {})}
    return merged


def apply_decision_policy(scores: pd.Series | np.ndarray, policy: dict) -> pd.Series:
    values = pd.Series(scores, dtype=float)
    labels = policy.get("labels", DEFAULT_POLICY["labels"])
    return pd.Series(
        np.select(
            [
                values >= float(policy["approve_min_score"]),
                values >= float(policy["manual_review_min_score"]),
            ],
            [labels["approve"], labels["manual_review"]],
            default=labels["reject"],
        ),
        index=values.index,
    )

