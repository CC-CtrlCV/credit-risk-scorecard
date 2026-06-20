from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.data import TARGET
from src.policy import apply_decision_policy, load_decision_policy
from src.scorecard import assign_grade, decision_to_score, score_contributions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch score applicants with the trained scorecard.")
    parser.add_argument("--input", required=True, help="CSV file containing applicant features.")
    parser.add_argument("--output", default="reports/batch_scores.csv", help="Output CSV path.")
    parser.add_argument("--model-path", default="models/scorecard_model.joblib")
    parser.add_argument("--policy", default="config/decision_policy.json")
    parser.add_argument(
        "--contrib-output",
        default=None,
        help="Optional long-format score contribution output CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = joblib.load(args.model_path)
    policy = load_decision_policy(args.policy)
    applicants = pd.read_csv(args.input)
    scores = score_applicants(applicants, artifact, policy)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_path, index=False)

    if args.contrib_output:
        contrib = score_applicant_contributions(applicants, artifact)
        contrib_path = Path(args.contrib_output)
        contrib_path.parent.mkdir(parents=True, exist_ok=True)
        contrib.to_csv(contrib_path, index=False)

    print(
        json.dumps(
            {
                "input_rows": int(len(applicants)),
                "output": str(output_path),
                "contrib_output": args.contrib_output,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def score_applicants(applicants: pd.DataFrame, artifact: dict, policy: dict) -> pd.DataFrame:
    feature_columns = artifact["feature_columns"]
    selected_features = artifact["selected_features"]
    missing = [feature for feature in feature_columns if feature not in applicants.columns]
    if missing:
        raise ValueError(f"Input file is missing required feature columns: {missing}")

    X = applicants[feature_columns].copy()
    for column in feature_columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    woe = artifact["binner"].transform(X)[[f"{feature}_woe" for feature in selected_features]]
    model = artifact["model"]
    pd_bad = model.predict_proba(woe)[:, 1]
    score_params = artifact.get("score_params", {})
    scores = decision_to_score(model.decision_function(woe), **score_params)

    output = pd.DataFrame(
        {
            "row_id": applicants.index,
            "pd": pd_bad,
            "score": scores,
            "grade": assign_grade(scores).to_numpy(),
            "decision": apply_decision_policy(scores, policy).to_numpy(),
        }
    )
    if TARGET in applicants.columns:
        output[TARGET] = applicants[TARGET].to_numpy()
    return output


def score_applicant_contributions(applicants: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    feature_columns = artifact["feature_columns"]
    selected_features = artifact["selected_features"]
    X = applicants[feature_columns].copy()
    for column in feature_columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    return score_contributions(
        artifact["binner"],
        artifact["model"],
        X,
        selected_features,
        **artifact.get("score_params", {}),
    )


if __name__ == "__main__":
    main()

