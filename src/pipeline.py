from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 1) - 1)))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURE_COLUMNS, TARGET, load_credit_data, validate_credit_schema
from src.eda import build_eda_outputs
from src.explainability import try_save_shap_summary
from src.metrics import (
    best_ks_threshold,
    evaluate_binary,
    lift_table,
    population_stability_index,
)
from src.plots import save_iv_plot, save_ks_plot, save_roc_plot, save_score_distribution
from src.policy import apply_decision_policy, load_decision_policy
from src.scorecard import assign_grade, build_scorecard_table, decision_to_score
from src.strategy import build_strategy_outputs, build_strategy_report
from src.woe import WOETransformer, flatten_woe_tables


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a bank credit risk scorecard.")
    parser.add_argument("--data-path", default=None, help="Path to Give Me Some Credit cs-training.csv.")
    parser.add_argument("--demo-rows", type=int, default=5000, help="Rows for synthetic demo data.")
    parser.add_argument("--use-demo-data", action="store_true", help="Force synthetic demo data.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--max-bins", type=int, default=5)
    parser.add_argument("--min-iv", type=float, default=0.02)
    parser.add_argument("--max-iv", type=float, default=10.0)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--policy", default="config/decision_policy.json")
    parser.add_argument(
        "--require-real-data",
        action="store_true",
        help="Fail instead of using demo data when no raw dataset is found.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    figure_dir = output_dir / "figures"
    model_dir = Path(args.model_dir)
    processed_dir = Path(args.processed_dir)
    for path in [output_dir, figure_dir, model_dir, processed_dir]:
        path.mkdir(parents=True, exist_ok=True)

    decision_policy = load_decision_policy(args.policy)
    df, source = load_credit_data(
        args.data_path,
        demo_rows=args.demo_rows,
        seed=args.seed,
        require_real_data=args.require_real_data,
        force_demo=args.use_demo_data,
    )
    data_quality = validate_credit_schema(df)
    df.to_csv(processed_dir / "modeling_dataset.csv", index=False)
    data_quality.to_csv(output_dir / "data_quality.csv", index=False)
    build_eda_outputs(df, output_dir, figure_dir, source)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.seed,
    )

    binner = WOETransformer(max_bins=args.max_bins)
    X_train_woe_all = binner.fit_transform(X_train, y_train)
    X_test_woe_all = binner.transform(X_test)

    iv_table = binner.iv_table_.copy()
    selected_features = iv_table.loc[
        (iv_table["iv"] >= args.min_iv) & (iv_table["iv"] <= args.max_iv),
        "feature",
    ].tolist()
    if not selected_features:
        selected_features = iv_table.head(min(8, len(iv_table)))["feature"].tolist()

    selected_woe_cols = [f"{feature}_woe" for feature in selected_features]
    X_train_woe = X_train_woe_all[selected_woe_cols]
    X_test_woe = X_test_woe_all[selected_woe_cols]

    scorecard_model = LogisticRegression(max_iter=1000, solver="lbfgs")
    scorecard_model.fit(X_train_woe, y_train)
    train_prob = scorecard_model.predict_proba(X_train_woe)[:, 1]
    test_prob = scorecard_model.predict_proba(X_test_woe)[:, 1]
    threshold = best_ks_threshold(y_train, train_prob)
    scorecard_metrics = evaluate_binary(y_test, test_prob, threshold=threshold)

    train_scores = decision_to_score(scorecard_model.decision_function(X_train_woe))
    test_scores = decision_to_score(scorecard_model.decision_function(X_test_woe))
    psi_value, psi_table = population_stability_index(train_scores, test_scores)

    comparison_rows, model_probabilities = train_comparison_models(
        X_train,
        X_test,
        y_train,
        y_test,
        seed=args.seed,
    )
    comparison_rows.insert(
        0,
        {
            "model": "WOE + Logistic Scorecard",
            **scorecard_metrics,
        },
    )
    comparison = pd.DataFrame(comparison_rows).sort_values("auc", ascending=False)
    comparison_public = comparison.drop(columns=["fitted_model"], errors="ignore")

    model_probabilities["WOE + Logistic Scorecard"] = test_prob

    scorecard_table = build_scorecard_table(binner, scorecard_model, selected_features)
    woe_table = flatten_woe_tables(binner)
    lift = lift_table(y_test, test_prob)

    predictions = X_test.copy()
    predictions[TARGET] = y_test
    predictions["pd"] = test_prob
    predictions["score"] = test_scores
    predictions["grade"] = assign_grade(test_scores).to_numpy()
    predictions["approve_decision"] = apply_decision_policy(test_scores, decision_policy).to_numpy()
    strategy_scored = predictions.rename(columns={"approve_decision": "decision"})
    strategy_summary, strategy_tables = build_strategy_outputs(
        strategy_scored[["pd", "score", "grade", "decision", TARGET]],
        "validation_split",
    )

    baseline_scores = pd.DataFrame(
        {
            "row_id": X_train.index,
            "pd": train_prob,
            "score": train_scores,
            "grade": assign_grade(train_scores).to_numpy(),
            "decision": apply_decision_policy(train_scores, decision_policy).to_numpy(),
            TARGET: y_train.to_numpy(),
        }
    )

    iv_table.to_csv(output_dir / "iv_table.csv", index=False)
    woe_table.to_csv(output_dir / "woe_table.csv", index=False)
    scorecard_table.to_csv(output_dir / "scorecard_table.csv", index=False)
    comparison_public.to_csv(output_dir / "model_comparison.csv", index=False)
    psi_table.to_csv(output_dir / "psi_table.csv", index=False)
    lift.to_csv(output_dir / "lift_table.csv", index=False)
    baseline_scores.to_csv(output_dir / "baseline_scores.csv", index=False)
    strategy_tables["score_band"].to_csv(output_dir / "score_band_table.csv", index=False)
    strategy_tables["cutoff"].to_csv(output_dir / "cutoff_simulation.csv", index=False)
    (output_dir / "strategy_report.md").write_text(
        build_strategy_report(strategy_summary, strategy_tables),
        encoding="utf-8",
    )
    predictions.head(500).to_csv(output_dir / "predictions_sample.csv", index=False)

    save_roc_plot(y_test, model_probabilities, figure_dir / "roc_curve.png")
    save_ks_plot(y_test, test_prob, figure_dir / "ks_curve.png")
    save_score_distribution(y_test, test_scores, figure_dir / "score_distribution.png")
    save_iv_plot(iv_table, figure_dir / "iv_top_features.png")

    shap_status = "not attempted"
    best_tree_model = max(
        (row for row in comparison_rows if row.get("fitted_model") is not None),
        key=lambda row: row.get("auc", -1),
        default=None,
    )
    if best_tree_model is not None:
        shap_status = try_save_shap_summary(
            best_tree_model["fitted_model"],
            prepare_numeric_matrix(X_test),
            figure_dir / "shap_summary.png",
        )

    artifact = {
        "binner": binner,
        "model": scorecard_model,
        "selected_features": selected_features,
        "feature_columns": FEATURE_COLUMNS,
        "target": TARGET,
        "threshold": threshold,
        "score_params": {
            "base_score": 600.0,
            "pdo": 50.0,
            "base_bad_odds": 1 / 20,
        },
        "feature_defaults": X_train.median(numeric_only=True).to_dict(),
        "decision_policy": decision_policy,
        "data_source": source,
    }
    joblib.dump(artifact, model_dir / "scorecard_model.joblib")

    for row in comparison_rows:
        row.pop("fitted_model", None)

    report = build_report(
        source=source,
        df=df,
        selected_features=selected_features,
        scorecard_metrics=scorecard_metrics,
        comparison=comparison_public,
        psi_value=psi_value,
        shap_status=shap_status,
    )
    (output_dir / "model_report.md").write_text(report, encoding="utf-8")

    print(json.dumps(
        {
            "data_source": source,
            "rows": int(len(df)),
            "bad_rate": round(float(y.mean()), 4),
            "selected_features": selected_features,
            "scorecard_auc": round(scorecard_metrics["auc"], 4),
            "scorecard_ks": round(scorecard_metrics["ks"], 4),
            "psi": round(psi_value, 4),
            "report": str(output_dir / "model_report.md"),
            "model": str(model_dir / "scorecard_model.joblib"),
        },
        ensure_ascii=False,
        indent=2,
    ))


def train_comparison_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    seed: int,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    rows: list[dict] = []
    probabilities: dict[str, np.ndarray] = {}

    numeric_logit = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    fit_and_collect(
        "Raw Numeric Logistic",
        numeric_logit,
        X_train,
        X_test,
        y_train,
        y_test,
        rows,
        probabilities,
    )

    random_forest = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=180,
                    min_samples_leaf=40,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    fit_and_collect(
        "Random Forest",
        random_forest,
        X_train,
        X_test,
        y_train,
        y_test,
        rows,
        probabilities,
        keep_model=True,
    )

    gradient_boosting = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=3,
                    random_state=seed,
                ),
            ),
        ]
    )
    fit_and_collect(
        "Gradient Boosting",
        gradient_boosting,
        X_train,
        X_test,
        y_train,
        y_test,
        rows,
        probabilities,
        keep_model=True,
    )

    optional_models = load_optional_boosting_models(seed)
    for name, model in optional_models:
        fit_and_collect(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            rows,
            probabilities,
            keep_model=True,
        )
    return rows, probabilities


def fit_and_collect(
    name: str,
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    rows: list[dict],
    probabilities: dict[str, np.ndarray],
    keep_model: bool = False,
) -> None:
    model.fit(X_train, y_train)
    train_prob = model.predict_proba(X_train)[:, 1]
    prob = model.predict_proba(X_test)[:, 1]
    threshold = best_ks_threshold(y_train, train_prob)
    metrics = evaluate_binary(y_test, prob, threshold=threshold)
    row = {"model": name, **metrics}
    row["fitted_model"] = model if keep_model else None
    rows.append(row)
    probabilities[name] = prob


def load_optional_boosting_models(seed: int) -> list[tuple[str, object]]:
    models: list[tuple[str, object]] = []
    try:
        from xgboost import XGBClassifier  # type: ignore

        models.append(
            (
                "XGBoost",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            XGBClassifier(
                                n_estimators=180,
                                max_depth=3,
                                learning_rate=0.05,
                                subsample=0.9,
                                colsample_bytree=0.9,
                                eval_metric="logloss",
                                random_state=seed,
                            ),
                        ),
                    ]
                ),
            )
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier  # type: ignore

        models.append(
            (
                "LightGBM",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            LGBMClassifier(
                                n_estimators=220,
                                learning_rate=0.04,
                                num_leaves=24,
                                subsample=0.9,
                                colsample_bytree=0.9,
                                random_state=seed,
                                verbose=-1,
                            ),
                        ),
                    ]
                ),
            )
        )
    except ImportError:
        pass
    return models


def prepare_numeric_matrix(X: pd.DataFrame) -> pd.DataFrame:
    return X.fillna(X.median(numeric_only=True))


def build_report(
    source: str,
    df: pd.DataFrame,
    selected_features: list[str],
    scorecard_metrics: dict[str, float],
    comparison: pd.DataFrame,
    psi_value: float,
    shap_status: str,
) -> str:
    bad_rate = df[TARGET].mean()
    psi_level = "stable" if psi_value < 0.1 else ("watch" if psi_value < 0.25 else "drift")
    comparison_md = comparison.round(4).to_markdown(index=False)
    selected_md = "\n".join(f"- {feature}" for feature in selected_features)
    metrics_md = "\n".join(
        f"- {key}: {value:.4f}" for key, value in scorecard_metrics.items()
    )
    return f"""# Bank Credit Risk Scorecard Report

## Data

- Source: {source}
- Rows: {len(df)}
- Bad rate: {bad_rate:.4f}

## Selected Scorecard Features

{selected_md}

## WOE + Logistic Scorecard Metrics

{metrics_md}
- PSI(train vs test score): {psi_value:.4f} ({psi_level})

## Model Comparison

{comparison_md}

## Outputs

- `reports/iv_table.csv`: IV ranking for feature screening.
- `reports/data_quality.csv`: required-field presence, missing rates and unique counts.
- `reports/eda_report.md`: exploratory data analysis and bad-rate profile.
- `reports/eda_feature_summary.csv`: numeric feature summary.
- `reports/eda_missing_summary.csv`: missing-value summary.
- `reports/woe_table.csv`: WOE and bad-rate table by bin.
- `reports/scorecard_table.csv`: scorecard points by bin.
- `reports/lift_table.csv`: decile lift and bad-capture table.
- `reports/psi_table.csv`: score stability buckets.
- `reports/baseline_scores.csv`: training split scores used as monitoring baseline.
- `reports/score_band_table.csv`: score bands with approval-risk distribution.
- `reports/cutoff_simulation.csv`: cutoff-level approval and bad-capture simulation.
- `reports/strategy_report.md`: business approval strategy report.
- `reports/predictions_sample.csv`: PD, score, grade and approval decision samples.
- `reports/figures/roc_curve.png`
- `reports/figures/ks_curve.png`
- `reports/figures/score_distribution.png`
- `reports/figures/iv_top_features.png`

## Explainability

- Scorecard interpretability: WOE bins and points are exported in `scorecard_table.csv`.
- SHAP status: {shap_status}
"""


if __name__ == "__main__":
    main()
