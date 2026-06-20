from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_credit_data
from src.woe import WOETransformer


def make_test_dir(name: str) -> Path:
    path = ROOT / "test_artifacts" / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def test_woe_numeric_categories_are_stable_for_float_inputs() -> None:
    X_train = pd.DataFrame({"late_count": [0, 0, 0, 1, 1, 2, 2, 3]})
    y_train = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    transformer = WOETransformer(max_bins=5).fit(X_train, y_train)

    labels = transformer.bin_labels(pd.DataFrame({"late_count": [0.0, 1.0, 9.0]}))

    assert labels.loc[0, "late_count"] == "0"
    assert labels.loc[1, "late_count"] == "1"
    assert labels.loc[2, "late_count"] == "OTHER"


def test_explicit_missing_data_path_does_not_fallback_to_demo() -> None:
    tmp_path = make_test_dir("missing_path")
    missing_path = tmp_path / "missing_cs_training.csv"
    with pytest.raises(FileNotFoundError):
        load_credit_data(missing_path)


def test_pipeline_runs_end_to_end_with_demo_data() -> None:
    tmp_path = make_test_dir("pipeline_demo")
    output_dir = tmp_path / "reports"
    model_dir = tmp_path / "models"
    processed_dir = tmp_path / "processed"
    command = [
        sys.executable,
        "-m",
        "src.pipeline",
        "--use-demo-data",
        "--demo-rows",
        "1200",
        "--output-dir",
        str(output_dir),
        "--model-dir",
        str(model_dir),
        "--processed-dir",
        str(processed_dir),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(completed.stdout)

    assert summary["data_source"] == "demo_synthetic"
    assert summary["rows"] == 1200
    assert (model_dir / "scorecard_model.joblib").exists()
    assert (output_dir / "model_report.md").exists()
    assert (output_dir / "eda_report.md").exists()
    assert (output_dir / "eda_feature_summary.csv").exists()
    assert (output_dir / "scorecard_table.csv").exists()
    assert (output_dir / "baseline_scores.csv").exists()
    assert (output_dir / "figures" / "eda_target_distribution.png").exists()
    assert (output_dir / "figures" / "roc_curve.png").exists()

    comparison = pd.read_csv(output_dir / "model_comparison.csv")
    assert "WOE + Logistic Scorecard" in set(comparison["model"])
    assert comparison["auc"].between(0, 1).all()

    scored_output = tmp_path / "batch_scores.csv"
    score_command = [
        sys.executable,
        "-m",
        "src.predict",
        "--input",
        str(processed_dir / "modeling_dataset.csv"),
        "--output",
        str(scored_output),
        "--model-path",
        str(model_dir / "scorecard_model.joblib"),
        "--policy",
        str(ROOT / "config" / "decision_policy.json"),
    ]
    subprocess.run(
        score_command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    scores = pd.read_csv(scored_output)
    assert {"row_id", "pd", "score", "grade", "decision"}.issubset(scores.columns)
    assert len(scores) == 1200
    assert scores["pd"].between(0, 1).all()
    assert set(scores["decision"]).issubset({"approve", "manual_review", "reject"})

    monitor_dir = tmp_path / "monitoring"
    monitor_command = [
        sys.executable,
        "-m",
        "src.monitor",
        "--baseline",
        str(output_dir / "baseline_scores.csv"),
        "--current",
        str(scored_output),
        "--output-dir",
        str(monitor_dir),
        "--batch-name",
        "pytest_batch",
    ]
    monitor_completed = subprocess.run(
        monitor_command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    monitor_summary = json.loads(monitor_completed.stdout)

    assert monitor_summary["batch_name"] == "pytest_batch"
    assert monitor_summary["score_psi"] >= 0
    assert (monitor_dir / "monitoring_report.md").exists()
    assert (monitor_dir / "score_psi.csv").exists()

    strategy_dir = tmp_path / "strategy"
    strategy_command = [
        sys.executable,
        "-m",
        "src.strategy",
        "--scores",
        str(scored_output),
        "--output-dir",
        str(strategy_dir),
        "--batch-name",
        "pytest_batch",
    ]
    strategy_completed = subprocess.run(
        strategy_command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    strategy_summary = json.loads(strategy_completed.stdout)

    assert strategy_summary["batch_name"] == "pytest_batch"
    assert 0 <= strategy_summary["best_cutoff_approve_rate"] <= 1
    assert (strategy_dir / "strategy_report.md").exists()
    assert (strategy_dir / "cutoff_simulation.csv").exists()


def test_run_project_script_smoke() -> None:
    tmp_path = make_test_dir("run_project")
    reports_dir = tmp_path / "full_reports"
    models_dir = tmp_path / "full_models"
    processed_dir = tmp_path / "full_processed"
    command = [
        sys.executable,
        "scripts/run_project.py",
        "--use-demo-data",
        "--demo-rows",
        "900",
        "--reports-dir",
        str(reports_dir),
        "--models-dir",
        str(models_dir),
        "--processed-dir",
        str(processed_dir),
        "--batch-name",
        "runner_test",
        "--skip-contrib",
    ]
    subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert (reports_dir / "model_report.md").exists()
    assert (reports_dir / "eda_report.md").exists()
    assert (reports_dir / "batch_scores.csv").exists()
    assert (reports_dir / "monitoring" / "monitoring_report.md").exists()
    assert (reports_dir / "strategy" / "strategy_report.md").exists()


def test_validate_dataset_script_accepts_valid_schema() -> None:
    tmp_path = make_test_dir("validate_dataset")
    data_path = tmp_path / "valid_credit_data.csv"
    output_path = tmp_path / "preflight.csv"
    sample = pd.DataFrame(
        {
            "SeriousDlqin2yrs": [0, 1],
            "RevolvingUtilizationOfUnsecuredLines": [0.2, 0.8],
            "age": [45, 32],
            "NumberOfTime30-59DaysPastDueNotWorse": [0, 1],
            "DebtRatio": [0.4, 1.2],
            "MonthlyIncome": [5000, 3200],
            "NumberOfOpenCreditLinesAndLoans": [8, 4],
            "NumberOfTimes90DaysLate": [0, 1],
            "NumberRealEstateLoansOrLines": [1, 0],
            "NumberOfTime60-89DaysPastDueNotWorse": [0, 0],
            "NumberOfDependents": [1, 2],
        }
    )
    sample.to_csv(data_path, index=False)

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/validate_dataset.py",
            "--data-path",
            str(data_path),
            "--output",
            str(output_path),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(completed.stdout)

    assert summary["rows"] == 2
    assert summary["missing_columns"] == []
    assert summary["target_binary"] is True
    assert output_path.exists()
