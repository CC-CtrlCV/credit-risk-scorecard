from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full credit risk scorecard project.")
    parser.add_argument("--data-path", default=None, help="Optional path to real cs-training.csv.")
    parser.add_argument("--demo-rows", type=int, default=5000)
    parser.add_argument("--use-demo-data", action="store_true", help="Force synthetic demo data.")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--policy", default="config/decision_policy.json")
    parser.add_argument("--batch-name", default="full_run")
    parser.add_argument(
        "--require-real-data",
        action="store_true",
        help="Fail instead of falling back to demo data when no raw dataset is found.",
    )
    parser.add_argument(
        "--skip-contrib",
        action="store_true",
        help="Skip long-format per-variable score contribution output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    models_dir = Path(args.models_dir)
    processed_dir = Path(args.processed_dir)

    pipeline_cmd = [
        sys.executable,
        "-m",
        "src.pipeline",
        "--demo-rows",
        str(args.demo_rows),
        "--output-dir",
        str(reports_dir),
        "--model-dir",
        str(models_dir),
        "--processed-dir",
        str(processed_dir),
        "--policy",
        args.policy,
    ]
    if args.data_path:
        pipeline_cmd.extend(["--data-path", args.data_path])
    if args.use_demo_data:
        pipeline_cmd.append("--use-demo-data")
    if args.require_real_data:
        pipeline_cmd.append("--require-real-data")

    scored_path = reports_dir / "batch_scores.csv"
    predict_cmd = [
        sys.executable,
        "-m",
        "src.predict",
        "--input",
        str(processed_dir / "modeling_dataset.csv"),
        "--output",
        str(scored_path),
        "--model-path",
        str(models_dir / "scorecard_model.joblib"),
        "--policy",
        args.policy,
    ]
    if not args.skip_contrib:
        predict_cmd.extend(
            ["--contrib-output", str(reports_dir / "batch_score_contributions.csv")]
        )

    monitor_cmd = [
        sys.executable,
        "-m",
        "src.monitor",
        "--baseline",
        str(reports_dir / "baseline_scores.csv"),
        "--current",
        str(scored_path),
        "--output-dir",
        str(reports_dir / "monitoring"),
        "--batch-name",
        args.batch_name,
    ]

    strategy_cmd = [
        sys.executable,
        "-m",
        "src.strategy",
        "--scores",
        str(scored_path),
        "--output-dir",
        str(reports_dir / "strategy"),
        "--batch-name",
        args.batch_name,
    ]

    run_step("train_scorecard", pipeline_cmd)
    run_step("batch_score", predict_cmd)
    run_step("monitor_scores", monitor_cmd)
    run_step("strategy_analysis", strategy_cmd)

    summary = {
        "reports_dir": str(reports_dir),
        "models_dir": str(models_dir),
        "processed_dir": str(processed_dir),
        "model_report": str(reports_dir / "model_report.md"),
        "eda_report": str(reports_dir / "eda_report.md"),
        "batch_scores": str(scored_path),
        "monitoring_report": str(reports_dir / "monitoring" / "monitoring_report.md"),
        "strategy_report": str(reports_dir / "strategy" / "strategy_report.md"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def run_step(name: str, command: list[str]) -> None:
    print(f"\n=== {name} ===", flush=True)
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    raise SystemExit(main())
