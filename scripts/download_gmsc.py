from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


DATASET = "brycecf/give-me-some-credit-dataset"
EXPECTED_FILE = "cs-training.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the Give Me Some Credit dataset from Kaggle."
    )
    parser.add_argument("--output-dir", default="data/raw/give_me_some_credit")
    parser.add_argument("--dataset", default=DATASET)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        print(
            "Kaggle CLI is not installed. Install optional dependencies first:\n"
            "  pip install -r requirements-optional.txt\n\n"
            "Then authenticate Kaggle CLI:\n"
            "  kaggle auth login\n\n"
            "If you use scripts/activate_env.ps1, credentials are stored under the project .kaggle directory.\n\n"
            "Manual fallback: download cs-training.csv from Kaggle and place it in data/raw/give_me_some_credit/.",
            file=sys.stderr,
        )
        return 2

    command = [
        kaggle_exe,
        "datasets",
        "download",
        "-d",
        args.dataset,
        "-p",
        str(output_dir),
        "--unzip",
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        print(
            "Kaggle download failed. Check that Kaggle CLI is authenticated and the dataset is accessible.",
            file=sys.stderr,
        )
        return completed.returncode

    expected_path = output_dir / EXPECTED_FILE
    if not expected_path.exists():
        candidates = ", ".join(path.name for path in output_dir.glob("*.csv"))
        print(
            f"Download finished, but {EXPECTED_FILE} was not found. CSV files present: {candidates}",
            file=sys.stderr,
        )
        return 3

    print(f"Downloaded dataset to {expected_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
