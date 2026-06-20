from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import FEATURE_COLUMNS, TARGET, validate_credit_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Give Me Some Credit input data.")
    parser.add_argument("--data-path", default="data/raw/give_me_some_credit/cs-training.csv")
    parser.add_argument("--output", default="reports/data_preflight.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_path = Path(args.data_path)
    if not data_path.exists():
        print(f"Data file not found: {data_path}", file=sys.stderr)
        return 2

    df = pd.read_csv(data_path)
    unnamed = [col for col in df.columns if col.lower().startswith("unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)

    schema = validate_credit_schema(df)
    missing_columns = schema.loc[~schema["exists"], "column"].tolist()
    target_ok = TARGET in df.columns and set(pd.Series(df[TARGET]).dropna().unique()).issubset({0, 1})

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema.to_csv(output_path, index=False)

    summary = {
        "data_path": str(data_path),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_columns": missing_columns,
        "target_binary": bool(target_ok),
        "bad_rate": float(df[TARGET].mean()) if TARGET in df.columns else None,
        "preflight_output": str(output_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if missing_columns:
        return 3
    if not target_ok:
        print(f"Target column {TARGET} must contain only 0/1 values.", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
