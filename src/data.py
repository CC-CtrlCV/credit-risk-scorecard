from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "SeriousDlqin2yrs"

FEATURE_COLUMNS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


RAW_CANDIDATES = [
    Path("data/raw/give_me_some_credit/cs-training.csv"),
    Path("data/raw/cs-training.csv"),
    Path("data/raw/give_me_some_credit.csv"),
    Path("data/raw/gmsc_train.csv"),
]


def validate_credit_schema(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in [TARGET, *FEATURE_COLUMNS]:
        exists = column in df.columns
        series = df[column] if exists else pd.Series(dtype=float)
        rows.append(
            {
                "column": column,
                "exists": exists,
                "dtype": str(series.dtype) if exists else "",
                "missing_count": int(series.isna().sum()) if exists else None,
                "missing_rate": float(series.isna().mean()) if exists and len(series) else None,
                "unique_count": int(series.nunique(dropna=True)) if exists else None,
            }
        )
    return pd.DataFrame(rows)


def find_raw_dataset(data_path: str | Path | None = None) -> Path | None:
    if data_path:
        path = Path(data_path)
        return path if path.exists() else None

    for path in RAW_CANDIDATES:
        if path.exists():
            return path
    return None


def load_credit_data(
    data_path: str | Path | None = None,
    demo_rows: int = 5000,
    seed: int = 42,
    require_real_data: bool = False,
    force_demo: bool = False,
) -> tuple[pd.DataFrame, str]:
    if force_demo:
        return generate_demo_credit_data(n_rows=demo_rows, seed=seed), "demo_synthetic"

    raw_path = find_raw_dataset(data_path)
    if raw_path is None:
        if data_path:
            raise FileNotFoundError(
                f"Explicit data path does not exist: {data_path}. "
                "Place cs-training.csv under data/raw/give_me_some_credit/ or pass a valid --data-path."
            )
        if require_real_data:
            candidates = ", ".join(str(path) for path in RAW_CANDIDATES)
            raise FileNotFoundError(
                "Real data is required, but no raw dataset was found. "
                f"Checked: {candidates}."
            )
        return generate_demo_credit_data(n_rows=demo_rows, seed=seed), "demo_synthetic"

    df = pd.read_csv(raw_path)
    unnamed = [col for col in df.columns if col.lower().startswith("unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)

    missing = [col for col in [TARGET, *FEATURE_COLUMNS] if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset {raw_path} is missing required columns: {missing}. "
            "Expected Give Me Some Credit cs-training.csv schema."
        )

    df = df[[TARGET, *FEATURE_COLUMNS]].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).astype(int)
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    return df, f"give_me_some_credit:{raw_path}"


def generate_demo_credit_data(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(46, 13, n_rows), 21, 85).round()
    monthly_income = rng.lognormal(mean=8.55, sigma=0.55, size=n_rows)
    income_missing = rng.random(n_rows) < 0.18
    monthly_income[income_missing] = np.nan

    utilization = rng.beta(1.1, 5.0, n_rows) * 1.8
    utilization_outliers = rng.random(n_rows) < 0.015
    utilization[utilization_outliers] *= rng.uniform(3, 9, utilization_outliers.sum())

    debt_ratio = rng.gamma(shape=1.7, scale=0.42, size=n_rows)
    debt_outliers = rng.random(n_rows) < 0.02
    debt_ratio[debt_outliers] *= rng.uniform(3, 12, debt_outliers.sum())

    open_credit = np.clip(rng.poisson(8, n_rows), 0, 45)
    real_estate = np.clip(rng.poisson(1.1, n_rows), 0, 12)
    dependents = np.clip(rng.poisson(0.9, n_rows), 0, 8).astype(float)
    dep_missing = rng.random(n_rows) < 0.035
    dependents[dep_missing] = np.nan

    num30 = zero_inflated_poisson(rng, n_rows, zero_prob=0.86, lam=1.2, max_value=8)
    num60 = zero_inflated_poisson(rng, n_rows, zero_prob=0.93, lam=0.8, max_value=6)
    num90 = zero_inflated_poisson(rng, n_rows, zero_prob=0.95, lam=0.7, max_value=6)

    income_for_risk = np.nan_to_num(monthly_income, nan=np.nanmedian(monthly_income))
    dependents_for_risk = np.nan_to_num(dependents, nan=0)
    logit = (
        -3.65
        + 1.55 * np.log1p(utilization)
        + 0.62 * (debt_ratio > 1.2)
        + 0.34 * (age < 30)
        - 0.012 * np.clip(age - 45, -20, 30)
        + 0.45 * num30
        + 0.75 * num60
        + 1.05 * num90
        - 0.000035 * np.clip(income_for_risk - 4500, -3000, 12000)
        + 0.10 * dependents_for_risk
        + rng.normal(0, 0.35, n_rows)
    )
    probability = 1 / (1 + np.exp(-logit))
    target = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            TARGET: target.astype(int),
            "RevolvingUtilizationOfUnsecuredLines": utilization,
            "age": age.astype(int),
            "NumberOfTime30-59DaysPastDueNotWorse": num30,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": monthly_income,
            "NumberOfOpenCreditLinesAndLoans": open_credit,
            "NumberOfTimes90DaysLate": num90,
            "NumberRealEstateLoansOrLines": real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": num60,
            "NumberOfDependents": dependents,
        }
    )


def zero_inflated_poisson(
    rng: np.random.Generator,
    n_rows: int,
    zero_prob: float,
    lam: float,
    max_value: int,
) -> np.ndarray:
    values = rng.poisson(lam=lam, size=n_rows)
    values[rng.random(n_rows) < zero_prob] = 0
    return np.clip(values, 0, max_value)
