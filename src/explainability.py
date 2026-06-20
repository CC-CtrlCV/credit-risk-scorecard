from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def try_save_shap_summary(model, X_sample: pd.DataFrame, output_path: Path) -> str:
    try:
        import shap  # type: ignore
    except ImportError:
        return "skipped: shap is not installed"

    try:
        sample = X_sample.sample(min(len(X_sample), 500), random_state=42)
        explain_model, explain_sample = prepare_model_input(model, sample)
        explainer = shap.Explainer(explain_model, explain_sample)
        values = explainer(explain_sample)
        shap.summary_plot(values, explain_sample, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(output_path, dpi=140, bbox_inches="tight")
        plt.close()
        return f"saved: {output_path}"
    except Exception as exc:  # pragma: no cover - optional dependency path
        plt.close()
        return f"skipped: shap failed with {exc.__class__.__name__}: {exc}"


def prepare_model_input(model, sample: pd.DataFrame):
    if not hasattr(model, "steps"):
        return model, sample

    estimator = model.steps[-1][1]
    if len(model.steps) == 1:
        return estimator, sample

    transformed = model[:-1].transform(sample)
    if isinstance(transformed, pd.DataFrame):
        return estimator, transformed

    columns = (
        list(sample.columns)
        if getattr(transformed, "shape", [None, None])[1] == len(sample.columns)
        else [f"feature_{idx}" for idx in range(transformed.shape[1])]
    )
    return estimator, pd.DataFrame(transformed, columns=columns, index=sample.index)
