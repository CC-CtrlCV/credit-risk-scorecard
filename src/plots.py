from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import RocCurveDisplay

from src.metrics import ks_curve


def save_roc_plot(y_true, model_probs: dict[str, object], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
    for name, prob in model_probs.items():
        RocCurveDisplay.from_predictions(y_true, prob, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_title("ROC Curve")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_ks_plot(y_true, y_prob, output_path: Path) -> None:
    curve = ks_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
    ax.plot(curve["sample_rate"], curve["cum_bad_rate"], label="Cumulative bad")
    ax.plot(curve["sample_rate"], curve["cum_good_rate"], label="Cumulative good")
    ax.plot(curve["sample_rate"], curve["ks"], label="KS", linestyle="--")
    ax.set_title("KS Curve")
    ax.set_xlabel("Sample rate sorted by predicted risk")
    ax.set_ylabel("Rate")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_score_distribution(y_true, scores, output_path: Path) -> None:
    frame = pd.DataFrame({"target": y_true, "score": scores})
    fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
    frame.loc[frame["target"] == 0, "score"].plot(
        kind="hist", bins=35, alpha=0.65, label="Good", ax=ax
    )
    frame.loc[frame["target"] == 1, "score"].plot(
        kind="hist", bins=35, alpha=0.65, label="Bad", ax=ax
    )
    ax.set_title("Score Distribution")
    ax.set_xlabel("Credit score")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_iv_plot(iv_table: pd.DataFrame, output_path: Path, top_n: int = 20) -> None:
    plot_df = iv_table.sort_values("iv", ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    ax.barh(plot_df["feature"], plot_df["iv"], color="#3b82f6")
    ax.set_title("Top IV Features")
    ax.set_xlabel("Information Value")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
