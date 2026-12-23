"""Report figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

BLUE = "#2a78d6"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "axes.titlelocation": "left",
    "axes.titlesize": 12,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "lines.linewidth": 2,
}


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def precision_recall(y_true, proba, threshold: float, path: Path) -> None:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    at = min(np.searchsorted(thresholds, threshold), len(thresholds) - 1)
    base = np.mean(y_true)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    # The first few points rest on a handful of employees and jump around, so start at 1% recall.
    shown = recall >= 0.01
    ax.plot(recall[shown], precision[shown], color=BLUE)
    ax.axhline(base, color=MUTED, linewidth=1.2, linestyle="--")
    ax.text(0.01, base + 0.02, f"Picking at random: {base:.1%}", color=INK, fontsize=9)
    ax.plot(recall[at], precision[at], "o", color=BLUE, markersize=9, markeredgecolor=SURFACE)
    ax.annotate(
        f"Chosen threshold\n{precision[at]:.0%} precision, {recall[at]:.0%} recall",
        (recall[at], precision[at]),
        xytext=(14, 10),
        textcoords="offset points",
        fontsize=9,
    )
    ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision")
    ax.set_title("Precision and recall on held-out employees")
    _save(fig, path)


def calibration(y_true, proba, path: Path) -> None:
    observed, predicted = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    top = max(observed.max(), predicted.max()) * 1.1
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1.2, linestyle="--")
    ax.text(top * 0.62, top * 0.7, "Perfect", color=INK, fontsize=9, ha="right")
    ax.plot(predicted, observed, "o-", color=BLUE, markersize=8, markeredgecolor=SURFACE)
    ax.set(xlim=(0, top), ylim=(0, top))
    ax.set(xlabel="Predicted probability", ylabel="Share actually promoted")
    ax.set_title("Calibration, by tenth of employees")
    _save(fig, path)


def importance(values: dict[str, float], path: Path) -> None:
    names = [n.replace("_", " ") for n in values][::-1]
    drops = list(values.values())[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bars = ax.barh(names, drops, color=BLUE, height=0.55)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    ax.set_xlabel("Drop in PR-AUC when the column is shuffled")
    ax.set_title("What the model relies on")
    _save(fig, path)


def save_all(y_true, proba, threshold: float, importances: dict[str, float], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        precision_recall(y_true, proba, threshold, out / "precision_recall.png")
        calibration(y_true, proba, out / "calibration.png")
        importance(importances, out / "importance.png")
