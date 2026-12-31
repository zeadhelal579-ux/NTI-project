"""Regenerate the result figures from the saved evaluation reports."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/figures"
GREEN, GRAY = "#087f6b", "#51677c"


def read(path):
    return json.loads((ROOT / path).read_text())


def save(fig, name):
    fig.savefig(OUT / name, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.axisbelow": True, "axes.titlelocation": "left"})
    previous = read("reports/phase4_holdout.json")["metrics"]
    current = read("reports/round5/comparison.json")
    labels = ["Reference refit", "First cycle", "Round 2 hybrid", "Round 2 engineered", "Round 5 selected"]
    rows = [previous[k] for k in ["reference_retrained", "phase3", "round2", "round2_without_anomaly"]]
    rows.append(current["round5"]["previously_evaluated_holdout"])
    colors = [GRAY] * 4 + [GREEN]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ["average_precision", "roc_auc"], ["Average precision", "ROC-AUC"]):
        values = [r[metric] for r in rows]
        ax.scatter(values, labels, c=colors, s=55)
        for label, v in zip(labels, values):
            ax.annotate(f"{v:.4f}", (v, label), xytext=(7, 0), textcoords="offset points", va="center")
        ax.set_xlim(min(values)-.18*(max(values)-min(values)), max(values)+.65*(max(values)-min(values)))
        ax.set_title(title)
        ax.grid(axis="x", alpha=.18)
        ax.margins(y=.18)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    axes[0].invert_yaxis()
    fig.suptitle("Ranking quality on the same 118,108 transactions", fontweight="bold")
    save(fig, "holdout-ranking.png")

    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    bars = ax.barh(labels, [r["frauds_caught"] for r in rows], color=colors, height=.55)
    ax.bar_label(bars, padding=6)
    ax.invert_yaxis()
    ax.set_xlim(0, rows[0]["alerts"])
    ax.set_xlabel("Confirmed frauds among 1,181 alerts (4,064 frauds in total)")
    ax.set_title("Reviewing the highest-risk 1% of transactions", fontweight="bold")
    ax.grid(axis="x", alpha=.18)
    save(fig, "holdout-alerts.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    folds = read("models/round5/validation.json")["folds"]
    for key, label, color in [("raw_lightgbm","Raw LightGBM",GRAY), ("engineered_lightgbm","Engineered LightGBM",GREEN),
                              ("hybrid_lightgbm","Engineered + anomaly score","#b36427")]:
        values = [f["metrics"][key]["average_precision"] for f in folds]
        ax.plot([1,2], values, marker="o", linewidth=2.5, color=color, label=label)
    ax.set_xticks([1,2], ["Earlier validation period", "Later validation period"])
    ax.set_ylabel("Average precision")
    ax.set_title("Final cycle model selection on development data", fontweight="bold")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    save(fig, "development-folds.png")


if __name__ == "__main__":
    main()
