"""Generate figures from saved experimental results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


def plot_training(dataset, title):

    df = pd.read_csv(RESULTS / dataset / "metrics.csv")

    with open(RESULTS / dataset / "test.json") as f:
        best_epoch = json.load(f)["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Training and validation loss
    axes[0].plot(
        df["epoch"], df["loss"],
        marker="o", label="Train loss"
    )

    axes[0].plot(
        df["epoch"], df["val_loss"],
        marker="o", label="Validation loss"
    )

    axes[0].axvline(
        best_epoch, color="gray", linestyle="--",
        label=f"Best epoch: {best_epoch}"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("ArcFace loss")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    # Validation accuracy
    axes[1].plot(
        df["epoch"], df["val_acc"] * 100,
        marker="o", color="#2E8B57",
        label="Validation accuracy"
    )

    axes[1].axvline(
        best_epoch, color="gray", linestyle="--",
        label=f"Best epoch: {best_epoch}"
    )

    axes[1].set_title("Validation accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    for ax in axes:
        ax.set_xticks(df["epoch"])

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()

    path = FIGURES / f"{dataset}_training.png"

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path.relative_to(ROOT)}")


def plot_comparison():

    df = pd.read_csv(RESULTS / "comparison.csv")

    metrics = ["R@1", "R@5", "mAP", "TAR@FAR"]
    x = np.arange(len(metrics))
    width = 0.35

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5), sharey=True
    )

    for ax, dataset in zip(axes, ["synthetic", "carvana"]):

        data = df[df["dataset"] == dataset]

        baseline = ax.bar(
            x - width / 2,
            data["baseline"] * 100,
            width,
            label="Raw pixels",
            color="#94A3B8"
        )

        embeddings = ax.bar(
            x + width / 2,
            data["embeddings"] * 100,
            width,
            label="Learned embeddings",
            color="#2563EB"
        )

        ax.bar_label(baseline, fmt="%.1f", fontsize=9)
        ax.bar_label(embeddings, fmt="%.1f", fontsize=9)

        ax.set_title(dataset.capitalize())
        ax.set_xticks(x, metrics)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Score (%)")
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Raw pixels vs. learned embeddings",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    path = FIGURES / "metrics_comparison.png"

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path.relative_to(ROOT)}")


def plot_improvement():

    df = pd.read_csv(RESULTS / "comparison.csv")

    metrics = ["R@1", "R@5", "mAP", "TAR@FAR"]
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    synthetic = df[df["dataset"] == "synthetic"]
    carvana = df[df["dataset"] == "carvana"]

    bars_s = ax.bar(
        x - width / 2,
        synthetic["improvement_pp"],
        width,
        label="Synthetic",
        color="#64748B"
    )

    bars_c = ax.bar(
        x + width / 2,
        carvana["improvement_pp"],
        width,
        label="Carvana",
        color="#2563EB"
    )

    ax.bar_label(bars_s, fmt="+%.1f", fontsize=10)
    ax.bar_label(bars_c, fmt="+%.1f", fontsize=10)

    ax.set_xticks(x, metrics)
    ax.set_ylabel("Improvement (percentage points)")
    ax.set_title("Improvement over raw-pixel baseline")
    ax.set_ylim(0, 70)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    path = FIGURES / "metrics_improvement.png"

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path.relative_to(ROOT)}")


def main():

    plot_training("synthetic", "Synthetic dataset")
    plot_training("carvana", "Carvana dataset")
    plot_comparison()
    plot_improvement()


if __name__ == "__main__":
    main()
