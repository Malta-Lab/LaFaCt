import ast
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.manifold import TSNE

BASE_DIR = Path("/mnt/E-SSD/barcelos/steering_vectors/final_comparisons/CAA/200_instances")
FIGURES_DIR = Path(__file__).parent / "figures"

GEMMA_MODELS = [
    "google_gemma-3-270M-it",
    "google_gemma-3-1b-it",
    "google_gemma-3-4b-it",
    "google_gemma-3-12b-it",
]

SHORT_NAMES = {
    "google_gemma-3-270M-it": "Gemma-3-270M",
    "google_gemma-3-1b-it":   "Gemma-3-1B",
    "google_gemma-3-4b-it":   "Gemma-3-4B",
    "google_gemma-3-12b-it":  "Gemma-3-12B",
}

# Okabe-Ito palette — colorblind-safe
BEHAVIOR_COLORS = {
    "factors_refuted":   "#0072B2",
    "factors_supported": "#E69F00",
}
BEHAVIOR_LABELS = {
    "factors_refuted":   "Refuted",
    "factors_supported": "Supported",
}


def load_factors(model_dir: str):
    path = BASE_DIR / model_dir / "projection" / "test_factors_refuted_similarities.csv"
    vectors, behaviors = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            if "factors" not in row["behavior"]:
                continue
            vectors.append(ast.literal_eval(row["similarity"]))
            behaviors.append(row["behavior"])
    return np.array(vectors, dtype=np.float32), behaviors


def scatter_ax(ax, coords, behaviors, title):
    for beh, color in BEHAVIOR_COLORS.items():
        mask = [b == beh for b in behaviors]
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=color,
            label=BEHAVIOR_LABELS[beh],
            alpha=0.65,
            s=18,
            linewidths=0,
        )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)


def add_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Claim verdict",
        loc="lower center",
        ncol=2,
        fontsize=10,
        title_fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )


def plot_tsne(datasets: list[tuple]):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.5))
    for ax, (model_dir, X, behaviors) in zip(axes, datasets):
        coords = TSNE(
            n_components=2,
            perplexity=30,
            random_state=42,
            init="pca",
            learning_rate="auto",
        ).fit_transform(X)
        scatter_ax(ax, coords, behaviors, SHORT_NAMES[model_dir])
        ax.set_xlabel("t-SNE 1", fontsize=9)
        ax.set_ylabel("t-SNE 2", fontsize=9)

    fig.suptitle(
        "t-SNE of projection similarities — Factors test set (Gemma models)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    add_legend(fig, axes[0])
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / "tsne_factors_gemma.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def plot_umap(datasets: list[tuple]):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.5))
    for ax, (model_dir, X, behaviors) in zip(axes, datasets):
        coords = umap.UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            random_state=42,
        ).fit_transform(X)
        scatter_ax(ax, coords, behaviors, SHORT_NAMES[model_dir])
        ax.set_xlabel("UMAP 1", fontsize=9)
        ax.set_ylabel("UMAP 2", fontsize=9)

    fig.suptitle(
        "UMAP of projection similarities — Factors test set (Gemma models)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    add_legend(fig, axes[0])
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / "umap_factors_gemma.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    print("Loading data...")
    datasets = [(m, *load_factors(m)) for m in GEMMA_MODELS]

    print("Running t-SNE...")
    plot_tsne(datasets)

    print("Running UMAP...")
    plot_umap(datasets)


if __name__ == "__main__":
    main()
