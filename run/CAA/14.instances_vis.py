import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

BASE_DIR = Path("/mnt/E-SSD/barcelos/steering_vectors/final_comparisons/CAA")
FIGURES_DIR = Path(__file__).parent / "figures"

DATASETS = ["averitec_refuted", "factors_refuted", "politifact_refuted"]
DATASET_LABELS = {
    "averitec_refuted": "AVeriTeC",
    "factors_refuted": "FACTORS",
    "politifact_refuted": "PolitiFact",
}

SHORT_NAMES = {
    "google_gemma-3-1b-it":             "Gemma-3-1B",
    "meta-llama_Llama-3.2-1B-Instruct": "Llama-3.2-1B",
    "Qwen_Qwen3.5-0.8B":                "Qwen3.5-0.8B"
    }

DATASET_COLORS = {
    "averitec_refuted":   "#4C72B0",
    "factors_refuted":    "#DD8452",
    "politifact_refuted": "#55A868",
}
DATASET_MARKERS = {
    "averitec_refuted":   "o",
    "factors_refuted":    "s",
    "politifact_refuted": "^",
}


def collect_data():
    """Returns {model: {dataset: [(n_instances, acc), ...]}}"""
    instance_dirs = sorted(
        (d for d in BASE_DIR.iterdir() if d.is_dir() and d.name.endswith("_instances")),
        key=lambda d: int(d.name.replace("_instances", "")),
    )

    data = {model: {ds: [] for ds in DATASETS} for model in SHORT_NAMES}

    for inst_dir in instance_dirs:
        n = int(inst_dir.name.replace("_instances", ""))
        for model in SHORT_NAMES:
            proj = inst_dir / model / "projection"
            if not proj.exists():
                continue
            for ds in DATASETS:
                path = proj / f"final_mlp_results_{ds}_similarities.json"
                if not path.exists():
                    continue
                with path.open() as f:
                    result = json.load(f)
                acc = result["summary"]["best_layer_test_acc"]
                data[model][ds].append((n, acc))

    return data


def plot_model(ax, model_key: str, model_data: dict):
    has_any = False
    for ds in DATASETS:
        points = model_data[ds]
        if not points:
            continue
        has_any = True
        xs, ys = zip(*sorted(points))
        ax.plot(
            xs, ys,
            label=DATASET_LABELS[ds],
            color=DATASET_COLORS[ds],
            marker=DATASET_MARKERS[ds],
            markersize=5,
            linewidth=1.8,
        )

    ax.set_title(SHORT_NAMES[model_key], fontsize=11, fontweight="bold", pad=6)
    ax.set_xlabel("# instances", fontsize=9)
    ax.set_ylabel("Test accuracy", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_xlim(9, 201)
    ax.set_xticks(range(10, 201, 10))
    ax.set_ylim(0.4, 1.0)
    ax.axhline(0.5, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.4, alpha=0.4)
    return has_any


def main():
    data = collect_data()

    models_with_data = [m for m in SHORT_NAMES if any(data[m][ds] for ds in DATASETS)]

    n_models = len(models_with_data)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(6 * n_cols, 6 * n_rows),
        constrained_layout=True,
    )
    axes_flat = axes.flat if n_rows > 1 else ([axes] if n_cols == 1 else list(axes))

    for ax, model_key in zip(axes_flat, models_with_data):
        plot_model(ax, model_key, data[model_key])

    for ax in list(axes_flat)[n_models:]:
        ax.set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        title="Dataset",
        loc="upper center",
        ncol=len(DATASETS),
        fontsize=10,
        title_fontsize=10,
        bbox_to_anchor=(0.5, -0.04),
        frameon=True,
    )

    fig.suptitle("CAA — Test Accuracy vs. Number of Training Instances", fontsize=14, fontweight="bold")

    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / "instances_accuracy.svg"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    out = FIGURES_DIR / "instances_accuracy.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
