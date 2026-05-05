import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path("/mnt/E-SSD/barcelos/steering_vectors/final_comparisons/CAA/200_instances")
FIGURES_DIR = Path(__file__).parent / "figures"
BEHAVIORS = ["averitec_refuted", "factors_refuted", "politifact_refuted"]

SHORT_NAMES = {
    "google_gemma-3-12b-it":            "Gemma-3-12B",
    "google_gemma-3-4b-it":             "Gemma-3-4B",
    "google_gemma-3-1b-it":             "Gemma-3-1B",
    "google_gemma-3-270M-it":           "Gemma-3-270M",
    "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "meta-llama_Llama-3.2-3B-Instruct": "Llama-3.2-3B",
    "meta-llama_Llama-3.2-1B-Instruct": "Llama-3.2-1B",
    "Qwen_Qwen3.5-9B":                  "Qwen3.5-9B",
    "Qwen_Qwen3.5-4B":                  "Qwen3.5-4B",
    "Qwen_Qwen3.5-2B":                  "Qwen3.5-2B",
    "Qwen_Qwen3.5-0.8B":                "Qwen3.5-0.8B",
}

COLORS = ["#0072B2", "#E69F00"]  # Okabe-Ito: blue + orange, safe for all colorblindness types

DATASET_NAMES = {
    "averitec": "AVeriTeC",
    "factors": "FACTors",
    "politifact": "LIAR",
}


def load_results(model_dir: str, trained_behavior: str):
    proj = BASE_DIR / model_dir / "projection"
    mlp_path = proj / f"final_mlp_results_{trained_behavior}_similarities.json"
    ood_path = proj / f"ood_results_{trained_behavior}.json"
    with mlp_path.open() as f:
        mlp = json.load(f)
    with ood_path.open() as f:
        ood = json.load(f)
    base_acc = mlp["summary"]["best_layer_test_acc"]
    ood_acc = {}
    for entry in ood["ood_results"]:
        key = entry["ood_behaviors"][0].rsplit("_", 1)[0]  # e.g. "factors_refuted" -> "factors"
        ood_acc[key] = entry["accuracy"]
    return base_acc, ood_acc


def collect_data():
    data = {b: {} for b in BEHAVIORS}
    for model_dir in sorted(SHORT_NAMES):
        for behavior in BEHAVIORS:
            try:
                base_acc, ood_acc = load_results(model_dir, behavior)
            except FileNotFoundError:
                print(f"  [skip] {model_dir} / {behavior} — file missing")
                continue
            trained_dataset = behavior.rsplit("_", 1)[0]  # e.g. "averitec"
            diffs = {
                ood_name: -round((base_acc - acc) / base_acc * 100, 2)
                for ood_name, acc in ood_acc.items()
                if ood_name != trained_dataset
            }
            data[behavior][model_dir] = diffs
    return data


def plot_behavior(trained_behavior: str, model_data: dict, ax, xlim=None):
    models = [m for m in SHORT_NAMES if m in model_data]
    if not models:
        return

    sample_diffs = next(iter(model_data.values()))
    ood_names = sorted(sample_diffs)  # e.g. ["factors", "politifact"]

    n_models = len(models)
    n_bars = len(ood_names)
    bar_h = 0.35
    group_gap = bar_h * n_bars + 0.15

    y_positions = np.arange(n_models) * group_gap

    for i, ood_name in enumerate(ood_names):
        offsets = y_positions + (i - (n_bars - 1) / 2) * bar_h
        values = [model_data[m].get(ood_name, 0.0) for m in models]
        ax.barh(
            offsets,
            values,
            height=bar_h,
            label=DATASET_NAMES.get(ood_name, ood_name.capitalize()),
            color=COLORS[i % len(COLORS)],
            edgecolor="white",
            linewidth=0.5,
        )

    if xlim is not None:
        ax.set_xlim(xlim)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)

    for i in range(len(models) - 1):
        mid = (y_positions[i] + y_positions[i + 1]) / 2
        ax.axhline(mid, color="black", linewidth=1.0, linestyle="-", alpha=0.35)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([SHORT_NAMES[m] for m in models], fontsize=10)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.tick_params(axis="y", which="both", length=0, pad=6)

    ax.set_xlabel("Accuracy change (%)  [(in-domain − OOD) / in-domain × 100]", fontsize=11)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.0f}%"))
    trained_dataset = DATASET_NAMES.get(trained_behavior.rsplit("_", 1)[0], trained_behavior.rsplit("_", 1)[0].capitalize())
    ax.set_title(f"Trained on: {trained_dataset}", fontsize=13, fontweight="bold", pad=10)
    ax.legend(title="OOD dataset", fontsize=9, title_fontsize=9)
    ax.spines[["top"]].set_visible(False)
    ax.spines["right"].set_visible(True)
    ax.spines["right"].set_color("gray")
    ax.spines["right"].set_linewidth(0.8)


def main():
    data = collect_data()

    populated = [b for b in BEHAVIORS if data[b]]
    max_models = max(
        len([m for m in sorted(SHORT_NAMES) if m in data[b]])
        for b in populated
    )
    fig_height = 0.7 * max_models + 1.5

    all_values = [
        v
        for b in populated
        for model_data in data[b].values()
        for v in model_data.values()
    ]
    margin = (max(all_values) - min(all_values)) * 0.05
    xlim = (min(all_values) - margin, max(all_values) + margin)

    fig, axes = plt.subplots(1, len(populated), figsize=(9 * len(populated), fig_height))
    if len(populated) == 1:
        axes = [axes]

    for ax, behavior in zip(axes, populated):
        plot_behavior(behavior, data[behavior], ax, xlim=xlim)

    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / "ood_drop_all.svg"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    out = FIGURES_DIR / "ood_drop_all.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
