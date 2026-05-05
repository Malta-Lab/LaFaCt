"""
Per-behavior MLP classifier on projection similarity vectors — final training
=============================================================================

For each behavior, looks up the designated layer from the final_steering_vectors
directory (final_steering_vectors/{model}/CAA/{behavior}/residual/layer_{N}/),
trains one MLP using only that layer's rows, and saves trained (scaler, clf) 
pairs under a `models/` dir.

Input CSVs (projection folder) have columns:
  behavior, layer, similarity (2048-d list as string), label
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def parse_vectors(series: pd.Series) -> np.ndarray:
    return np.array([ast.literal_eval(v) for v in series], dtype=np.float32)


def load_and_filter(path: Path, behaviors: list[str] | None) -> pd.DataFrame:
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)
    df = pd.read_csv(path)
    required = {"layer", "similarity", "label", "behavior"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        print(f"Error: missing columns {missing} in {path.name}", file=sys.stderr)
        sys.exit(1)
    if behaviors:
        df = df[df["behavior"].isin(behaviors)].copy()
    return df


def lookup_behavior_layer(sv_root: Path, model: str, behavior: str) -> int | None:
    """Return the layer number stored under final_steering_vectors for (model, behavior)."""
    residual_dir = sv_root / model / "CAA" / behavior / "residual"
    if not residual_dir.exists():
        return None
    layer_dirs = sorted(residual_dir.glob("layer_*"))
    if not layer_dirs:
        return None
    return int(layer_dirs[0].name.split("_")[1])


def infer_model_from_path(train_path: Path) -> str | None:
    """Infer model name from the train CSV path (expects .../CAA/{model}/projection/...)."""
    for part in train_path.parts:
        # heuristic: model dirs contain '_' and are not 'CAA', 'projection', etc.
        if part not in {"CAA", "projection", "comparisons"} and ("_" in part or "-" in part):
            # check if the next sibling is 'projection'
            idx = train_path.parts.index(part)
            if idx + 1 < len(train_path.parts) and train_path.parts[idx + 1] == "projection":
                return part
    return None


def run(
    train_csv: str,
    test_csv: str,
    sv_root: str,
    model: str | None,
    compared_sv: str | None,
    behaviors: list[str] | None,
    hidden_layers: tuple[int, ...],
    max_iter: int,
    models_dir: str | None,
    output: str | None,
) -> None:
    train_path = Path(train_csv)
    test_path = Path(test_csv)
    sv_root_path = Path(sv_root)

    if compared_sv is None:
        stem = train_path.stem
        compared_sv = stem.replace("train_", "").replace("_similarities", "")

    if model is None:
        model = infer_model_from_path(train_path)
        if model is None:
            print("Error: could not infer model from path. Pass --model explicitly.", file=sys.stderr)
            sys.exit(1)

    train_df = load_and_filter(train_path, behaviors)
    test_df = load_and_filter(test_path, behaviors)

    available_behaviors = sorted(test_df["behavior"].unique())

    if behaviors:
        unknown = set(behaviors) - set(available_behaviors)
        if unknown:
            print(f"Error: unknown behaviors {unknown}. Available: {available_behaviors}", file=sys.stderr)
            sys.exit(1)
    else:
        parts = compared_sv.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in ("supported", "refuted"):
            dataset_prefix = parts[0]
            behaviors = [
                b for b in available_behaviors
                if b in (f"{dataset_prefix}_supported", f"{dataset_prefix}_refuted")
            ]
            if not behaviors:
                print(
                    f"Warning: no behaviors matching '{dataset_prefix}_supported/refuted' found. "
                    f"Using all available: {available_behaviors}",
                    file=sys.stderr,
                )
                behaviors = available_behaviors
        else:
            behaviors = available_behaviors

    train_df = train_df[train_df["behavior"].isin(behaviors)].copy()
    test_df = test_df[test_df["behavior"].isin(behaviors)].copy()

    if train_df.empty or test_df.empty:
        empty = [name for name, df in [("train", train_df), ("test", test_df)] if df.empty]
        print(f"Skipping: no data in {empty} after filtering.", file=sys.stderr)
        return

    # Resolve designated layer for each behavior
    behavior_layer: dict[str, int] = {}
    for b in behaviors:
        layer = lookup_behavior_layer(sv_root_path, model, b)
        if layer is None:
            print(f"Warning: no layer found for behavior '{b}' in {sv_root_path / model}. Skipping.", file=sys.stderr)
        else:
            behavior_layer[b] = layer

    if not behavior_layer:
        print("Error: no behaviors with a valid layer found.", file=sys.stderr)
        sys.exit(1)

    train_dataset = train_df

    print(f"Train file          : {train_path.name}")
    print(f"Test  file          : {test_path.name}")
    print(f"Model               : {model}")
    print(f"Compared SV         : {compared_sv}")
    print(f"SV root             : {sv_root_path}")
    print(f"Hidden layers       : {hidden_layers}")
    print(f"Behavior → layer    : {behavior_layer}")
    print(f"Train samples   : {len(train_dataset)}  (label 1: {(train_dataset['label']==1).sum()}, 0: {(train_dataset['label']==0).sum()})")
    print(f"Test  samples       : {len(test_df)}  (label 1: {(test_df['label']==1).sum()}, 0: {(test_df['label']==0).sum()})")
    print()

    save_dir = Path(models_dir) if models_dir else train_path.parent / "models" / compared_sv
    save_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []

    for behavior, layer in sorted(behavior_layer.items()):
        prefix, suffix = behavior.rsplit("_", 1)
        complement = f"{prefix}_{'supported' if suffix == 'refuted' else 'refuted'}"
        pair = [behavior, complement]

        tr = train_dataset[train_dataset["behavior"].isin(pair) & (train_dataset["layer"] == layer)]
        te = test_df[test_df["behavior"].isin(pair) & (test_df["layer"] == layer)]

        if tr.empty:
            print(f"  [{behavior} / layer {layer}] skipped — no training rows.", file=sys.stderr)
            continue
        if te.empty:
            print(f"  [{behavior} / layer {layer}] skipped — no test rows.", file=sys.stderr)
            continue

        X_tr = parse_vectors(tr["similarity"])
        y_tr = tr["label"].to_numpy(dtype=int)
        X_te = parse_vectors(te["similarity"])
        y_te = te["label"].to_numpy(dtype=int)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        clf = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation="relu",
            max_iter=max_iter,
            random_state=42,
            early_stopping=False,
            n_iter_no_change=10,
        )
        clf.fit(X_tr, y_tr)

        tr_preds = clf.predict(X_tr)
        te_preds = clf.predict(X_te)

        tr_acc = float((tr_preds == y_tr).mean())
        te_acc = float((te_preds == y_te).mean())
        tr_f1 = float(f1_score(y_tr, tr_preds, average="binary", zero_division=0))
        te_f1 = float(f1_score(y_te, te_preds, average="binary", zero_division=0))

        model_file = save_dir / f"{behavior}_layer_{layer}.pkl"
        joblib.dump((scaler, clf), model_file)

        records.append({
            "behavior": behavior,
            "layer": layer,
            "train_acc": tr_acc,
            "train_f1": tr_f1,
            "test_acc": te_acc,
            "test_f1": te_f1,
        })
        print(
            f"  [{behavior} / layer {layer:>2}] "
            f"train acc {tr_acc:.4f}  test acc {te_acc:.4f}  → {model_file.name}",
            flush=True,
        )

    if not records:
        print("No results to report.", file=sys.stderr)
        return

    results = pd.DataFrame(records).sort_values("behavior", ignore_index=True)

    print()
    header = f"{'Behavior':<30}  {'Layer':>5} {'Tr Acc':>8}  {'Tr F1':>8}  {'Te Acc':>8}  {'Te F1':>8}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for _, row in results.iterrows():
        print(
            f"{row['behavior']:<30}  "
            f"{int(row['layer']):>5}  "
            f"{row['train_acc']:>8.4f}  "
            f"{row['train_f1']:>8.4f}  "
            f"{row['test_acc']:>8.4f}  "
            f"{row['test_f1']:>8.4f}"
        )

    print()
    print("=" * len(header))
    best_idx = results["test_acc"].idxmax()
    print(f"Mean test  acc      : {results['test_acc'].mean():.4f}")
    print(f"\nModels saved to     : {save_dir}")

    if output is None:
        out_stem = train_path.stem.replace("train_", "final_mlp_results_", 1)
        out_path = train_path.with_name(out_stem).with_suffix(".json")
    else:
        out_path = Path(output)

    result_json = {
        "meta": {
            "train_csv": str(train_path),
            "test_csv": str(test_path),
            "model": model,
            "compared_sv": compared_sv,
            "sv_root": str(sv_root_path),
            "behaviors": list(behaviors),
            "behavior_layer": behavior_layer,
            "train_samples": int(len(train_dataset)),
            "test_samples": int(len(test_df)),
            "models_dir": str(save_dir),
        },
        "summary": {
            "mean_test_acc": float(results["test_acc"].mean()),
            "best_behavior": results.loc[best_idx, "behavior"],
            "best_layer": int(results.loc[best_idx, "layer"]),
            "best_layer_test_acc": float(results.loc[best_idx, "test_acc"]),
            "best_layer_test_f1": float(results.loc[best_idx, "test_f1"]),
        },
        "behaviors": results.to_dict(orient="records"),
    }

    out_path.write_text(json.dumps(result_json, indent=2))
    print(f"Results saved to    : {out_path}")


def main_config(config_path: str) -> None:
    """Config-driven entry point: loops over models × limits × compared_behaviors."""
    import yaml

    with open(config_path) as f:
        config = yaml.safe_load(f)

    models = config["models"]
    compared_behaviors = config["behaviors"]
    limits = config.get("limits", list(range(10, 200, 10)))
    hidden_layers = tuple(config.get("hidden_layers", [256, 64]))
    max_iter = config.get("max_iter", 200)
    comparisons_base = Path(config.get("comparisons_base", "final_comparisons"))
    sv_base = Path(config.get("sv_base", "final_steering_vectors"))
    method = config.get("method", "CAA")
    sim_method = config.get("sim_method", "projection")

    for model_name in models:
        model_dir = model_name.replace("/", "_")
        for limit in limits:
            sv_root = sv_base / f"{limit}_instances"
            proj_dir = comparisons_base / method / f"{limit}_instances" / model_dir / sim_method

            for compared_behavior in compared_behaviors:
                train_csv = proj_dir / f"train_{compared_behavior}_similarities.csv"
                test_csv = proj_dir / f"test_{compared_behavior}_similarities.csv"

                if not train_csv.exists() or not test_csv.exists():
                    print(f"[{limit} inst / {model_dir} / {compared_behavior}] CSVs not found, skipping.")
                    continue

                print(f"\n{'='*70}")
                print(f"[{limit} instances] {model_dir} | {compared_behavior}")
                print(f"{'='*70}")
                run(
                    train_csv=str(train_csv),
                    test_csv=str(test_csv),
                    sv_root=str(sv_root),
                    model=model_dir,
                    compared_sv=compared_behavior,
                    behaviors=None,
                    hidden_layers=hidden_layers,
                    max_iter=max_iter,
                    models_dir=None,
                    output=None,
                )


def main() -> None:
    # Dispatch to config-driven loop when a YAML file is passed
    if len(sys.argv) == 2 and sys.argv[1].endswith((".yaml", ".yml")):
        main_config(sys.argv[1])
        return

    parser = argparse.ArgumentParser(
        description="Per-behavior final MLP training using layer from final_steering_vectors."
    )
    parser.add_argument(
        "train_csv",
        nargs="?",
        default="/B/steering_vectors/activation_engineering/comparisons/CAA/200_instances/meta-llama_Llama-3.2-1B-Instruct/projection/train_averitec_refuted_similarities.csv",
        help="Path to the training similarities CSV",
    )
    parser.add_argument(
        "test_csv",
        nargs="?",
        default="/B/steering_vectors/activation_engineering/comparisons/CAA/200_instances/meta-llama_Llama-3.2-1B-Instruct/projection/test_averitec_refuted_similarities.csv",
        help="Path to the test similarities CSV",
    )
    parser.add_argument(
        "--sv-root",
        default="/mnt/E-SSD/barcelos/steering_vectors/final_steering_vectors",
        metavar="PATH",
        help="Root directory of final_steering_vectors",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help="Model name (e.g. meta-llama_Llama-3.2-1B-Instruct). Inferred from train_csv path if omitted.",
    )
    parser.add_argument(
        "--compared-sv",
        default=None,
        metavar="SV",
        help="Name of the steering vector used as reference (default: inferred from filename)",
    )
    parser.add_argument(
        "--behaviors",
        nargs="+",
        default=None,
        metavar="B",
        help="Subset of behaviors to include (default: all)",
    )
    parser.add_argument(
        "--hidden-layers",
        nargs="+",
        type=int,
        default=[256, 64],
        metavar="N",
        help="Hidden layer sizes (default: 256 64)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=200,
        metavar="N",
        help="Max training iterations (default: 200)",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        metavar="PATH",
        help="Directory to save trained models (default: <train_csv_dir>/models/<compared_sv>/)",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="Path to save results JSON (default: auto-derived from train_csv)",
    )
    args = parser.parse_args()
    run(
        args.train_csv,
        args.test_csv,
        args.sv_root,
        args.model,
        args.compared_sv,
        args.behaviors,
        tuple(args.hidden_layers),
        args.max_iter,
        args.models_dir,
        args.output,
    )


if __name__ == "__main__":
    main()
