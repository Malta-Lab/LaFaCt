"""
Per-layer MLP classifier on projection similarity vectors
==========================================================

Trains a small MLP per layer on 2048-dim similarity vectors,
evaluates on a held-out test CSV.

Input CSVs (projection folder) have columns:
  behavior, layer, similarity (2048-d list as string), label
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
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


def run(
    train_csv: str,
    val_csv:str,
    test_csv: str,
    compared_sv: str | None,
    behaviors: list[str] | None,
    hidden_layers: tuple[int, ...],
    max_iter: int,
    top_k: int,
    classifier: str = "lr",
    output: str | None = None,
) -> None:
    train_path = Path(train_csv)
    val_path = Path(val_csv)
    test_path = Path(test_csv)

    if compared_sv is None:
        stem = train_path.stem
        compared_sv = stem.replace("train_", "").replace("_similarities", "")

    train_df = load_and_filter(train_path, behaviors)
    val_df = load_and_filter(val_path, behaviors)
    test_df = load_and_filter(test_path, behaviors)
    
    
    available_behaviors = sorted(test_df["behavior"].unique())
    
    if behaviors:
        unknown = set(behaviors) - set(available_behaviors)
        if unknown:
            print(f"Error: unknown behaviors {unknown}. Available: {available_behaviors}", file=sys.stderr)
            sys.exit(1)
        test_behaviors = behaviors
    else:
        # Auto-derive: keep only the refuted/supported variants of the target dataset
        parts = compared_sv.rsplit("_", 1)
        test_behaviors = available_behaviors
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
    val_df = val_df[val_df["behavior"].isin(behaviors)].copy()
    # test_df = test_df[test_df["behavior"].isin(test_behaviors)].copy()
    test_df = test_df[test_df["behavior"].isin(behaviors)].copy()
    print(val_df['behavior'].unique())
    print(test_df["behavior"].unique())

    if train_df.empty or val_df.empty or test_df.empty:
        empty = [name for name, df in [("train", train_df), ("val", val_df), ("test", test_df)] if df.empty]
        print(f"Skipping: no data in {empty} after filtering.", file=sys.stderr)
        return

    layers = sorted(train_df["layer"].unique())
    test_layers = set(test_df["layer"].unique())
    missing = set(layers) - test_layers
    if missing:
        print(f"Warning: layers {missing} missing from test — skipped.", file=sys.stderr)
        layers = [l for l in layers if l in test_layers]

    print(f"Train file          : {train_path.name}")
    print(f"Val file            : {val_path.name}")
    print(f"Test  file          : {test_path.name}")
    print(f"Compared SV         : {compared_sv}")
    print(f"Training Behaviors  : {behaviors}")
    print(f"Layers              : {len(layers)}")
    print(f"Hidden layers       : {hidden_layers}")
    print(f"Train samples       : {len(train_df)}  (label 1: {(train_df['label']==1).sum()}, 0: {(train_df['label']==0).sum()})")
    print(f"Val   samples       : {len(val_df)}  (label 1: {(val_df['label']==1).sum()}, 0: {(val_df['label']==0).sum()})")
    print(f"Test  samples       : {len(test_df)}  (label 1: {(test_df['label']==1).sum()}, 0: {(test_df['label']==0).sum()})")
    print()

    records: list[dict] = []

    val_layers = set(val_df["layer"].unique())
    for layer in layers:
        tr = train_df[train_df["layer"] == layer]
        va = val_df[val_df["layer"] == layer] if layer in val_layers else None
        te = test_df[test_df["layer"] == layer]

        X_tr = parse_vectors(tr["similarity"])
        y_tr = tr["label"].to_numpy(dtype=int)
        X_te = parse_vectors(te["similarity"])
        y_te = te["label"].to_numpy(dtype=int)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        if classifier == "mlp":
            clf = MLPClassifier(
                hidden_layer_sizes=hidden_layers,
                activation="relu",
                max_iter=max_iter,
                random_state=42,
                early_stopping=True,
                n_iter_no_change=10,
            )
        else:
            clf = LogisticRegression()
        clf.fit(X_tr, y_tr)

        tr_preds = clf.predict(X_tr)
        te_preds = clf.predict(X_te)

        tr_acc = float((tr_preds == y_tr).mean())
        te_acc = float((te_preds == y_te).mean())
        tr_f1 = float(f1_score(y_tr, tr_preds, average="binary", zero_division=0))
        te_f1 = float(f1_score(y_te, te_preds, average="binary", zero_division=0))

        if va is not None and len(va) > 0:
            X_va = scaler.transform(parse_vectors(va["similarity"]))
            y_va = va["label"].to_numpy(dtype=int)
            va_preds = clf.predict(X_va)
            va_acc = float((va_preds == y_va).mean())
            va_f1 = float(f1_score(y_va, va_preds, average="binary", zero_division=0))
        else:
            va_acc = float("nan")
            va_f1 = float("nan")

        records.append({
            "layer": layer,
            "train_acc": tr_acc,
            "train_f1": tr_f1,
            "val_acc": va_acc,
            "val_f1": va_f1,
            "test_acc": te_acc,
            "test_f1": te_f1,
        })
        print(f"  Layer {layer:>2} done — val acc {va_acc:.4f}  test acc {te_acc:.4f}", flush=True)

    results = pd.DataFrame(records).sort_values("layer", ignore_index=True)

    print()
    header = f"{'Layer':>5}  {'Tr Acc':>8}  {'Tr F1':>8}  {'Va Acc':>8}  {'Va F1':>8}  {'Te Acc':>8}  {'Te F1':>8}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for _, row in results.iterrows():
        print(
            f"{int(row['layer']):>5}  "
            f"{row['train_acc']:>8.4f}  "
            f"{row['train_f1']:>8.4f}  "
            f"{row['val_acc']:>8.4f}  "
            f"{row['val_f1']:>8.4f}  "
            f"{row['test_acc']:>8.4f}  "
            f"{row['test_f1']:>8.4f}"
        )

    print()
    print("=" * len(header))
    best_idx = results["val_acc"].idxmax()
    worst_idx = results["val_acc"].idxmin()
    print(f"Mean val  accuracy  : {results['val_acc'].mean():.4f}")
    print(f"Std  val  accuracy  : {results['val_acc'].std():.4f}")
    print(f"Best val  accuracy  : {results['val_acc'].max():.4f}  (layer {int(results.loc[best_idx, 'layer'])})  → test acc {results.loc[best_idx, 'test_acc']:.4f}")
    print(f"Worst val accuracy  : {results['val_acc'].min():.4f}  (layer {int(results.loc[worst_idx, 'layer'])})  → test acc {results.loc[worst_idx, 'test_acc']:.4f}")

    if top_k > 0:
        top = results.nlargest(top_k, "val_acc")
        print()
        print(f"Top-{top_k} layers by val accuracy (model selection):")
        print(header)
        print(sep)
        for _, row in top.iterrows():
            print(
                f"{int(row['layer']):>5}  "
                f"{row['train_acc']:>8.4f}  "
                f"{row['train_f1']:>8.4f}  "
                f"{row['val_acc']:>8.4f}  "
                f"{row['val_f1']:>8.4f}  "
                f"{row['test_acc']:>8.4f}  "
                f"{row['test_f1']:>8.4f}"
            )

    if output is None:
        if isinstance(clf, MLPClassifier):
            out_stem = train_path.stem.replace("train_", "mlp_clf_results_", 1)
        else:  
            out_stem = train_path.stem.replace("train_", "clf_results_", 1)
        out_path = train_path.with_name(out_stem).with_suffix(".json")
    else:
        out_path = Path(output)

    result_json = {
        "meta": {
            "train_csv": str(train_path),
            "test_csv": str(test_path),
            "compared_sv": compared_sv,
            "behaviors": list(behaviors),
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
        },
        "summary": {
            "mean_val_acc": float(results["val_acc"].mean()),
            "std_val_acc": float(results["val_acc"].std()),
            "best_layer": int(results.loc[best_idx, "layer"]),
            "best_val_acc": float(results.loc[best_idx, "val_acc"]),
            "best_layer_test_acc": float(results.loc[best_idx, "test_acc"]),
            "best_layer_test_f1": float(results.loc[best_idx, "test_f1"]),
            "worst_layer": int(results.loc[worst_idx, "layer"]),
            "worst_val_acc": float(results.loc[worst_idx, "val_acc"]),
            "worst_layer_test_acc": float(results.loc[worst_idx, "test_acc"]),
        },
        "layers": results.to_dict(orient="records"),
    }

    out_path.write_text(json.dumps(result_json, indent=2))
    print(f"\nResults saved to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-layer MLP classifier on CAA projection similarity vectors."
    )
    parser.add_argument(
        "train_csv",
        nargs="?",
        default="/B/steering_vectors/activation_engineering/comparisons/CAA/meta-llama_Llama-3.2-1B-Instruct/projection/train_averitec_refuted_similarities.csv",
        help="Path to the training similarities CSV",
    )
    parser.add_argument(
        "val_csv",
        nargs="?",
        default="/B/steering_vectors/activation_engineering/comparisons/CAA/meta-llama_Llama-3.2-1B-Instruct/projection/val_averitec_refuted_similarities.csv",
        help="Path to the test similarities CSV",
    )
    parser.add_argument(
        "test_csv",
        nargs="?",
        default="/B/steering_vectors/activation_engineering/comparisons/CAA/meta-llama_Llama-3.2-1B-Instruct/projection/test_averitec_refuted_similarities.csv",
        help="Path to the test similarities CSV",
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
        help="Hidden layer sizes (default: 256)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=200,
        metavar="N",
        help="Max training iterations (default: 200)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        metavar="K",
        help="Print top-K layers by test accuracy (default: 5, 0 = skip)",
    )
    parser.add_argument(
        "--classifier",
        default="lr",
        choices=["mlp", "lr"],
        help="Classifier to use: 'mlp' or 'lr' (logistic regression, default)",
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
        args.val_csv,
        args.test_csv,
        args.compared_sv,
        args.behaviors,
        tuple(args.hidden_layers),
        args.max_iter,
        args.top_k,
        args.classifier,
        args.output,
    )


if __name__ == "__main__":
    main()
