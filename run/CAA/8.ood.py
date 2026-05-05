"""
Out-of-domain MLP inference
===========================

For each LLM directory in final_comparisons/CAA/, loads the trained (scaler, clf)
PKL files produced by 7.train_final_mlp.py and evaluates them on behaviors they were
NOT trained on (out-of-domain).

OOD setup: each test_{behavior}_similarities.csv already contains rows for all 6
behaviors projected against the same steering vector at a single layer.  The MLP
trained on behavior X is applied to the rows belonging to behaviors Y and Z.

Example
-------
  averitec_refuted_layer_15.pkl  ←  trained on averitec rows
  test_averitec_refuted_similarities.csv  ←  contains factors + politifact rows too
  OOD inference: predict factors_refuted/supported + politifact_refuted/supported

Usage
-----
  python 8.ood.py [comparisons_dir] [--models M1 M2 ...] [--behaviors B1 B2 ...]
                  [--output-dir PATH]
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


def parse_vectors(series: pd.Series) -> np.ndarray:
    return np.array([ast.literal_eval(v) for v in series], dtype=np.float32)


def complement_of(behavior: str) -> str:
    prefix, suffix = behavior.rsplit("_", 1)
    return f"{prefix}_{'supported' if suffix == 'refuted' else 'refuted'}"


def ood_pairs_for(trained_behavior: str, all_behaviors: list[str]) -> list[list[str]]:
    """Return groups of OOD behavior pairs (refuted+supported) excluding the trained pair."""
    trained_prefix = trained_behavior.rsplit("_", 1)[0]
    seen_prefixes: set[str] = set()
    groups: list[list[str]] = []
    for b in sorted(all_behaviors):
        prefix = b.rsplit("_", 1)[0]
        if prefix == trained_prefix or prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)
        pair = [f"{prefix}_refuted", f"{prefix}_supported"]
        present = [p for p in pair if p in all_behaviors]
        if present:
            groups.append(present)
    return groups


def run(
    comparisons_dir: Path,
    models: list[str] | None,
    behaviors: list[str] | None,
    output_dir: Path | None,
) -> None:
    caa_root = comparisons_dir

    if not caa_root.exists():
        print(f"Error: comparisons dir not found: {caa_root}", file=sys.stderr)
        sys.exit(1)

    model_dirs = sorted(
        d for d in caa_root.iterdir()
        if d.is_dir() and (models is None or d.name in models)
    )
    if not model_dirs:
        print("Error: no model directories found.", file=sys.stderr)
        sys.exit(1)

    all_records: list[dict] = []

    for model_dir in model_dirs:
        model_name = model_dir.name
        proj_dir = model_dir / "projection"
        models_root = proj_dir / "models"

        if not models_root.exists():
            print(f"  [{model_name}] no models/ dir — skipping.", file=sys.stderr)
            continue

        pkl_files = sorted(models_root.glob("*/*.pkl"))
        if not pkl_files:
            print(f"  [{model_name}] no PKL files found — skipping.", file=sys.stderr)
            continue

        print(f"\n{'='*70}")
        print(f"Model: {model_name}")
        print(f"{'='*70}")

        for pkl_path in pkl_files:
            stem = pkl_path.stem  # e.g. averitec_refuted_layer_15
            parts = stem.rsplit("_layer_", 1)
            if len(parts) != 2:
                print(f"  Skipping unrecognised PKL name: {pkl_path.name}", file=sys.stderr)
                continue

            trained_behavior, layer_str = parts
            layer = int(layer_str)

            if behaviors and trained_behavior not in behaviors:
                continue

            test_csv = proj_dir / f"test_{trained_behavior}_similarities.csv"
            if not test_csv.exists():
                print(
                    f"  [{trained_behavior}] test CSV not found: {test_csv.name} — skipping.",
                    file=sys.stderr,
                )
                continue

            df = pd.read_csv(test_csv)
            required = {"behavior", "similarity", "label"}
            if not required.issubset(df.columns):
                print(
                    f"  [{trained_behavior}] missing columns {required - set(df.columns)} — skipping.",
                    file=sys.stderr,
                )
                continue

            available_behaviors = sorted(df["behavior"].unique().tolist())
            ood_groups = ood_pairs_for(trained_behavior, available_behaviors)

            if not ood_groups:
                print(f"  [{trained_behavior}] no OOD behavior groups found — skipping.", file=sys.stderr)
                continue

            scaler, clf = joblib.load(pkl_path)

            print(f"\n  Trained on : {trained_behavior}  (layer {layer})")
            print(f"  PKL        : {pkl_path.name}")
            print(f"  Test CSV   : {test_csv.name}")
            print(f"  OOD groups : {ood_groups}")
            print()

            header = f"  {'OOD behavior pair':<45}  {'N':>5}  {'Acc':>8}  {'F1':>8}"
            sep = "  " + "-" * (len(header) - 2)
            print(header)
            print(sep)

            ood_results: list[dict] = []
            for pair in ood_groups:
                pair_mask = df["behavior"].isin(pair)
                sub = df[pair_mask]
                if sub.empty:
                    print(f"  {'+'.join(pair):<45}  no rows — skipped", file=sys.stderr)
                    continue

                X = parse_vectors(sub["similarity"])
                y = sub["label"].to_numpy(dtype=int)

                X_scaled = scaler.transform(X)
                preds = clf.predict(X_scaled)

                acc = float((preds == y).mean())
                f1 = float(f1_score(y, preds, average="binary", zero_division=0))

                label_str = " + ".join(pair)
                print(f"  {label_str:<45}  {len(y):>5}  {acc:>8.4f}  {f1:>8.4f}")

                ood_results.append({
                    "ood_behaviors": pair,
                    "n_samples": int(len(y)),
                    "accuracy": acc,
                    "f1": f1,
                })

            if not ood_results:
                continue

            mean_acc = float(np.mean([r["accuracy"] for r in ood_results]))
            print(sep)
            print(f"  {'Mean OOD accuracy':<45}       {mean_acc:>8.4f}")

            result = {
                "meta": {
                    "model": model_name,
                    "trained_behavior": trained_behavior,
                    "layer": layer,
                    "test_csv": str(test_csv),
                    "pkl": str(pkl_path),
                },
                "ood_results": ood_results,
                "summary": {"mean_ood_acc": mean_acc},
            }

            out_dir = output_dir if output_dir else proj_dir
            out_path = out_dir / f"ood_results_{trained_behavior}.json"
            out_path.write_text(json.dumps(result, indent=2))
            print(f"\n  Saved → {out_path}")

            all_records.append({
                "model": model_name,
                "trained_behavior": trained_behavior,
                "layer": layer,
                "mean_ood_acc": mean_acc,
            })

    if not all_records:
        print("\nNo results to report.", file=sys.stderr)
        return

    print(f"\n\n{'='*70}")
    print("AGGREGATE SUMMARY")
    print(f"{'='*70}")
    summary_df = pd.DataFrame(all_records).sort_values(
        ["model", "trained_behavior"], ignore_index=True
    )
    header = f"  {'Model':<45}  {'Behavior':<25}  {'Layer':>5}  {'OOD Acc':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for _, row in summary_df.iterrows():
        print(
            f"  {row['model']:<45}  {row['trained_behavior']:<25}  "
            f"{int(row['layer']):>5}  {row['mean_ood_acc']:>8.4f}"
        )
    overall = summary_df["mean_ood_acc"].mean()
    print(f"\n  Overall mean OOD accuracy: {overall:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OOD inference: apply trained MLP models to out-of-domain behaviors."
    )
    parser.add_argument(
        "comparisons_dir",
        nargs="?",
        default="/mnt/E-SSD/barcelos/steering_vectors/final_comparisons/CAA/200_instances",
        help="Root of final_comparisons/CAA/200_instances (default: %(default)s)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="LLM model names to process (default: all)",
    )
    parser.add_argument(
        "--behaviors",
        nargs="+",
        default=None,
        metavar="B",
        help="Trained behaviors to evaluate (default: all PKLs found)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="PATH",
        help="Directory to write result JSONs (default: same projection/ dir as PKL)",
    )
    args = parser.parse_args()
    run(
        Path(args.comparisons_dir),
        args.models,
        args.behaviors,
        Path(args.output_dir) if args.output_dir else None,
    )


if __name__ == "__main__":
    main()
