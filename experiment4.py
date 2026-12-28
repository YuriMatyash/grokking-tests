from __future__ import annotations

import argparse
import math
import re
import traceback
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")  # Save plots without opening a window.
import matplotlib.pyplot as plt
import pandas as pd

from hkc_metrics.hkc_controller import HKCController


# Default paths work when this file is in the repository root.
REPO_ROOT = Path(__file__).resolve().parent
ARCHIVE_ROOT = REPO_ROOT / "grokking_experiments2" / "models"
OUTPUT_ROOT = REPO_ROOT / "grokking_experiment4"

# Same analysis settings as the Experiment 4 notebook.
METRICS = "all"
EPOCHS = "all"
SPLIT = "test"
DEVICE = "auto"
BATCH_SIZE = 1024
C_PATH_COUNT = 32
C_PATH_SAMPLES = 129
C_PATH_SEED = 42
K4_REPRESENTATION = "logits"
OVERWRITE_METRICS = False

# names
METRIC_NAMES = {
    "K1": "Weight Entropy",
    "K2": "Spectral Entropy",
    "K3": "Path Entropy",
    "K4": "Functional Spectral Entropy",
    "C1": "Folding Density",
    "C2": "Folding Intensity",
    "C3": "Folding Regularity",
    "H1": "Output Entropy",
    "H2": "Residual Entropy",
    "H3": "Cross Entropy",
    "A_shift": "A_shift",
}
ORDER = list(METRIC_NAMES)
EXPECTED = {
    "K1": [f"K.K1_{layer}" for layer in ("embedding_weight", "mlp_0_weight", "mlp_2_weight", "mlp_4_weight")],
    "K2": [f"K.K2_{layer}" for layer in ("embedding_weight", "mlp_0_weight", "mlp_2_weight", "mlp_4_weight")],
    "K3": ["K.K3_mlp"],
    "K4": [f"K.K4_{K4_REPRESENTATION}"],
    "C1": ["C.C1"],
    "C2": ["C.C2"],
    "C3": ["C.C3"],
    "H1": [f"H.H1_{SPLIT}"],
    "H2": [f"H.H2_{SPLIT}"],
    "H3": [f"H.H3_{SPLIT}"],
    "A_shift": [f"alignment.A_shift_{SPLIT}"],
}


def metric_info(column: str) -> tuple[str, str]:
    """Convert stored column names to Eli's title + an unambiguous layer suffix."""
    match = re.fullmatch(r"(?:K|C|H|alignment)\.(K[1-4]|C[1-3]|H[1-3]|A_shift)(?:_(.*))?", column)
    if not match:
        return "", column
    metric, suffix = match.groups()
    title = METRIC_NAMES.get(metric, metric)
    layer_labels = {
        "embedding_weight": "Embedding",
        "mlp_0_weight": "Layer 1",
        "mlp_2_weight": "Layer 2",
        "mlp_4_weight": "Output Layer",
        "mlp": "MLP",
        "logits": "Logits",
        "probabilities": "Probabilities",
        "test": "Test",
        "train_clean": "Clean Train",
        "train_noisy": "Noisy Train",
        "all_clean": "All Clean Inputs",
    }
    if suffix:
        title += f" — {layer_labels.get(suffix, suffix.replace('_', ' ').title())}"
    return metric, title


def metric_columns(df: pd.DataFrame) -> list[str]:
    columns = [col for col in df.columns if metric_info(col)[0]]
    return sorted(columns, key=lambda col: (ORDER.index(metric_info(col)[0]), col))


def find_missing_epochs(analyzer: HKCController, epochs: str) -> list[int]:
    """Check HDF5 dataset presence (not numeric values; valid metrics may be NaN)."""
    available = analyzer.available_epochs()
    requested = [available[0], available[-1]] if epochs == "first_last" else available
    if not available:
        raise ValueError("Archive has no model snapshots")
    wanted = [col for cols in EXPECTED.values() for col in cols]
    missing = []
    with h5py.File(analyzer.path, "r") as file:
        for epoch in requested:
            key = f"epoch_{epoch:05d}"
            if any(f"metrics/{col.split('.', 1)[0]}/{key}/{col.split('.', 1)[1]}" not in file for col in wanted):
                missing.append(epoch)
    return missing


def save_combined_figure(df: pd.DataFrame, output_path: Path, model: str, seed: str) -> int:
    """Save ONE image with one subplot per calculated metric."""
    columns = metric_columns(df)
    if not columns:
        raise ValueError("No calculated HKC metrics found in this archive")

    ncols = 3
    nrows = math.ceil(len(columns) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(17.5, 3.5 * nrows), squeeze=False)
    axes = axes.flat

    for column, ax in zip(columns, axes):
        code, title = metric_info(column)
        metric_values = df[["epoch", column]].dropna()
        if len(metric_values):
            ax.plot(metric_values["epoch"], metric_values[column], color="#1264a3", linewidth=1.6)
        else:
            ax.text(0.5, 0.5, "No finite values", ha="center", va="center", transform=ax.transAxes)

        ax.set_title(title, fontsize=11, pad=9)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"{code} value", color="#1264a3", fontsize=9)
        ax.tick_params(axis="y", labelcolor="#1264a3", labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(alpha=0.2)

        if "history.testAccuracy" in df:
            valid = df[["epoch", "history.testAccuracy"]].dropna()
            if len(valid):
                right = ax.twinx()
                right.plot(valid["epoch"], valid["history.testAccuracy"], "--", color="#df7f21", linewidth=1.25)
                right.set_ylim(-0.025, 1.025)
                right.set_ylabel("Test accuracy (0–1)", color="#df7f21", fontsize=9)
                right.tick_params(axis="y", labelcolor="#df7f21", labelsize=8)

    for ax in axes:
        if not ax.has_data() and not ax.texts:
            ax.set_visible(False)

    fig.suptitle(f"HKC metrics — {model} / {seed}", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.012, "Blue: metric (left Y-axis)    |    Orange dashed: test accuracy (right Y-axis)",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.024, 1, 0.965), h_pad=2.2, w_pad=1.9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=105, bbox_inches="tight")
    plt.close(fig)
    return len(columns)


def process_archive(path: Path, args: argparse.Namespace) -> tuple[dict, pd.DataFrame]:
    model_id = path.parents[2].name
    seed_id = path.parent.name
    output_dir = OUTPUT_ROOT / model_id / seed_id
    output_dir.mkdir(parents=True, exist_ok=True)

    analyzer = HKCController(path, device=DEVICE, batch_size=BATCH_SIZE)
    if not args.plots_only:
        # Avoid recomputing snapshots for which every metric is already stored.
        if args.overwrite:
            epochs_to_compute = args.epochs
        else:
            epochs_to_compute = find_missing_epochs(analyzer, args.epochs)
        if epochs_to_compute:
            print(f"  Calculating metrics for {len(epochs_to_compute) if isinstance(epochs_to_compute, list) else 'all'} epochs", flush=True)
            analyzer.run(
                metrics=METRICS,
                epochs=epochs_to_compute,
                split=SPLIT,
                path_count=C_PATH_COUNT,
                path_samples=C_PATH_SAMPLES,
                path_seed=C_PATH_SEED,
                k4_representation=K4_REPRESENTATION,
                overwrite=args.overwrite,
                verbose=False,
            )
        else:
            print("  All metric datasets already exist: skipping recalculation", flush=True)

    df = analyzer.results_table().sort_values("epoch").reset_index(drop=True)
    columns = metric_columns(df)
    if not columns:
        raise ValueError("No HKC metrics found; run without --plots-only first")
    df.to_csv(output_dir / "all_results.csv", index=False)
    plotted = save_combined_figure(df, output_dir / "all_metrics.png", model_id, seed_id)
    analyzed_epochs = int(df.loc[df[columns].notna().any(axis=1), "epoch"].nunique())

    labeled = df.copy()
    labeled.insert(0, "seed", seed_id)
    labeled.insert(0, "model", model_id)
    return {
        "model": model_id,
        "seed": seed_id,
        "archive": str(path),
        "epochs_with_finite_metrics": analyzed_epochs,
        "metric_columns": plotted,
        "plots_saved": 1,
        "status": "ok",
    }, labeled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plots-only", action="store_true", help="Only export existing HKC metrics; no calculation")
    parser.add_argument("--max-runs", type=int, default=None, help="Process only the first N model/seed archives")
    parser.add_argument("--epochs", choices=("all", "first_last"), default="all", help="Epochs to calculate (default: all)")
    parser.add_argument("--overwrite", action="store_true", help="Recalculate metric datasets even if they exist")
    args = parser.parse_args()

    paths = sorted(ARCHIVE_ROOT.glob("model_*/seeds/seed_*/HKC_data.h5"))
    if args.max_runs is not None:
        paths = paths[:args.max_runs]
    if not paths:
        raise SystemExit(f"No HKC archives found under: {ARCHIVE_ROOT}\nRun Experiment 2 first, or place this script in the repository root.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(paths)} archives. Output: {OUTPUT_ROOT}", flush=True)
    summaries, failures, tables = [], [], []
    for index, path in enumerate(paths, 1):
        model, seed = path.parents[2].name, path.parent.name
        print(f"[{index}/{len(paths)}] {model} / {seed}", flush=True)
        try:
            summary, labeled = process_archive(path, args)
            summaries.append(summary)
            tables.append(labeled)
            print(f"  Saved one combined plot + all_results.csv ({summary['metric_columns']} metrics)", flush=True)
        except Exception as exc:
            failures.append({"model": model, "seed": seed, "error": str(exc), "traceback": traceback.format_exc()})
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
        # Preserve progress if processing is interrupted.
        pd.DataFrame(summaries).to_csv(OUTPUT_ROOT / "run_summary.csv", index=False)
        if failures:
            pd.DataFrame(failures).to_csv(OUTPUT_ROOT / "failed_runs.csv", index=False)
        if tables:
            pd.concat(tables, ignore_index=True, sort=False).to_csv(
                OUTPUT_ROOT / "all_models_all_results.csv", index=False
            )

    print(f"\nFinished: {len(summaries)} successful, {len(failures)} failed.")
    print(f"Results saved in: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
