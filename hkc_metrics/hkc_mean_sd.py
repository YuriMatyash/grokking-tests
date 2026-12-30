#!/usr/bin/env python3
"""Aggregate Experiment 4 HKC metrics across seeds and plot mean +/- sample SD.

Place this file in <repository>/hkc_metrics/hkc_mean_sd.py and run from anywhere:

    python hkc_metrics/hkc_mean_sd.py
    python hkc_metrics/hkc_mean_sd.py --models model_002 model_003 model_006

Input (automatically detected, in priority order):
  1. <repo>/grokking_experiment4/all_models_all_results.csv
  2. <repo>/grokking_experiment4/model_*/seed_*/all_results.csv

Alternatively, use --input /path/to/all_models_all_results.csv.

Output (NO per-seed files modified):
  <repo>/grokking_experiment4/model_XXX/all_metrics_mean_sd.png
  <repo>/grokking_experiment4/model_XXX/mean_sd_all_results.csv
  <repo>/grokking_experiment4/all_models_mean_sd.csv
  <repo>/grokking_experiment4/early_comparison_mean_sd.csv

Each *_mean is the arithmetic mean of available seed measurements for that
model/epoch; *_sd is the SAMPLE standard deviation (ddof=1); *_n is the number
of available, finite seed measurements. Missing epochs/values are NOT
interpolated or treated as zero. SD is NaN for fewer than two valid seeds.
All accuracy columns stay in the original [0, 1] units.

Requirements: pandas, numpy, matplotlib. No torch, h5py, or GPU is required.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Safe over SSH/headless Linux
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


# This script lives INSIDE the hkc_metrics package.
DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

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
    "A_shift": "Shifted Accuracy",
}

LAYER_LABELS = {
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

METRIC_PATTERN = re.compile(r"^(?:K|C|H|alignment)\.(K[1-4]|C[1-3]|H[1-3]|A_shift)(?:_(.*))?$")
KEY_EPOCHS = (0, 200, 500, 1000, 1500, 2000, 4000, 10000)
KEY_COLUMNS = ("K.K3_mlp", "C.C1", "history.testAccuracy")
BLUE, ORANGE = "#1264a3", "#df7f21"


def metric_info(column: str) -> tuple[str, str]:
    """Same names as experiment4.py, so figures remain directly comparable."""
    match = METRIC_PATTERN.fullmatch(column)
    if match is None:
        return "", column
    code, suffix = match.groups()
    title = METRIC_NAMES[code]
    if suffix:
        title += " — " + LAYER_LABELS.get(suffix, suffix.replace("_", " ").title())
    return code, title


def metric_columns(columns) -> list[str]:
    found = [c for c in columns if metric_info(c)[0]]
    ordered = list(METRIC_NAMES)
    return sorted(found, key=lambda col: (ordered.index(metric_info(col)[0]), col))


def load_results(input_csv: Path | None, output_root: Path) -> tuple[pd.DataFrame, str]:
    """Read previously computed CSVs; never open/recompute HDF5 archives."""
    if input_csv is not None:
        if not input_csv.is_file():
            raise FileNotFoundError(f"Input CSV not found: {input_csv}")
        print(f"Reading combined CSV: {input_csv}", flush=True)
        df = pd.read_csv(input_csv, low_memory=False)
        source = str(input_csv)
    else:
        combined = output_root / "all_models_all_results.csv"
        if combined.is_file():
            print(f"Reading combined CSV: {combined}", flush=True)
            df = pd.read_csv(combined, low_memory=False)
            source = str(combined)
        else:
            paths = sorted(output_root.glob("model_*/seed_*/all_results.csv"))
            if not paths:
                raise FileNotFoundError(
                    "No results CSV found. Expected either:\n"
                    f"  {combined}\n"
                    f"  {output_root}/model_*/seed_*/all_results.csv\n"
                    "Run experiment4.py first, or pass --input PATH."
                )
            parts = []
            for path in paths:
                part = pd.read_csv(path, low_memory=False)
                part["model"] = path.parent.parent.name
                part["seed"] = path.parent.name
                parts.append(part)
            df = pd.concat(parts, ignore_index=True, sort=False)
            source = f"{len(paths)} per-seed all_results.csv files"
            print(f"Reading {source}", flush=True)

    required = {"model", "seed", "epoch"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Input CSV is empty")

    df["model"] = df["model"].astype(str)
    df["seed"] = df["seed"].astype(str)
    df["epoch"] = pd.to_numeric(df["epoch"], errors="raise").astype("int64")

    # Prevent a repeated seed from counting multiple times in the average.
    duplicates = df.duplicated(["model", "seed", "epoch"], keep=False)
    if duplicates.any():
        example = df.loc[duplicates, ["model", "seed", "epoch"]].head(5)
        raise ValueError("Duplicate (model, seed, epoch) rows detected:\n" + example.to_string(index=False))

    value_cols = [c for c in df.columns if c not in ("model", "seed", "epoch")]
    if not metric_columns(value_cols):
        raise ValueError("No K/C/H/alignment metric columns found in input CSV")
    for col in value_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    return df.sort_values(["model", "seed", "epoch"]).reset_index(drop=True), source


def aggregate_model(seed_rows: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each epoch across SEEDS (not across arbitrary CSV rows)."""
    if seed_rows["model"].nunique() != 1:
        raise ValueError("Expected exactly one model in aggregate_model")
    values = [col for col in seed_rows.columns if col not in ("model", "seed", "epoch")]
    if not values:
        raise ValueError("No numeric columns to aggregate")

    grouped = seed_rows.groupby("epoch", sort=True, observed=True)
    stats = grouped[values].agg(["mean", "std", "count"])
    # Flatten MultiIndex using explicit, human-readable names.
    stats.columns = [f"{column}_{'sd' if stat == 'std' else 'n' if stat == 'count' else 'mean'}"
                     for column, stat in stats.columns]
    stats.insert(0, "n_seeds", grouped["seed"].nunique().to_numpy())
    stats.insert(0, "model", seed_rows["model"].iloc[0])
    stats = stats.reset_index()
    stats = stats[["model", "epoch", "n_seeds", *[col for col in stats.columns
                        if col not in ("model", "epoch", "n_seeds")]]]
    return stats


def draw_mean_sd(ax, data: pd.DataFrame, column: str, *, color: str,
                 line_style: str = "-", label: str | None = None,
                 alpha: float = 0.16, limit_01: bool = False) -> bool:
    mean_col, sd_col = f"{column}_mean", f"{column}_sd"
    if mean_col not in data:
        return False
    epochs = data["epoch"].to_numpy(dtype=float)
    means = pd.to_numeric(data[mean_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(means).any():
        return False
    ax.plot(epochs, means, line_style, color=color, linewidth=1.55, label=label)
    if sd_col in data:
        sds = pd.to_numeric(data[sd_col], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(epochs) & np.isfinite(means) & np.isfinite(sds)
        if mask.any():
            lower, upper = means - sds, means + sds
            if limit_01:
                lower, upper = np.clip(lower, 0, 1), np.clip(upper, 0, 1)
            ax.fill_between(epochs, lower, upper, where=mask,
                            interpolate=False, color=color, alpha=alpha, linewidth=0)
    return True


def plot_model(summary: pd.DataFrame, columns: list[str], output_path: Path,
               model: str, n_seeds: int, dpi: int) -> None:
    ncols = 3
    nrows = math.ceil(len(columns) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(17.5, 3.5 * nrows), squeeze=False)
    axes = axes.ravel()

    for ax, column in zip(axes, columns):
        code, title = metric_info(column)
        shown = draw_mean_sd(ax, summary, column, color=BLUE, label=title)
        if not shown:
            ax.text(0.5, 0.5, "No available measurements", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10)
        ax.set_title(title, fontsize=11, pad=9)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel(f"{code} value", fontsize=9, color=BLUE)
        ax.tick_params(axis="y", labelcolor=BLUE, labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(alpha=0.20)

        if "history.testAccuracy_mean" in summary:
            right = ax.twinx()
            shown_accuracy = draw_mean_sd(
                right, summary, "history.testAccuracy", color=ORANGE,
                line_style="--", label="Test accuracy", alpha=0.13, limit_01=True
            )
            if shown_accuracy:
                right.set_ylim(-0.025, 1.025)
                right.set_ylabel("Test accuracy (0–1)", fontsize=9, color=ORANGE)
                right.tick_params(axis="y", labelcolor=ORANGE, labelsize=8)
            else:
                right.remove()

    for ax in axes[len(columns):]:
        ax.set_visible(False)

    fig.suptitle(f"HKC metrics — {model}\nMean ± SD across {n_seeds} seeds",
                 fontsize=15, weight="bold", y=0.998)
    fig.legend(handles=[
        Line2D([0], [0], color=BLUE, linewidth=2, label="Metric mean (left Y-axis)"),
        Patch(facecolor=BLUE, alpha=0.17, label="Metric ±1 SD"),
        Line2D([0], [0], color=ORANGE, linestyle="--", linewidth=2,
               label="Mean test accuracy (right Y-axis)"),
        Patch(facecolor=ORANGE, alpha=0.13, label="Test accuracy ±1 SD"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.002), ncol=4,
               frameon=False, fontsize=10)
    fig.text(0.5, 0.019,
             "SD is the sample standard deviation across seeds (ddof=1); missing values excluded; no interpolation.",
             ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.056, 1, 0.956), h_pad=2.25, w_pad=1.9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def make_early_comparison(all_aggregated: pd.DataFrame, epochs: tuple[int, ...]) -> pd.DataFrame:
    """Compact, checkable data for comparing K3/C1/accuracy in emails/reports."""
    rows = all_aggregated[all_aggregated["epoch"].isin(epochs)].copy()
    wanted = ["model", "epoch", "n_seeds"]
    for name in KEY_COLUMNS:
        wanted.extend(f"{name}_{suffix}" for suffix in ("mean", "sd", "n")
                  if f"{name}_{suffix}" in rows)
    rows = rows[wanted].sort_values(["model", "epoch"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT,
                        help="Repository root (normally inferred from the script's location)")
    parser.add_argument("--input", type=Path, default=None,
                        help="Combined all_models_all_results.csv (optional; auto-detected by default)")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Results folder (default: <repo>/grokking_experiment4)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Only aggregate selected models, e.g. model_002 model_006")
    parser.add_argument("--dpi", type=int, default=110,
                        help="Output PNG resolution (default 110)")
    parser.add_argument("--csv-only", action="store_true",
                        help="Create mean/SD CSVs without generating PNG plots")
    args = parser.parse_args()

    repo_root = args.repo_root.expanduser().resolve()
    output_root = (args.output_root.expanduser().resolve() if args.output_root is not None
                   else repo_root / "grokking_experiment4")
    source_csv = args.input.expanduser().resolve() if args.input is not None else None
    output_root.mkdir(parents=True, exist_ok=True)
    data, source = load_results(source_csv, output_root)

    models = sorted(data["model"].unique())
    if args.models:
        missing = sorted(set(args.models) - set(models))
        if missing:
            raise ValueError(f"Models not present in data: {missing}. Available: {models}")
        models = [name for name in models if name in args.models]

    combined_results = []
    for i, model in enumerate(models, start=1):
        subset = data.loc[data["model"] == model].copy()
        n_seeds = subset["seed"].nunique()
        summary = aggregate_model(subset)
        dest = output_root / model  # sibling of seed_XX directories
        dest.mkdir(parents=True, exist_ok=True)
        csv_path = dest / "mean_sd_all_results.csv"
        summary.to_csv(csv_path, index=False, float_format="%.12g")
        combined_results.append(summary)
        print(f"[{i}/{len(models)}] {model}: {n_seeds} seeds, {len(summary)} epochs -> {csv_path}", flush=True)

        if not args.csv_only:
            columns = metric_columns(subset.columns)
            png_path = dest / "all_metrics_mean_sd.png"
            plot_model(summary, columns, png_path, model, n_seeds, args.dpi)
            print(f"    Saved plot -> {png_path}", flush=True)

    all_aggregated = pd.concat(combined_results, ignore_index=True, sort=False)
    all_path = output_root / "all_models_mean_sd.csv"
    all_aggregated.to_csv(all_path, index=False, float_format="%.12g")
    comparison_path = output_root / "early_comparison_mean_sd.csv"
    make_early_comparison(all_aggregated, KEY_EPOCHS).to_csv(
        comparison_path, index=False, float_format="%.12g"
    )
    print(f"\nSource: {source}")
    print(f"Combined means/SDs: {all_path}")
    print(f"Selected early-epoch comparison: {comparison_path}")
    print("Original per-seed results and HDF5 archives were NOT modified.")


if __name__ == "__main__":
    main()
