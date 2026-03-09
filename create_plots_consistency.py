#!/usr/bin/env python3
"""
Creates a plot showing average consistency metrics across layers for a single experiment configuration.
For each layer, it calculates a 'final average value' for each seed by averaging the last N 
metric entries for that seed. The Matplotlib plot shows the mean (across seeds) of these 
'final average values' for each layer, with a shaded ribbon representing ±1 standard deviation.
The TikZ output is minimalistic, showing only the mean line.

    \\addplot coordinates { … }; (for TikZ)
    \\addlegendentry{<label>}

Edit the USER CONFIG block and run:  python create_plots_consistency.py
"""

from __future__ import annotations

# ───────────────────────────  USER CONFIG  ────────────────────────────
PLOT_NAME = "consistency_softmax" # folder + figure base-name

# Specify the single experiment configuration directory name
TARGET_CONFIG_DIR_NAME = "L3_d5_N20_softmax_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000" # Replace with your actual config dir name

# Configuration for the metrics and plot
NUM_LAYERS = 3 # The total number of layers to check (e.g., if 3, checks L1, L2, L3)
METRIC_PATTERN = "Consistency/L{layer}/Min-Consistency-Diff-Rel" # Metric name pattern
NUM_FINAL_ENTRIES_TO_AVERAGE = 20 # Number of final data points (from each seed's timeseries) to average

PROJECT     = "Dissertation_Experiments"   # sub-folder inside results/
RESULTS_DIR = "results"                    # root where training artefacts live
IMAGE_FMT   = "png"                        # png / pdf / svg
# ───────────────────────────────────────────────────────────────────────
# Optional axis limits for the **saved figure** (TikZ unaffected)
Y_MIN: float | None = None 
Y_MAX: float | None = None
X_MIN: float | None = 0.5 # Adjusted for layer plot
X_MAX: float | None = NUM_LAYERS + 0.5 # Adjusted for layer plot
# ───────────────────────────────────────────────────────────────────────

import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# ═══════════════════════════  helpers  ════════════════════════════════
def load_metric_csvs_per_seed(config_dir: Path, metric: str) -> list[pd.DataFrame]:
    """Return one DataFrame per seed with columns ['Step', metric_value (named as seed name)]."""
    dfs: list[pd.DataFrame] = []
    for seed_dir in sorted(config_dir.glob("seed_*")):
        csv_path = seed_dir / "metrics_timeseries.csv"
        if not csv_path.exists():
            print(f"[SKIP] {csv_path} missing for metric '{metric}' in {seed_dir.name}", file=sys.stderr)
            continue
        try:
            df_full_seed = pd.read_csv(csv_path, dtype={"Step": int})
            df_full_seed["MetricValue"] = pd.to_numeric(df_full_seed["MetricValue"], errors='coerce')
            
            df_metric_for_seed = df_full_seed[df_full_seed["MetricName"] == metric][["Step", "MetricValue"]].copy()
            df_metric_for_seed.rename(columns={"MetricValue": seed_dir.name}, inplace=True)
            
            if df_metric_for_seed.empty or df_metric_for_seed[seed_dir.name].isnull().all():
                continue
            dfs.append(df_metric_for_seed)
        except Exception as e:
            print(f"[ERROR] Failed to process {csv_path} for metric '{metric}' in seed {seed_dir.name}: {e}", file=sys.stderr)
            continue
    return dfs

def tikz_layer_plot_minimal(label: str, df_summary: pd.DataFrame, x_col:str, y_col:str) -> str:
    """
    Return PGFPlots code for one mean curve for layer-wise plots (minimalistic).
    """
    df_summary[y_col] = pd.to_numeric(df_summary[y_col], errors='coerce')

    valid_rows = df_summary[pd.notna(df_summary[y_col])]
    if valid_rows.empty:
        return ""

    def coords_str(series_x, series_y):
        return " ".join(f"({int(x)},{y_val})" for x, y_val in zip(series_x, series_y))

    mean_coords  = coords_str(valid_rows[x_col], valid_rows[y_col])

    if not mean_coords:
        return ""

    return textwrap.dedent(
        f"""\
        % ---- {label}
        \\addplot coordinates {{{mean_coords}}};
        \\addlegendentry{{{label}}}

        """
    )


# ═══════════════════════════  main logic  ═════════════════════════════
def main() -> None:
    base_results = Path(RESULTS_DIR)
    out_dir      = Path("plots") / PLOT_NAME

    if out_dir.exists():
        for p in out_dir.glob("*"):
            p.unlink(missing_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    
    cfg_dir = base_results / PROJECT / TARGET_CONFIG_DIR_NAME
    if not cfg_dir.exists():
        print(f"[FATAL] Target configuration directory {cfg_dir} not found. Exiting.", file=sys.stderr)
        sys.exit(1)
    
    print(f"Processing configuration: {TARGET_CONFIG_DIR_NAME}")

    layer_numbers_for_plot = []
    mean_of_final_seed_averages_for_plot = []
    std_dev_of_final_seed_averages_for_plot = []

    for layer_idx in range(1, NUM_LAYERS + 1):
        current_metric_name = METRIC_PATTERN.format(layer=layer_idx)
        print(f"  Loading metric for L{layer_idx}: {current_metric_name}")
        
        seed_dataframes = load_metric_csvs_per_seed(cfg_dir, current_metric_name)
        
        if not seed_dataframes:
            print(f"  [WARN] No seed data found for metric “{current_metric_name}”. Skipping L{layer_idx}.", file=sys.stderr)
            continue
            
        final_averages_this_layer_across_seeds = []
        for seed_df in seed_dataframes:
            metric_values_this_seed = seed_df[seed_df.columns[-1]].dropna()
            if len(metric_values_this_seed) < NUM_FINAL_ENTRIES_TO_AVERAGE:
                if len(metric_values_this_seed) > 0:
                    entries_to_avg_this_seed = metric_values_this_seed.tail(len(metric_values_this_seed))
                else:
                    continue 
            else:
                entries_to_avg_this_seed = metric_values_this_seed.tail(NUM_FINAL_ENTRIES_TO_AVERAGE)

            if entries_to_avg_this_seed.empty:
                continue
            avg_for_this_seed = entries_to_avg_this_seed.mean()
            if not pd.isna(avg_for_this_seed):
                final_averages_this_layer_across_seeds.append(avg_for_this_seed)

        if not final_averages_this_layer_across_seeds:
            print(f"  [WARN] L{layer_idx}: No valid final averages calculated across any seeds for “{current_metric_name}”. Skipping L{layer_idx}.", file=sys.stderr)
            continue
        
        mean_final_avg = np.mean(final_averages_this_layer_across_seeds)
        std_final_avg = 0.0
        if len(final_averages_this_layer_across_seeds) > 1:
            std_final_avg = np.std(final_averages_this_layer_across_seeds, ddof=1)
        
        if pd.isna(mean_final_avg):
            print(f"  [WARN] L{layer_idx}: Mean of final seed averages is NaN for “{current_metric_name}”. Skipping L{layer_idx}.", file=sys.stderr)
            continue

        layer_numbers_for_plot.append(layer_idx)
        mean_of_final_seed_averages_for_plot.append(mean_final_avg)
        std_dev_of_final_seed_averages_for_plot.append(std_final_avg if not pd.isna(std_final_avg) else 0)

    if not layer_numbers_for_plot: 
        print(
            f"[FATAL] No data processed for any layer in configuration '{TARGET_CONFIG_DIR_NAME}'. "
            f"Metric pattern: {METRIC_PATTERN}. Please check data files and configuration.",
            file=sys.stderr
        )
        sys.exit(1)

    x_plot = np.array(layer_numbers_for_plot)
    y_plot = np.array(mean_of_final_seed_averages_for_plot)
    y_err = np.array(std_dev_of_final_seed_averages_for_plot)

    plot_label = f"Mean of final {NUM_FINAL_ENTRIES_TO_AVERAGE} step avgs (across seeds)"
    plt.plot(x_plot, y_plot, marker='o', linestyle='-', label=plot_label) 
    plt.fill_between(x_plot, y_plot - y_err, y_plot + y_err, alpha=0.20) 
    
    plt.xlabel("Layer")
    plt.ylabel(f"Avg. Relative Consistency Diff (Final {NUM_FINAL_ENTRIES_TO_AVERAGE} Steps per Seed)")
    plt.title(f"Layer-wise Consistency ({TARGET_CONFIG_DIR_NAME})")
    plt.xticks(range(1, NUM_LAYERS + 1)) 
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    if Y_MIN is not None or Y_MAX is not None:
        plt.ylim(bottom=Y_MIN, top=Y_MAX)
    
    if layer_numbers_for_plot:
        effective_X_MIN = min(layer_numbers_for_plot) - 0.5 if X_MIN is None else X_MIN
        effective_X_MAX = max(layer_numbers_for_plot) + 0.5 if X_MAX is None else X_MAX
        plt.xlim(left=effective_X_MIN, right=effective_X_MAX)

    img_out = out_dir / f"{PLOT_NAME}.{IMAGE_FMT}"
    plt.savefig(img_out, bbox_inches="tight", dpi=300)
    print(f"Wrote plot to {img_out}")

    summary_df = pd.DataFrame({
        "Layer": layer_numbers_for_plot,
        f"MeanOfFinalSeedAverages_RelConsDiff_Last{NUM_FINAL_ENTRIES_TO_AVERAGE}": mean_of_final_seed_averages_for_plot,
        f"StdDevOfFinalSeedAverages_RelConsDiff_Last{NUM_FINAL_ENTRIES_TO_AVERAGE}": std_dev_of_final_seed_averages_for_plot
    })
    csv_out = out_dir / f"{PLOT_NAME}_summary.csv"
    summary_df.to_csv(csv_out, index=False)
    print(f"Wrote summary data to {csv_out}")

    if not summary_df.empty:
        y_col_name = f"MeanOfFinalSeedAverages_RelConsDiff_Last{NUM_FINAL_ENTRIES_TO_AVERAGE}"
        # err_col_name is not used by tikz_layer_plot_minimal
        tikz_str = tikz_layer_plot_minimal(
            plot_label.replace(" (across seeds)", ""), 
            summary_df, 
            "Layer", 
            y_col_name
        )
        if tikz_str:
            tikz_out = out_dir / f"{PLOT_NAME}.tikz"
            with open(tikz_out, "w", encoding="utf-8") as f:
                f.write("% Minimal PGFPlots snippet for layer-wise plot (mean line only).\n% Plotting Layer vs. Average Relative Consistency Difference (Mean of seed's final averages)\n\n")
                f.write(tikz_str)
            print(f"Wrote TikZ snippet to {tikz_out}")
        else:
            print("[INFO] TikZ snippet not generated as there was no valid data for plotting after processing.")
    else:
        print("[INFO] Summary DataFrame is empty, TikZ snippet not generated.")

if __name__ == "__main__":
    main()
