#!/usr/bin/env python3
"""
Create per-metric CSVs, a PNG/PDF/SVG plot, and a minimal PGFPlots (.tikz)
snippet for a single experiment configuration, plotting specified metrics.

    \\addplot coordinates { … }
    \\addlegendentry{<label>}

Edit the USER CONFIG block and run:  python create_plots_L1-cos.py
"""

from __future__ import annotations

# ───────────────────────────  USER CONFIG  ────────────────────────────
PLOT_NAME = "1L_cosine_softmax" # folder + figure base-name

# Specify the single experiment configuration directory name
TARGET_CONFIG_DIR_NAME = "L1_d5_N20_softmax_iso_steps5000_Btrain2048_lr0.001_interval10_Bval10000" # Replace with your actual config dir name

# Specify the metrics to plot from the above configuration and their legend labels
METRICS_TO_PLOT: dict[str, str] = {
    "LqueryGreedyLayerwise/L1/Cosine-Sensitivity-vs-TF": r"LqueryOptimal vs TF (L1)",
    "StdGDOverall/L1/Cosine-Sensitivity-vs-TF": r"StdGDOverall vs TF (L1)",
}

PROJECT     = "Dissertation_Experiments"   # sub-folder inside results/
RESULTS_DIR = "results"                    # root where training artefacts live
IMAGE_FMT   = "png"                        # png / pdf / svg
# ───────────────────────────────────────────────────────────────────────
# Optional axis limits for the **saved figure** (TikZ unaffected)
Y_MIN: float | None = 0.0
Y_MAX: float | None = 1.0
X_MIN: float | None = 0
X_MAX: float | None = None # Set to a value like 5000 if desired
# ───────────────────────────────────────────────────────────────────────

import sys
import textwrap
from functools import reduce
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# ═══════════════════════════  helpers  ════════════════════════════════
def load_metric_csvs(config_dir: Path, metric: str) -> list[pd.DataFrame]:
    """Return one DataFrame per seed with columns ['Step', metric_value]."""
    dfs: list[pd.DataFrame] = []
    for seed_dir in sorted(config_dir.glob("seed_*")):
        csv_path = seed_dir / "metrics_timeseries.csv"
        if not csv_path.exists():
            print(f"[SKIP] {csv_path} missing for metric '{metric}'", file=sys.stderr)
            continue
        try:
            df = pd.read_csv(csv_path, dtype={"Step": int})
            df = df[df["MetricName"] == metric][["Step", "MetricValue"]].copy()
            if df.empty:
                # print(f"[INFO] {csv_path} contains no rows for metric "\"{metric}\"", file=sys.stderr) # Too verbose
                continue
            df.rename(columns={"MetricValue": seed_dir.name}, inplace=True)
            dfs.append(df)
        except Exception as e:
            print(f"[ERROR] Failed to process {csv_path} for metric '{metric}': {e}", file=sys.stderr)
            continue
    return dfs


def aggregate_over_seeds(dfs: list[pd.DataFrame], metric_name_for_error: str) -> pd.DataFrame:
    """Outer-join on Step, then compute μ & σ (sample std)."""
    if not dfs:
        # This is now handled by checking plotted_anything, specific error message there
        # print(f"[WARN] No usable seed CSVs found for metric '{metric_name_for_error}'", file=sys.stderr)
        return pd.DataFrame(columns=["Step", "mean", "std"]) # Return empty df
    joined = reduce(lambda l, r: pd.merge(l, r, on="Step", how="outer"), dfs)
    joined.sort_values("Step", inplace=True)
    seed_cols = [c for c in joined.columns if c != "Step"]
    joined["mean"] = joined[seed_cols].mean(axis=1, skipna=True)
    joined["std"]  = joined[seed_cols].std(axis=1, skipna=True)
    return joined[["Step", "mean", "std"]]


def tikz_block(label: str, df: pd.DataFrame) -> str:
    """Return minimal PGFPlots code for one mean curve."""
    coords = "\n".join(f"  ({int(s)}, {v})" for s, v in zip(df["Step"], df["mean"]) if pd.notna(v))
    return textwrap.dedent(
        f"""\
        \\addplot coordinates {{
{coords}
        }};
        \\addlegendentry{{{label}}}

        """
    )


# ═══════════════════════════  main logic  ═════════════════════════════
def main() -> None:
    base_results = Path(RESULTS_DIR)
    out_dir      = Path("plots") / PLOT_NAME

    # 0) ensure empty folder
    if out_dir.exists():
        for p in out_dir.glob("*"):
            p.unlink(missing_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plotted_anything_overall = False
    tikz_fragments: list[str] = []

    cfg_dir = base_results / PROJECT / TARGET_CONFIG_DIR_NAME
    if not cfg_dir.exists():
        print(f"[FATAL] Target configuration directory {cfg_dir} not found. Exiting.", file=sys.stderr)
        sys.exit(1)
    
    print(f"Processing configuration: {TARGET_CONFIG_DIR_NAME}")

    for metric_name, legend_label in METRICS_TO_PLOT.items():
        print(f"  Loading metric: {metric_name}")
        seed_dfs = load_metric_csvs(cfg_dir, metric_name)
        
        if not seed_dfs:
            print(f"  [WARN] No data found for metric \"{metric_name}\" in {cfg_dir}. Skipping this metric.", file=sys.stderr)
            continue
            
        agg = aggregate_over_seeds(seed_dfs, metric_name)
        if agg.empty or agg['mean'].isnull().all():
            print(f"  [WARN] Aggregated data is empty or all NaN for metric \"{metric_name}\". Skipping this metric.", file=sys.stderr)
            continue

        # 1) per-metric CSV
        sanitized_metric_name = metric_name.replace("/", "_").replace("-", "_")
        csv_out = out_dir / f"{TARGET_CONFIG_DIR_NAME}_{sanitized_metric_name}.csv"
        agg.to_csv(csv_out, index=False)
        print(f"  Wrote aggregated data to {csv_out}")

        # 2) matplotlib (mean ± σ)
        plt.plot(agg["Step"], agg["mean"], label=legend_label)
        plt.fill_between(
            agg["Step"],
            agg["mean"] - agg["std"],
            agg["mean"] + agg["std"],
            alpha=0.20,
        )
        plotted_anything_overall = True # Mark that at least one metric was successfully plotted

        # 3) TikZ snippet
        tikz_fragments.append(tikz_block(legend_label, agg))

    if not plotted_anything_overall:
        print(
            f"[FATAL] No data found for *any* of the specified metrics in configuration '{TARGET_CONFIG_DIR_NAME}'. "
            f"Checked metrics: {', '.join(METRICS_TO_PLOT.keys())}. "
            "Please check RESULTS_DIR, PROJECT, TARGET_CONFIG_DIR_NAME, and METRICS_TO_PLOT.",
            file=sys.stderr
        )
        sys.exit(1) # Exit if no data was plotted at all

    plt.xlabel("Step")
    plt.ylabel("Cosine Similarity") # Updated Y-axis label
    plt.title(f"{PLOT_NAME} for {TARGET_CONFIG_DIR_NAME}") # Updated title
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)


    if Y_MIN is not None or Y_MAX is not None:
        plt.ylim(bottom=Y_MIN, top=Y_MAX)
    if X_MAX is not None:
        current_xlim = plt.xlim()
        plt.xlim(left=current_xlim[0] if X_MIN is None else X_MIN, 
                 right=X_MAX)
    elif X_MIN is not None:
        current_xlim = plt.xlim()
        plt.xlim(left=X_MIN, right=current_xlim[1])


    img_out = out_dir / f"{PLOT_NAME}.{IMAGE_FMT}"
    plt.savefig(img_out, bbox_inches="tight", dpi=300)
    print(f"Wrote plot to {img_out}")

    # 4) write TikZ file (no axis wrapper)
    if tikz_fragments:
        tikz_out = out_dir / f"{PLOT_NAME}.tikz"
        with open(tikz_out, "w", encoding="utf-8") as f:
            f.write("% Minimal PGFPlots snippet; wrap in your own axis.\n\n")
            f.writelines(tikz_fragments)
        print(f"Wrote TikZ snippet to {tikz_out}")
    else:
        print("[INFO] No TikZ fragments generated as no metrics were plotted successfully.")


if __name__ == "__main__":
    main()
