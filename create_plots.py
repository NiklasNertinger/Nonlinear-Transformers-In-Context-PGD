from __future__ import annotations
# ───────────────────────────  USER CONFIG  ────────────────────────────
PLOT_NAME   = "depth_sweep"                # folder + figure base-name
METRIC      = "Minimiser/L1/P-Sparse-Error"             # exactly as in metrics_timeseries.csv
CONFIGS     = [                            # experiment-config directories
    "L1_d5_N20_alu_a-0.9_b1_iso_steps5000_Btrain2048_lr0.001_interval10_Bval10000",
    "L1_d5_N20_alu_a-0.9_b1_iso_steps5000_Btrain2048_lr0.001_interval10_Bval10000"
]
PROJECT     = "Dissertation_Experiments"                 # sub-folder inside results/
RESULTS_DIR = "results"                    # root where training artefacts live
IMAGE_FMT   = "png"                        # png / pdf / svg
# ───────────────────────────────────────────────────────────────────────

# optional fixed y-axis limits for the saved FIGURE (TikZ unaffected)
Y_MIN: float | None = None
Y_MAX: float | None = 3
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
        csv = seed_dir / "metrics_timeseries.csv"
        if not csv.exists():
            print(f"[SKIP] {csv} missing", file=sys.stderr)
            continue
        df = pd.read_csv(csv, dtype={"Step": int})
        df = df[df["MetricName"] == metric][["Step", "MetricValue"]].copy()
        if df.empty:
            print(f"[SKIP] {csv} contains no rows for metric “{metric}”", file=sys.stderr)
            continue
        df.rename(columns={"MetricValue": seed_dir.name}, inplace=True)
        dfs.append(df)
    return dfs


def aggregate_over_seeds(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Outer-join on Step, then compute μ & σ (sample std)."""
    if not dfs:
        raise ValueError("No usable seed CSVs found")
    joined = reduce(lambda l, r: pd.merge(l, r, on="Step", how="outer"), dfs)
    joined.sort_values("Step", inplace=True)
    seed_cols = [c for c in joined.columns if c != "Step"]
    joined["mean"] = joined[seed_cols].mean(axis=1, skipna=True)
    joined["std"] = joined[seed_cols].std(axis=1, skipna=True)
    return joined[["Step", "mean", "std"]]


def tikz_block(name: str, df: pd.DataFrame) -> str:
    """Return minimal PGFPlots code for one mean curve."""
    coords = "\n".join(f"  ({int(s)}, {v})" for s, v in zip(df["Step"], df["mean"]))
    return textwrap.dedent(
        f"""\
        % -- data from {name}.csv
        \\addplot coordinates {{
{coords}
        }};
        \\addlegendentry{{{name}}}

        """
    )


# ═══════════════════════════  main logic  ═════════════════════════════
def main() -> None:
    base_results = Path(RESULTS_DIR)
    out_dir = Path("plots") / PLOT_NAME

    # 0) ensure empty folder
    if out_dir.exists():
        for p in out_dir.glob("*"):
            p.unlink(missing_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plotted_anything = False
    tikz_fragments: list[str] = []

    for cfg in CONFIGS:
        cfg_dir = base_results / PROJECT / cfg
        if not cfg_dir.exists():
            print(f"[WARN] config dir {cfg_dir} not found – skipping", file=sys.stderr)
            continue

        seed_dfs = load_metric_csvs(cfg_dir, METRIC)
        if not seed_dfs:
            continue
        agg = aggregate_over_seeds(seed_dfs)

        # 1) per-config CSV
        csv_out = out_dir / f"{cfg}.csv"
        agg.to_csv(csv_out, index=False)
        print("Wrote", csv_out)

        # 2) matplotlib (mean ± σ)
        plt.plot(agg["Step"], agg["mean"], label=cfg)
        plt.fill_between(
            agg["Step"],
            agg["mean"] - agg["std"],
            agg["mean"] + agg["std"],
            alpha=0.20,
        )
        plotted_anything = True

        # 3) bare TikZ snippet
        tikz_fragments.append(tikz_block(cfg, agg))

    if not plotted_anything:
        raise RuntimeError(
            "No data found for *any* configuration – "
            "check RESULTS_DIR, PROJECT, CONFIGS, and METRIC."
        )

    plt.xlabel("Step")
    plt.ylabel(METRIC)
    plt.title(PLOT_NAME)
    plt.legend()

    if Y_MIN is not None or Y_MAX is not None:
        plt.ylim(bottom=Y_MIN, top=Y_MAX)

    img_out = out_dir / f"{PLOT_NAME}.{IMAGE_FMT}"
    plt.savefig(img_out, bbox_inches="tight", dpi=300)
    print("Wrote", img_out)

    # 4) write TikZ file (no axis wrapper, as requested)
    tikz_out = out_dir / f"{PLOT_NAME}.tikz"
    with open(tikz_out, "w", encoding="utf-8") as f:
        f.write("% Minimal PGFPlots snippet; wrap in your own axis.\n\n")
        f.writelines(tikz_fragments)
    print("Wrote", tikz_out)


if __name__ == "__main__":
    main()