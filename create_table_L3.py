#!/usr/bin/env python3
"""
Generates a LaTeX table summarizing L0 metrics from specified experiment configurations.
For each configuration and metric, it averages the last N entries across all seeds.
It also calculates an overall average for a special metric across all configurations.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# ───────────────────────────  USER CONFIG  ────────────────────────────
EXPERIMENT_CONFIGS: dict[str, str] = {
    r"Linear": "L3_d5_N20_alu_a1_b1_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
    r"ReLU": "L3_d5_N20_alu_a0_b1_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
    r"$(\alpha,\beta)=(0.1,1)$": "L3_d5_N20_alu_a0.1_b1_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
    r"$(\alpha,\beta)=(3,1)$": "L3_d5_N20_alu_a3_b1_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
    r"$(\alpha,\beta)=(-3,1)$": "L3_d5_N20_alu_a-3_b1_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
    r"$(\alpha,\beta)=(-1,-1)$": "L3_d5_N20_alu_a-1_b-1_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
    r"$(\alpha,\beta)=(-0.9,1)$": "L3_d5_N20_alu_a-0.9_b1_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
    r"$(\alpha,\beta)=(-0.99,1)$": "L3_d5_N20_alu_a-0.99_b1_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
    r"softmax": "L3_d5_N20_softmax_iso_steps50000_Btrain2048_lr0.001_interval125_Bval10000",
}

METRICS_FOR_TABLE_COLUMNS: list[str] = [
    "Performance/L3/In-Context-Loss-TF",
    "LqueryGreedyLayerwise/L3/In-Context-Loss",
    "LqueryGreedyLayerwise/L3/RMSE-Pred-Diff-vs-TF",
    "LqueryGreedyLayerwise/L3/Cosine-Sensitivity-vs-TF"
]

SPECIAL_METRIC_FOR_OVERALL_AVG: str = "StdGDOverall/L3/In-Context-Loss"

NUM_FINAL_ENTRIES_TO_AVERAGE = 20
PROJECT_NAME = "Dissertation_Experiments"
RESULTS_BASE_DIR = "results"
DECIMAL_PLACES = 4

# ───────────────────────────────────────────────────────────────────────

def collect_final_entries_per_seed(config_dir_path: Path, metric_name: str, num_final_entries: int) -> list[float]:
    """
    For the given config directory and metric name,
    collects the last N values for the metric from each seed's CSV,
    pools them all, and returns the list.
    """
    all_values = []
    if not config_dir_path.exists() or not config_dir_path.is_dir():
        print(f"[WARN] Config dir not found: {config_dir_path}", file=sys.stderr)
        return []

    for seed_dir in sorted(config_dir_path.glob("seed_*")):
        csv_path = seed_dir / "metrics_timeseries.csv"
        if not csv_path.exists():
            print(f"[SKIP] CSV missing: {csv_path}", file=sys.stderr)
            continue

        try:
            df = pd.read_csv(csv_path)
            vals = df[df["MetricName"] == metric_name]["MetricValue"].dropna().tolist()
            last_vals = vals[-num_final_entries:] if len(vals) >= num_final_entries else vals
            all_values.extend(last_vals)
        except Exception as e:
            print(f"[ERROR] Reading {csv_path}: {e}", file=sys.stderr)
            continue

    return all_values

def generate_latex_table(table_data_list: list[dict], column_metrics: list[str], decimal_places: int) -> str:
    if not table_data_list:
        return "% No data to generate table."

    num_metric_cols = len(column_metrics)
    col_format = "l" + "r" * num_metric_cols 

    header_labels = []
    for m in column_metrics:
        parts = m.split('/')
        label = parts[-1] 
        if "-vs-" in label: 
            label = label.replace("-vs-", " vs ")
        if "In-Context-Loss-TF" == label: 
            label = "ICL TF (L0)" 
        elif "In-Context-Loss" == label: 
            label = "ICL Lquery (L0)"
        elif "RMSE-Pred-Diff-vs-TF" == label:
            label = "RMSE Lquery vs TF (L0)"
        header_labels.append(label)
        
    header = " & ".join(["Configuration"] + header_labels) + " \\\\"

    rows_str = ""
    for i, row_dict in enumerate(table_data_list):
        row_values = [row_dict.get("label", "N/A")]
        for metric_key in column_metrics:
            val = row_dict.get(metric_key)
            if val is not None and not np.isnan(val):
                row_values.append(f"{val:.{decimal_places}f}")
            else:
                row_values.append("---") 
        rows_str += " & ".join(row_values)
        if i < len(table_data_list) - 1:
            rows_str += " \\\\ \\midrule\n"
        else:
            rows_str += " \\\\ \\bottomrule\n"
            
    if not table_data_list:
        rows_str = "\\multicolumn{{{0}}}{{c}}{{No data available}} \\\\ \\bottomrule\n".format(1 + num_metric_cols)

    caption = f"Summary of L0 Performance Metrics. Values are averaged over the last {NUM_FINAL_ENTRIES_TO_AVERAGE} entries from all seeds for each configuration."

    table_str = f"""\\
\\begin{{table}}[htbp!]
    \\centering
    \\caption{{{caption}}}
    \\label{{tab:l0_performance_summary}}
    \\begin{{tabular}}{{{col_format}}}
        \\toprule
        {header}
        \\midrule
        {rows_str}
    \\end{{tabular}}
\\end{{table}}
"""
    return table_str

def main() -> None:
    base_results_path = Path(RESULTS_BASE_DIR) / PROJECT_NAME
    processed_table_data = []
    all_config_means_for_special_metric: list[float] = []

    print("Starting data processing for LaTeX table...\n")

    for descriptive_label, config_dir_name in EXPERIMENT_CONFIGS.items():
        print(f"Processing config: {descriptive_label} ({config_dir_name})")
        config_path = base_results_path / config_dir_name
        
        current_row_metrics = {"label": descriptive_label}

        for metric_key in METRICS_FOR_TABLE_COLUMNS:
            all_entries = collect_final_entries_per_seed(config_path, metric_key, NUM_FINAL_ENTRIES_TO_AVERAGE)
            if all_entries:
                avg_metric_value = np.mean(all_entries)
                current_row_metrics[metric_key] = avg_metric_value
                print(f"  Metric {metric_key.split('/')[-1]}: {avg_metric_value:.{DECIMAL_PLACES}f} (from {len(all_entries)} total entries)")
            else:
                current_row_metrics[metric_key] = np.nan 
                print(f"  Metric {metric_key.split('/')[-1]}: No data found")

        all_entries_special = collect_final_entries_per_seed(config_path, SPECIAL_METRIC_FOR_OVERALL_AVG, NUM_FINAL_ENTRIES_TO_AVERAGE)
        if all_entries_special:
            avg_special_metric_for_config = np.mean(all_entries_special)
            all_config_means_for_special_metric.append(avg_special_metric_for_config)
            print(f"  Metric {SPECIAL_METRIC_FOR_OVERALL_AVG.split('/')[-1]} (for this config): {avg_special_metric_for_config:.{DECIMAL_PLACES}f}")
        else:
            print(f"  Metric {SPECIAL_METRIC_FOR_OVERALL_AVG.split('/')[-1]}: No data found for this config")
        
        processed_table_data.append(current_row_metrics)
        print("---")

    overall_avg_of_special_metric_str = "N/A"
    if all_config_means_for_special_metric:
        final_overall_avg = np.mean(all_config_means_for_special_metric)
        overall_avg_of_special_metric_str = f"{final_overall_avg:.{DECIMAL_PLACES}f}"
    
    print("\nData processing complete.")
    print("="*40)
    print("LaTeX Table Output:")
    print("="*40)
    
    latex_table = generate_latex_table(processed_table_data, METRICS_FOR_TABLE_COLUMNS, DECIMAL_PLACES)
    print(latex_table)
    
    print("="*40)
    print("% Note for LaTeX document (or include in caption/text):")
    print(f"% The overall average for '{SPECIAL_METRIC_FOR_OVERALL_AVG}' across all listed configurations is: {overall_avg_of_special_metric_str}.")
    print("="*40)

if __name__ == "__main__":
    main()
