"""
Utility functions for Weights & Biases (wandb) integration.
"""

import wandb
import csv
from pathlib import Path
import numpy as np # For isinstance check
import torch # For isinstance check

def init_wandb_run(initialized_config, job_type="train"):
    """
    Ensures the active wandb run (expected to be initialized by wandb.agent or a preceding wandb.init())
    has a descriptive name based on the initialized_config.
    Provides a fallback to initialize a run if no active run exists (highly unexpected in sweep context).

    Args:
        initialized_config: The fully initialized wandb.config object from an active run.
        job_type (str): Type of the job, e.g., 'train', 'eval'.

    Returns:
        wandb.run object
    """
    current_run = wandb.run

    if current_run is None:
        print("CRITICAL WARNING: init_wandb_run called but wandb.run is None. Attempting fallback init.")
        config_dict_fb = dict(initialized_config) if hasattr(initialized_config, 'keys') else initialized_config
        if not isinstance(config_dict_fb, dict):
             print("CRITICAL ERROR: Fallback init failed, config_dict_fb is not a dict for init.")
             config_dict_fb = {}

        project_name_fb = config_dict_fb.get('wandb_project_name', "Default_Project_Fallback")
        
        temp_fallback_name_parts = []
        if hasattr(initialized_config, 'activation_choice'): temp_fallback_name_parts.append(initialized_config.activation_choice)
        if hasattr(initialized_config, 'seed'): temp_fallback_name_parts.append(f"seed{initialized_config.seed}")
        temp_fallback_name = "_".join(temp_fallback_name_parts) if temp_fallback_name_parts else f"fb-run-{wandb.util.generate_id()}"

        current_run = wandb.init(
            project=project_name_fb,
            config=config_dict_fb,
            name=temp_fallback_name,
            job_type=job_type
        )
        if current_run:
            print(f"Fallback wandb.init() succeeded. Run ID: {current_run.id}")
            initialized_config = current_run.config 
        else:
            print("CRITICAL ERROR: Fallback wandb.init() failed to create a run.")
            return None 

    desired_run_name_parts = []
    
    if hasattr(initialized_config, 'activation_choice'):
        act_str = initialized_config.activation_choice
        desired_run_name_parts.append(act_str)
        if act_str.lower() == "alu":
            if hasattr(initialized_config, 'alu_alpha'):
                desired_run_name_parts.append(f"a{initialized_config.alu_alpha}")
            if hasattr(initialized_config, 'alu_beta'):
                desired_run_name_parts.append(f"b{initialized_config.alu_beta}")
    else:
        desired_run_name_parts.append("no_act_config")

    if hasattr(initialized_config, 'num_layers'): 
        desired_run_name_parts.append(f"L{initialized_config.num_layers}")
    if hasattr(initialized_config, 'N_tokens'):
        desired_run_name_parts.append(f"N{initialized_config.N_tokens}")
    if hasattr(initialized_config, 'd_features'):
        desired_run_name_parts.append(f"d{initialized_config.d_features}")
    
    if hasattr(initialized_config, 'noise_variance') and initialized_config.noise_variance > 0:
        desired_run_name_parts.append(f"noise{initialized_config.noise_variance:.2f}")
    if hasattr(initialized_config, 'eigenvalues_list_config') and initialized_config.eigenvalues_list_config is not None:
        if isinstance(initialized_config.eigenvalues_list_config, list) and not all(v == 1.0 for v in initialized_config.eigenvalues_list_config):
             desired_run_name_parts.append("noniso")
    if hasattr(initialized_config, 'seed'):
        desired_run_name_parts.append(f"seed{initialized_config.seed}")
    
    desired_run_name = "_".join(desired_run_name_parts) if desired_run_name_parts else f"run-{current_run.id}"

    if current_run.name != desired_run_name:
        current_run.name = desired_run_name
    
    return current_run

def log_wandb_metrics(metrics_dict, step, prefix=None):
    """
    Logs a dictionary of metrics to wandb, prepending a prefix to keys.

    Args:
        metrics_dict (dict): Dictionary of metrics to log.
        step (int): The current global step (e.g., training iteration).
        prefix (str, optional): A prefix to add to all metric keys for namespacing.
                                Example: prefix="Val/Layer1" results in "Val/Layer1/MetricName".
                                If None or empty, keys are used as is.
    """
    if wandb.run is None:
        print("Warning: wandb run not initialized. Cannot log metrics.")
        return

    if prefix and prefix.strip(): # If prefix is not None and not empty/whitespace
        metrics_to_log = {f"{prefix}/{key}": value for key, value in metrics_dict.items()}
    else: # Log keys as they are
        metrics_to_log = metrics_dict
    
    wandb.log(metrics_to_log, step=step)

def finish_wandb_run():
    """
    Finishes the current wandb run, if one is active.
    """
    if wandb.run is not None:
        wandb.finish()

def append_metrics_to_csv(csv_filepath, metrics_dict, current_step):
    """
    Appends a dictionary of metrics for a given step to a CSV file.
    If the file doesn't exist, it creates it and writes a header row.

    Args:
        csv_filepath (str or Path): Full path to the CSV file.
        metrics_dict (dict): Dictionary of metrics to log.
        current_step (int): The current global training step.
    """
    # Ensure path is a Path object for easier handling
    csv_p = Path(csv_filepath)
    file_exists = csv_p.is_file()
    
    # Prepare header dynamically from keys if file is new, ensure "Step" is first
    # Or, use a fixed set of expected headers if that's more robust.
    # For dynamic, ensure consistent order or sort keys for header.
    # Here, we write one row per metric, so header is simpler.

    try:
        with open(csv_p, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists or csv_p.stat().st_size == 0: # Check size for truly empty file
                writer.writerow(["Step", "MetricName", "MetricValue"]) # Write header if new file or empty
            
            for metric_name, metric_value in metrics_dict.items():
                value_to_write = metric_value
                if isinstance(metric_value, torch.Tensor):
                    value_to_write = metric_value.item() if metric_value.numel() == 1 else str(metric_value.detach().cpu().tolist()) # Ensure on CPU and detached
                elif isinstance(metric_value, np.ndarray):
                    value_to_write = str(metric_value.tolist()) if metric_value.size > 1 else str(metric_value.item())
                elif isinstance(metric_value, list):
                    value_to_write = str(metric_value)
                # Add other type conversions if necessary (e.g., for specific objects)
                
                writer.writerow([current_step, metric_name, value_to_write])
    except Exception as e:
        print(f"Error writing to CSV {csv_filepath}: {e}") 