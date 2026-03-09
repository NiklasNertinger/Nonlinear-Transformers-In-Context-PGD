"""
Main experiment driver script to be used with Weights & Biases sweeps.
"""

import os
import sys
import yaml
import random
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path
import wandb

from wandb_utils import init_wandb_run, log_wandb_metrics, finish_wandb_run
from transformer import Transformer
from training import train_transformer_model
# Assuming construct_sigma_and_inverse and setup_data_generator remain in experiments.py for now
from experiments import construct_sigma_and_inverse, setup_data_generator 

def set_seed(seed_value):
    """Set seed for reproducibility."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)

def setup_experiment_folder_and_skip(config):
    """
    Constructs a config-specific and seed-specific folder.
    Checks if the seed-specific run can be skipped.
    Creates directories if not skipped.
    Returns the path to the seed-specific folder and a skipped boolean.
    """
    # Build config_specific_exp_folder name (without seed)
    config_run_name_parts = []
    if hasattr(config, 'num_layers'):
        config_run_name_parts.append(f"L{config.num_layers}")
    if hasattr(config, 'd_features'):
        config_run_name_parts.append(f"d{config.d_features}")
    if hasattr(config, 'N_tokens'):
        config_run_name_parts.append(f"N{config.N_tokens}")
    
    act_str = "default_act"
    if hasattr(config, 'activation_choice'):
        act_str = config.activation_choice
        if act_str == "alu" and hasattr(config, 'alu_alpha') and hasattr(config, 'alu_beta'):
            act_str = f"alu_a{config.alu_alpha}_b{config.alu_beta}"
    config_run_name_parts.append(act_str)

    if hasattr(config, 'noise_variance') and config.noise_variance > 0:
        config_run_name_parts.append(f"noise{config.noise_variance:.2f}")
    
    eig_conf_str = "iso"
    if hasattr(config, 'eigenvalues_list_config') and config.eigenvalues_list_config is not None:
        if isinstance(config.eigenvalues_list_config, list):
            if not all(v == 1.0 for v in config.eigenvalues_list_config) or \
               (hasattr(config, 'd_features') and len(config.eigenvalues_list_config) != config.d_features):
                eig_conf_str = f"noniso_custom"
    config_run_name_parts.append(eig_conf_str)

    if hasattr(config, 'num_steps'):
        config_run_name_parts.append(f"steps{config.num_steps}")
    if hasattr(config, 'batch_size_train'):
        config_run_name_parts.append(f"Btrain{config.batch_size_train}")
    if hasattr(config, 'learning_rate'):
        config_run_name_parts.append(f"lr{config.learning_rate}")
    if hasattr(config, 'metric_interval'):
        config_run_name_parts.append(f"interval{config.metric_interval}")
    # gd_eta_source was removed, skip adding it to folder name
    if hasattr(config, 'batch_size_val'):
        config_run_name_parts.append(f"Bval{config.batch_size_val}")
    
    config_specific_base_name = "_".join(config_run_name_parts)
    project_name_for_path = config.wandb_project_name if hasattr(config, 'wandb_project_name') else "Default_Project"
    config_specific_exp_folder = Path("results") / project_name_for_path / config_specific_base_name

    seed_specific_folder = config_specific_exp_folder / f"seed_{config.seed}"
    completion_marker_path = seed_specific_folder / ".completed"

    if not config.force_rerun and completion_marker_path.exists():
        print(f"Skipping completed run (seed {config.seed}): {seed_specific_folder}")
        return str(seed_specific_folder), True 
    else:
        config_specific_exp_folder.mkdir(parents=True, exist_ok=True)
        seed_specific_folder.mkdir(parents=True, exist_ok=True)    
        print(f"Running experiment (seed {config.seed}) in: {seed_specific_folder}")
        return str(seed_specific_folder), False

def main_training_function():
    """
    Main function called by wandb.agent for each run in a sweep.
    """
    # Agent initializes the run, let's ensure we get the correct objects
    run = wandb.init() # This will either use the agent's init or start a new one if run directly.
    config = run.config  # Use the config from the initialized run.
    current_wandb_run = init_wandb_run(config)

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_specific_folder_path_str, skipped = setup_experiment_folder_and_skip(config)

    if skipped:
        if run: 
             finish_wandb_run() 
        return

    # Determine the config_specific_exp_folder (parent of seed_specific_folder_path_str)
    config_specific_exp_folder_path = str(Path(seed_specific_folder_path_str).parent)

    # Data Setup
    Sigma = None
    Sigma_inv = None
    actual_eigenvalues = [1.0] * config.d_features # Default to isotropic

    if config.eigenvalues_list_config is not None:
        if isinstance(config.eigenvalues_list_config, list):
            if len(config.eigenvalues_list_config) == config.d_features:
                actual_eigenvalues = config.eigenvalues_list_config
                if not all(v == 1.0 for v in actual_eigenvalues):
                    Sigma, Sigma_inv, _ = construct_sigma_and_inverse(
                        d=config.d_features, 
                        eigenvalues_list=actual_eigenvalues, 
                        device=device, 
                        diagonal_covariance=config.diagonal_covariance
                    )
            else:
                print(f"Warning: eigenvalues_list_config length mismatch. Expected {config.d_features}, got {len(config.eigenvalues_list_config)}. Using isotropic.")
                actual_eigenvalues = [1.0] * config.d_features
        
    # Update the run's config with actual_eigenvalues (it's already initialized)
    config.update({'actual_eigenvalues': actual_eigenvalues, 'using_sigma': Sigma is not None}, allow_val_change=True)

    data_gen = setup_data_generator(
        B=config.batch_size_train,
        N=config.N_tokens,
        d=config.d_features,
        Sigma=Sigma,
        noise_variance=config.noise_variance,
        device=device
    )

    # Model & Optimizer Setup
    model = Transformer(
        n_layer=config.num_layers,
        d=config.d_features,
        var=config.param_init_var,
        activation=config.activation_choice,
        alu_alpha=config.alu_alpha,
        alu_beta=config.alu_beta
    ).to(device)

    if config.optimizer_type.lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    elif config.optimizer_type.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=config.learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer_type: {config.optimizer_type}")

    # Train the model
    train_transformer_model(
        model=model,
        optimizer=optimizer,
        num_steps=config.num_steps,
        data_generator=data_gen,
        metric_interval=config.metric_interval,
        device=device,
        batch_size_val=config.batch_size_val,
        N_tokens=config.N_tokens,
        d_features=config.d_features,
        training_batch_size=config.batch_size_train,
        experiment_folder="results", # Top-level, base_folder will be more specific
        seed=config.seed,
        preconditioning_matrix=Sigma_inv,
        base_folder=config_specific_exp_folder_path, # Pass the config-specific folder path
        covariance_matrix=Sigma,
        noise_variance=config.noise_variance,
        line_search_min=config.line_search_min,
        line_search_max=config.line_search_max,
        line_search_steps=config.line_search_steps,
        wandb_run=current_wandb_run,
        track_param_convergence=config.track_param_convergence_metrics,
        alu_alpha=config.alu_alpha,
        alu_beta=config.alu_beta
    )

    # Create completion marker in the seed-specific folder
    (Path(seed_specific_folder_path_str) / ".completed").touch()
    print(f"Run completed. Marker created at: {Path(seed_specific_folder_path_str) / '.completed'}")

    if current_wandb_run:
        finish_wandb_run()

if __name__ == "__main__":
    # Load sweep configuration
    # Default to sweep.yaml if no argument is provided
    sweep_yaml_path = sys.argv[1] if len(sys.argv) > 1 else "sweep.yaml"
    if not Path(sweep_yaml_path).exists():
        print(f"Error: Sweep configuration file not found at {sweep_yaml_path}")
        sys.exit(1)

    with open(sweep_yaml_path, 'r') as f:
        sweep_config_dict = yaml.safe_load(f)

    if sweep_config_dict is None:
        print(f"Error: Could not load sweep configuration from {sweep_yaml_path}")
        sys.exit(1)

    # Extract project name for wandb.sweep call
    project_name = "ALU_Transformer_ICL" # Default
    if 'parameters' in sweep_config_dict and \
       'wandb_project_name' in sweep_config_dict['parameters'] and \
       'value' in sweep_config_dict['parameters']['wandb_project_name']:
        project_name = sweep_config_dict['parameters']['wandb_project_name']['value']
    else:
        print(f"Warning: wandb_project_name not found in {sweep_yaml_path}, using default: {project_name}")

    sweep_id = wandb.sweep(sweep=sweep_config_dict, project=project_name)
    print(f"Starting W&B sweep with ID: {sweep_id}")
    
    # Determine the number of runs for the agent
    # Example: run all combinations if method is grid, or a fixed number for random/bayes
    # For simplicity, let's assume a small number for testing, or it can be taken from YAML.
    agent_run_count = None # Agent runs indefinitely by default unless count is specified
    if 'method' in sweep_config_dict and sweep_config_dict['method'] == 'grid':
        # For grid sweeps, agent usually runs until all combinations are done.
        # Setting count=None is appropriate. Or calculate total combinations if needed.
        pass 
    # else: # For random/bayes, a count is more common.
    #    agent_run_count = 10 # Example count

    wandb.agent(sweep_id, function=main_training_function, count=agent_run_count)
    print("W&B sweep agent finished.") 