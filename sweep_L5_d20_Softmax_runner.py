"""
Runner for sweep_L5_d20_Softmax.yaml.
Imports main_training_function from sweep_runner.py.
"""

import sys
import yaml
from pathlib import Path
import wandb

from sweep_runner import main_training_function

if __name__ == "__main__":
    sweep_yaml_path = "sweep_L5_d20_Softmax.yaml"

    if not Path(sweep_yaml_path).exists():
        print(f"Error: Sweep configuration file not found at {sweep_yaml_path}")
        sys.exit(1)

    with open(sweep_yaml_path, 'r') as f:
        sweep_config_dict = yaml.safe_load(f)

    if sweep_config_dict is None:
        print(f"Error: Could not load sweep configuration from {sweep_yaml_path}")
        sys.exit(1)

    project_name = "ALU_Transformer_ICL" 
    if 'parameters' in sweep_config_dict and \
       'wandb_project_name' in sweep_config_dict['parameters'] and \
       'value' in sweep_config_dict['parameters']['wandb_project_name']:
        project_name = sweep_config_dict['parameters']['wandb_project_name']['value']
    else:
        print(f"Warning: wandb_project_name not found in {sweep_yaml_path}, using default: {project_name}")

    sweep_id = wandb.sweep(sweep=sweep_config_dict, project=project_name)
    print(f"Starting W&B sweep with ID: {sweep_id} for {sweep_yaml_path}")
    
    agent_run_count = None 
    if 'method' in sweep_config_dict and sweep_config_dict['method'] == 'grid':
        pass 

    wandb.agent(sweep_id, function=main_training_function, count=agent_run_count)
    print(f"W&B sweep agent finished for {sweep_yaml_path}.") 