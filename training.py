"""
Implements:
1) A training loop for the Transformer on linear-regression prompts.
2) Validation logic comparing to baselines via line search.
3) Utility functions to save logs, pick best metrics, and plot results.
"""


import os
import csv
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from tqdm.auto import tqdm
from pathlib import Path

from metrics import (
    in_context_loss_transformer,
    rmse_prediction_difference, mae_prediction_difference, nrmse_prediction_difference,
    compute_sensitivity,
    cosine_sensitivity,
    l2_sensitivity_difference,
    line_search_eta,
    line_search_a_prime_for_L_query_step,
    calculate_gamma_obs_and_cth,
    calculate_p_relevant_error,
    calculate_q_relevant_error,
    calculate_p_sparse_error,
    calculate_q_sparse_error,
    calculate_a_isotropy_and_scalar_match,
    calculate_consistency_residuals,
    line_search_eta_for_current_gd_step,
    line_search_effective_eta_for_L_query_step
)
from baselines import GradientDescentOneStep, GradientDescentMultiStep, calculate_L_query_gradient_static
from transformer import transformer_predict
from data import generate_linear_regression_data
from wandb_utils import log_wandb_metrics, append_metrics_to_csv


def validate_transformer_on_regression(
    model,
    Z_val,
    y_val_true_query,
    N_tokens: int,
    d_features: int,
    alu_alpha: float,
    alu_beta: float,
    track_param_convergence: bool,
    line_search_min: float,
    line_search_max: float,
    line_search_steps: int,
    device,
    preconditioning_matrix_for_gd=None
):
    """
    Validates a Transformer layer-wise against three distinct GD baselines and two new greedy GD baselines.
    Calculates performance, GD correspondence, consistency, and param convergence metrics for each layer.
    """
    model.eval()
    flat_val_dict = {}
    B, N_plus_1, d_plus_1_Zval = Z_val.shape
    L_total = model.n_layer
    dtype = Z_val.dtype

    _, all_Z_states = model(Z_val, output_all_Z_ell=True)

    X_prompt_ex_b = Z_val[:, :N_tokens, :d_features].to(dtype)
    Y_prompt_ex_b = Z_val[:, :N_tokens, d_features].to(dtype)
    X_query_b = Z_val[:, N_tokens, :d_features].to(dtype)

    # Candidate magnitudes for eta and a_prime line searches
    # For effective_eta in LqueryGreedy, candidates can be positive or negative.
    # Let's use the same symmetric range for effective_eta candidates for now.
    # eta_candidates_magnitudes are positive, line_search_a_prime tests signs.
    # For effective_eta_candidates, we can generate a symmetric list around 0.
    # Or, use positive magnitudes and the line search function can test signs if designed so,
    # but line_search_effective_eta_for_L_query_step expects effective_eta_candidates directly.
    
    positive_eta_candidates = torch.linspace(line_search_min, line_search_max, steps=line_search_steps // 2, device=device).tolist()
    # Ensure 0 is not picked if min is 0, to avoid issues with negative list comprehension below if min=0
    if line_search_min == 0.0:
        positive_eta_candidates = torch.linspace(1e-6, line_search_max, steps=line_search_steps // 2, device=device).tolist()
        
    negative_eta_candidates = [-eta for eta in positive_eta_candidates if eta > 0] # Exclude 0 if present
    # Combine, add 0 if it wasn't implicitly there (e.g. if min_search > 0)
    # Ensure sorted and unique if needed, though order might not matter for iteration.
    # For line_search_effective_eta_for_L_query_step, it iterates as given.
    effective_eta_candidates = sorted(list(set(negative_eta_candidates + [0.0] + positive_eta_candidates)))
    if not effective_eta_candidates: # Handle if steps are too few
        effective_eta_candidates = [0.0, 0.1, -0.1, 1.0, -1.0]

    eta_magnitudes_for_a_prime = torch.linspace(line_search_min if line_search_min > 0 else 1e-6, line_search_max, steps=line_search_steps, device=device).tolist()


    # --- Baseline 1: Standard GD (Overall Optimal 1-Step eta_std for all layers) ---
    std_gd_one_step_calculator = GradientDescentOneStep(eta=1.0, Sigma_inv=preconditioning_matrix_for_gd)
    best_eta_std_overall, _ = line_search_eta(
        effective_eta_candidates, # Use full candidate list for eta
        GradientDescentOneStep, Z_val, y_val_true_query, Sigma_inv=preconditioning_matrix_for_gd
    )
    if best_eta_std_overall is None: best_eta_std_overall = 0.0 # Fallback
    flat_val_dict["StdGDOverall/Best-Eta-1Step"] = best_eta_std_overall
    w_std_gd_overall_b = torch.zeros(B, d_features, device=device, dtype=dtype)

    # --- Baseline 2: Query-Adaptive GD (Learned Params from TF) ---
    learned_layer_params_list = []
    if L_total > 0:
        for l_idx in range(L_total):
            P_L_ell = model.allparam[l_idx, 0, :, :].detach()
            Q_L_ell = model.allparam[l_idx, 1, :, :].detach()
            gamma_obs_ell = P_L_ell[d_features, d_features].item()
            A_block_L_ell = Q_L_ell[:d_features, :d_features]
            lambda_fit_A_block_ell = (torch.trace(A_block_L_ell) / d_features).item() if d_features > 0 else 0.0
            a_prime_l_val = lambda_fit_A_block_ell
            learned_layer_params_list.append({'a_prime_l': a_prime_l_val, 'gamma_obs_l': gamma_obs_ell})
    w_Lquery_learned_b = torch.zeros(B, d_features, device=device, dtype=dtype)
    
    # --- Baseline 3: Query-Adaptive GD (Optimal a'_l per step, gamma_obs=1, for LqueryOptimalOriginal) ---
    w_Lquery_optimal_original_b = torch.zeros(B, d_features, device=device, dtype=dtype)

    # --- Baseline 4: Standard GD (Greedy Layerwise eta) ---
    w_std_gd_greedy_b = torch.zeros(B, d_features, device=device, dtype=dtype)

    # --- Baseline 5: Query-Adaptive GD (Greedy Layerwise effective_eta, learned a_prime for grad) ---
    w_Lquery_greedy_b = torch.zeros(B, d_features, device=device, dtype=dtype)

    # Layer-wise Evaluation Loop
    for L_eval in range(L_total + 1):
        current_Z_tf = all_Z_states[L_eval]
        y_pred_tf_L_eval = transformer_predict(model, Z_val, layer_eval=L_eval)
        def tf_predict_fn_L_eval(z_input_for_sens): return transformer_predict(model, z_input_for_sens, layer_eval=L_eval)
        s_tf_L_eval = compute_sensitivity(tf_predict_fn_L_eval, Z_val)
        flat_val_dict[f"Performance/L{L_eval}/In-Context-Loss-TF"] = F.mse_loss(y_pred_tf_L_eval, y_val_true_query).item()

        # --- Std GD (Overall Eta) Update & Metrics ---
        if L_eval > 0:
            grad_std_overall = std_gd_one_step_calculator._compute_W1_gradient_equivalent(w_std_gd_overall_b, X_prompt_ex_b, Y_prompt_ex_b)
            w_std_gd_overall_b = w_std_gd_overall_b - best_eta_std_overall * grad_std_overall 
        y_pred_std_gd_overall_L_eval = torch.einsum('bd,bd->b', w_std_gd_overall_b, X_query_b)
        s_std_gd_overall_L_eval = w_std_gd_overall_b.clone()
        flat_val_dict[f"StdGDOverall/L{L_eval}/In-Context-Loss"] = F.mse_loss(y_pred_std_gd_overall_L_eval, y_val_true_query).item()
        flat_val_dict[f"StdGDOverall/L{L_eval}/RMSE-Pred-Diff-vs-TF"] = rmse_prediction_difference(y_pred_tf_L_eval, y_pred_std_gd_overall_L_eval).item()
        flat_val_dict[f"StdGDOverall/L{L_eval}/MAE-Pred-Diff-vs-TF"] = mae_prediction_difference(y_pred_tf_L_eval, y_pred_std_gd_overall_L_eval).item()
        flat_val_dict[f"StdGDOverall/L{L_eval}/NRMSE-Pred-Diff-vs-TF"] = nrmse_prediction_difference(y_pred_tf_L_eval, y_pred_std_gd_overall_L_eval, y_val_true_query).item()
        flat_val_dict[f"StdGDOverall/L{L_eval}/Cosine-Sensitivity-vs-TF"] = cosine_sensitivity(s_tf_L_eval, s_std_gd_overall_L_eval).item()

        # --- L_query GD (Learned Params) Update & Metrics ---
        if L_eval > 0 and learned_layer_params_list: 
            idx = L_eval - 1 
            if idx < len(learned_layer_params_list):
                current_config_learned = learned_layer_params_list[idx]
                grad_Lq_learned = calculate_L_query_gradient_static(
                    w_Lquery_learned_b, X_prompt_ex_b, Y_prompt_ex_b, X_query_b, 
                    current_config_learned['a_prime_l'], N_tokens, alu_alpha, alu_beta, device)
                eff_step_learned = - current_config_learned['gamma_obs_l'] * current_config_learned['a_prime_l'] # User provided this negative sign
                grad_to_apply_Lq_learned = grad_Lq_learned.clone()
                if preconditioning_matrix_for_gd is not None:
                    if preconditioning_matrix_for_gd.ndim == 2:
                        grad_to_apply_Lq_learned = torch.matmul(preconditioning_matrix_for_gd, grad_to_apply_Lq_learned.transpose(0, 1)).transpose(0, 1)
                    else:
                        grad_to_apply_Lq_learned = torch.bmm(preconditioning_matrix_for_gd, grad_to_apply_Lq_learned.unsqueeze(-1)).squeeze(-1)
                w_Lquery_learned_b = w_Lquery_learned_b - eff_step_learned * grad_to_apply_Lq_learned
                flat_val_dict[f"LqueryLearned/L{L_eval}/Learned_a_prime_l"] = current_config_learned['a_prime_l']
                flat_val_dict[f"LqueryLearned/L{L_eval}/Learned_gamma_obs_l"] = current_config_learned['gamma_obs_l']
        y_pred_Lquery_learned_L_eval = torch.einsum('bd,bd->b', w_Lquery_learned_b, X_query_b)
        s_Lquery_learned_L_eval = w_Lquery_learned_b.clone()
        flat_val_dict[f"LqueryLearned/L{L_eval}/In-Context-Loss"] = F.mse_loss(y_pred_Lquery_learned_L_eval, y_val_true_query).item()
        flat_val_dict[f"LqueryLearned/L{L_eval}/RMSE-Pred-Diff-vs-TF"] = rmse_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_learned_L_eval).item()
        flat_val_dict[f"LqueryLearned/L{L_eval}/MAE-Pred-Diff-vs-TF"] = mae_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_learned_L_eval).item()
        flat_val_dict[f"LqueryLearned/L{L_eval}/NRMSE-Pred-Diff-vs-TF"] = nrmse_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_learned_L_eval, y_val_true_query).item()
        flat_val_dict[f"LqueryLearned/L{L_eval}/Cosine-Sensitivity-vs-TF"] = cosine_sensitivity(s_tf_L_eval, s_Lquery_learned_L_eval).item()

        # --- L_query GD (Optimal a'_l per step, gamma_obs=1 - Original LqueryOptimal) ---
        if L_eval > 0:
            best_a_prime_this_step_orig, _ = line_search_a_prime_for_L_query_step(
                eta_magnitudes_for_a_prime, w_Lquery_optimal_original_b, X_prompt_ex_b, Y_prompt_ex_b, X_query_b,
                y_val_true_query, alu_alpha, alu_beta, N_tokens, 
                gamma_obs_for_this_step=1.0, Sigma_inv=preconditioning_matrix_for_gd, device=device
            )
            if best_a_prime_this_step_orig is None: best_a_prime_this_step_orig = 0.0 # Fallback
            flat_val_dict[f"LqueryOptimalOriginal/L{L_eval}/Optimal-a-prime"] = best_a_prime_this_step_orig
            grad_Lq_optimal_orig = calculate_L_query_gradient_static(
                w_Lquery_optimal_original_b, X_prompt_ex_b, Y_prompt_ex_b, X_query_b,
                best_a_prime_this_step_orig, N_tokens, alu_alpha, alu_beta, device)
            eff_step_optimal_orig = 1.0 * best_a_prime_this_step_orig 
            grad_to_apply_Lq_opt_orig = grad_Lq_optimal_orig.clone()
            if preconditioning_matrix_for_gd is not None:
                if preconditioning_matrix_for_gd.ndim == 2:
                    grad_to_apply_Lq_opt_orig = torch.matmul(preconditioning_matrix_for_gd, grad_to_apply_Lq_opt_orig.transpose(0, 1)).transpose(0, 1)
                else:
                    grad_to_apply_Lq_opt_orig = torch.bmm(preconditioning_matrix_for_gd, grad_to_apply_Lq_opt_orig.unsqueeze(-1)).squeeze(-1)
            w_Lquery_optimal_original_b = w_Lquery_optimal_original_b - eff_step_optimal_orig * grad_to_apply_Lq_opt_orig
        y_pred_Lquery_optimal_original_L_eval = torch.einsum('bd,bd->b', w_Lquery_optimal_original_b, X_query_b)
        s_Lquery_optimal_original_L_eval = w_Lquery_optimal_original_b.clone()
        flat_val_dict[f"LqueryOptimalOriginal/L{L_eval}/In-Context-Loss"] = F.mse_loss(y_pred_Lquery_optimal_original_L_eval, y_val_true_query).item()
        flat_val_dict[f"LqueryOptimalOriginal/L{L_eval}/RMSE-Pred-Diff-vs-TF"] = rmse_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_optimal_original_L_eval).item()
        flat_val_dict[f"LqueryOptimalOriginal/L{L_eval}/MAE-Pred-Diff-vs-TF"] = mae_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_optimal_original_L_eval).item()
        flat_val_dict[f"LqueryOptimalOriginal/L{L_eval}/NRMSE-Pred-Diff-vs-TF"] = nrmse_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_optimal_original_L_eval, y_val_true_query).item()
        flat_val_dict[f"LqueryOptimalOriginal/L{L_eval}/Cosine-Sensitivity-vs-TF"] = cosine_sensitivity(s_tf_L_eval, s_Lquery_optimal_original_L_eval).item()

        # --- New Baseline: StdGDGreedyLayerwise ---
        if L_eval > 0:
            best_eta_std_greedy_layer, _ = line_search_eta_for_current_gd_step(
                effective_eta_candidates, w_std_gd_greedy_b, X_prompt_ex_b, Y_prompt_ex_b, X_query_b,
                y_val_true_query, preconditioning_matrix_for_gd, device
            )
            if best_eta_std_greedy_layer is None: best_eta_std_greedy_layer = 0.0 # Fallback
            flat_val_dict[f"StdGDGreedyLayerwise/L{L_eval}/Best-Eta-Layer"] = best_eta_std_greedy_layer
            temp_gd_calculator = GradientDescentOneStep(eta=1.0, Sigma_inv=preconditioning_matrix_for_gd)
            grad_for_std_greedy_update = temp_gd_calculator._compute_W1_gradient_equivalent(w_std_gd_greedy_b, X_prompt_ex_b, Y_prompt_ex_b)
            w_std_gd_greedy_b = w_std_gd_greedy_b - best_eta_std_greedy_layer * grad_for_std_greedy_update
        y_pred_std_gd_greedy_L_eval = torch.einsum('bd,bd->b', w_std_gd_greedy_b, X_query_b)
        s_std_gd_greedy_L_eval = w_std_gd_greedy_b.clone()
        flat_val_dict[f"StdGDGreedyLayerwise/L{L_eval}/In-Context-Loss"] = F.mse_loss(y_pred_std_gd_greedy_L_eval, y_val_true_query).item()
        flat_val_dict[f"StdGDGreedyLayerwise/L{L_eval}/RMSE-Pred-Diff-vs-TF"] = rmse_prediction_difference(y_pred_tf_L_eval, y_pred_std_gd_greedy_L_eval).item()
        flat_val_dict[f"StdGDGreedyLayerwise/L{L_eval}/MAE-Pred-Diff-vs-TF"] = mae_prediction_difference(y_pred_tf_L_eval, y_pred_std_gd_greedy_L_eval).item()
        flat_val_dict[f"StdGDGreedyLayerwise/L{L_eval}/NRMSE-Pred-Diff-vs-TF"] = nrmse_prediction_difference(y_pred_tf_L_eval, y_pred_std_gd_greedy_L_eval, y_val_true_query).item()
        flat_val_dict[f"StdGDGreedyLayerwise/L{L_eval}/Cosine-Sensitivity-vs-TF"] = cosine_sensitivity(s_tf_L_eval, s_std_gd_greedy_L_eval).item()

        # --- New Baseline: LqueryGreedyLayerwise ---
        fixed_a_prime_for_Lq_greedy_grad = 0.0 
        if L_eval > 0 and learned_layer_params_list:
            config_idx = min(L_eval - 1, len(learned_layer_params_list) - 1)
            if config_idx >=0:
                 fixed_a_prime_for_Lq_greedy_grad = learned_layer_params_list[config_idx]['a_prime_l']
        flat_val_dict[f"LqueryGreedyLayerwise/L{L_eval}/Fixed_a_prime_for_grad"] = fixed_a_prime_for_Lq_greedy_grad
        
        if L_eval > 0:
            best_eff_eta_Lq_greedy_layer, _ = line_search_effective_eta_for_L_query_step(
                effective_eta_candidates, w_Lquery_greedy_b, X_prompt_ex_b, Y_prompt_ex_b, X_query_b, y_val_true_query,
                fixed_a_prime_for_Lq_greedy_grad, N_tokens, alu_alpha, alu_beta, preconditioning_matrix_for_gd, device
            )
            if best_eff_eta_Lq_greedy_layer is None: best_eff_eta_Lq_greedy_layer = 0.0 # Fallback
            flat_val_dict[f"LqueryGreedyLayerwise/L{L_eval}/Best-Effective-Eta-Layer"] = best_eff_eta_Lq_greedy_layer
            grad_for_Lq_greedy_update = calculate_L_query_gradient_static(
                w_Lquery_greedy_b, X_prompt_ex_b, Y_prompt_ex_b, X_query_b,
                fixed_a_prime_for_Lq_greedy_grad, N_tokens, alu_alpha, alu_beta, device)
            grad_Lq_greedy_to_apply = grad_for_Lq_greedy_update.clone()
            if preconditioning_matrix_for_gd is not None:
                Sigma_inv_eff_greedy = preconditioning_matrix_for_gd.to(device=device, dtype=w_Lquery_greedy_b.dtype)
                if Sigma_inv_eff_greedy.ndim == 2:
                    grad_Lq_greedy_to_apply = torch.matmul(Sigma_inv_eff_greedy, grad_Lq_greedy_to_apply.transpose(0,1)).transpose(0,1)
                else:
                    grad_Lq_greedy_to_apply = torch.bmm(Sigma_inv_eff_greedy, grad_Lq_greedy_to_apply.unsqueeze(-1)).squeeze(-1)
            w_Lquery_greedy_b = w_Lquery_greedy_b - best_eff_eta_Lq_greedy_layer * grad_Lq_greedy_to_apply
        y_pred_Lquery_greedy_L_eval = torch.einsum('bd,bd->b', w_Lquery_greedy_b, X_query_b)
        s_Lquery_greedy_L_eval = w_Lquery_greedy_b.clone()
        flat_val_dict[f"LqueryGreedyLayerwise/L{L_eval}/In-Context-Loss"] = F.mse_loss(y_pred_Lquery_greedy_L_eval, y_val_true_query).item()
        flat_val_dict[f"LqueryGreedyLayerwise/L{L_eval}/RMSE-Pred-Diff-vs-TF"] = rmse_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_greedy_L_eval).item()
        flat_val_dict[f"LqueryGreedyLayerwise/L{L_eval}/MAE-Pred-Diff-vs-TF"] = mae_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_greedy_L_eval).item()
        flat_val_dict[f"LqueryGreedyLayerwise/L{L_eval}/NRMSE-Pred-Diff-vs-TF"] = nrmse_prediction_difference(y_pred_tf_L_eval, y_pred_Lquery_greedy_L_eval, y_val_true_query).item()
        flat_val_dict[f"LqueryGreedyLayerwise/L{L_eval}/Cosine-Sensitivity-vs-TF"] = cosine_sensitivity(s_tf_L_eval, s_Lquery_greedy_L_eval).item()

        # --- Consistency & Parameter Metrics (Unchanged from before) ---
        if L_eval > 0: 
            X0_all_for_consistency = Z_val[:, :, :d_features]
            Y0_all_for_consistency = Z_val[:, :, d_features]
            Y_ell_tf_for_consistency = current_Z_tf[:, :, d_features]
            abs_diff, rel_diff = calculate_consistency_residuals(X0_all_for_consistency, Y0_all_for_consistency, Y_ell_tf_for_consistency)
            flat_val_dict[f"Consistency/L{L_eval}/Min-Consistency-Diff-Abs"] = abs_diff.item()
            flat_val_dict[f"Consistency/L{L_eval}/Min-Consistency-Diff-Rel"] = rel_diff.item()
            if track_param_convergence:
                ell_param = L_eval - 1 
                P_L_ell = model.allparam[ell_param, 0, :, :].detach()
                Q_L_ell = model.allparam[ell_param, 1, :, :].detach()
                gamma_obs_ell, c_th_ell = calculate_gamma_obs_and_cth(
                    P_L_ell, N_tokens, d_features, 
                    alu_alpha, alu_beta, 
                    current_gamma_obs_for_cth=P_L_ell[d_features, d_features].item()
                )
                flat_val_dict[f"Minimiser/L{L_eval}/gamma_obs_raw"] = gamma_obs_ell.item()
                flat_val_dict[f"Minimiser/L{L_eval}/c_th_calculated_current_gamma"] = c_th_ell.item()
                flat_val_dict[f"Minimiser/L{L_eval}/P-Relevant-Error"] = calculate_p_relevant_error(P_L_ell, d_features, gamma_obs_ell).item()
                flat_val_dict[f"Minimiser/L{L_eval}/Q-Relevant-Error"] = calculate_q_relevant_error(Q_L_ell, d_features, c_th_ell).item()
                flat_val_dict[f"Minimiser/L{L_eval}/P-Sparse-Error"] = calculate_p_sparse_error(P_L_ell, d_features, gamma_obs_ell).item()
                flat_val_dict[f"Minimiser/L{L_eval}/Q-Sparse-Error"] = calculate_q_sparse_error(Q_L_ell, d_features, c_th_ell).item()
                a_iso, a_scalar_match, lambda_fit_val = calculate_a_isotropy_and_scalar_match(Q_L_ell, d_features, c_th_ell)
                flat_val_dict[f"Minimiser/L{L_eval}/A-Isotropy"] = a_iso.item()
                flat_val_dict[f"Minimiser/L{L_eval}/A-ScalarMatch"] = a_scalar_match.item()
                flat_val_dict[f"Minimiser/L{L_eval}/lambda_fit_A_raw"] = lambda_fit_val.item()
                flat_val_dict[f"Minimiser/L{L_eval}/a_prime_l_learned_from_Q"] = -lambda_fit_val.item()

    model.train() 
    return flat_val_dict


def train_transformer_model(
    model,
    optimizer,
    num_steps,
    data_generator,
    metric_interval,
    device,
    batch_size_val=1000,
    N_tokens=20,
    d_features=5,
    training_batch_size=32,
    experiment_folder="results",
    seed=0,
    preconditioning_matrix=None,
    base_folder=None,
    covariance_matrix=None,
    noise_variance=0.0,
    line_search_min=0.001,
    line_search_max=2.0,
    line_search_steps=100,
    wandb_run=None,
    track_param_convergence=False,
    alu_alpha: float = 0.0,
    alu_beta: float = 1.0
):
    """
    Train a Transformer on linear-regression prompts, record metrics to wandb, and save results.
    Args:
        track_param_convergence (bool): Whether to compute param convergence metrics.
        alu_alpha (float): ALU alpha param.
        alu_beta (float): ALU beta param.
    """
    model.train()

    # Determine paths using base_folder (config_specific_exp_folder) and seed
    if not base_folder: # Should always be provided by sweep_runner
        print("Warning: base_folder (config_specific_exp_folder) not provided to train_transformer_model. Local saving might fail.")
        # Fallback, though not ideal
        config_specific_exp_folder = Path(experiment_folder) / f"unknown_config_seed_{seed}"
    else:
        config_specific_exp_folder = Path(base_folder)
    
    seed_sub_folder = config_specific_exp_folder / f"seed_{seed}"
    seed_sub_folder.mkdir(parents=True, exist_ok=True)
    
    metrics_csv_path = seed_sub_folder / "metrics_timeseries.csv"
    # The existing seed_folder for Sigma, model state, P/Q should now be seed_sub_folder
    current_seed_artifacts_folder = seed_sub_folder 

    if covariance_matrix is not None:
        np.savetxt(current_seed_artifacts_folder / "Sigma.csv", covariance_matrix.cpu().numpy(), delimiter=",")

    progress_bar = tqdm(range(num_steps), desc="Train_Transformer", unit="step")
    
    # Initialize accumulators for training loss
    accumulated_train_loss = 0.0
    steps_in_interval = 0
    
    first_val_step = 0 

    for step in progress_bar:
        Z_train, y_train_true_query = data_generator()
        Z_train, y_train_true_query = Z_train.to(device), y_train_true_query.to(device)

        optimizer.zero_grad()
        loss_train = in_context_loss_transformer(model, Z_train, y_train_true_query) 
        loss_train.backward()
        optimizer.step()

        # Accumulate training loss
        accumulated_train_loss += loss_train.item()
        steps_in_interval += 1

        is_val_step = (step == first_val_step or 
                       (metric_interval > 0 and (step + 1) % metric_interval == 0) or 
                       step == num_steps - 1)

        if is_val_step:
            avg_train_loss_for_interval = float('nan')
            if steps_in_interval > 0:
                avg_train_loss_for_interval = accumulated_train_loss / steps_in_interval
            elif step == first_val_step: # Special case for step 0 if it's a val step and interval hasn't run
                avg_train_loss_for_interval = loss_train.item() # Use current batch loss
            
            avg_train_metrics = {"Train-Performance/Avg-Loss-Interval": avg_train_loss_for_interval}
            if wandb_run and steps_in_interval > 0 or (step == first_val_step and not np.isnan(avg_train_loss_for_interval)):
                log_wandb_metrics(avg_train_metrics, step=step, prefix=None) 
                append_metrics_to_csv(metrics_csv_path, avg_train_metrics, step)
            
            # Reset accumulators
            accumulated_train_loss = 0.0
            steps_in_interval = 0

            # Validation logic
            Z_val_batch, y_val_batch_true_query = generate_linear_regression_data(
                batch_size=batch_size_val,
                num_tokens=N_tokens, 
                feature_dim=d_features, 
                sigma=covariance_matrix,
                noise_variance=noise_variance,
                device=device
            )
            
            val_dict = validate_transformer_on_regression(
                model=model, Z_val=Z_val_batch, y_val_true_query=y_val_batch_true_query,
                N_tokens=N_tokens, d_features=d_features, alu_alpha=alu_alpha, alu_beta=alu_beta,
                track_param_convergence=track_param_convergence,
                line_search_min=line_search_min, line_search_max=line_search_max, line_search_steps=line_search_steps,
                device=device, preconditioning_matrix_for_gd=preconditioning_matrix 
            )
            
            if wandb_run: 
                log_wandb_metrics(val_dict, step=step, prefix=None)
            append_metrics_to_csv(metrics_csv_path, val_dict, step)

            final_layer_key = f"Performance/L{model.n_layer}/In-Context-Loss-TF"
            progress_bar_postfix = {"TrainLoss(batch)": f"{loss_train.item():.4f}"}
            if not np.isnan(avg_train_loss_for_interval):
                 progress_bar_postfix["TrainLoss(avg)"] = f"{avg_train_loss_for_interval:.4f}"
            if val_dict and final_layer_key in val_dict: 
                progress_bar_postfix.update({
                    "ValLossTF_Lfinal": f"{val_dict.get(final_layer_key, float('nan')):.4f}"
                })
            std_gd_eta_key = "StdGDOverall/Best-Eta-1Step"
            if val_dict and std_gd_eta_key in val_dict:
                 progress_bar_postfix["StdGD_Eta"] = f"{val_dict[std_gd_eta_key]:.4f}"
            progress_bar.set_postfix(progress_bar_postfix)

            if step == first_val_step and track_param_convergence and model.n_layer > 0 and wandb_run:
                P_L_layer0 = model.allparam[0, 0, :, :].detach()
                _ , c_th_gamma_one = calculate_gamma_obs_and_cth(
                    P_L_layer0, N_tokens, d_features, alu_alpha, alu_beta, 
                    current_gamma_obs_for_cth=1.0, epsilon=1e-8
                )
                if not torch.isnan(c_th_gamma_one):
                    c_th_metric_dict = {"Minimiser-Theory/c_th_at_gamma_one_L0params": c_th_gamma_one.item()}
                    wandb.log(c_th_metric_dict, step=step)
                    append_metrics_to_csv(metrics_csv_path, c_th_metric_dict, step)

    torch.save(model.state_dict(), current_seed_artifacts_folder / "model_final_state.pt")

    if wandb_run and track_param_convergence and model.n_layer > 0:
        final_layer_idx = model.n_layer -1
        P_L_final_layer = model.allparam[final_layer_idx, 0, :, :].detach()
        gamma_obs_final_layer, c_th_final_layer_val_gamma = calculate_gamma_obs_and_cth(
            P_L_final_layer, 
            N_tokens, d_features,
            alu_alpha, alu_beta,
            current_gamma_obs_for_cth=P_L_final_layer[d_features, d_features].item(), 
            epsilon=1e-8
        )
        if not torch.isnan(gamma_obs_final_layer) and not torch.isnan(c_th_final_layer_val_gamma):
            wandb.run.summary[f"Minimiser-Theory/L{final_layer_idx}/gamma_obs_X_cth_val_gamma"] = (gamma_obs_final_layer * c_th_final_layer_val_gamma).item()
        if not torch.isnan(gamma_obs_final_layer):
             wandb.run.summary[f"Minimiser-Theory/L{final_layer_idx}/gamma_obs_raw"] = gamma_obs_final_layer.item()

    # Save learned P and Q matrices
    if wandb_run and model.n_layer > 0: 
        if not current_seed_artifacts_folder:
            print("Warning: current_seed_artifacts_folder not defined. Cannot save P, Q matrices locally.")
        else:
            for layer_idx in range(model.n_layer):
                P_L_ell = model.allparam[layer_idx, 0, :, :].detach().cpu().numpy()
                Q_L_ell = model.allparam[layer_idx, 1, :, :].detach().cpu().numpy()
                p_filename = current_seed_artifacts_folder / f"P_matrix_layer_{layer_idx}.csv"
                q_filename = current_seed_artifacts_folder / f"Q_matrix_layer_{layer_idx}.csv"
                try:
                    np.savetxt(p_filename, P_L_ell, delimiter=",")
                    if wandb.run: wandb.save(str(p_filename)) 
                except Exception as e:
                    print(f"Error saving/uploading {p_filename}: {e}")
                try:
                    np.savetxt(q_filename, Q_L_ell, delimiter=",")
                    if wandb.run: wandb.save(str(q_filename))
                except Exception as e:
                    print(f"Error saving/uploading {q_filename}: {e}")