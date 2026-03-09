"""
Provides evaluation routines, including:
1) in-context loss for the Transformer.
2) Prediction alignment metrics (L2 difference).
3) Sensitivity computation and comparison (cosine & L2).
4) A line_search_eta function for one-step GD baselines.
"""


import torch
import torch.nn.functional as F
import numpy as np
from baselines import calculate_L_query_gradient_static, GradientDescentOneStep


def in_context_loss_transformer(transformer_model, Z, y_true):
    """
    Compute a scalar MSE loss for the transformer's test prediction vs. y_true.

    The transformer's final coordinate for the test token is stored as -prediction,
    so we negate that coordinate before comparing to y_true.

    Args:
        transformer_model: The trained Transformer model.
        Z: shape (B, n+1, d+1), containing training + test tokens.
        y_true: shape (B,), the ground-truth test labels.

    Returns:
        A scalar mean-squared-error loss.
    """
    output = transformer_model(Z)
    # The last token's last coordinate is -pred, so flip sign.
    y_pred = -output[:, -1, -1]
    return F.mse_loss(y_pred, y_true)


def rmse_prediction_difference(y_pred_1, y_pred_2):
    """Computes the Root Mean Squared Error of the difference between two sets of predictions."""
    if y_pred_1.numel() == 0: # Handle empty tensors
        return torch.tensor(0.0, device=y_pred_1.device, dtype=y_pred_1.dtype)
    return torch.sqrt(torch.mean((y_pred_1 - y_pred_2)**2))


def mae_prediction_difference(y_pred_1, y_pred_2):
    """Computes the Mean Absolute Error of the difference between two sets of predictions."""
    if y_pred_1.numel() == 0:
        return torch.tensor(0.0, device=y_pred_1.device, dtype=y_pred_1.dtype)
    return torch.mean(torch.abs(y_pred_1 - y_pred_2))


def nrmse_prediction_difference(y_pred_1, y_pred_2, y_true_for_norm, epsilon=1e-8):
    """Computes RMSE of difference, normalized by stddev of y_true_for_norm."""
    dev = y_pred_1.device
    dtype = y_pred_1.dtype # Ensure consistent dtype
    if y_pred_1.numel() == 0:
        return torch.tensor(float('nan'), device=dev, dtype=dtype)
            
    # Detach tensors before calculation if they might have grads
    rmse_diff = torch.sqrt(torch.mean((y_pred_1.detach() - y_pred_2.detach())**2))
    
    if y_true_for_norm.numel() <= 1:
        std_y_true = torch.tensor(0.0, device=dev, dtype=dtype)
    else:
        std_y_true = torch.std(y_true_for_norm.detach()) 
    
    epsilon_tensor = torch.tensor(epsilon, device=dev, dtype=dtype)
    # Denominator should be max of std_y_true and epsilon to prevent division by zero
    # and to handle cases where std_y_true is smaller than epsilon.
    denominator = torch.max(std_y_true, epsilon_tensor)

    # If denominator is still effectively zero (i.e., std_y_true was ~0 and epsilon is small),
    # then behavior depends on rmse_diff.
    if denominator < epsilon_tensor: # This implies std_y_true was also < epsilon
        if rmse_diff < epsilon_tensor: 
            # If both difference and true variance are tiny, NRMSE is effectively 0.
            return torch.tensor(0.0, device=dev, dtype=dtype)
        else: 
            # Difference is non-trivial but variance is tiny; NRMSE would be large.
            # Return RMSE / epsilon to give a large, scaled value instead of Inf/NaN directly.
            return rmse_diff / epsilon_tensor # This will be large as desired
    return rmse_diff / denominator


def compute_sensitivity(model_predict_fn, Z):
    """
    Compute gradient of a model's test prediction wrt. the test token's features.

    Short summary:
      We clone Z with requires_grad, sum the model's predictions,
      and backprop to gather grad in Z_clone.grad at the test token.

    Args:
        model_predict_fn: Function mapping Z -> predictions of shape (B,).
        Z: shape (B, n+1, d+1). We'll clone and set requires_grad.

    Returns:
        shape (B, d). Gradients wrt. the test token's features.
    """
    Z_clone = Z.clone().detach().requires_grad_(True)
    y_pred_sum = model_predict_fn(Z_clone).sum()
    y_pred_sum.backward()
    return Z_clone.grad[:, -1, :-1]


def cosine_sensitivity(sens_tf, sens_gd):
    """
    Compute mean cosine similarity between two (B, d) sets of sensitivity vectors.

    Returns a scalar average similarity in [−1, 1].
    """
    return F.cosine_similarity(sens_tf, sens_gd, dim=1).mean()


def l2_sensitivity_difference(sens_tf, sens_gd):
    """
    Compute average L2 norm difference between two (B, d) sensitivity sets.

    Returns a single scalar: the mean L2 difference.
    """
    diff = sens_tf - sens_gd
    return torch.norm(diff, p=2) / diff.shape[0]


def line_search_eta(eta_values, gd_model_class, Z_val, y_val, Sigma_inv=None):
    """
    Grid search over candidate eta to minimize MSE for a one-step GD baseline.

    Short:
      For each eta in eta_values, instantiate the GD model, predict the test labels,
      compute MSE, and pick the best eta.

    Args:
        eta_values: A sequence of eta candidates (float).
        gd_model_class: Class implementing `predict_single(...)`.
        Z_val: shape (B_val, n+1, d+1), validation prompt.
        y_val: shape (B_val,), validation labels.
        Sigma_inv: Optional preconditioning matrix.

    Returns:
        best_eta: The float in eta_values that yields minimal MSE.
        losses: A list of MSE values for each candidate.
    """
    losses = []
    for eta in eta_values:
        gd_model = gd_model_class(eta=eta, Sigma_inv=Sigma_inv)
        y_pred = gd_model.predict_single(Z_val)
        losses.append(F.mse_loss(y_pred, y_val).item())

    losses_t = torch.tensor(losses, dtype=torch.float32)
    best_eta_idx = torch.argmin(losses_t)
    best_eta = eta_values[best_eta_idx]
    return best_eta, losses


# Parameter Convergence Metrics

def calculate_gamma_obs_and_cth(P_L_full, N_tokens, d_features, alu_alpha, alu_beta, current_gamma_obs_for_cth, epsilon=1e-8):
    dev = P_L_full.device
    dtype = P_L_full.dtype

    gamma_obs_actual = P_L_full[d_features, d_features] # This is the raw observed gamma

    # Use the passed current_gamma_obs_for_cth to calculate this instance of c_th
    gamma_for_cth_calc = torch.tensor(current_gamma_obs_for_cth, device=dev, dtype=dtype)

    k_denom_part1 = 2.0 * (float(alu_alpha)**2 + float(alu_beta)**2) * (float(d_features) + 2.0)
    k_denom_part2 = (float(alu_alpha) + float(alu_beta))**2 * (float(N_tokens) - 1.0)
    K_denom_scalar = k_denom_part1 + k_denom_part2
    
    K_denom_tensor = torch.tensor(K_denom_scalar, device=dev, dtype=dtype)
    epsilon_tensor = torch.tensor(epsilon, device=dev, dtype=dtype)
    alu_alpha_tensor = torch.tensor(alu_alpha, device=dev, dtype=dtype)
    alu_beta_tensor = torch.tensor(alu_beta, device=dev, dtype=dtype)
    N_tokens_tensor = torch.tensor(N_tokens, device=dev, dtype=dtype)

    numerator_c_th_val = 2.0 * N_tokens_tensor * (alu_alpha_tensor + alu_beta_tensor)
    
    # Cap denominators away from zero, preserving sign for gamma_for_cth_calc
    # Corrected logic for near-zero case to ensure the sign of epsilon matches original sign if non-zero, or defaults positive for true zero
    if torch.abs(gamma_for_cth_calc) < epsilon_tensor:
        gamma_for_cth_calc_safe_denom = torch.sign(gamma_for_cth_calc + torch.copysign(epsilon_tensor, gamma_for_cth_calc) if gamma_for_cth_calc != 0 else epsilon_tensor) * epsilon_tensor
    else:
        gamma_for_cth_calc_safe_denom = gamma_for_cth_calc # Use original if not near zero
    # Safety net if it became exactly zero due to epsilon choice and very small gamma_for_cth_calc
    if torch.abs(gamma_for_cth_calc_safe_denom) < epsilon_tensor: 
        gamma_for_cth_calc_safe_denom = torch.copysign(epsilon_tensor, gamma_for_cth_calc_safe_denom if gamma_for_cth_calc_safe_denom !=0 else torch.tensor(1.0, device=dev, dtype=dtype) )

    if torch.abs(K_denom_tensor) < epsilon_tensor:
        k_denom_safe_denom = torch.sign(K_denom_tensor + torch.copysign(epsilon_tensor, K_denom_tensor) if K_denom_tensor != 0 else epsilon_tensor) * epsilon_tensor
    else:
        k_denom_safe_denom = K_denom_tensor # Use original if not near zero
    if torch.abs(k_denom_safe_denom) < epsilon_tensor: 
        k_denom_safe_denom = torch.copysign(epsilon_tensor, k_denom_safe_denom if k_denom_safe_denom != 0 else torch.tensor(1.0, device=dev, dtype=dtype))

    if torch.abs(numerator_c_th_val) < epsilon_tensor: # Numerator is effectively zero
        c_th = torch.tensor(0.0, device=dev, dtype=dtype)
    elif torch.abs(gamma_for_cth_calc_safe_denom) < epsilon_tensor or torch.abs(k_denom_safe_denom) < epsilon_tensor: # Denominators are effectively zero
        # This case implies c_th would be very large or undefined. 
        # Depending on interpretation, could be inf, nan, or a large capped value.
        # For stability in metrics, often better to return 0 or a very large number if it implies error.
        # Given the formula, if a denominator is zero and numerator isn't, it's inf. Let's make it 0 for metric stability for now.
        c_th = torch.tensor(0.0, device=dev, dtype=dtype) 
    else: # Numerator is non-zero, proceed with safe denominators
        c_th = (-1.0 / gamma_for_cth_calc_safe_denom) * (numerator_c_th_val / k_denom_safe_denom)
    
    return gamma_obs_actual, c_th


def calculate_p_relevant_error(P_L_full, d_features, gamma_obs_actual, epsilon=1e-8):
    dev = P_L_full.device
    dtype = P_L_full.dtype
    epsilon_tensor = torch.tensor(epsilon, device=dev, dtype=dtype)
    b_0_L = P_L_full[d_features, :d_features]
    norm_b_0_L = torch.norm(b_0_L, p=2)
    abs_gamma_obs_safe = torch.max(epsilon_tensor, torch.abs(gamma_obs_actual))
    return norm_b_0_L / abs_gamma_obs_safe


def calculate_q_relevant_error(Q_L_full, d_features, c_th, epsilon=1e-8):
    dev = Q_L_full.device
    dtype = Q_L_full.dtype
    epsilon_tensor = torch.tensor(epsilon, device=dev, dtype=dtype)
    d_features_tensor = torch.tensor(d_features, device=dev, dtype=dtype)

    A_L = Q_L_full[:d_features, :d_features]
    q_lastrow_L = Q_L_full[d_features, :] 
    I_d = torch.eye(d_features, device=dev, dtype=dtype)
    
    norm_A_L_cth_Id_sq = torch.norm(A_L - c_th * I_d, p='fro')**2
    norm_q_lastrow_L_sq = torch.norm(q_lastrow_L, p=2)**2
    
    numerator = torch.sqrt(norm_A_L_cth_Id_sq + norm_q_lastrow_L_sq)
    denominator_val = torch.abs(c_th) * torch.sqrt(d_features_tensor)
    denominator_safe = torch.max(epsilon_tensor, denominator_val)
    return numerator / denominator_safe


def calculate_p_sparse_error(P_L_full, d_features, gamma_obs_actual, epsilon=1e-8):
    dev = P_L_full.device
    dtype = P_L_full.dtype
    epsilon_tensor = torch.tensor(epsilon, device=dev, dtype=dtype)

    P_target_sparse = torch.zeros_like(P_L_full)
    P_target_sparse[d_features, d_features] = gamma_obs_actual
    
    norm_diff = torch.norm(P_L_full - P_target_sparse, p='fro')
    abs_gamma_obs_safe = torch.max(epsilon_tensor, torch.abs(gamma_obs_actual))
    return norm_diff / abs_gamma_obs_safe


def calculate_q_sparse_error(Q_L_full, d_features, c_th, epsilon=1e-8):
    dev = Q_L_full.device
    dtype = Q_L_full.dtype
    epsilon_tensor = torch.tensor(epsilon, device=dev, dtype=dtype)
    d_features_tensor = torch.tensor(d_features, device=dev, dtype=dtype)

    Q_target_sparse = torch.zeros_like(Q_L_full)
    I_d = torch.eye(d_features, device=dev, dtype=dtype)
    Q_target_sparse[:d_features, :d_features] = c_th * I_d
    
    norm_diff = torch.norm(Q_L_full - Q_target_sparse, p='fro')
    denominator_val = torch.abs(c_th) * torch.sqrt(d_features_tensor)
    denominator_safe = torch.max(epsilon_tensor, denominator_val)
    return norm_diff / denominator_safe


def calculate_a_isotropy_and_scalar_match(Q_L_full, d_features, c_th, epsilon=1e-8):
    dev = Q_L_full.device
    dtype = Q_L_full.dtype
    epsilon_tensor = torch.tensor(epsilon, device=dev, dtype=dtype)
    d_features_tensor = torch.tensor(d_features, device=dev, dtype=dtype)

    A_L = Q_L_full[:d_features, :d_features]
    
    if d_features == 0: # Avoid division by zero for trace calculation if d_features is 0
        lambda_fit = torch.tensor(0.0, device=dev, dtype=dtype)
    else:
        lambda_fit = torch.trace(A_L) / d_features_tensor
    
    I_d = torch.eye(d_features, device=dev, dtype=dtype)
    norm_A_L = torch.norm(A_L, p='fro')
    norm_A_L_safe = torch.max(epsilon_tensor, norm_A_L)
    a_isotropy = torch.norm(A_L - lambda_fit * I_d, p='fro') / norm_A_L_safe
    
    abs_c_th_safe = torch.max(epsilon_tensor, torch.abs(c_th))
    a_scalar_match = torch.abs(lambda_fit - c_th) / abs_c_th_safe
    
    return a_isotropy, a_scalar_match, lambda_fit


def calculate_consistency_residuals(X0_all_tokens, Y0_all_tokens, Y_ell_all_tokens, epsilon=1e-8):
    """
    Calculates consistency residuals for a given layer's responses.
    Args:
        X0_all_tokens (torch.Tensor): Initial covariates (B, N_tokens+1, d).
        Y0_all_tokens (torch.Tensor): Initial targets/responses (B, N_tokens+1).
        Y_ell_all_tokens (torch.Tensor): Current responses at layer ell (B, N_tokens+1).
        epsilon (float): Small value for numerical stability in division.
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: min_consistency_diff_abs (scalar), min_consistency_diff_rel (scalar).
    """
    dev = X0_all_tokens.device
    dtype = X0_all_tokens.dtype

    # d_ell_b = Y0_b - Y_ell_b. Target for X0_b^T w_b. (Shape: B, N_tokens+1)
    d_ell = Y0_all_tokens - Y_ell_all_tokens

    # Solve X0_b^T w_b = d_ell_b for w_b using torch.linalg.lstsq for each batch item.
    # X0_all_tokens shape (B, N_tokens+1, d)
    # d_ell shape (B, N_tokens+1)
    # We want to solve A x = b, where A is X0_all_tokens[b] (N_tokens+1, d) and b is d_ell[b] (N_tokens+1)
    # lstsq expects Ax=B, returns x that minimizes ||Ax-B||^2.
    # Here, A = X0_all_tokens, B = d_ell.unsqueeze(-1) for it to be (B, N_tokens+1, 1)
    # Solution x (w_best_fit) will be (B, d, 1)
    
    try:
        # Requires PyTorch 1.9+ for batched lstsq with different matrices
        # For older versions or specific needs, a loop might be required.
        # Assuming current PyTorch version supports batched operations for lstsq correctly.
        w_best_fit_batched = torch.linalg.lstsq(X0_all_tokens, d_ell.unsqueeze(-1)).solution # (B, d, 1)
    except Exception as e:
        # Fallback to loop if batched lstsq fails (e.g. older PyTorch or specific error)
        # This is less efficient but more robust to version differences.
        print(f"Batched torch.linalg.lstsq failed with {e}, falling back to loop.")
        B, Np1, d = X0_all_tokens.shape
        w_best_fit_list = []
        for b_idx in range(B):
            try:
                w_b = torch.linalg.lstsq(X0_all_tokens[b_idx], d_ell[b_idx].unsqueeze(-1)).solution
                w_best_fit_list.append(w_b)
            except torch.linalg.LinAlgError as lae:
                 print(f"torch.linalg.lstsq failed for batch item {b_idx}: {lae}. Using zeros for w_best_fit.")
                 w_best_fit_list.append(torch.zeros((d, 1), device=dev, dtype=dtype))
        w_best_fit_batched = torch.stack(w_best_fit_list) # (B, d, 1)

    # residuals r_ell = d_ell - X0_all_tokens @ w_best_fit
    # X0_all_tokens (B, N+1, d) @ w_best_fit_batched (B, d, 1) -> (B, N+1, 1)
    predictions = torch.bmm(X0_all_tokens, w_best_fit_batched).squeeze(-1) # (B, N+1)
    r_ell = d_ell - predictions # (B, N+1)

    norm_r_sq_batch = torch.sum(r_ell**2, dim=1) # Sum over N+1 tokens for each batch item (B,)
    norm_d_sq_batch = torch.sum(d_ell**2, dim=1) # (B,)

    min_consistency_diff_abs = torch.mean(norm_r_sq_batch) # Mean over batch
    
    # Changed calculation for min_consistency_diff_rel to be average of ratios
    epsilon_tensor_local = torch.tensor(epsilon, device=norm_d_sq_batch.device, dtype=norm_d_sq_batch.dtype)
    # Prevent division by zero for individual items in batch if norm_d_sq_batch[i] is zero
    denominators_safe = torch.max(norm_d_sq_batch, epsilon_tensor_local)
    
    ratios_per_batch_item = norm_r_sq_batch / denominators_safe
    # Handle cases where original norm_d_sq_batch was ~0 and norm_r_sq_batch was also ~0 => ratio should be 0
    # If norm_d_sq_batch was ~0 but norm_r_sq_batch was not, ratio is large (correctly via epsilon)
    # This logic is implicitly handled if ratios_per_batch_item has a large value due to small denominator.
    # If both numerator and original denominator were zero, norm_r_sq_batch/epsilon_tensor_local -> 0.
    min_consistency_diff_rel = torch.mean(ratios_per_batch_item)

    return min_consistency_diff_abs, min_consistency_diff_rel


def line_search_a_prime_for_L_query_step(
    a_prime_candidate_magnitudes, # List of positive floats for |a'|
    w_current_b,                  # Current weights (B, d)
    X_prompt_examples_b,          # (B, N, d)
    Y_prompt_examples_b,          # (B, N) - initial targets y_0
    X_query_b,                    # (B, d)
    y_val_true_query_b,           # (B,) - true query labels for MSE calc
    alu_alpha, alu_beta, N_tokens,
    gamma_obs_for_this_step=1.0, 
    Sigma_inv=None, 
    device=None # device can be inferred from tensors but good to have option
):
    """
    Performs a line search over candidate magnitudes for a_prime to minimize MSE of a single L_query GD step.
    Tests both positive and negative a_prime for each magnitude.
    """
    if device is None:
        device = w_current_b.device
    dtype = w_current_b.dtype

    min_loss_achieved = torch.tensor(float('inf'), device=device, dtype=dtype)
    best_signed_a_prime = torch.tensor(0.0, device=device, dtype=dtype)

    # Ensure inputs are on the correct device and dtype if not already
    w_current_b = w_current_b.to(device, dtype=dtype)
    X_prompt_examples_b = X_prompt_examples_b.to(device, dtype=dtype)
    Y_prompt_examples_b = Y_prompt_examples_b.to(device, dtype=dtype)
    X_query_b = X_query_b.to(device, dtype=dtype)
    y_val_true_query_b = y_val_true_query_b.to(device, dtype=dtype)
    if Sigma_inv is not None:
        Sigma_inv = Sigma_inv.to(device, dtype=dtype)

    for mag_a_prime in a_prime_candidate_magnitudes:
        for sign in [1.0, -1.0]:
            current_a_prime_candidate = sign * mag_a_prime
            
            # Calculate gradient of L_query using the static function
            grad_L_query = calculate_L_query_gradient_static(
                w_current_b, X_prompt_examples_b, Y_prompt_examples_b, X_query_b,
                current_a_prime_candidate, N_tokens, alu_alpha, alu_beta, device
            )

            effective_step_scalar = gamma_obs_for_this_step * current_a_prime_candidate
            w_next = w_current_b.clone() # Important to clone
            
            grad_to_apply = grad_L_query.clone()
            if Sigma_inv is not None:
                if Sigma_inv.ndim == 2: # (d,d)
                    grad_to_apply = torch.matmul(Sigma_inv, grad_to_apply.transpose(0,1)).transpose(0,1)
                else: # Assume batched Sigma_inv (B,d,d)
                    grad_to_apply = torch.bmm(Sigma_inv, grad_to_apply.unsqueeze(-1)).squeeze(-1)
            
            w_next = w_next - effective_step_scalar * grad_to_apply
            
            y_pred = torch.einsum('bd,bd->b', w_next, X_query_b)
            current_loss = F.mse_loss(y_pred, y_val_true_query_b)

            if current_loss < min_loss_achieved:
                min_loss_achieved = current_loss
                best_signed_a_prime = torch.tensor(current_a_prime_candidate, device=device, dtype=dtype)
                
    return best_signed_a_prime.item(), min_loss_achieved.item()


def line_search_eta_for_current_gd_step(
    eta_candidates,  # List of float: candidate eta values
    w_current_b,     # torch.Tensor (B, d): current batch of weight vectors
    X_prompt_ex_b,   # torch.Tensor (B, N, d): prompt example covariates
    Y_prompt_ex_b,   # torch.Tensor (B, N): initial prompt example targets (y_0)
    X_query_b,       # torch.Tensor (B, d): query covariates
    y_val_true_query_b, # torch.Tensor (B,): true query labels for MSE calculation
    Sigma_inv,       # torch.Tensor (d, d) or (B,d,d) or None: preconditioning matrix
    device           # torch.device
):
    """Finds the best eta for a single standard GD step to minimize MSE on query."""
    min_mse_achieved = torch.tensor(float('inf'), device=device, dtype=w_current_b.dtype)
    best_eta = None # Or a default like 0.0
    dtype = w_current_b.dtype

    # Ensure all inputs are on the correct device and dtype
    w_current_b = w_current_b.to(device, dtype=dtype)
    X_prompt_ex_b = X_prompt_ex_b.to(device, dtype=dtype)
    Y_prompt_ex_b = Y_prompt_ex_b.to(device, dtype=dtype)
    X_query_b = X_query_b.to(device, dtype=dtype)
    y_val_true_query_b = y_val_true_query_b.to(device, dtype=dtype)
    if Sigma_inv is not None:
        Sigma_inv = Sigma_inv.to(device, dtype=dtype)

    # Instantiate with a placeholder eta, as we only need its gradient calculation method
    # The Sigma_inv is passed to the calculator here.
    gd_one_step_calculator = GradientDescentOneStep(eta=1.0, Sigma_inv=Sigma_inv)
    grad_std_mse = gd_one_step_calculator._compute_W1_gradient_equivalent(w_current_b, X_prompt_ex_b, Y_prompt_ex_b)

    if grad_std_mse is None or torch.isnan(grad_std_mse).any() or torch.isinf(grad_std_mse).any():
        # If gradient is problematic, cannot proceed with line search for eta
        # print("Warning: Problematic gradient in line_search_eta_for_current_gd_step. Returning no best eta.")
        return best_eta, min_mse_achieved.item() if not torch.isinf(min_mse_achieved) else float('nan')

    for eta_candidate in eta_candidates:
        w_next_b = w_current_b - eta_candidate * grad_std_mse
        y_pred_next_b = torch.einsum('bd,bd->b', w_next_b, X_query_b)
        current_mse = F.mse_loss(y_pred_next_b, y_val_true_query_b)

        if not torch.isnan(current_mse) and not torch.isinf(current_mse):
            if current_mse < min_mse_achieved:
                min_mse_achieved = current_mse
                best_eta = eta_candidate
            
    return best_eta, min_mse_achieved.item() if not torch.isinf(min_mse_achieved) else float('nan')


def line_search_effective_eta_for_L_query_step(
    effective_eta_candidates, # List of float: candidate effective step sizes
    w_current_b,             # torch.Tensor (B, d): current batch of weight vectors
    X_prompt_ex_b,           # torch.Tensor (B, N, d)
    Y_prompt_ex_b,           # torch.Tensor (B, N)
    X_query_b,               # torch.Tensor (B, d)
    y_val_true_query_b,      # torch.Tensor (B,)
    fixed_a_prime_for_grad_calc, # float: The a'_l value to use for calculating L_query gradient
    N_tokens,                # int
    alu_alpha,               # float
    alu_beta,                # float
    Sigma_inv,               # torch.Tensor (d,d) or (B,d,d) or None
    device                   # torch.device
):
    """Finds the best effective_eta for a single L_query GD step to minimize MSE on query."""
    min_mse_achieved = torch.tensor(float('inf'), device=device, dtype=w_current_b.dtype)
    best_effective_eta = None # Or a default like 0.0
    dtype = w_current_b.dtype

    # Ensure all inputs are on the correct device and dtype
    w_current_b = w_current_b.to(device, dtype=dtype)
    X_prompt_ex_b = X_prompt_ex_b.to(device, dtype=dtype)
    Y_prompt_ex_b = Y_prompt_ex_b.to(device, dtype=dtype)
    X_query_b = X_query_b.to(device, dtype=dtype)
    y_val_true_query_b = y_val_true_query_b.to(device, dtype=dtype)
    if Sigma_inv is not None:
        Sigma_inv = Sigma_inv.to(device, dtype=dtype)

    grad_L_query = calculate_L_query_gradient_static(
        w_current_b, X_prompt_ex_b, Y_prompt_ex_b, X_query_b,
        fixed_a_prime_for_grad_calc, N_tokens, alu_alpha, alu_beta, device
    )

    if grad_L_query is None or torch.isnan(grad_L_query).any() or torch.isinf(grad_L_query).any():
        # print("Warning: Problematic gradient in line_search_effective_eta_for_L_query_step. Returning no best eta.")
        return best_effective_eta, min_mse_achieved.item() if not torch.isinf(min_mse_achieved) else float('nan')

    grad_to_apply = grad_L_query.clone()
    if Sigma_inv is not None:
        Sigma_inv_eff = Sigma_inv # Already on correct device and dtype from above
        if Sigma_inv_eff.ndim == 2:
            grad_to_apply = torch.matmul(Sigma_inv_eff, grad_to_apply.transpose(0,1)).transpose(0,1)
        else: # Assume batched Sigma_inv (B,d,d)
            grad_to_apply = torch.bmm(Sigma_inv_eff, grad_to_apply.unsqueeze(-1)).squeeze(-1)

    for eta_candidate in effective_eta_candidates:
        w_next_b = w_current_b - eta_candidate * grad_to_apply
        y_pred_next_b = torch.einsum('bd,bd->b', w_next_b, X_query_b)
        current_mse = F.mse_loss(y_pred_next_b, y_val_true_query_b)

        if not torch.isnan(current_mse) and not torch.isinf(current_mse):
            if current_mse < min_mse_achieved:
                min_mse_achieved = current_mse
                best_effective_eta = eta_candidate
    
    return best_effective_eta, min_mse_achieved.item() if not torch.isinf(min_mse_achieved) else float('nan')