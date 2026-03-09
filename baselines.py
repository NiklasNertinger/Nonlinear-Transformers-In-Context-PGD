"""
Implements baseline methods for in-context learning comparisons:
1) One-step (preconditioned) GradientDescentOneStep class.
2) A constructed_transformer_predict function that encodes a step of GD in transformer-like attention parameters with constructed weights.
"""


import torch

from transformer import attention


# Standalone function for L_query gradient calculation
def calculate_L_query_gradient_static(w_current_b, X_prompt_examples_b, Y_prompt_examples_b, X_query_b, 
                                      current_a_prime_l, N_tokens, alu_alpha, alu_beta, device):
    """
    Calculates the gradient of L_query(w) w.r.t. w_current_b.
    Args:
        w_current_b (torch.Tensor): Current weight vector (B, d).
        X_prompt_examples_b (torch.Tensor): Prompt example covariates (B, N, d).
        Y_prompt_examples_b (torch.Tensor): Initial prompt example targets (B, N).
        X_query_b (torch.Tensor): Query covariate (B, d).
        current_a_prime_l (float): Scalar a'_l for the current layer, determines c_i signs.
        N_tokens (int): Number of prompt examples (n).
        alu_alpha (float): Alpha for ALU.
        alu_beta (float): Beta for ALU.
        device (torch.device): Device for tensor creation.
    Returns:
        torch.Tensor: Gradient (B, d).
    """
    dtype = X_prompt_examples_b.dtype

    dot_products = torch.einsum('bnd,bd->bn', X_prompt_examples_b, X_query_b) # (B, N)
    
    a_prime_tensor = torch.tensor(current_a_prime_l, device=device, dtype=dtype)
    arg_for_c_i_sign = a_prime_tensor * dot_products # (B, N)

    c_i_weights_for_L_query = torch.full_like(arg_for_c_i_sign, alu_alpha, dtype=dtype)
    c_i_weights_for_L_query[arg_for_c_i_sign >= 0] = alu_beta
    
    predictions_on_prompt = torch.einsum('bnd,bd->bn', X_prompt_examples_b, w_current_b)
    residuals = predictions_on_prompt - Y_prompt_examples_b
    
    weighted_residuals = c_i_weights_for_L_query * residuals
    grad = torch.einsum('bnd,bn->bd', X_prompt_examples_b, weighted_residuals) / float(N_tokens)
    return grad

class GradientDescentOneStep:
    """
    Single-step gradient descent for linear regression.

    Short:
      W_1 = (eta / N) sum_i y_i x_i, optional preconditioning by Sigma_inv.

    Longer:
      The class can predict all tokens or just the final token (test).
      Preconditioning is applied if Sigma_inv is provided, else identity.
    """
    def __init__(self, eta, Sigma_inv=None):
        self.eta = eta
        self.Sigma_inv = Sigma_inv

    def _compute_W1(self, X, Y):
        """
        Internal routine computing the weight vector for a single step.

        Args:
            X: (B, N, d).
            Y: (B, N).

        Returns:
            (B, d) weight vector after one-step GD.
        """
        raw = torch.einsum('bni->bi', Y.unsqueeze(-1) * X)  # sum of y_i x_i
        W1 = self.eta / X.shape[1] * raw

        d = X.shape[2]
        if self.Sigma_inv is None:
            Sigma_inv_local = torch.eye(d, device=X.device)
        else:
            Sigma_inv_local = self.Sigma_inv.to(X.device)

        B_size = X.shape[0]
        Sigma_inv_batch = Sigma_inv_local.unsqueeze(0).expand(B_size, -1, -1)
        W1 = torch.bmm(Sigma_inv_batch, W1.unsqueeze(-1)).squeeze(-1)
        return W1

    def predict(self, Z):
        """
        Predict for all tokens in prompt (B, N+1, d+1).

        Args:
            Z: The full prompt with N training tokens + 1 test token.

        Returns:
            (B, N+1) predictions for each token's x_i.
        """
        X = Z[:, :, :-1]
        Y = Z[:, :-1, -1]
        W1 = self._compute_W1(X[:, :-1], Y)
        return torch.einsum('bd,bnd->bn', W1, X)

    def predict_single(self, Z):
        """
        Predict only the test token (the last token).

        Args:
            Z: (B, N+1, d+1).

        Returns:
            (B,) predicted test labels.
        """
        X = Z[:, :, :-1]
        Y = Z[:, :-1, -1]
        x_test = Z[:, -1, :-1]
        W1 = self._compute_W1(X[:, :-1], Y)
        return torch.einsum('bd,bd->b', W1, x_test)

    def _compute_W1_gradient_equivalent(self, w_current, X_prompt_examples, Y_prompt_examples):
        """
        Calculates -nabla L_std(w_current) for standard MSE loss.
        Used by Standard GD baseline. L_std = 0.5/N * sum (w^T x_i - y_i)^2
        nabla L_std = 1/N * sum x_i (w^T x_i - y_i)
        Returns this gradient (without the negative sign yet).
        """
        B, N, d = X_prompt_examples.shape
        dtype = X_prompt_examples.dtype
        dev = X_prompt_examples.device

        if w_current.ndim == 1:
            w_current_b = w_current.unsqueeze(0).expand(B, -1).to(dtype)
        else:
            w_current_b = w_current.to(dtype)

        predictions = torch.einsum('bnd,bd->bn', X_prompt_examples, w_current_b)
        residuals = predictions - Y_prompt_examples
        
        grad = torch.einsum('bnd,bn->bd', X_prompt_examples, residuals) / float(N)
        
        # Apply preconditioning if Sigma_inv is present
        if self.Sigma_inv is not None:
            Sigma_inv_eff = self.Sigma_inv.to(device=dev, dtype=dtype)
            if Sigma_inv_eff.ndim == 2:
                 grad = torch.matmul(Sigma_inv_eff, grad.transpose(0,1)).transpose(0,1)
            else: # Assume batched Sigma_inv (B,d,d)
                grad = torch.bmm(Sigma_inv_eff, grad.unsqueeze(-1)).squeeze(-1)
        return grad


class GradientDescentMultiStep:
    """
    Multi-step gradient descent for linear regression using the query-adaptive loss L_query.
    NOTE: The primary multi-step GD baseline logic for validation is currently implemented directly
    within training.py::validate_transformer_on_regression to handle three different GD variants
    and their specific parameter derivations (StdGD, LqueryLearned, LqueryOptimal).
    This class provides a more general structure for multi-step L_query GD but might not be
    directly used by the main validation path if that path customizes step-by-step parameter sourcing.
    """
    def __init__(self, layer_config_list, N_tokens, d_features, alu_alpha, alu_beta, Sigma_inv=None):
        """
        Args:
            layer_config_list (list): List of dicts, each with {'a_prime_l': float, 'gamma_obs_l': float}.
            N_tokens (int): Number of prompt examples (n).
            d_features (int): Feature dimension (d).
            alu_alpha (float): Alpha parameter for ALU activation in L_query.
            alu_beta (float): Beta parameter for ALU activation in L_query.
            Sigma_inv (torch.Tensor, optional): Preconditioning matrix (d x d). Defaults to None.
        """
        self.layer_config_list = layer_config_list
        self.N_tokens = N_tokens
        self.d_features = d_features
        self.alu_alpha = alu_alpha
        self.alu_beta = alu_beta
        self.Sigma_inv = Sigma_inv

    def predict_single_after_L_steps(self, Z_prompt, num_steps_to_run):
        """
        Predicts the query token's label after num_steps_to_run of GD.
        """
        B = Z_prompt.shape[0]
        dev = Z_prompt.device
        dtype = Z_prompt.dtype

        X_prompt_examples_b = Z_prompt[:, :self.N_tokens, :self.d_features].to(dtype)
        Y_prompt_examples_b = Z_prompt[:, :self.N_tokens, self.d_features].to(dtype) 
        X_query_b = Z_prompt[:, self.N_tokens, :self.d_features].to(dtype)

        w_ell = torch.zeros(B, self.d_features, device=dev, dtype=dtype)

        if num_steps_to_run > len(self.layer_config_list) and len(self.layer_config_list) > 0:
            print(f"Warning: num_steps_to_run ({num_steps_to_run}) is greater than available layer_configs ({len(self.layer_config_list)}). GD will use last config for excess steps.")

        for ell in range(num_steps_to_run):
            if not self.layer_config_list: # Handle case of empty list for L=0 model
                break
            config_idx = min(ell, len(self.layer_config_list) - 1)
            layer_cfg = self.layer_config_list[config_idx]
            
            current_a_prime_l = layer_cfg['a_prime_l']
            current_gamma_obs_l = layer_cfg['gamma_obs_l']
            
            # Call the static function
            grad_L_query = calculate_L_query_gradient_static(
                w_ell, X_prompt_examples_b, Y_prompt_examples_b, X_query_b, 
                current_a_prime_l, self.N_tokens, self.alu_alpha, self.alu_beta, dev
            )
            
            effective_step_scalar = current_gamma_obs_l * current_a_prime_l

            if self.Sigma_inv is not None:
                Sigma_inv_eff = self.Sigma_inv.to(device=dev, dtype=dtype)
                if Sigma_inv_eff.ndim == 2:
                     grad_L_query = torch.matmul(Sigma_inv_eff, grad_L_query.transpose(0,1)).transpose(0,1)
                else: 
                    grad_L_query = torch.bmm(Sigma_inv_eff, grad_L_query.unsqueeze(-1)).squeeze(-1)

            w_ell = w_ell - effective_step_scalar * grad_L_query 

        y_pred_gd = torch.einsum('bd,bd->b', w_ell, X_query_b)
        return y_pred_gd, w_ell