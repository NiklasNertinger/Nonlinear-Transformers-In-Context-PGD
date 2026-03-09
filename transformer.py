"""
Contains:
1) A single-head or multi-head linear (optionally nonlinear) attention function.
2) A Transformer class for in-context learning.
3) A helper transformer_predict function to extract the model's test prediction.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def attention(P, Q, Z, activation=None):
    """
    Compute self-attention for a single head, thesis-aligned: P Z M sigma(Z^T Q Z).
    Z shape is (B, N_plus_1, D_plus_1) where N_plus_1 is sequence length, D_plus_1 is token dimension.
    P, Q are (D_plus_1, D_plus_1).
    """
    B, N_plus_1, D_plus_1 = Z.shape
    N_tokens = N_plus_1 - 1 # This is 'n' from the thesis (number of prompt examples)
    current_device = Z.device # Get device from Z for new tensors

    # Step 1: Calculate scores S_raw = Z^T Q Z (batch-wise)
    # Z is (B, N+1, D+1). Z[b, n, :] is z_n^T (row vector for token n).
    # S_raw[b, n, m] = z_n^T Q z_m
    S_raw = torch.einsum('BNi, ij, BMj -> BNM', Z, Q, Z) # (B, N+1, N+1)
    
    # Step 2: Apply activation: scores_activated = sigma(S_raw)
    scores_activated = activation(S_raw) if activation is not None else S_raw # (B, N+1, N+1)

    # Step 3: Create Causal Mask M (N+1, N+1) as per thesis: I_n with 0 at (N,N) for query pos
    # This means the (n+1)-th token (query token) does not contribute as a value when forming Z M
    M_causal_mask = torch.eye(N_plus_1, device=current_device, dtype=Z.dtype)
    if N_tokens >= 0: # Ensure N_tokens (n) is valid before indexing M
        M_causal_mask[N_tokens, N_tokens] = 0 # Mask out the query token itself from being a value in Z M sigma(...)
                                            # This corresponds to the (n+1)-th token (index n)

    # Step 4: Calculate Z_0 M sigma(Z_0^T Q Z_0)
    # Let Z_math = Z.transpose(-1, -2)  # (B, D+1, N+1) for thesis-like token columns
    # Z_math_masked_by_M = Z_math @ M_causal_mask  (B, D+1, N+1)
    # This is equivalent to Z[b,:,:].T @ M_causal_mask for each batch item b
    # Z_math_masked_by_M[b,d,n_col] = sum_k Z_math[b,d,k] * M_causal_mask[k, n_col]
    Z_math_masked_by_M = torch.einsum('BDN, NM -> BDM', Z.transpose(-1,-2), M_causal_mask) 
    
    # Term before P: (Z_0 M) @ sigma(Z_0^T Q Z_0)
    # Z_math_masked_by_M is (B, D+1, N+1)
    # scores_activated is (B, N+1, N+1)
    # Result should be (B, D+1, N+1)
    term_before_P = torch.einsum('BDN, BNM -> BDM', Z_math_masked_by_M, scores_activated)

    # Step 5: P @ term_before_P
    # P is (D+1, D+1)
    out_math_dims = torch.einsum('ik, BkN -> BiN', P, term_before_P) # (B, D+1, N+1)

    # Transpose back to code's Z dimension convention (tokens as rows)
    out_code_dims = out_math_dims.transpose(-1, -2) # (B, N+1, D+1)
    
    if N_tokens <= 0: # Avoid division by zero or negative if N_tokens (n) is 0 or less (e.g. only query token)
        # If N_tokens is 0, scaling is undefined by 1/n. Return unscaled or zeros.
        # The original code scaled by N (n_tokens). Let's be consistent.
        # If N_tokens = 0 (e.g. N_plus_1 = 1, only query), the sum in PGD is empty, so effectively 0 update.
        # Returning zeros matches this. If N_tokens=1, scale by 1.
        return torch.zeros_like(out_code_dims) 
        # Or handle based on specific desired behavior for n=0 case. For now, let's assume n >= 1 for meaningful scaling.
        # The dissertation usually implies n >= 1 for prompt examples.

    return out_code_dims / float(N_tokens)


class Transformer(nn.Module):
    """
    A multi-layer, multi-head Transformer with extended linear attention.

    Short:
      Stores parameters in allparam for P/Q, builds up attention across n_layer layers,
      n_head heads each, adding them residually.

    Longer:
      - allparam shape: (n_layer, n_head, 2, feature_dim+1, feature_dim+1).
      - forward pass: for each layer, sum attention heads -> residual connection.
      - activation can be linear, ALU, ReLU, or softmax.

    Attributes:
        n_layer: Number of self-attention layers.
        d: Feature dimension (excluding label dimension).
        activation_fn: Callable or None for the attn matrix transformation.
        act_str: String for the chosen activation name.
    """
    def __init__(self, n_layer, d, var, activation=None, alu_alpha=0.0, alu_beta=1.0):
        super().__init__()
        # allparam shape: (n_layer, 2, d + 1, d + 1)
        self.register_parameter(
            'allparam',
            nn.Parameter(torch.zeros(n_layer, 2, d + 1, d + 1))
        )
        with torch.no_grad():
            self.allparam.normal_(0, var)

        self.n_layer = n_layer
        self.d = d

        self.alu_alpha = alu_alpha
        self.alu_beta = alu_beta
        self.activation_choice = activation

        if self.activation_choice is None or self.activation_choice.lower() == 'linear':
            current_alpha_eff = 1.0
            current_beta_eff = 1.0
            def alu_linear_fn(x_tensor):
                return torch.where(x_tensor >= 0, current_beta_eff * x_tensor, current_alpha_eff * x_tensor)
            self.activation_fn = alu_linear_fn
            self.act_str = "linear_as_alu_1_1"
        elif self.activation_choice.lower() == "alu":
            current_alpha = self.alu_alpha
            current_beta = self.alu_beta
            def alu_fn(x_tensor):
                return torch.where(x_tensor >= 0, current_beta * x_tensor, current_alpha * x_tensor)
            self.activation_fn = alu_fn
            self.act_str = f"alu_a{self.alu_alpha}_b{self.alu_beta}"
        elif self.activation_choice.lower() == "softmax":
            self.activation_fn = lambda x_tensor: F.softmax(x_tensor, dim=-1)
            self.act_str = "softmax"
        elif self.activation_choice.lower() == "relu":
            current_alpha = 0.0
            current_beta = 1.0
            def relu_fn(x_tensor):
                return torch.where(x_tensor >= 0, current_beta * x_tensor, current_alpha * x_tensor)
            self.activation_fn = relu_fn
            self.act_str = "relu_as_alu_0_1"
        else:
            raise ValueError(f"Unknown activation: {self.activation_choice}")

    def forward(self, Z, output_all_Z_ell=False):
        """
        Forward pass over tokens (B, N+1, d+1).

        The last token is typically (x_test, 0).
        At each layer, we apply attention and add it (residual).
        NOTE: This is now a single-head transformer.

        Args:
            Z: (B, N+1, d+1) tokens. # d+1 here refers to self.d+1
            output_all_Z_ell (bool): If True, return all intermediate Z states.

        Returns:
            If output_all_Z_ell is False: (B, N+1, d+1) final tokens Z_L.
            If output_all_Z_ell is True: Tuple ((B, N+1, d+1) final tokens Z_L, list_of_Z_states)
                                         where list_of_Z_states contains Z_0, Z_1, ..., Z_L.
        """
        current_Z = Z
        all_Z_states = []
        if output_all_Z_ell:
            all_Z_states.append(current_Z.clone()) # Store Z_0

        for layer_idx in range(self.n_layer):
            Z_prev_loop = current_Z # This is Z_ell
            P_matrix = self.allparam[layer_idx, 0] 
            Q_matrix = self.allparam[layer_idx, 1] 
            
            residue = attention(P_matrix, Q_matrix, Z_prev_loop, activation=self.activation_fn)
            current_Z = Z_prev_loop + residue # This is Z_{ell+1}
            if output_all_Z_ell:
                all_Z_states.append(current_Z.clone()) # Store Z_{ell+1}
        
        if output_all_Z_ell:
            return current_Z, all_Z_states
        else:
            return current_Z

    def zero_p(self):
        """
        Zero out the P matrices in allparam (the "value" projection),
        typically for theoretical constraints on certain dims.
        Note: This zeros out the *entire* (d+1)x(d+1) P matrix.
        """
        with torch.no_grad():
            for layer_idx in range(self.n_layer):
                # No head loop, direct access for single head
                self.allparam[layer_idx, 0].zero_() # Zero out P_matrix for the layer


def transformer_predict(model, Z, layer_eval=None):
    """
    Convenience function: run model(Z) and extract test prediction as -output[:, -1, -1].
    Can predict from an intermediate layer state if layer_eval is specified.

    Args:
        model: The Transformer.
        Z: (B, N+1, d+1).
        layer_eval (int, optional): If None, use final layer output. 
                                  If int k, use state Z_k (0 <= k <= model.n_layer).
                                  Z_0 is input, Z_L is output of final layer L-1.

    Returns:
        (B,) test predictions (by convention: negative of final token's final coordinate).
    """
    if layer_eval is None:
        # Use final layer output
        output_final = model(Z, output_all_Z_ell=False)
        target_Z = output_final
    else:
        if not (0 <= layer_eval <= model.n_layer):
            raise ValueError(f"layer_eval must be between 0 and {model.n_layer} (inclusive). Got {layer_eval}")
        # Get all intermediate states
        _, all_Z_states = model(Z, output_all_Z_ell=True)
        # all_Z_states[k] is Z_k (state after k-1 layers, or input Z_0 if k=0)
        target_Z = all_Z_states[layer_eval] 
    
    return -target_Z[:, -1, -1]