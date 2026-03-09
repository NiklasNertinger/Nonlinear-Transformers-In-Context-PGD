"""
High-level orchestration of multi-run experiments:
1) Building folder names & condition number info.
2) Running multiple seeds/configs, aggregating logs.
3) Plotting aggregate metrics across seeds.
"""


import os
import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import csv
import random

from transformer import Transformer
from training import train_transformer_model
from data import random_orthogonal, generate_linear_regression_data


#############################
# Main Experiment Setup Utilities (Kept)
#############################

def construct_sigma_and_inverse(d, eigenvalues_list, device, diagonal_covariance):
    """
    Build Sigma = U * diag(eigenvalues) * U^T and Sigma_inv from random orthogonal U.

    Args:
        d: Feature dimension.
        eigenvalues_list: e.g. [2.0, 1.0, 0.5,...].
        device: Torch device.
        diagonal_covariance: True for Sigma diagonal matrix

    Returns:
        Sigma, Sigma_inv (both d x d),
        eig_tensor (the diag of eigenvalues).
    """
    eig_tensor = torch.tensor(eigenvalues_list, dtype=torch.float32, device=device)
    Lambda = torch.diag(eig_tensor)
    if diagonal_covariance:
        U = torch.eye(d, device=device)
    else:
        U = random_orthogonal(d, device=device)
    Sigma = U @ Lambda @ U.t()
    Lambda_inv = torch.diag(1.0 / eig_tensor)
    Sigma_inv = U @ Lambda_inv @ U.t()
    return Sigma, Sigma_inv, eig_tensor


def setup_data_generator(B, N, d, Sigma, noise_variance, device):
    """
    Create a closure that returns (Z, y_test) using generate_linear_regression_data
    with the given Sigma.

    Args:
        B: Training batch size.
        N: Number of tokens.
        d: Feature dimension.
        Sigma: Covariance matrix.
        noise_variance: Variance of additive noise.
        device: Torch device.

    Returns:
        data_gen function with no args that returns Z, y_test each call.
    """
    def data_gen():
        Z, y_test = generate_linear_regression_data(
            batch_size=B,
            num_tokens=N,
            feature_dim=d,
            sigma=Sigma,
            noise_variance=noise_variance,
            device=device
        )
        return Z, y_test
    return data_gen


def save_lambda_csv_if_exists(out_folder, all_logs):
    """
    If 'Lambda' is in the first log, save it as Lambda.csv.

    Args:
        out_folder: folder to save.
        all_logs: list of logs, possibly containing 'Lambda'.
    """
    # If 'Lambda' is in the first log and all_logs is not empty
    if all_logs and 'Lambda' in all_logs[0]:
        lamb = np.array(all_logs[0]['Lambda'])
        np.savetxt(os.path.join(out_folder, "Lambda.csv"), lamb, delimiter=",")