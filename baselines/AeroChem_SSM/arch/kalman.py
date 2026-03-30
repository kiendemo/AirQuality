"""
Neural Kalman Cell for UDE-Kalman-Net.

One-step Kalman update:
    K  = P⁻ / (P⁻ + R + ε)          — Kalman gain (clamped to [0, 1])
    ν  = Z_obs − S⁻ + 0.1 · δ(S⁻, Z_obs)  — innovation with neural correction
    S⁺ = S⁻ + K · ν                  — posterior mean
    P⁺ = (1 − K) · P⁻               — posterior variance (clamped from below)

The neural gain correction δ(S⁻, Z_obs) = Tanh(Linear([S⁻, Z_obs])) adds a small
learnable correction to the raw innovation (initialized near zero via random Linear init).
"""

from typing import Tuple

import torch
import torch.nn as nn


class NeuralKalmanCell(nn.Module):
    """
    One-step neural Kalman update cell.

    Implements the Kalman filter update equations with a learned innovation correction.
    All tensors are (B, N, state_dim) — per-node diagonal covariance.
    """

    def __init__(self, state_dim: int, num_nodes: int):
        super(NeuralKalmanCell, self).__init__()
        self.state_dim = state_dim
        self.num_nodes = num_nodes

        # Neural correction to innovation: δ = Tanh(W·[S⁻, Z_obs])
        self.gain_correction = nn.Sequential(
            nn.Linear(state_dim * 2, state_dim),
            nn.Tanh(),
        )

    def forward(
        self,
        prior_mean: torch.Tensor,
        prior_var: torch.Tensor,
        measurement: torch.Tensor,
        measurement_var: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            prior_mean:      (B, N, state_dim) — S⁻ from UDE step
            prior_var:       (B, N, state_dim) — P⁻ from UDE step
            measurement:     (B, N, state_dim) — Z_obs from MambaBranch
            measurement_var: (B, N, state_dim) — R from MambaBranch

        Returns:
            posterior_mean: (B, N, state_dim) — S⁺
            posterior_var:  (B, N, state_dim) — P⁺
        """
        # Kalman gain K = P⁻ / (P⁻ + R)
        kalman_gain = prior_var / (prior_var + measurement_var + 1e-6)
        kalman_gain = torch.clamp(kalman_gain, min=0.0, max=1.0)

        # Innovation with neural correction
        innovation = measurement - prior_mean
        context    = torch.cat([prior_mean, measurement], dim=-1)
        innovation = innovation + 0.1 * self.gain_correction(context)

        # Posterior update
        posterior_mean = prior_mean + kalman_gain * innovation
        posterior_var  = torch.clamp((1.0 - kalman_gain) * prior_var, min=1e-6)

        return posterior_mean, posterior_var


__all__ = ['NeuralKalmanCell']
