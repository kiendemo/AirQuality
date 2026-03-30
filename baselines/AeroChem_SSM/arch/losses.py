"""
Loss functions for UDE-Kalman-Net.

Gaussian NLL (paper Eq. 22):
    L_NLL(Ŷ_t, σ²_t, X_t) = ½·log(σ²_t) + (X_t − Ŷ_t)² / (2·σ²_t)

Combined loss (paper Eq. 23):
    L = L_MAE + λ_nll · L_NLL + λ_phy · ‖F_drift‖²_F

Numerical stability:
    σ² is produced via exp(clamp(D_var(P⁺), -6, 3.5)) in the model, giving
    σ² ∈ [e^{-6}, e^{3.5}] ≈ [0.002, 33.1].  We additionally clamp here to
    guard against any residual numerical drift.
"""

import math
import torch

# λ_nll: weight of the heteroscedastic NLL uncertainty term (paper Eq. 23).
# Set to 0.01 so the NLL gradient is an order of magnitude smaller than MAE,
# preventing the log(σ²) term from dominating and causing forward-pass NaN.
LAMBDA_NLL = 0.01

# λ_phy: physics regularization weight — penalizes large drift magnitudes
# to keep the neural correction term small relative to the physics prior
LAMBDA_PHY = 1e-3


def gaussian_nll_loss(
    pred: torch.Tensor,
    sigma2: torch.Tensor,
    target: torch.Tensor,
    null_val: float = float('nan'),
) -> torch.Tensor:
    """
    Heteroscedastic Gaussian Negative Log-Likelihood.

    L_NLL(Ŷ_t, σ²_t, X_t) = ½·log(σ²_t) + (X_t − Ŷ_t)² / (2·σ²_t)

    Args:
        pred:     (B, T, N, output_dim) — posterior mean Ŷ_t = D_out(S⁺_t)
        sigma2:   (B, T, N, output_dim) — observation variance σ²_t from var_decoder
        target:   (B, T, N, output_dim) — ground truth X_t
        null_val: value treated as missing (masked out)
    """
    # Double-clamp: model produces σ² in [0.002, 33.1] via log-space;
    # clamp here as a safety net against edge cases.
    sigma2 = torch.clamp(sigma2, min=1e-4, max=50.0)
    if isinstance(null_val, float) and math.isnan(null_val):
        mask = ~torch.isnan(target)
    else:
        mask = (target != null_val)
    nll = 0.5 * torch.log(sigma2) + 0.5 * (target - pred) ** 2 / sigma2
    return (nll * mask.float()).sum() / (mask.float().sum() + 1e-8)


__all__ = ['gaussian_nll_loss', 'LAMBDA_NLL', 'LAMBDA_PHY']
