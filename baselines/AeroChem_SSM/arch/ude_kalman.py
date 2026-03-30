"""
UDE-Kalman-Net: Universal Differential Equation + Neural Kalman Filter.

Autoregressive spatiotemporal forecasting for air quality.
Compatible with the BasicTS framework.

Architecture overview:
    1. Input normalization: RobustInputScaler (log1p + instance norm on covariates)
    2. Process model: UDEFunc — physics (Graph Laplacian + advection) + neural drift + SDE diffusion
    3. Measurement model: MambaBranch — S-Mamba encoder → (Z_obs, R_obs)
    4. Fusion: NeuralKalmanCell — per-step Kalman update (S⁺, P⁺)
    5. Output: output_decoder(S⁺) → prediction;  exp(clamp(var_decoder(P⁺.detach()))) → σ²

Adaptive virtual observation (paper Eq. 4–5):
    Z_obs,t = Z_base + α · tanh(S⁺_{t-1})
    R_obs,t = R_base · (1 + β · t / T_out)

Loss (paper Eq. 23):
    L = L_MAE + λ_nll · L_NLL + λ_phy · ‖F_drift‖²_F,   λ_nll = 0.01,  λ_phy = 1e-3

Sub-modules:
    losses.py        — gaussian_nll_loss, LAMBDA_NLL
    physics.py       — GraphLaplacian, AnisoAdvection, GatedChemReaction, UDEFunc
    preprocessing.py — RobustInputScaler
    measurement.py   — MambaBranch
    kalman.py        — NeuralKalmanCell
"""

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from .losses       import gaussian_nll_loss, LAMBDA_NLL, LAMBDA_PHY
from .physics      import GraphLaplacian, AnisoAdvection, GatedChemReaction, UDEFunc
from .preprocessing import RobustInputScaler
from .measurement  import MambaBranch
from .kalman       import NeuralKalmanCell


class UDEKalmanForecaster(nn.Module):
    """
    Main UDE-Kalman-Net forecaster compatible with BasicTS.

    BasicTS integration:
        - forward() returns {'prediction': ..., 'sigma2': ...}
        - SimpleTimeSeriesForecastingRunner uses inspect.signature to match keys
          to the combined_mae_nll_loss(prediction, target, sigma2, null_val) arguments
        - return_uncertainty=True returns tuple (pred, sigma2) for train_with_warmstart.py
    """

    def __init__(
        self,
        # BasicTS required
        seq_len: int,
        pred_len: int,
        num_nodes: int,
        input_dim: int,
        output_dim: int,
        # UDE parameters
        state_dim: int = 8,
        ude_hidden_dim: int = 64,
        physics_weight: float = 0.1,
        adjacency_path: Optional[str] = None,
        # S-Mamba / backbone parameters
        backbone_type: str = 'mamba',
        d_model: int = 64,
        d_state: int = 16,
        d_ff: int = 128,
        e_layers: int = 2,
        embed: str = 'timeF',
        freq: str = 'h',
        time_of_day_size: int = 24,
        use_norm: bool = True,
        activation: str = 'gelu',
        # Solver
        dropout: float = 0.1,
        solver_dt: float = 1.0,
        solver_method: str = 'euler',
        **kwargs,
    ):
        super(UDEKalmanForecaster, self).__init__()

        self.seq_len       = seq_len
        self.pred_len      = pred_len
        self.num_nodes     = num_nodes
        self.input_dim     = input_dim
        self.output_dim    = output_dim
        self.state_dim     = state_dim
        self.solver_dt     = solver_dt
        self.solver_method = solver_method
        self.d_model       = d_model
        self.backbone_type = str(backbone_type).lower()

        self.input_scaler = RobustInputScaler(
            num_features=input_dim,
            emission_indices=[14, 15, 16, 17, 18],
            temporal_indices=[10, 11, 12, 13],
            eps=1e-5,
        )

        self.input_encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, state_dim),
        )

        self.ude_func = UDEFunc(
            num_nodes=num_nodes,
            state_dim=state_dim,
            hidden_dim=ude_hidden_dim,
            adjacency_path=adjacency_path,
            physics_weight=physics_weight,
            dropout=dropout,
        )

        self.mamba_branch = MambaBranch(
            seq_len=seq_len,
            input_dim=input_dim,
            state_dim=state_dim,
            num_nodes=num_nodes,
            backbone_type=self.backbone_type,
            d_model=d_model,
            d_state=d_state,
            e_layers=e_layers,
            d_ff=d_ff,
            dropout=dropout,
            embed=embed,
            freq=freq,
            time_of_day_size=time_of_day_size,
            use_norm=use_norm,
            activation=activation,
        )

        self.kalman_cell = NeuralKalmanCell(
            state_dim=state_dim,
            num_nodes=num_nodes,
        )

        self.output_decoder = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim),
        )

        self.variance_estimator = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.Softplus(),
        )

        # σ²_t = exp(clamp(D_var(P⁺_t), -6, 3.5))  — log-space parameterization.
        # Compared to Softplus, this bounds σ² ∈ [e^{-6}, e^{3.5}] ≈ [0.002, 33.1]
        # and keeps the gradient ∂NLL/∂(log σ²) = ½ − (X−Ŷ)²/(2σ²) in a stable range.
        self.var_decoder = nn.Linear(state_dim, output_dim)

        # Adaptive virtual observation scalars (paper Eq. 4–5)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.beta  = nn.Parameter(torch.tensor(0.1))

    def solve_ude_step(
        self,
        initial_state: torch.Tensor,
        dt: float,
        context_step: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One-step UDE integration.

        Args:
            initial_state: (B, N, state_dim) — S⁺_{t-1}
            dt:            time delta (hours)
            context_step:  (B, N, C)  — covariate slice at time t, or None

        Returns:
            next_state:  (B, N, state_dim) — S⁻_t
            process_var: (B, N, state_dim) — P⁻_t = Softplus(V(S⁻_t)) + 1e-4
            drift_reg:   scalar            — mean squared drift norm ‖f(S)‖₂²
        """
        self.ude_func.set_context(context_step)

        if self.solver_method == 'sde':
            try:
                import torchsde
                B, N, D = initial_state.shape
                x0 = initial_state.reshape(B * N, D)
                ts = torch.tensor([0.0, dt], device=initial_state.device)
                xs = torchsde.sdeint(self.ude_func, x0, ts, method='euler', dt=dt / 4)
                next_state = xs[-1].reshape(B, N, D)
                drift_reg = torch.tensor(0.0, device=initial_state.device,
                                         dtype=initial_state.dtype)
            except ImportError:
                print("[WARNING] torchsde not installed, falling back to Euler.")
                next_state, drift_reg = self._euler_step(initial_state, dt)
        else:
            next_state, drift_reg = self._euler_step(initial_state, dt)

        self.ude_func.set_context(None)

        process_var = self.variance_estimator(next_state) + 1e-4
        return next_state, process_var, drift_reg

    def _euler_step(self, x: torch.Tensor, dt: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Euler-Maruyama integration step.

        x_{t+1} = x_t + f(x_t)·dt + g(x_t)·√dt·ξ,   ξ ~ N(0, I)

        Returns:
            x_next:    (B, N, state_dim)
            drift_reg: scalar — mean squared L2 norm of f(x_t) for physics regularization
        """
        B, N, D = x.shape
        x_flat = x.reshape(B * N, D)
        t      = torch.zeros(1, device=x.device)

        drift     = self.ude_func.f(t, x_flat)
        diffusion = self.ude_func.g(t, x_flat)
        noise     = torch.randn_like(x_flat)

        x_next    = x_flat + drift * dt + diffusion * (dt ** 0.5) * noise
        # Hard clip prevents state explosion across 216 Euler steps.
        # Threshold of 5 is intentionally conservative — latent states from
        # input_encoder(last_obs) are well within ±2 after LayerNorm.
        x_next    = torch.clamp(x_next, min=-5.0, max=5.0)
        drift_reg = drift.pow(2).mean()
        return x_next.reshape(B, N, D), drift_reg

    def _get_mamba_hidden(
        self,
        history_data: torch.Tensor,
        future_data: torch.Tensor,
        batch_seen: int,
        epoch: int,
        train: bool,
    ) -> torch.Tensor:
        """Extract backbone hidden representation (B, N, d_model)."""
        return self.mamba_branch.encode(
            history_data=history_data,
            future_data=future_data,
            batch_seen=batch_seen,
            epoch=epoch,
            train=train,
        )

    def forward(
        self,
        history_data: torch.Tensor,
        future_data: Optional[torch.Tensor] = None,
        batch_seen: int = 0,
        epoch: int = 0,
        train: bool = True,
        return_uncertainty: bool = False,
        **kwargs,
    ) -> Union[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """
        Autoregressive Kalman decoding over pred_len steps.

        Normalization contract:
            - BasicTS ZScoreScaler normalizes channel 0 (PM2.5) BEFORE this call.
            - Channels 1–18 are raw; RobustInputScaler handles them here.
            - Output is in the same normalized space as channel 0.
            - BasicTS inverse_transforms the output AFTER this call.

        Args:
            history_data: (B, seq_len, N, input_dim)
            future_data:  (B, pred_len, N, input_dim) or None
            batch_seen:   iteration counter (for compatibility)
            epoch:        epoch counter (for compatibility)
            train:        training flag (for compatibility)
            return_uncertainty: if True returns (pred, sigma2) tuple
                               (used by train_with_warmstart.py)

        Returns:
            dict {'prediction': (B, T, N, output_dim), 'sigma2': (B, T, N, output_dim)}
            — or tuple (pred, sigma2) when return_uncertainty=True
        """
        B, L_in, N, C = history_data.shape
        assert L_in == self.seq_len,  f"Input length {L_in} != seq_len {self.seq_len}"
        assert N == self.num_nodes,   f"Num nodes {N} != num_nodes {self.num_nodes}"
        assert C == self.input_dim,   f"Input dim {C} != input_dim {self.input_dim}"

        history_data = self.input_scaler(history_data)
        if future_data is not None:
            future_data = self.input_scaler(future_data)

        last_obs      = history_data[:, -1, :, :].clone()
        current_state = self.input_encoder(last_obs)

        if future_data is None:
            future_data_for_mamba = torch.zeros(B, 1, N, C,
                                                device=history_data.device,
                                                dtype=history_data.dtype)
        else:
            future_data_for_mamba = future_data[:, :1, :, :].clone()
            future_data_for_mamba[..., 0] = 0.0  # mask target channel

        mamba_hidden = self._get_mamba_hidden(
            history_data, future_data_for_mamba, batch_seen, epoch, train
        )
        z_base = self.mamba_branch.measurement_head(mamba_hidden)   # (B, N, state_dim)
        r_base = self.mamba_branch.uncertainty_head(mamba_hidden) + 1e-4

        predictions:     list[torch.Tensor] = []
        var_predictions: list[torch.Tensor] = []
        drift_reg_sum = torch.tensor(0.0, device=history_data.device, dtype=history_data.dtype)

        for t in range(self.pred_len):
            if future_data is not None and future_data.shape[1] >= (t + 1):
                context_step = future_data[:, t, :, :]
            else:
                context_step = last_obs

            prior_mean, prior_var, drift_reg_step = self.solve_ude_step(
                current_state, self.solver_dt, context_step=context_step
            )
            drift_reg_sum = drift_reg_sum + drift_reg_step

            # Adaptive virtual observation (paper Eq. 4–5)
            z_obs = z_base + torch.tanh(current_state) * self.alpha
            r_obs = r_base * (1.0 + self.beta * t / self.pred_len)

            posterior_mean, posterior_var = self.kalman_cell(
                prior_mean=prior_mean,
                prior_var=prior_var,
                measurement=z_obs,
                measurement_var=r_obs,
            )

            current_state = posterior_mean

            predictions.append(self.output_decoder(current_state))

            # σ²: detach P⁺ so that NLL gradients do not flow back through the
            # Kalman variance chain (P⁺ → P⁻ → Euler → drift_net) during BPTT.
            # The var_decoder head still receives NLL gradients directly and trains
            # normally; only the 216-step path is severed to prevent gradient explosion.
            log_sigma2 = torch.clamp(self.var_decoder(posterior_var.detach()),
                                     min=-6.0, max=3.5)
            var_predictions.append(torch.exp(log_sigma2))

        predictions  = torch.stack(predictions,  dim=1)
        sigma2_preds = torch.stack(var_predictions, dim=1)

        assert predictions.shape == (B, self.pred_len, N, self.output_dim), \
            f"Output shape {predictions.shape} != ({B}, {self.pred_len}, {N}, {self.output_dim})"

        drift_reg = drift_reg_sum / self.pred_len

        if return_uncertainty:
            return predictions, sigma2_preds
        return {'prediction': predictions, 'sigma2': sigma2_preds, 'drift_reg': drift_reg}


__all__ = [
    'gaussian_nll_loss', 'LAMBDA_NLL', 'LAMBDA_PHY',
    'GraphLaplacian', 'AnisoAdvection', 'GatedChemReaction', 'UDEFunc',
    'RobustInputScaler',
    'MambaBranch',
    'NeuralKalmanCell',
    'UDEKalmanForecaster',
]
