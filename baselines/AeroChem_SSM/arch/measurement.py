"""
Measurement model for UDE-Kalman-Net.

MambaBranch wraps S-Mamba (or LSTM for ablation) as the virtual sensor Z_obs, R_obs.
It encodes the full history window into a latent representation (B, N, d_model) and
applies two heads:
    - measurement_head:  Z_obs = Linear(d_model → state_dim)          — predicted observation
    - uncertainty_head:  R_obs = Softplus(Linear(d_model → state_dim)) — measurement noise

The S-Mamba encoder hidden state is captured via a forward hook registered at init.
"""

import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn as nn


# Lazy singleton for S_Mamba class (avoids repeated sys.path manipulation)
_BASELINES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')
_S_Mamba = None


def _get_s_mamba():
    global _S_Mamba
    if _S_Mamba is None:
        baselines = os.path.join(_BASELINES_DIR, 'baselines')
        if baselines not in sys.path:
            sys.path.insert(0, baselines)
        from S_Mamba.arch.s_mamba_arch import S_Mamba as _cls
        _S_Mamba = _cls
    return _S_Mamba


class MambaBranch(nn.Module):
    """
    Data-driven measurement model using S-Mamba or LSTM backbone.

    Outputs Z_obs (B, N, state_dim) and R_obs (B, N, state_dim).
    The encode() method returns the raw backbone hidden state (B, N, d_model)
    for use in the adaptive virtual observation scheme (paper Eq. 4–5).

    S-Mamba note: pred_len=1 is used because only the encoder hidden state matters;
    the projection head output is discarded. The encoder hidden is captured via a
    forward hook on self.s_mamba.encoder.
    """

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        state_dim: int,
        num_nodes: int,
        backbone_type: str = 'mamba',
        d_model: int = 64,
        d_state: int = 16,
        e_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        embed: str = 'timeF',
        freq: str = 'h',
        time_of_day_size: int = 24,
        use_norm: bool = True,
        activation: str = 'gelu',
    ):
        super(MambaBranch, self).__init__()
        self.seq_len      = seq_len
        self.input_dim    = input_dim
        self.state_dim    = state_dim
        self.num_nodes    = num_nodes
        self.d_model      = d_model
        self.backbone_type = str(backbone_type).lower()

        self.encoder_hidden_cache: Optional[torch.Tensor] = None

        if self.backbone_type == 'mamba':
            self.s_mamba = _get_s_mamba()(
                seq_len=seq_len,
                pred_len=1,
                d_model=d_model,
                d_state=d_state,
                d_ff=d_ff,
                e_layers=e_layers,
                dropout=dropout,
                activation=activation,
                use_norm=use_norm,
                embed=embed,
                freq=freq,
                time_of_day_size=time_of_day_size,
            )

            def _capture_encoder_output(module, input, output):
                self.encoder_hidden_cache = output[0]  # (B, N+tokens, d_model)

            if hasattr(self.s_mamba, 'encoder'):
                self.s_mamba.encoder.register_forward_hook(_capture_encoder_output)

        elif self.backbone_type == 'lstm':
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=d_model,
                num_layers=e_layers,
                dropout=dropout if e_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=False,
            )
        else:
            raise ValueError(
                f"Unsupported backbone_type: '{backbone_type}'. Use 'mamba' or 'lstm'."
            )

        self.measurement_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, state_dim),
        )

        self.uncertainty_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, state_dim),
            nn.Softplus(),
        )

    def encode(
        self,
        history_data: torch.Tensor,
        future_data: Optional[torch.Tensor] = None,
        batch_seen: int = 0,
        epoch: int = 0,
        train: bool = True,
    ) -> torch.Tensor:
        """
        Return backbone hidden representation: (B, N, d_model).

        Args:
            history_data: (B, L, N, C)
            future_data:  (B, 1, N, C) — dummy placeholder for S-Mamba decoder token
        """
        B, L, N, C = history_data.shape
        assert N == self.num_nodes and C == self.input_dim

        if self.backbone_type == 'mamba':
            if future_data is None:
                future_data = torch.zeros(B, 1, N, C,
                                          device=history_data.device,
                                          dtype=history_data.dtype)
            self.s_mamba(
                history_data=history_data,
                future_data=future_data,
                batch_seen=batch_seen,
                epoch=epoch,
                train=train,
            )
            if self.encoder_hidden_cache is None:
                raise RuntimeError(
                    "Encoder hidden cache is None — forward hook may not be working."
                )
            return self.encoder_hidden_cache[:, :N, :]  # (B, N, d_model)

        # LSTM: reshape to (B*N, L, C) → take last hidden state
        x      = history_data.reshape(B * N, L, C)
        out, _ = self.lstm(x)                         # (B*N, L, d_model)
        return out[:, -1, :].reshape(B, N, self.d_model)

    def forward(
        self,
        history_data: torch.Tensor,
        future_data: Optional[torch.Tensor] = None,
        batch_seen: int = 0,
        epoch: int = 0,
        train: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            z_obs: (B, N, state_dim) — predicted measurement
            r_obs: (B, N, state_dim) — measurement variance R (positive)
        """
        B, _, N, _ = history_data.shape
        hidden = self.encode(history_data, future_data, batch_seen, epoch, train)

        z_obs = self.measurement_head(hidden)
        r_obs = self.uncertainty_head(hidden) + 1e-4

        assert z_obs.shape == (B, N, self.state_dim)
        assert r_obs.shape == (B, N, self.state_dim)

        return z_obs, r_obs


__all__ = ['MambaBranch']
