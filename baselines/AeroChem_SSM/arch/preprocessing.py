"""
Input preprocessing for UDE-Kalman-Net.

RobustInputScaler handles the heterogeneous feature scales in KnowAirV2:
    - Channel 0 (PM2.5):        pass-through (already Z-score normalized by BasicTS)
    - Channels 1–9 (Met vars):  instance normalization per sample
    - Channels 10–13 (Temporal): pass-through (S-Mamba uses floor division on them)
    - Channels 14–18 (Emissions): log1p transform + instance normalization

Instance normalization is applied per-sample (not per-batch) for stability with
outlier-heavy emission distributions.
"""

import torch
import torch.nn as nn


class RobustInputScaler(nn.Module):
    """
    Robust per-sample normalization for mixed-scale features.

    Critical design decisions:
    1. Channel 0 passes through because BasicTS ZScoreScaler already normalizes it.
    2. Temporal features (10–13) pass through because S-Mamba uses floor division
       on them for positional embedding — normalizing would break the embedding.
    3. Emission channels (14–18) receive log1p before instance norm to compress the
       heavy-tailed [0, 100k+] distribution to ≈ [0, 11.5], then instance-normalize.
    4. Learnable affine (γ, β) applied only to normalized channels.
    """

    def __init__(
        self,
        num_features: int,
        emission_indices: list = [14, 15, 16, 17, 18],
        temporal_indices: list = [10, 11, 12, 13],
        eps: float = 1e-5,
    ):
        """
        Args:
            num_features:     Total number of input feature channels (C).
            emission_indices: Indices of emission channels (log1p + instance norm).
            temporal_indices: Indices of temporal channels (pass-through).
            eps:              Numerical stability constant for variance.
        """
        super(RobustInputScaler, self).__init__()
        self.num_features     = num_features
        self.emission_indices = emission_indices
        self.temporal_indices = temporal_indices
        self.eps              = eps

        # Boolean mask: True for channels that will be normalized
        mask = torch.ones(num_features, dtype=torch.bool)
        mask[0] = False
        for idx in temporal_indices:
            if 0 <= idx < num_features:
                mask[idx] = False
        self.register_buffer('normalize_mask', mask)

        num_normalized = int(mask.sum().item())
        self.num_normalized_channels = num_normalized

        # Learnable affine parameters for normalized channels
        self.gamma = nn.Parameter(torch.ones(1, 1, 1, num_normalized))
        self.beta  = nn.Parameter(torch.zeros(1, 1, 1, num_normalized))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, C)
        Returns:
            scaled: (B, T, N, C)  — same shape, covariate channels normalized
        """
        B, T, N, C = x.shape
        assert C == self.num_features, f"Expected {self.num_features} features, got {C}"

        # Partition channels
        pass_through_channels  = []   # list of (original_c_idx, tensor [B,T,N,1])
        normalize_channel_data = []   # list of tensor [B,T,N,1], same ordering
        normalize_c_indices    = []   # original channel indices for normalized channels

        for c in range(C):
            if self.normalize_mask[c]:
                normalize_channel_data.append(x[..., c:c+1])
                normalize_c_indices.append(c)
            else:
                pass_through_channels.append((c, x[..., c:c+1]))

        if len(normalize_channel_data) == 0:
            return x

        # Apply log1p to emission channels BEFORE concatenating (avoids in-place on autograd tensor)
        emission_set = set(self.emission_indices)
        processed = []
        for i, orig_c in enumerate(normalize_c_indices):
            ch = normalize_channel_data[i]  # (B, T, N, 1)
            if orig_c in emission_set:
                ch = torch.log1p(ch.clamp(min=0.0))
            processed.append(ch)

        # Stack into (B, T, N, num_normalized)
        data_norm = torch.cat(processed, dim=-1)

        # Instance normalization: statistics over (T, N) per sample
        data_flat = data_norm.view(B, T * N, -1)           # (B, T*N, K)
        mean      = data_flat.mean(dim=1, keepdim=True)    # (B, 1, K)
        var       = data_flat.var(dim=1, keepdim=True, unbiased=False)
        std       = torch.sqrt(var + self.eps)
        data_flat = (data_flat - mean) / std
        data_norm = data_flat.view(B, T, N, -1)            # (B, T, N, K)

        # Learnable affine
        data_norm = data_norm * self.gamma + self.beta

        # Reconstruct full tensor in original channel order
        all_channels = pass_through_channels + list(zip(normalize_c_indices,
                                                        data_norm.unbind(dim=-1)))
        all_channels.sort(key=lambda pair: pair[0])
        return torch.cat([ch.unsqueeze(-1) if ch.dim() == 3 else ch
                          for _, ch in all_channels], dim=-1)


__all__ = ['RobustInputScaler']
