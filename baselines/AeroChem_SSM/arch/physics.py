"""
Physics components for UDE-Kalman-Net.

Components:
    - GraphLaplacian: Normalized graph Laplacian for spatial diffusion (L = I - D^{-1/2} A D^{-1/2})
    - AnisoAdvection: Wind-driven anisotropic advection (edge weights from wind · e_ij dot product)
    - GatedChemReaction: Meteorology-gated attention reaction (zero-init safe mode)
    - UDEFunc: Full UDE drift f(t,x) and diffusion g(t,x) combining all physics terms

SDE form (Ito):
    dS = f(S)dt + g(S)dW
    f(S) = -λ₁·L·S + NN(S) + λ₂·A_wind(S) + R_chem(S, E, M)
    g(S) = σ_net(S) · 0.1
"""

import csv
import pickle
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(x: float) -> float:
    """Inverse of softplus: softplus(z) = log(1+exp(z)) → z = log(exp(x)-1)."""
    if x <= 0:
        return -30.0
    return float(np.log(np.expm1(x))) if x > 1e-6 else float(np.log(x + 1e-12))


class GraphLaplacian(nn.Module):
    """
    Normalized Graph Laplacian for spatial diffusion modeling.

    L = I - D^{-1/2} A D^{-1/2}

    Registered as a non-trainable buffer. Self-loops are added before normalization
    to ensure connectivity, following standard GCN convention (Kipf & Welling 2017).
    """

    def __init__(self, adjacency_path: str, num_nodes: int):
        super(GraphLaplacian, self).__init__()
        self.num_nodes = num_nodes

        try:
            with open(adjacency_path, 'rb') as f:
                adj_mx = pickle.load(f)

            if isinstance(adj_mx, np.ndarray):
                adj_mx = torch.from_numpy(adj_mx).float()
            elif not isinstance(adj_mx, torch.Tensor):
                adj_mx = torch.tensor(adj_mx, dtype=torch.float32)

            if adj_mx.shape[0] != num_nodes:
                print(f"[WARNING] Adjacency matrix shape {adj_mx.shape} doesn't match "
                      f"num_nodes {num_nodes}; falling back to identity.")
                adj_mx = torch.eye(num_nodes, dtype=torch.float32)
        except Exception:
            print(f"[WARNING] Could not load adjacency from {adjacency_path}, using identity.")
            adj_mx = torch.eye(num_nodes, dtype=torch.float32)

        adj_mx = adj_mx + torch.eye(num_nodes)
        degree = adj_mx.sum(dim=1)
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0

        D_inv_sqrt = torch.diag(d_inv_sqrt)
        norm_adj = D_inv_sqrt @ adj_mx @ D_inv_sqrt
        laplacian = torch.eye(num_nodes) - norm_adj

        self.register_buffer('laplacian', laplacian)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, C) → L·x: (B, N, C)"""
        return torch.matmul(self.laplacian, x)



class AnisoAdvection(nn.Module):
    """
    Wind-driven anisotropic advection operator.

    Computes dynamic edge weights w_ij = ReLU(v_i · e_ij), where e_ij is the
    unit direction from node i to node j, and v_i is the wind vector at node i.
    The contribution to node i from its neighbors is then aggregated and subtracted
    (random-walk Laplacian), scaled by learnable λ₂ = Softplus(λ₂_raw).

    If node coordinates are unavailable, returns zeros (preserves baseline behavior).
    """

    def __init__(
        self,
        adjacency_path: str,
        num_nodes: int,
        node_coords_path: Optional[str] = None,
        lambda2_init: float = 1e-5,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.eps = eps

        raw_init = _inv_softplus(lambda2_init)
        self._lambda2_raw = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))

        try:
            with open(adjacency_path, "rb") as f:
                adj = pickle.load(f)
            if isinstance(adj, np.ndarray):
                adj = torch.from_numpy(adj).float()
            elif not isinstance(adj, torch.Tensor):
                adj = torch.tensor(adj, dtype=torch.float32)
            if adj.shape[0] != num_nodes:
                raise ValueError(f"adj shape {tuple(adj.shape)} != ({num_nodes},{num_nodes})")
        except Exception:
            self._init_disabled()
            return

        nz = (adj > 0).nonzero(as_tuple=False)
        nz = nz[nz[:, 0] != nz[:, 1]]
        if nz.numel() == 0:
            self._init_disabled()
            return

        src_idx = nz[:, 0].long()
        dst_idx = nz[:, 1].long()

        # Auto-detect coords for KnowAirV2-BTHSA (228 stations)
        import os
        if node_coords_path is None:
            auto = os.path.join("datasets", "KnowAirV2", "stations_bthsa.csv")
            if os.path.exists(auto) and num_nodes == 228:
                node_coords_path = auto

        coords = None
        if node_coords_path is not None and os.path.exists(node_coords_path):
            try:
                lon_lat = []
                with open(node_coords_path, "r", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        lon_lat.append((float(row["lon"]), float(row["lat"])))
                if len(lon_lat) == num_nodes:
                    coords = torch.tensor(lon_lat, dtype=torch.float32)  # (N,2)
            except Exception:
                coords = None

        if coords is None:
            self._init_disabled()
            return

        d = coords[dst_idx] - coords[src_idx]                     # (E,2)
        norm = torch.norm(d, dim=-1, keepdim=True).clamp_min(eps)
        e_ij = d / norm                                            # (E,2)

        self.register_buffer("_enabled", torch.tensor(True))
        self.register_buffer("src_idx", src_idx)
        self.register_buffer("dst_idx", dst_idx)
        self.register_buffer("e_ij", e_ij)
        self._warned = False

    def _init_disabled(self) -> None:
        self.register_buffer("_enabled", torch.tensor(False))
        self.register_buffer("src_idx", torch.zeros(1, dtype=torch.long))
        self.register_buffer("dst_idx", torch.zeros(1, dtype=torch.long))
        self.register_buffer("e_ij", torch.zeros(1, 2, dtype=torch.float32))
        self._warned = False

    @property
    def lambda2(self) -> torch.Tensor:
        return F.softplus(self._lambda2_raw)

    def forward(self, x: torch.Tensor, wind_vec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:        (B, N, D)
            wind_vec: (B, N, 2) — wind (u, v) components
        Returns:
            adv_term: (B, N, D)  — −λ₂ · L_rw · x
        """
        if not bool(self._enabled.item()):
            if not self._warned:
                print("[WARNING] AnisoAdvection disabled (missing coords/adj). Returning zeros.")
                self._warned = True
            return torch.zeros_like(x)

        B, N, D = x.shape
        assert N == self.num_nodes, f"AnisoAdvection expected N={self.num_nodes}, got {N}"

        src, dst, e_ij = self.src_idx, self.dst_idx, self.e_ij  # (E,), (E,), (E,2)
        E = src.numel()

        v_src = wind_vec[:, src, :]                                  # (B,E,2)
        dot   = (v_src * e_ij.unsqueeze(0)).sum(dim=-1)              # (B,E)
        w     = F.relu(dot)                                          # (B,E)

        idx_src  = src.unsqueeze(0).expand(B, E)                     # (B,E)
        deg      = torch.zeros(B, N, device=x.device, dtype=x.dtype)
        deg.scatter_add_(dim=1, index=idx_src, src=w.to(dtype=x.dtype))

        deg_src = deg.gather(dim=1, index=idx_src).clamp_min(self.eps)   # (B,E)
        w_norm  = (w.to(dtype=x.dtype) / deg_src).unsqueeze(-1)          # (B,E,1)

        x_dst   = x[:, dst, :]                                           # (B,E,D)
        contrib = w_norm * x_dst                                         # (B,E,D)
        agg     = torch.zeros(B, N, D, device=x.device, dtype=x.dtype)
        agg.scatter_add_(dim=1, index=idx_src.unsqueeze(-1).expand(B, E, D), src=contrib)

        l_x = x - agg  # random-walk Laplacian divergence
        return -self.lambda2 * l_x



class GatedChemReaction(nn.Module):
    """
    Meteorology-gated attention reaction (zero-init safe mode).

    Computes a chemistry correction term conditioned on emission strengths and
    meteorological scalars via self-attention, gated by meteorological context.
    Output projection is zero-initialized so the term starts as no-op.
    """

    def __init__(
        self,
        state_dim: int,
        emission_dim: int,
        meteo_dim: int,
        d_attn: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(state_dim + emission_dim, d_attn),
            nn.LayerNorm(d_attn),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn     = nn.MultiheadAttention(embed_dim=d_attn, num_heads=num_heads,
                                              dropout=dropout, batch_first=True)
        self.gate     = nn.Linear(meteo_dim, d_attn)
        self.out_proj = nn.Linear(d_attn, state_dim)

        # Zero-init: term contributes nothing at initialization
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        state: torch.Tensor,
        emissions: torch.Tensor,
        meteo_scalars: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            state:         (B, N, state_dim)
            emissions:     (B, N, emission_dim)
            meteo_scalars: (B, N, meteo_dim)
        Returns:
            chem_correction: (B, N, state_dim)  — zero at init
        """
        h = torch.cat([state, emissions], dim=-1)   # (B, N, state+emission)
        h = self.in_proj(h)                          # (B, N, d_attn)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        g = torch.sigmoid(self.gate(meteo_scalars))  # (B, N, d_attn)
        return self.out_proj(attn_out * g)            # (B, N, state_dim)



class UDEFunc(nn.Module):
    """
    Universal Differential Equation drift f(t,x) and diffusion g(t,x).

    SDE (Ito):  dS = f(S)dt + g(S)dW

    f(S) = -λ₁ · L · S          [Graph Laplacian diffusion, physics_weight = λ₁]
         + NN_drift(S)            [Neural unknown dynamics]
         + A_wind(S, wind)        [Anisotropic advection, zero at init]
         + R_chem(S, E, M)        [Gated chemistry, zero at init]

    g(S) = σ_net(S) · 0.1        [State-dependent process noise]

    Per-step covariate context (wind/meteo/emissions) is injected via set_context()
    before each solver call and cleared afterwards.
    """

    noise_type = 'diagonal'  # Required by torchsde
    sde_type   = 'ito'

    def __init__(
        self,
        num_nodes: int,
        state_dim: int,
        hidden_dim: int = 64,
        adjacency_path: Optional[str] = None,
        physics_weight: float = 0.1,
        dropout: float = 0.1,
        advection_coords_path: Optional[str] = None,
        advection_lambda2_init: float = 1e-5,
        emissions_indices: Tuple[int, ...] = (14, 15, 16, 17, 18),
        meteo_indices: Tuple[int, ...] = (1, 2, 5, 6, 7, 8, 9),
        wind_uv_indices: Tuple[int, int] = (8, 9),
    ):
        super(UDEFunc, self).__init__()
        self.num_nodes        = num_nodes
        self.state_dim        = state_dim
        self.physics_weight   = physics_weight
        self.emissions_indices = tuple(emissions_indices)
        self.meteo_indices    = tuple(meteo_indices)
        self.wind_uv_indices  = tuple(wind_uv_indices)
        self._context: Optional[torch.Tensor] = None

        self.laplacian = GraphLaplacian(adjacency_path, num_nodes)

        self.drift_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, state_dim),
        )
        # Zero-init output layer: at t=0 the neural drift contributes nothing,
        # so the UDE starts as pure physics prior (-λ₁·L·S).
        # This dramatically reduces initial state explosion risk.
        nn.init.zeros_(self.drift_net[-1].weight)
        nn.init.zeros_(self.drift_net[-1].bias)

        self.diffusion_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, state_dim),
            nn.Softplus(),
        )

        self.advection = AnisoAdvection(
            adjacency_path=adjacency_path,
            num_nodes=num_nodes,
            node_coords_path=advection_coords_path,
            lambda2_init=advection_lambda2_init,
        )
        self.reaction = GatedChemReaction(
            state_dim=state_dim,
            emission_dim=len(self.emissions_indices),
            meteo_dim=len(self.meteo_indices),
            d_attn=max(32, hidden_dim),
            num_heads=4,
            dropout=dropout,
        )

    def set_context(self, context: Optional[torch.Tensor]) -> None:
        """
        Inject per-step covariate tensor (B, N, C_full) before each solver call.
        Set to None after the call to avoid accidental reuse.
        """
        self._context = context

    def f(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Drift f(t,x): (B*N, state_dim) — physics + neural + advection + chemistry."""
        B_N = x.shape[0]
        B   = B_N // self.num_nodes

        x_spatial = x.view(B, self.num_nodes, self.state_dim)

        physics_term = -self.physics_weight * self.laplacian(x_spatial)
        neural_term  = self.drift_net(x).view(B, self.num_nodes, self.state_dim)
        drift_base   = physics_term + neural_term

        C_ctx   = self._context.shape[-1] if self._context is not None else 0
        max_idx = max(max(self.wind_uv_indices), max(self.emissions_indices),
                      max(self.meteo_indices))

        if self._context is not None and C_ctx > max_idx:
            ctx   = self._context
            u_idx, v_idx = self.wind_uv_indices
            wind_vec  = torch.stack([ctx[..., u_idx], ctx[..., v_idx]], dim=-1)
            emissions = torch.stack([ctx[..., i] for i in self.emissions_indices], dim=-1)
            meteo     = torch.stack([ctx[..., i] for i in self.meteo_indices],     dim=-1)

            drift_adv  = self.advection(x_spatial, wind_vec)
            drift_chem = self.reaction(x_spatial, emissions, meteo)
            drift      = drift_base + drift_adv + drift_chem
        else:
            drift = drift_base

        return drift.reshape(B_N, self.state_dim)

    def g(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Diffusion g(t,x): (B*N, state_dim) — state-dependent process noise."""
        return self.diffusion_net(x) * 0.1


__all__ = [
    '_inv_softplus',
    'GraphLaplacian',
    'AnisoAdvection',
    'GatedChemReaction',
    'UDEFunc',
]
