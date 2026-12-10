"""Lie-group continuous action-space policy adapter for PAIRS.

Parametrizes the action correction operator in the similarity group
Sim(d_a) = R_+ x SO(d_a) plus a zero-DC-gain depthwise temporal filter:

    R = exp(A - A^T) in SO(d_a),   S = diag(exp(s)) in R_+^{d_a}
    mu(z, a^0) = clip( (S R) a^0 + K_zdc(a^0), [a_low, a_high] )

Key properties:
  - Dimension-agnostic across 2D, 4D, and 7D action spaces.
  - Full-rank / well-conditioned: det(S R) > 0 everywhere.
  - Exact identity at initialization (s = 0, A = 0, K_zdc = 0 => mu == a^0).
  - Positivity subspace mask preserves exact identity on unexcited channels.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LieGroupPolicyAdapter(nn.Module):
    """Context-gated Sim(d_a) + zero-DC-gain temporal continuous policy adapter."""

    def __init__(
        self,
        context_dim: int,
        action_dim: int,
        hidden_dim: int = 24,
        temporal_kernel: int = 5,
        use_temporal_residual: bool = True,
    ):
        super().__init__()
        self.context_dim = int(context_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.temporal_kernel = int(temporal_kernel)
        self.use_temporal_residual = bool(use_temporal_residual)

        # Gate branch ("When to intervene")
        self.gate_linear = nn.Linear(context_dim, 1)
        self.gate_mlp = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.gate_linear.weight)
        nn.init.zeros_(self.gate_linear.bias)
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

        # Operator branch ("How to intervene") in Lie algebra of Sim(d_a)
        self.n_skew = action_dim * (action_dim - 1) // 2
        tri_i, tri_j = torch.triu_indices(action_dim, action_dim, offset=1)
        self.register_buffer("tri_i", tri_i)
        self.register_buffer("tri_j", tri_j)

        self.ctx_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.Tanh(),
        )
        self.log_scale_global = nn.Parameter(torch.zeros(1))
        self.log_scale_axis = nn.Parameter(torch.zeros(action_dim))
        self.skew_global = nn.Parameter(torch.zeros(self.n_skew))

        # Kept for state-dict compatibility (frozen at zero in global Sim(d_a) mode)
        self.ctx_scale = nn.Linear(hidden_dim, action_dim)
        self.ctx_skew = nn.Linear(hidden_dim, self.n_skew)
        nn.init.zeros_(self.ctx_scale.weight)
        nn.init.zeros_(self.ctx_scale.bias)
        nn.init.zeros_(self.ctx_skew.weight)
        nn.init.zeros_(self.ctx_skew.bias)

        if self.use_temporal_residual:
            self.temporal_conv = nn.Conv1d(
                action_dim,
                action_dim,
                kernel_size=temporal_kernel,
                groups=action_dim,
                bias=False,
            )
            nn.init.zeros_(self.temporal_conv.weight)

    def _build_operator(
        self, z: torch.Tensor, gate: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct M(z) = diag(exp(g * log_s)) @ exp(g * A) along the Sim(d_a) geodesic."""
        bsz = z.shape[0]
        d_a = self.action_dim
        h_ctx = self.ctx_encoder(z)
        g = torch.ones((bsz, 1), device=z.device, dtype=z.dtype) if gate is None else gate.view(bsz, 1)

        raw_log_s = (
            self.log_scale_global.view(1, 1)
            + self.log_scale_axis.view(1, d_a)
            + self.ctx_scale(h_ctx)
        )
        log_s = 1.2 * torch.tanh(raw_log_s / 1.2)
        scales = torch.exp(g * log_s)

        skew_vec = self.skew_global.unsqueeze(0) + self.ctx_skew(h_ctx)
        A = z.new_zeros((bsz, d_a, d_a))
        A[:, self.tri_i, self.tri_j] = g * skew_vec
        A = A - A.transpose(-1, -2)
        R = torch.linalg.matrix_exp(A)

        M = scales.unsqueeze(-1) * R
        return M, log_s, skew_vec

    @torch.no_grad()
    def global_operator(self) -> np.ndarray:
        """Return the (d_a, d_a) global spatial operator M = S @ R."""
        d_a = self.action_dim
        log_s = 1.2 * torch.tanh((self.log_scale_global + self.log_scale_axis) / 1.2)
        A = torch.zeros((d_a, d_a), dtype=log_s.dtype)
        A[self.tri_i, self.tri_j] = self.skew_global
        A = A - A.T
        R = torch.linalg.matrix_exp(A)
        return (torch.exp(log_s).unsqueeze(-1) * R).cpu().numpy()


def zero_sum_temporal(model: LieGroupPolicyAdapter, base_actions: torch.Tensor) -> torch.Tensor:
    """Zero-DC-gain depthwise temporal filter (orthogonal to constant scaling S)."""
    if not model.use_temporal_residual:
        return torch.zeros_like(base_actions)
    w = model.temporal_conv.weight
    w_zero = w - w.mean(dim=-1, keepdim=True)
    pad_left = model.temporal_kernel // 2
    pad_right = model.temporal_kernel - 1 - pad_left
    x_pad = F.pad(base_actions.transpose(1, 2), (pad_left, pad_right), mode="replicate")
    return F.conv1d(x_pad, w_zero, groups=model.action_dim).transpose(1, 2)


def forward_adapter(
    model: LieGroupPolicyAdapter,
    z: torch.Tensor,
    base_actions: torch.Tensor,
    use_gate: bool,
    action_low: torch.Tensor,
    action_high: torch.Tensor,
    gate_temp: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-forward-pass action plan adaptation."""
    bsz, _, d_a = base_actions.shape
    g_logit = model.gate_linear(z).squeeze(-1)
    gate = torch.sigmoid(g_logit / gate_temp) if use_gate else torch.ones(bsz, device=z.device, dtype=z.dtype)
    M, _, _ = model._build_operator(z, gate=gate)
    temp = zero_sum_temporal(model, base_actions)
    mu = torch.einsum("bod,bhd->bho", M, base_actions) + gate.view(bsz, 1, 1) * temp
    mu = torch.clamp(mu, min=action_low.view(1, 1, d_a), max=action_high.view(1, 1, d_a))
    return mu, g_logit


@torch.no_grad()
def apply_positivity_mask(
    model: LieGroupPolicyAdapter,
    active_dim: torch.Tensor,
    active_skew: torch.Tensor,
) -> None:
    """Enforce exact identity on action dimensions with zero empirical excitation."""
    model.skew_global.mul_(active_skew)
    model.log_scale_axis.copy_(
        torch.where(
            active_dim,
            torch.zeros_like(model.log_scale_axis),
            -model.log_scale_global.expand_as(model.log_scale_axis),
        )
    )
    if model.use_temporal_residual:
        model.temporal_conv.weight.mul_(active_dim.to(model.temporal_conv.weight.dtype).view(-1, 1, 1))
