"""Losses, counterfactual kernel estimator, and Empirical-Bayes causal gate for PAIRS.

Implements Section 4.3 Eq. (12) verbatim:
    L_causal = -(1 / |P_t|) * sum_{(a+, a-) in P_t} log( pi(a+) / (pi(a+) + pi(a-)) )
using a heavy-tailed Cauchy policy log-density:
    log pi(a | mu) = -log(1 + ||a - mu||^2 / sigma^2),
whose redescending gradients reject isolated nominal-failure outliers.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F


def causal_pairwise_loss(
    mu: torch.Tensor,
    cand_actions: torch.Tensor,
    outcomes: torch.Tensor,
    action_scale: float,
    sigma_ratio: float = 0.25,
    margin: float = 0.01,
) -> torch.Tensor:
    """Exact Eq. (12) pairwise probability-ratio causal loss with Cauchy policy density.

    Args:
        mu: Adapted action sequence `(B, H, d_a)`.
        cand_actions: Executed alternative action branches `(B, K, H, d_a)`.
        outcomes: Measured branch outcomes `(B, K)`.
        action_scale: Empirical RMS scale of candidate perturbations.
        sigma_ratio: Bandwidth multiplier relative to `action_scale`.
        margin: Minimum outcome difference to form an informative preference pair.
    """
    sig2 = max(sigma_ratio * float(action_scale), 1e-4) ** 2
    sq = (cand_actions - mu.unsqueeze(1)).square().mean(dim=(2, 3))
    log_pi = -torch.log1p(sq / sig2)

    diff = outcomes[:, :, None] - outcomes[:, None, :]
    pw = torch.where(diff > margin, diff.clamp(0.0, 2.0), torch.zeros_like(diff))
    pair_nll = F.softplus(log_pi[:, None, :] - log_pi[:, :, None])  # -log(pi+ / (pi+ + pi-))
    per_ctx = (pair_nll * pw).sum(dim=(1, 2)) / pw.sum(dim=(1, 2)).clamp_min(1e-6)
    return per_ctx.mean()


def kernel_outcome(
    mu_np: np.ndarray,
    cands_np: np.ndarray,
    u_np: np.ndarray,
    s_np: np.ndarray,
    action_scale: float,
    sigma_ratio: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate an adapted action plan against executed branches via kernel regression."""
    sigma = max(sigma_ratio * float(action_scale), 1e-4)
    sq = np.mean((cands_np - mu_np[:, None, :, :]) ** 2, axis=(2, 3))
    logits = -sq / (2.0 * sigma * sigma)
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    u_hat = np.sum(w * u_np, axis=1)
    s_near = s_np[np.arange(len(s_np)), np.argmin(sq, axis=1)]
    return u_hat, s_near


def fit_eb_causal_gate(
    z_np: np.ndarray,
    s_fit_np: np.ndarray,
    s_op: np.ndarray,
    ids: np.ndarray,
    reg_c: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Fit an L2-regularized linear gate from observable operator rescue/harm contrasts.

    Zero hidden regime labels are used:
      - y = 1: (s_0 == 0) & (s_op == 1)  (operator rescues base failure)
      - y = 0: (s_0 == 1) & (s_op == 0)  (operator harms base success)
      - Neutral ties (0->0 or 1->1) are excluded rather than mislabeled as 0.
    """
    z_sub = z_np[ids]
    s0 = s_fit_np[ids, 0]
    sop = s_op[ids]
    pos = (s0 < 0.5) & (sop > 0.5)
    neg = (s0 > 0.5) & (sop < 0.5)
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    d = z_sub.shape[1]

    if n_pos >= 2 and n_neg >= 2:
        mask = pos | neg
        y = pos[mask].astype(int)
        clf = LogisticRegression(C=reg_c, max_iter=500, solver="lbfgs")
        clf.fit(z_sub[mask], y)
        return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])

    # Empirical-Bayes log-odds fallback when only one contrast class is observed
    p_eb = (n_pos + 0.5) / (n_pos + n_neg + 1.0)
    bias = float(np.log(p_eb / (1.0 - p_eb)))
    return np.zeros(d, dtype=np.float32), bias
