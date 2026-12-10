"""PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution."""
from __future__ import annotations

from pairs.adapter import LieGroupPolicyAdapter, apply_positivity_mask, forward_adapter, zero_sum_temporal
from pairs.data import ALL_TASKS, TASK_SPECS, load_task_split
from pairs.ensemble import GuardedLieEnsemble, load_adapter
from pairs.losses import causal_pairwise_loss, fit_eb_causal_gate, kernel_outcome
from pairs.projection import apply_context_projection, fit_context_projection
from pairs.trainer import train_and_calibrate

__version__ = "1.0.0"

__all__ = [
    "ALL_TASKS",
    "TASK_SPECS",
    "LieGroupPolicyAdapter",
    "GuardedLieEnsemble",
    "apply_context_projection",
    "apply_positivity_mask",
    "causal_pairwise_loss",
    "fit_context_projection",
    "fit_eb_causal_gate",
    "forward_adapter",
    "kernel_outcome",
    "load_adapter",
    "load_task_split",
    "train_and_calibrate",
    "zero_sum_temporal",
]
