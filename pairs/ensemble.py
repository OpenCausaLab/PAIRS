"""Single-forward-pass guarded ensemble inference wrapper for PAIRS checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import numpy as np
import torch

from pairs.adapter import LieGroupPolicyAdapter, forward_adapter
from pairs.projection import apply_context_projection


class GuardedLieEnsemble:
    """Bootstrap ensemble of Lie-group action adapters with OOD-guarded abstention.

    At deployment time, evaluates a single forward pass per decision:
      1. Projects the prefix context feature z.
      2. Checks whether z lies within the empirical support radius and whether
         the lower confidence bound of the intervention gate exceeds tau:
             p_lcb(z) = mean_m p_m(z) - risk_weight * std_m p_m(z) >= tau.
      3. If abstaining, returns the frozen base planner action a^0 unchanged;
         otherwise outputs the ensemble-averaged adapted action sequence.
    """

    def __init__(self, saved: Dict):
        self.saved = saved
        self.projection = saved["projection"]
        self.action_low = np.asarray(saved["action_low"], dtype=np.float32)
        self.action_high = np.asarray(saved["action_high"], dtype=np.float32)
        self.gate_temp = float(saved.get("gate_temp", 1.0))
        self.training_features = np.asarray(saved["training_features"], dtype=np.float32)
        self.support_radius = float(saved["support_radius"])
        self.risk_weight = float(saved.get("risk_weight", 0.5))
        self.gate_threshold = float(saved.get("gate_threshold", 1.01))

        self.models = []
        for state in saved["states"]:
            m = LieGroupPolicyAdapter(
                context_dim=saved["input_dim"],
                action_dim=saved["action_dim"],
                hidden_dim=saved.get("hidden_dim", 24),
                temporal_kernel=saved.get("temporal_kernel", 5),
                use_temporal_residual=saved.get("use_temporal_residual", True),
            )
            m.load_state_dict(state)
            m.eval()
            self.models.append(m)

    @torch.inference_mode()
    def gate_lcb(self, raw_feature: np.ndarray) -> np.ndarray:
        """Compute ensemble lower-confidence-bound intervention probability."""
        feat = np.asarray(raw_feature, dtype=np.float32)
        if feat.ndim == 1:
            feat = feat[None, :]
        z = torch.from_numpy(apply_context_projection(feat, self.projection))
        probs = torch.stack(
            [torch.sigmoid(m.gate_linear(z).squeeze(-1) / self.gate_temp) for m in self.models],
            dim=0,
        ).numpy()
        return probs.mean(axis=0) - self.risk_weight * probs.std(axis=0)

    @torch.inference_mode()
    def should_intervene(self, raw_feature: np.ndarray) -> np.ndarray:
        """Return boolean mask indicating whether PAIRS intervenes on each context."""
        feat = np.asarray(raw_feature, dtype=np.float32)
        if feat.ndim == 1:
            feat = feat[None, :]
        if self.gate_threshold > 1.0:
            return np.zeros(len(feat), dtype=bool)
        z_np = apply_context_projection(feat, self.projection)
        dist = np.mean((z_np[:, None, :] - self.training_features[None, :, :]) ** 2, axis=-1).min(axis=1)
        supported = dist <= self.support_radius
        p_lcb = self.gate_lcb(feat)
        return supported & (p_lcb >= self.gate_threshold)

    @torch.inference_mode()
    def adapt_physical_plan(
        self,
        raw_feature: np.ndarray,
        base_physical_actions: np.ndarray,
    ) -> np.ndarray:
        """Adapt a physical action sequence in one forward pass (or abstain cleanly).

        Args:
            raw_feature: Context feature vector `(F,)` or batch `(B, F)`.
            base_physical_actions: Frozen planner action sequence `(H, d_a)` or `(B, H, d_a)`.

        Returns:
            Adapted physical action sequence with the same shape as `base_physical_actions`.
        """
        feat = np.asarray(raw_feature, dtype=np.float32)
        if feat.ndim == 1:
            feat = feat[None, :]
        a0_np = np.asarray(base_physical_actions, dtype=np.float32)
        squeeze = a0_np.ndim == 2
        if squeeze:
            a0_np = a0_np[None, :, :]

        active = self.should_intervene(feat)
        if not active.any():
            return a0_np[0].copy() if squeeze else a0_np.copy()

        z = torch.from_numpy(apply_context_projection(feat, self.projection))
        a0 = torch.from_numpy(a0_np)
        low = torch.from_numpy(self.action_low)
        high = torch.from_numpy(self.action_high)
        preds = []
        for m in self.models:
            mu, _ = forward_adapter(m, z, a0, use_gate=False, action_low=low, action_high=high, gate_temp=self.gate_temp)
            preds.append(mu)
        full_mu = torch.clamp(
            torch.stack(preds, dim=0).mean(dim=0),
            low.view(1, 1, -1),
            high.view(1, 1, -1),
        ).numpy()
        out = np.where(active[:, None, None], full_mu, a0_np)
        return out[0] if squeeze else out

    def global_operator(self) -> np.ndarray:
        """Mean (d_a, d_a) global spatial operator across ensemble members."""
        return np.mean([m.global_operator() for m in self.models], axis=0)


def load_adapter(ckpt_path: Union[str, Path]) -> GuardedLieEnsemble:
    """Load a saved PAIRS checkpoint (`adapter.pt`) on CPU."""
    saved = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    return GuardedLieEnsemble(saved)
