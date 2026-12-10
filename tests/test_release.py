"""Automated verification tests for the PAIRS open-source release."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from pairs import (
    ALL_TASKS,
    TASK_SPECS,
    LieGroupPolicyAdapter,
    apply_positivity_mask,
    causal_pairwise_loss,
    load_adapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_ROOT = REPO_ROOT / "checkpoints"
RESULTS_ROOT = REPO_ROOT / "results"


def test_sha256_integrity():
    sha_file = CKPT_ROOT / "SHA256SUMS"
    lines = [l.strip() for l in sha_file.read_text().splitlines() if l.strip()]
    assert len(lines) == 24
    for line in lines:
        expected, rel_path = line.split()
        actual = hashlib.sha256((CKPT_ROOT / rel_path).read_bytes()).hexdigest()
        assert actual == expected, f"Checksum mismatch for {rel_path}"


def test_all_24_checkpoints_load_and_infer():
    rng = np.random.default_rng(42)
    for task in ALL_TASKS:
        spec = TASK_SPECS[task]
        for seed in (0, 1, 2):
            ckpt_dir = CKPT_ROOT / task / f"seed{seed}"
            ens = load_adapter(ckpt_dir / "adapter.pt")
            rep = json.loads((ckpt_dir / "fit_report.json").read_text())

            # Operator parity against saved fit report
            M = ens.global_operator()
            M_ref = np.asarray(rep["M_full"], dtype=np.float32)
            assert np.allclose(M, M_ref, atol=2e-3), f"M_full mismatch on {task} seed {seed}"

            # Single-forward-pass inference shape, bounds, and clean abstention check
            feat_dim = ens.projection["mean"].shape[0]
            feat = rng.standard_normal(feat_dim).astype(np.float32)
            base_plan = np.clip(rng.standard_normal((spec["chunk_len"], spec["action_dim"])).astype(np.float32), -0.8, 0.8)
            out = ens.adapt_physical_plan(feat, base_plan)
            assert out.shape == base_plan.shape
            assert np.all(np.isfinite(out))
            assert np.all(out >= -1.0 - 1e-6) and np.all(out <= 1.0 + 1e-6)
            if ens.gate_threshold > 1.0:
                assert np.allclose(out, base_plan), f"Expected exact abstention on {task} seed {seed}"


def test_positivity_mask_preserves_unexcited_identity():
    model = LieGroupPolicyAdapter(context_dim=8, action_dim=4)
    with torch.no_grad():
        model.log_scale_global.fill_(0.4)
        model.skew_global.fill_(0.3)
        model.temporal_conv.weight.fill_(0.2)
    active_dim = torch.tensor([True, True, False, False])
    active_skew = (active_dim[model.tri_i] & active_dim[model.tri_j]).float()
    apply_positivity_mask(model, active_dim, active_skew)
    M = model.global_operator()
    assert np.allclose(M[2:, :], np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32), atol=1e-6)
    assert np.allclose(M[:, 2:], np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=np.float32), atol=1e-6)
    assert float(model.temporal_conv.weight[2:].abs().max().item()) == 0.0


def test_eq12_cauchy_pairwise_loss_direction():
    cands = torch.tensor([[[[0.0, 0.0]], [[1.0, 0.0]]]])  # (1, 2, 1, 2)
    outcomes = torch.tensor([[0.0, 1.0]])
    mu_good = torch.tensor([[[0.95, 0.0]]], requires_grad=True)
    mu_bad = torch.tensor([[[0.05, 0.0]]], requires_grad=True)
    l_good = causal_pairwise_loss(mu_good, cands, outcomes, action_scale=1.0)
    l_bad = causal_pairwise_loss(mu_bad, cands, outcomes, action_scale=1.0)
    assert float(l_good.item()) < float(l_bad.item())
    l_bad.backward()
    # Gradient wrt mu_bad[0,0,0] must be negative (moving mu toward a+=1.0 reduces loss)
    assert float(mu_bad.grad[0, 0, 0].item()) < 0.0


def test_archived_summary_matches_paper():
    summary = json.loads((RESULTS_ROOT / "final_8task_summary.json").read_text())
    assert abs(summary["avg_shifted"] - 69.58) < 0.02
    assert abs(summary["avg_nominal"] - 78.25) < 0.02
    assert set(summary["tasks"].keys()) == set(ALL_TASKS)
