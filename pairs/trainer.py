"""End-to-end training and calibration pipeline for PAIRS (final paper EQ12-v2).

Three unified, shift-agnostic stages on CPU (zero hidden regime labels during training):
  1. Stage 1 ("How to intervene"):
     Fit global isotropic Sim(d_a) + zero-DC-gain temporal filter restricted to the
     empirically excited action subspace using exact Sec. 4.3 Eq. (12) Cauchy pairwise
     causal loss + gentle Lie-algebra L2 regularization.
  2. Stage 2 ("When to intervene"):
     Fit an L2-regularized linear gate on observable operator rescue/harm contrasts
     across bootstrap ensemble members (no regime labels).
  3. Stage 3 (Calibration-set Guarded Abstention):
     Select a conservative lower-confidence-bound threshold tau on the held-out
     calibration split; abstain cleanly (tau = 1.01 -> frozen planner) whenever
     adaptation is unnecessary or unsafe.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from pairs.adapter import LieGroupPolicyAdapter, apply_positivity_mask, forward_adapter
from pairs.data import TASK_SPECS, load_task_split
from pairs.ensemble import GuardedLieEnsemble
from pairs.losses import causal_pairwise_loss, fit_eb_causal_gate, kernel_outcome
from pairs.projection import apply_context_projection, fit_context_projection


def fit_sim_operator(
    model: LieGroupPolicyAdapter,
    zf: torch.Tensor,
    a0f: torch.Tensor,
    cands_f: torch.Tensor,
    uf: torch.Tensor,
    sf: torch.Tensor,
    rescue_all: torch.Tensor,
    ids: np.ndarray,
    vi: np.ndarray,
    action_scale: float,
    low: torch.Tensor,
    high: torch.Tensor,
    active_dim: torch.Tensor,
    reg_scale: float = 0.05,
    reg_skew: float = 0.025,
    reg_temp: float = 0.10,
) -> None:
    """Fit global Sim(d_a) + K_zdc via warm-started Eq. (12) Cauchy pairwise causal loss."""
    for p in model.parameters():
        p.requires_grad_(False)
    sim_params = [model.log_scale_global, model.skew_global]
    all_params = [model.log_scale_global, model.skew_global, model.temporal_conv.weight]
    for p in all_params:
        p.requires_grad_(True)
    active_skew = (active_dim[model.tri_i] & active_dim[model.tri_j]).float()

    with torch.no_grad():
        model.log_scale_global.zero_()
        model.log_scale_axis.zero_()
        model.skew_global.zero_()
        model.temporal_conv.weight.zero_()

    # Step 1a: Shift-agnostic warm-start toward the highest-rescue branch on failing contexts
    rm_tr = rescue_all[ids]
    if rm_tr.any():
        sf_tr = sf[ids][rm_tr]
        rescue_counts = (sf_tr[:, 1:] > 0.5).float().sum(dim=0)
        u_tie = (uf[ids][rm_tr, 1:] - uf[ids][rm_tr, :1]).mean(dim=0)
        best_k = 1 + int((rescue_counts + 1e-3 * u_tie).argmax().item())
        target_a = cands_f[ids][rm_tr, best_k]
        a0_sub = a0f[ids][rm_tr]
        z_sub = zf[ids][rm_tr]
        opt_ws = torch.optim.Adam(sim_params, lr=0.08)
        for _ in range(80):
            opt_ws.zero_grad()
            apply_positivity_mask(model, active_dim, active_skew)
            mu_ws, _ = forward_adapter(model, z_sub, a0_sub, use_gate=False, action_low=low, action_high=high)
            l_ws = (mu_ws - target_a).square().mean() + 0.002 * model.log_scale_global.square().mean()
            l_ws.backward()
            model.skew_global.grad.mul_(active_skew)
            opt_ws.step()
            apply_positivity_mask(model, active_dim, active_skew)

    # Step 1b: Exact Sec. 4.3 Eq. (12) Cauchy pairwise probability-ratio loss + Lie L2 reg
    y_eff = sf + 0.1 * (uf - uf[:, :1])
    opt = torch.optim.AdamW(all_params, lr=0.03, weight_decay=1e-4)

    def _loss(sub: np.ndarray) -> torch.Tensor:
        mu, _ = forward_adapter(model, zf[sub], a0f[sub], use_gate=False, action_low=low, action_high=high)
        rm = rescue_all[sub]
        if not rm.any():
            return mu.sum() * 0.0
        l_causal = causal_pairwise_loss(mu[rm], cands_f[sub][rm], y_eff[sub][rm], action_scale)
        reg = (
            reg_scale * model.log_scale_global.square().mean()
            + reg_skew * model.skew_global.square().mean()
            + reg_temp * model.temporal_conv.weight.square().mean()
        )
        return l_causal + reg

    best_st, best_v, stale = copy.deepcopy(model.state_dict()), float("inf"), 0
    for _ in range(180):
        opt.zero_grad()
        apply_positivity_mask(model, active_dim, active_skew)
        loss = _loss(ids)
        loss.backward()
        if model.skew_global.grad is not None:
            model.skew_global.grad.mul_(active_skew)
        if model.temporal_conv.weight.grad is not None:
            model.temporal_conv.weight.grad.mul_(active_dim.float().view(-1, 1, 1))
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        apply_positivity_mask(model, active_dim, active_skew)

        with torch.no_grad():
            val_loss = float(_loss(vi).item())
        if val_loss < best_v - 1e-6:
            best_v, best_st, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= 40:
            break

    model.load_state_dict(best_st)
    apply_positivity_mask(model, active_dim, active_skew)
    model.eval()


def train_and_calibrate(
    data_root: Union[str, Path],
    task: str,
    seed: int = 0,
    members: int = 5,
    out_dir: Optional[Union[str, Path]] = None,
) -> Dict:
    """Train a 5-member PAIRS ensemble and calibrate its abstention gate on CPU."""
    torch.set_num_threads(1)
    spec = TASK_SPECS[task]
    fit = load_task_split(data_root, task, "fit", spec["chunk_len"])
    cal = load_task_split(data_root, task, "calibration", spec["chunk_len"])

    groups = fit["groups"]
    unique_g = np.unique(groups)
    rng = np.random.default_rng(2026120700 + seed)
    order = rng.permutation(unique_g)
    n_val = max(2, len(order) // 4)
    val_g, train_g = order[:n_val], order[n_val:]
    ti = np.flatnonzero(np.isin(groups, train_g))
    vi = np.flatnonzero(np.isin(groups, val_g))

    action_dim = fit["base_actions"].shape[-1]
    proj = fit_context_projection(fit["features"][ti], action_dim=action_dim, visual_rank=2)
    z_fit = apply_context_projection(fit["features"], proj)
    z_cal = apply_context_projection(cal["features"], proj)

    train_diffs = fit["cand_actions"][ti, 1:] - fit["base_actions"][ti, None, :, :]
    action_scale = float(np.sqrt(np.mean(train_diffs ** 2)))
    dim_sig = np.sqrt(np.mean(train_diffs ** 2, axis=(0, 1, 2)))
    active_dim = torch.from_numpy(dim_sig > 1e-3 * max(float(dim_sig.max()), 1e-8))

    action_low = np.full(action_dim, -1.0, dtype=np.float32)
    action_high = np.full(action_dim, 1.0, dtype=np.float32)

    zf, zc = torch.from_numpy(z_fit), torch.from_numpy(z_cal)
    a0f, a0c = torch.from_numpy(fit["base_actions"]), torch.from_numpy(cal["base_actions"])
    cands_f = torch.from_numpy(fit["cand_actions"])
    uf = torch.from_numpy(fit["utilities"].astype(np.float32))
    sf = torch.from_numpy(fit["successes"].astype(np.float32))
    low, high = torch.from_numpy(action_low), torch.from_numpy(action_high)

    best_gain = uf.max(dim=1).values - uf[:, 0]
    rescue_all = (sf[:, 0] < 0.5) & (sf.max(dim=1).values > 0.5)
    if int(rescue_all[ti].sum()) < 5:
        rescue_all = (~sf[:, 0].bool()) & (best_gain > 0.05)

    train_z = zf[ti].numpy().astype(np.float32)
    train_grp = groups[ti]
    dist_mat = np.mean((train_z[:, None] - train_z[None]) ** 2, axis=-1)
    dist_mat[train_grp[:, None] == train_grp[None, :]] = np.inf
    support_radius = max(float(np.quantile(dist_mat.min(1), 0.95) * 2.0), 1e-4)

    u_fit_np, s_fit_np = fit["utilities"].astype(np.float32), fit["successes"].astype(np.float32)
    u_cal_np, s_cal_np = cal["utilities"].astype(np.float32), cal["successes"].astype(np.float32)

    states, probs_cal, full_mus_cal = [], [], []
    for m_idx in range(members):
        torch.manual_seed(20261212 + seed * 100 + m_idx)
        model = LieGroupPolicyAdapter(zf.shape[1], action_dim, hidden_dim=24, temporal_kernel=5, use_temporal_residual=True)
        sampled_g = rng.choice(train_g, size=len(train_g), replace=True)
        ids = np.concatenate([np.flatnonzero(groups == grp) for grp in sampled_g])

        fit_sim_operator(model, zf, a0f, cands_f, uf, sf, rescue_all, ids, vi, action_scale, low, high, active_dim)

        with torch.no_grad():
            mu_fit, _ = forward_adapter(model, zf, a0f, use_gate=False, action_low=low, action_high=high)
            mu_cal, _ = forward_adapter(model, zc, a0c, use_gate=False, action_low=low, action_high=high)
        full_mus_cal.append(mu_cal.numpy())
        _, s_op = kernel_outcome(mu_fit.numpy(), fit["cand_actions"], u_fit_np, s_fit_np, action_scale)
        w_g, b_g = fit_eb_causal_gate(z_fit, s_fit_np, s_op, ids)

        st = copy.deepcopy(model.state_dict())
        st["gate_linear.weight"] = torch.from_numpy(w_g[None, :])
        st["gate_linear.bias"] = torch.tensor([b_g], dtype=torch.float32)
        states.append(st)

        logits_cal = z_cal @ w_g + b_g
        probs_cal.append(1.0 / (1.0 + np.exp(-np.clip(logits_cal, -30.0, 30.0))))

    risk_weight = 0.5
    probs_cal_arr = np.stack(probs_cal, axis=0)
    p_lcb = probs_cal_arr.mean(axis=0) - risk_weight * probs_cal_arr.std(axis=0)
    auroc_cal = float(roc_auc_score(cal["conditions"], p_lcb)) if np.std(p_lcb) > 1e-8 else 0.5

    cal_z = zc.numpy()
    cal_dist = np.mean((cal_z[:, None] - train_z[None]) ** 2, axis=-1).min(1)
    supported = cal_dist <= support_radius

    mu_full_c = np.mean(full_mus_cal, axis=0)
    a0_c = cal["base_actions"].astype(np.float32)
    u_base_c, _ = kernel_outcome(a0_c, cal["cand_actions"], u_cal_np, s_cal_np, action_scale)
    cond = cal["conditions"]
    nom_m, shf_m = (cond == 0), (cond == 1)

    grid = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.01]
    best_row, best_key = None, (-1e9, -1e9, -1e9)
    for tau in grid:
        if tau > 1.0:
            continue
        act = supported & (p_lcb >= tau)
        g = act.astype(np.float32)
        mu = a0_c + g[:, None, None] * (mu_full_c - a0_c)
        u_hat, s_near = kernel_outcome(mu, cal["cand_actions"], u_cal_np, s_cal_np, action_scale)
        shf_r = int(((s_near[shf_m] > 0.5) & (s_cal_np[shf_m, 0] < 0.5)).sum())
        shf_h = int(((s_near[shf_m] < 0.5) & (s_cal_np[shf_m, 0] > 0.5)).sum())
        nom_sg = float(s_near[nom_m].mean() - s_cal_np[nom_m, 0].mean())
        shf_sg = float(s_near[shf_m].mean() - s_cal_np[shf_m, 0].mean())
        shf_ug = float(np.mean(u_hat[shf_m] - u_base_c[shf_m]))
        mean_sg = 0.5 * (shf_sg + nom_sg)
        if (
            (auroc_cal >= 0.50 - 1e-6)
            and (nom_sg >= -0.05 - 1e-9)
            and (shf_r > shf_h)
            and (mean_sg > 1e-6)
            and (shf_ug >= 0.005)
            and (float(g[shf_m].mean()) >= float(g[nom_m].mean()) - 1e-9)
        ):
            key = (round(mean_sg, 4), round(nom_sg, 4), round(shf_ug, 4))
            if key > best_key:
                best_key = key
                best_row = {
                    "tau": tau,
                    "shf_g": round(float(g[shf_m].mean()), 3),
                    "nom_g": round(float(g[nom_m].mean()), 3),
                    "shf_frz": round(float(s_cal_np[shf_m, 0].mean() * 100), 1),
                    "shf_surr": round(float(s_near[shf_m].mean() * 100), 1),
                    "nom_frz": round(float(s_cal_np[nom_m, 0].mean() * 100), 1),
                    "nom_surr": round(float(s_near[nom_m].mean() * 100), 1),
                }

    if best_row is None:
        best_row = {
            "tau": 1.01,
            "shf_g": 0.0,
            "nom_g": 0.0,
            "shf_frz": round(float(s_cal_np[shf_m, 0].mean() * 100), 1),
            "shf_surr": round(float(s_cal_np[shf_m, 0].mean() * 100), 1),
            "nom_frz": round(float(s_cal_np[nom_m, 0].mean() * 100), 1),
            "nom_surr": round(float(s_cal_np[nom_m, 0].mean() * 100), 1),
        }

    saved = {
        "adapter_type": "guarded_lie_group_adapter_v8",
        "method": "pairs_eq12_v2",
        "task": task,
        "training_seed": seed,
        "input_dim": int(zf.shape[1]),
        "action_dim": int(action_dim),
        "active_dim": active_dim.tolist(),
        "hidden_dim": 24,
        "temporal_kernel": 5,
        "use_temporal_residual": True,
        "gate_temp": 1.0,
        "gate_threshold": float(best_row["tau"]),
        "risk_weight": float(risk_weight),
        "training_features": train_z,
        "support_radius": float(support_radius),
        "action_low": action_low.tolist(),
        "action_high": action_high.tolist(),
        "action_scale": action_scale,
        "projection": proj,
        "states": states,
        "chosen": best_row,
        "auroc_cal": round(auroc_cal, 4),
    }

    ens = GuardedLieEnsemble(saved)
    M = ens.global_operator()
    sc = round(float(np.sqrt(max(abs(np.linalg.det(M[:2, :2])), 0.0))), 2)
    ang = round(float(np.rad2deg(np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))), 1)
    saved["global_2d"] = {"scale": sc, "angle_deg": ang}

    if out_dir is not None:
        save_dir = Path(out_dir) / task / f"seed{seed}"
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(saved, save_dir / "adapter.pt")
        report = {
            "chosen": best_row,
            "auroc_cal": round(auroc_cal, 4),
            "global_2d": saved["global_2d"],
            "M_full": np.round(M, 3).tolist(),
        }
        (save_dir / "fit_report.json").write_text(json.dumps(report, indent=2) + "\n")

    return saved
