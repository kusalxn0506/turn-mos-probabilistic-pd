"""
Self-Contained Offline Verification Suite for Turn-IMM Probabilistic Biomechanics (v2.1).

Runs completely offline without private CARE-PD or SMPL .pkl files (~1-2 seconds):
  1. Bit-exact 0.0 causality invariance under +99 m future perturbation
     (Turn-IMM, MC-MoS, and Gated World CV-Kalman)
  2. Online frame-by-frame streaming equivalence vs. batch reconstruction
  3. Overconfident limb-swap (conf = 0.95 flat) + 10 deg AR(1) pelvis-yaw recovery
  4. Exact tie-safe pure-NumPy AUPRC & AUROC edge cases
  5. Exact Sherman-Morrison REML LMM & Mundlak Within-Between synthetic recovery
  6. Strict RFC-8259 JSON compliance across all outputs/*.json summaries
  7. Zero false-positive gating on clean narrow-stance and crossover leg motions
  8. Exact algebraic equivalence of 12 de Leva (1996) segments -> 22 SMPL joint weights
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from run_clinical_stats_audit import (
    fit_mundlak_within_between_lmm,
    fit_random_intercept_lmm,
)
from src.corruption import (
    LEFT_LEG_JOINTS,
    RIGHT_LEG_JOINTS,
    inject_limb_swap_and_lag,
    inject_overconfident_limb_swap,
    inject_pelvis_yaw_ar1_jitter,
)
from src.imm_filter import (
    TurnIMMOnlineTracker,
    reconstruct_turn_aware_imm,
    reconstruct_world_cv_kalman_causal,
)
from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    DE_LEVA_SEGMENTS,
    J_HEAD,
    J_L_ANKLE,
    J_L_COLLAR,
    J_L_ELBOW,
    J_L_FOOT,
    J_L_HIP,
    J_L_KNEE,
    J_L_SHOULDER,
    J_L_WRIST,
    J_NECK,
    J_PELVIS,
    J_R_ANKLE,
    J_R_COLLAR,
    J_R_ELBOW,
    J_R_FOOT,
    J_R_HIP,
    J_R_KNEE,
    J_R_SHOULDER,
    J_R_WRIST,
    J_SPINE1,
    J_SPINE2,
    J_SPINE3,
    compute_biomechanics,
)
from src.mc_mos import (
    compute_pr_auc,
    compute_roc_auc,
    propagate_mc_mos,
    propagate_mc_mos_frame,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_synthetic_180_turn(fps: float = 50.0, duration_s: float = 3.2) -> np.ndarray:
    """Build a physically coherent 22-joint SMPL-layout 180-degree turning trajectory (+Y up)."""
    T = int(round(fps * duration_s))
    t = np.arange(T, dtype=np.float64) / fps

    # Smooth S-curve 180 deg turn centered at t = 1.6 s
    s = np.clip((t - 0.6) / 2.0, 0.0, 1.0)
    yaw = np.pi * (3.0 * s**2 - 2.0 * s**3)

    # Pelvis trajectory along curved arc
    px = 0.45 * np.sin(yaw) + 0.015 * np.sin(2.0 * np.pi * 0.9 * t)
    pz = 0.45 * (1.0 - np.cos(yaw)) + 0.25 * t
    py = 0.92 + 0.015 * np.sin(2.0 * np.pi * 1.8 * t)

    # Rest offsets in pelvis-local frame: x = +Left, y = +Up, z = +Forward
    base_local = np.zeros((22, 3), dtype=np.float64)
    base_local[J_PELVIS] = [0.00, 0.00, 0.00]
    base_local[J_L_HIP] = [0.10, -0.04, 0.00]
    base_local[J_R_HIP] = [-0.10, -0.04, 0.00]
    base_local[J_SPINE1] = [0.00, 0.14, 0.00]
    base_local[J_SPINE2] = [0.00, 0.28, 0.00]
    base_local[J_SPINE3] = [0.00, 0.42, 0.00]
    base_local[J_NECK] = [0.00, 0.54, 0.00]
    base_local[J_HEAD] = [0.00, 0.68, 0.02]
    base_local[J_L_COLLAR] = [0.08, 0.46, 0.00]
    base_local[J_R_COLLAR] = [-0.08, 0.46, 0.00]
    base_local[J_L_SHOULDER] = [0.18, 0.46, 0.00]
    base_local[J_R_SHOULDER] = [-0.18, 0.46, 0.00]
    base_local[J_L_ELBOW] = [0.22, 0.20, 0.04]
    base_local[J_R_ELBOW] = [-0.22, 0.20, 0.04]
    base_local[J_L_WRIST] = [0.20, -0.04, 0.12]
    base_local[J_R_WRIST] = [-0.20, -0.04, 0.12]
    base_local[J_L_KNEE] = [0.11, -0.46, 0.02]
    base_local[J_R_KNEE] = [-0.11, -0.46, 0.02]
    base_local[J_L_ANKLE] = [0.11, -0.84, 0.00]
    base_local[J_R_ANKLE] = [-0.11, -0.84, 0.00]
    base_local[J_L_FOOT] = [0.11, -0.90, 0.14]
    base_local[J_R_FOOT] = [-0.11, -0.90, 0.14]

    joints = np.zeros((T, 22, 3), dtype=np.float64)
    for k in range(T):
        c, sn = math.cos(yaw[k]), math.sin(yaw[k])
        # Matches src/kinematics.py: fwd = [sin(yaw), cos(yaw)], lat (+Left) = [cos(yaw), -sin(yaw)]
        loc = base_local.copy()
        phase = 2.0 * np.pi * 0.9 * t[k]
        # Alternating step swing in pelvis-local forward & vertical axes
        l_swing = max(0.0, math.sin(phase))
        r_swing = max(0.0, -math.sin(phase))
        loc[J_L_KNEE, 2] += 0.08 * math.sin(phase)
        loc[J_R_KNEE, 2] -= 0.08 * math.sin(phase)
        loc[J_L_ANKLE, 2] += 0.14 * math.sin(phase)
        loc[J_R_ANKLE, 2] -= 0.14 * math.sin(phase)
        loc[J_L_ANKLE, 1] += 0.05 * l_swing
        loc[J_R_ANKLE, 1] += 0.05 * r_swing
        loc[J_L_FOOT, 2] += 0.14 * math.sin(phase)
        loc[J_R_FOOT, 2] -= 0.14 * math.sin(phase)
        loc[J_L_FOOT, 1] += 0.05 * l_swing
        loc[J_R_FOOT, 1] += 0.05 * r_swing

        # Rotate local (lat, up, fwd) -> world (x, y, z)
        wx = px[k] + loc[:, 0] * c + loc[:, 2] * sn
        wy = py[k] + loc[:, 1]
        wz = pz[k] - loc[:, 0] * sn + loc[:, 2] * c
        joints[k, :, 0] = wx
        joints[k, :, 1] = wy
        joints[k, :, 2] = wz

    return joints


class TestTurnIMMCorePipeline(unittest.TestCase):
    def test_bit_exact_causality_invariance(self):
        fps = 50.0
        gt = make_synthetic_180_turn(fps=fps)
        occ = np.arange(65, 90)
        obs, conf = inject_limb_swap_and_lag(gt, occ, LEFT_LEG_JOINTS, np.random.default_rng(123))

        t_cut = len(obs) // 2
        obs_pert = obs.copy()
        obs_pert[t_cut + 1 :] += 99.0
        conf_pert = conf.copy()
        conf_pert[t_cut + 1 :] = 0.05

        a = reconstruct_turn_aware_imm(obs, conf, fps=fps)
        b = reconstruct_turn_aware_imm(obs_pert, conf_pert, fps=fps)
        for k in ("rec_pos", "rec_vel", "local_covs", "floor_y_causal", "l_pend_causal"):
            self.assertEqual(float(np.max(np.abs(a[k][: t_cut + 1] - b[k][: t_cut + 1]))), 0.0)

        mca = propagate_mc_mos(a, n_samples=100, seed=42)
        mcb = propagate_mc_mos(b, n_samples=100, seed=42)
        for k in ("median", "std", "p_unstable"):
            self.assertEqual(float(np.max(np.abs(mca[k][: t_cut + 1] - mcb[k][: t_cut + 1]))), 0.0)

        cva = reconstruct_world_cv_kalman_causal(obs, conf, fps=fps, use_tier2_gate=True, coast_tau=0.14)
        cvb = reconstruct_world_cv_kalman_causal(obs_pert, conf_pert, fps=fps, use_tier2_gate=True, coast_tau=0.14)
        for k in ("rec_pos", "rec_vel", "floor_y_causal", "l_pend_causal"):
            self.assertEqual(float(np.max(np.abs(cva[k][: t_cut + 1] - cvb[k][: t_cut + 1]))), 0.0)

    def test_online_streaming_matches_batch_and_mc_frame(self):
        fps = 50.0
        gt = make_synthetic_180_turn(fps=fps, duration_s=1.6)
        obs, conf = inject_limb_swap_and_lag(gt, np.arange(30, 50), LEFT_LEG_JOINTS, np.random.default_rng(7))

        batch = reconstruct_turn_aware_imm(obs, conf, fps=fps)
        tracker = TurnIMMOnlineTracker(fps=fps)
        rng = np.random.default_rng(99)
        for t in range(len(obs)):
            st = tracker.step(obs[t], conf[t])
            self.assertTrue(np.allclose(st["rec_pos"], batch["rec_pos"][t], atol=1e-12))
            self.assertTrue(np.allclose(st["rec_vel"], batch["rec_vel"][t], atol=1e-12))
            mc_f = propagate_mc_mos_frame(st, n_samples=64, rng=rng)
            self.assertTrue(np.isfinite(mc_f["median"]))
            self.assertTrue(0.0 <= mc_f["p_unstable"] <= 1.0)

    def test_overconfident_swap_and_pelvis_yaw_jitter_recovery(self):
        fps = 50.0
        gt = make_synthetic_180_turn(fps=fps)
        occ = np.arange(65, 90)
        eval_fr = np.arange(65, 100)  # Occlusion + post-occlusion reacquisition
        rng = np.random.default_rng(42)
        # +180 deg Left turn => outer-swing occluded leg is RIGHT_LEG_JOINTS
        obs, conf_flat = inject_overconfident_limb_swap(gt, occ, RIGHT_LEG_JOINTS, rng, conf_val=0.95)
        obs, _ = inject_pelvis_yaw_ar1_jitter(obs, std_deg=10.0, phi=0.92, rng=rng)

        b_ref = compute_biomechanics(gt, fps, compute_convex_mos=False)
        imm = reconstruct_turn_aware_imm(obs, conf_flat, fps=fps)
        cv = reconstruct_world_cv_kalman_causal(obs, conf_flat, fps=fps)

        b_imm = compute_biomechanics(
            imm["rec_pos"], fps, joints_vel=imm["rec_vel"],
            heading_xz_ref=imm["pelvis"]["heading_xz"],
            floor_y_ref=imm["floor_y_causal"], l_pend_ref=imm["l_pend_causal"],
            compute_convex_mos=False,
        )
        b_cv = compute_biomechanics(
            cv["rec_pos"], fps, joints_vel=cv["rec_vel"],
            floor_y_ref=cv["floor_y_causal"], l_pend_ref=cv["l_pend_causal"],
            compute_convex_mos=False,
        )

        # Confidence-free gate must trigger despite flat conf = 0.95
        self.assertGreater(int(np.sum(imm["gated_mask"][occ])), 0)
        mae_imm = float(np.mean(np.abs(b_imm["mos_ml"][eval_fr] - b_ref["mos_ml"][eval_fr])))
        mae_cv = float(np.mean(np.abs(b_cv["mos_ml"][eval_fr] - b_ref["mos_ml"][eval_fr])))
        self.assertLess(mae_imm, mae_cv)

    def test_tie_safe_auprc_and_auroc(self):
        # Tied scores must match sklearn average_precision_score (0.50, not optimistic order)
        y_tied = np.array([1, 0, 1, 0], dtype=np.int32)
        s_tied = np.array([0.9, 0.9, 0.0, 0.0], dtype=np.float64)
        self.assertAlmostEqual(compute_pr_auc(y_tied, s_tied), 0.5, places=12)

        # Perfect ranking
        y_perf = np.array([0, 0, 1, 1], dtype=np.int32)
        s_perf = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        self.assertAlmostEqual(compute_pr_auc(y_perf, s_perf), 1.0, places=12)
        self.assertAlmostEqual(compute_roc_auc(y_perf, s_perf), 1.0, places=12)

        # Constant score equals base prevalence
        y_const = np.array([1, 0, 0, 0], dtype=np.int32)
        s_const = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        self.assertAlmostEqual(compute_pr_auc(y_const, s_const), 0.25, places=12)

        # All-negative returns NaN cleanly
        y_zero = np.zeros(5, dtype=np.int32)
        self.assertTrue(math.isnan(compute_pr_auc(y_zero, np.linspace(0, 1, 5))))

    def test_reml_lmm_and_mundlak_within_between_recovery(self):
        rng = np.random.default_rng(2026)
        groups, x_list, y_list = [], [], []
        true_bw, true_bb = 1.5, 4.0
        for s in range(60):
            u_i = rng.normal(0.0, 1.0)
            if s < 25:
                xs = np.array([0.0] * 6 + [1.0] * 6)  # Paired within-subject
            elif s < 45:
                xs = np.zeros(6)
            else:
                xs = np.ones(6)
            x_bar = float(np.mean(xs))
            ys = 5.0 + true_bw * (xs - x_bar) + true_bb * x_bar + u_i + rng.normal(0.0, 0.5, len(xs))
            groups.extend([f"S{s:02d}"] * len(xs))
            x_list.append(xs)
            y_list.append(ys)
        x_all = np.concatenate(x_list)
        y_all = np.concatenate(y_list)

        lmm = fit_random_intercept_lmm(y_all, x_all, groups)
        self.assertLess(lmm["lrt_p"], 1e-6)
        self.assertGreater(lmm["icc"], 0.4)

        mundlak = fit_mundlak_within_between_lmm(y_all, x_all, groups)
        self.assertAlmostEqual(mundlak["beta_within_cm"], true_bw, delta=0.25)
        self.assertAlmostEqual(mundlak["beta_between_cm"], true_bb, delta=0.60)
        self.assertLess(mundlak["lrt_within_p"], 1e-6)
        self.assertLess(mundlak["lrt_between_p"], 1e-4)

    def test_outputs_json_strict_rfc8259_valid(self):
        out_dir = REPO_ROOT / "outputs"
        json_files = sorted(out_dir.glob("*.json"))
        self.assertGreaterEqual(len(json_files), 6)

        def _reject_const(c):
            raise ValueError(f"Non-standard JSON constant: {c}")

        for jf in json_files:
            with self.subTest(file=jf.name):
                json.loads(jf.read_text(), parse_constant=_reject_const)

    def test_clean_narrow_stance_and_crossover_zero_false_gating(self):
        """Clean conf=1.0 narrow stances and midline crossovers must never trigger false gating."""
        fps, T = 100.0, 400
        legs = [J_L_KNEE, J_L_ANKLE, J_L_FOOT, J_R_KNEE, J_R_ANKLE, J_R_FOOT]
        base = make_synthetic_180_turn(fps=fps, duration_s=3.2)[0]
        t = np.arange(T) / fps
        bump = np.sin(np.pi * np.clip(t - 1.5, 0.0, 1.0)) ** 2
        conf = np.ones((T, 22), dtype=np.float64)

        cases = (
            ("small step in", -0.03, 0.0),
            ("narrow stance", -0.12, 0.0),
            ("crossover", -0.30, 0.15),
            ("step out", 0.30, 0.0),
        )
        for name, dx, dz in cases:
            with self.subTest(case=name):
                joints = np.repeat(base[None], T, axis=0)
                for j, w in ((J_L_KNEE, 0.6), (J_L_ANKLE, 1.0), (J_L_FOOT, 1.0)):
                    joints[:, j, 0] += w * dx * bump
                    joints[:, j, 2] += dz * bump

                imm = reconstruct_turn_aware_imm(joints, conf, fps=fps)
                gated_frames = int(imm["gated_mask"][:, legs].any(axis=1).sum())
                imm_err_cm = float(np.linalg.norm(imm["rec_pos"][:, J_L_FOOT] - joints[:, J_L_FOOT], axis=-1).max() * 100.0)
                self.assertEqual(gated_frames, 0)
                self.assertLess(imm_err_cm, 0.6)

                gcv = reconstruct_world_cv_kalman_causal(joints, conf, fps=fps, use_tier2_gate=True, coast_tau=0.14)
                gcv_err_cm = float(np.linalg.norm(gcv["rec_pos"][:, J_L_FOOT] - joints[:, J_L_FOOT], axis=-1).max() * 100.0)
                self.assertLess(gcv_err_cm, 0.8)

    def test_noisy_crossover_ar1_and_maha_gcv_track_reset(self):
        """Verify 1 mm white & 3.5 mm AR(1) crossovers stay ungated, and Maha-Gated CV resets after occlusion."""
        fps, T = 100.0, 400
        legs = [J_L_KNEE, J_L_ANKLE, J_L_FOOT, J_R_KNEE, J_R_ANKLE, J_R_FOOT]
        base = make_synthetic_180_turn(fps=fps, duration_s=3.2)[0]
        t = np.arange(T) / fps
        bump = np.sin(np.pi * np.clip(t - 1.5, 0.0, 1.0)) ** 2
        j_cross = np.repeat(base[None], T, axis=0)
        for j, w in ((J_L_KNEE, 0.6), (J_L_ANKLE, 1.0), (J_L_FOOT, 1.0)):
            j_cross[:, j, 0] += w * (-0.30) * bump
            j_cross[:, j, 2] += 0.15 * bump
        conf = np.ones((T, 22), dtype=np.float64)

        # 1) 1.0 mm white noise & 3.5 mm temporally correlated AR(1) (phi=0.90) noise on 30 cm crossover
        rng = np.random.default_rng(77)
        j_w1 = j_cross + rng.normal(0.0, 0.001, j_cross.shape)
        imm_w1 = reconstruct_turn_aware_imm(j_w1, conf, fps=fps, sigma_meas=0.0035)
        self.assertEqual(int(imm_w1["gated_mask"][:, legs].any(axis=1).sum()), 0)

        e_ar1 = np.zeros_like(j_cross)
        sd_ar1 = 0.0035 * np.sqrt(1.0 - 0.90 ** 2)
        for k in range(1, T):
            e_ar1[k] = 0.90 * e_ar1[k - 1] + rng.normal(0.0, sd_ar1, (22, 3))
        imm_ar1 = reconstruct_turn_aware_imm(j_cross + e_ar1, conf, fps=fps, sigma_meas=0.0035)
        self.assertEqual(int(imm_ar1["gated_mask"][:, legs].any(axis=1).sum()), 0)
        self.assertLess(float(np.linalg.norm(imm_ar1["rec_pos"][:, J_L_FOOT] - j_cross[:, J_L_FOOT], axis=-1).max() * 100.0), 2.5)

        # 2) Maha-Gated World CV must reset cleanly after a 0.50 s mid-pivot occlusion (no permanent lockout)
        j_turn = make_synthetic_180_turn(fps=fps, duration_s=3.2)
        occ = np.arange(140, 190)
        jo, co = inject_limb_swap_and_lag(j_turn, occ, RIGHT_LEG_JOINTS, np.random.default_rng(42))
        gcv = reconstruct_world_cv_kalman_causal(jo, co, fps=fps, sigma_meas=0.0035, use_tier2_gate=True, coast_tau=0.14)
        post_reacq_err_cm = float(np.linalg.norm(gcv["rec_pos"][215:, J_R_FOOT] - j_turn[215:, J_R_FOOT], axis=-1).mean() * 100.0)
        self.assertLess(post_reacq_err_cm, 2.5)

    def test_de_leva_12_segment_to_22_joint_mapping_exact(self):
        """12 de Leva (1996) segment CoMs must map identically to the 22 SMPL joint weights."""
        self.assertEqual(len(DE_LEVA_SEGMENTS), 12)
        self.assertAlmostEqual(sum(seg[3] for seg in DE_LEVA_SEGMENTS), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(DE_LEVA_JOINT_WEIGHTS)), 1.0, places=12)

        rng = np.random.default_rng(123)
        pts = rng.normal(0.0, 1.0, size=(20, 22, 3))
        com_seg = np.zeros((20, 3), dtype=np.float64)
        for j_prox, j_dist, ratio, mass in DE_LEVA_SEGMENTS:
            com_seg += mass * ((1.0 - ratio) * pts[:, j_prox] + ratio * pts[:, j_dist])
        com_joint = np.einsum("j,tjk->tk", DE_LEVA_JOINT_WEIGHTS, pts)
        self.assertTrue(np.allclose(com_seg, com_joint, atol=1e-14))


if __name__ == "__main__":
    unittest.main()
