"""
MERCon v2 Offline Go/No-Go Verification Gate (T1 - T8).

Every test runs at BOTH 30 Hz and 100 Hz with pinned seeds and an INDEPENDENT
Van Loan matrix-exponential OU truth simulator (scipy.linalg.expm).
Zero real data or dev-A fitting is permitted until all 8 tests pass!

Run all tests (single-threaded BLAS recommended for T8 timing):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        python3 -m unittest tests/test_v2_gate.py -v
"""

from __future__ import annotations

import time
import unittest
from typing import Dict, Tuple

import numpy as np
from scipy.linalg import expm
from scipy.stats import chi2

from src.v2.kinematics import (
    COMMON_LR_SWAP_PERM,
    C_ANKLE_L,
    C_ANKLE_R,
    C_FOOT_L,
    C_FOOT_R,
    C_HIP_L,
    C_HIP_R,
    C_KNEE_L,
    C_KNEE_R,
    DEFAULT_DE_LEVA_FEMALE,
    DEFAULT_DE_LEVA_MALE,
    FootBoxParams,
    build_de_leva_model,
    compute_mos_ml_v2_frame,
    compute_progression_lateral_axis,
    compute_soft_hof_secondary_mos,
    drot_y,
    pelvis_basis,
    rot_y,
)
from src.v2.mc_mos import evaluate_mos_point_and_mc_frame, extract_world_kinematics_from_state
from src.v2.ou_ekf import (
    BONE_EDGES,
    IDX_OMEGA,
    IDX_P,
    IDX_PSI,
    IDX_P_VEL,
    IDX_UB,
    IDX_UB_VEL,
    LEG_POS_SLICES,
    LEG_VEL_SLICES,
    MEAS_DIM,
    MEAS_LEG_SLICES,
    N_LEGS,
    STATE_DIM,
    CoupledEKFConfig,
    CoupledOUEKFTracker,
    _PERM_INDICES,
    bone_length_and_jacobian_pelvis_local,
    bone_length_and_jacobian_world,
    build_ou_50d,
    measurement_h_pelvis_local,
    measurement_h_world,
    measurement_jacobian_pelvis_local,
    measurement_jacobian_world,
    ou_block_1d,
    world_velocity_jacobian_pelvis_local,
    world_velocity_pelvis_local,
)
from src.v2.triangulation import fit_visibility_variance_lookup, triangulate_common14_two_view

FREQS = (30.0, 100.0)


# =============================================================================
# Independent Van Loan Matrix-Exponential OU Truth Simulator (Never calls ou_ekf!)
# =============================================================================
def van_loan_ou_1d(dt: float, tau: float, sigma_v: float) -> Tuple[np.ndarray, np.ndarray]:
    """Independent Van Loan matrix-exponential discretization of 1D OU SDE."""
    A = np.array([[0.0, 1.0], [0.0, -1.0 / tau]], dtype=np.float64)
    Gc = np.array([[0.0, 0.0], [0.0, 2.0 * (sigma_v ** 2) / tau]], dtype=np.float64)
    M = np.zeros((4, 4), dtype=np.float64)
    M[0:2, 0:2] = -A * dt
    M[0:2, 2:4] = Gc * dt
    M[2:4, 2:4] = A.T * dt
    E = expm(M)
    F_vl = E[2:4, 2:4].T
    Q_vl = F_vl @ E[0:2, 2:4]
    Q_vl = 0.5 * (Q_vl + Q_vl.T)
    return F_vl, Q_vl


def van_loan_ou_50d(cfg: CoupledEKFConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Build 50x50 (F, Q) strictly via independent Van Loan matrix exponentials."""
    dt = 1.0 / cfg.fps
    F = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
    Q = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)

    def _put3(ps: slice, vs: slice, f2: np.ndarray, q2: np.ndarray) -> None:
        p0, v0 = ps.start, vs.start
        for d in range(3):
            F[p0 + d, p0 + d] = f2[0, 0]
            F[p0 + d, v0 + d] = f2[0, 1]
            F[v0 + d, p0 + d] = f2[1, 0]
            F[v0 + d, v0 + d] = f2[1, 1]
            Q[p0 + d, p0 + d] = q2[0, 0]
            Q[p0 + d, v0 + d] = q2[0, 1]
            Q[v0 + d, p0 + d] = q2[1, 0]
            Q[v0 + d, v0 + d] = q2[1, 1]

    _put3(IDX_P, IDX_P_VEL, *van_loan_ou_1d(dt, cfg.tau_p, cfg.sigma_vp))
    fw, qw = van_loan_ou_1d(dt, cfg.tau_omega, cfg.sigma_omega)
    F[IDX_PSI : IDX_OMEGA + 1, IDX_PSI : IDX_OMEGA + 1] = fw
    Q[IDX_PSI : IDX_OMEGA + 1, IDX_PSI : IDX_OMEGA + 1] = qw
    _put3(IDX_UB, IDX_UB_VEL, *van_loan_ou_1d(dt, cfg.tau_ub, cfg.sigma_vub))
    fl, ql = van_loan_ou_1d(dt, cfg.tau_limb, cfg.sigma_vlimb)
    for k in range(N_LEGS):
        _put3(LEG_POS_SLICES[k], LEG_VEL_SLICES[k], fl, ql)
    return F, Q


def make_anatomical_mean_state(b_hip: float = 0.10) -> Tuple[np.ndarray, np.ndarray]:
    """Realistic standing 50D pelvis-local state + matching bone lengths L_ref (6,)."""
    x = np.zeros(STATE_DIM, dtype=np.float64)
    x[IDX_P] = np.array([0.0, 0.95, 0.0], dtype=np.float64)
    x[IDX_PSI] = 0.25
    x[IDX_UB] = np.array([0.0, 0.36, 0.01], dtype=np.float64)
    # Local leg joints: [x_lat (+left), y_up, z_fwd]
    leg_pos = [
        np.array([+b_hip, -0.43, 0.02]),   # L knee
        np.array([-b_hip, -0.43, -0.02]),  # R knee
        np.array([+b_hip, -0.86, 0.00]),   # L ankle
        np.array([-b_hip, -0.86, -0.04]),  # R ankle
        np.array([+b_hip, -0.92, 0.14]),   # L foot D
        np.array([-b_hip, -0.92, 0.10]),   # R foot D
    ]
    for k in range(N_LEGS):
        x[LEG_POS_SLICES[k]] = leg_pos[k]

    L_ref = np.empty(6, dtype=np.float64)
    for e_i in range(6):
        c_val, _ = bone_length_and_jacobian_pelvis_local(x, e_i, b_hip)
        L_ref[e_i] = c_val
    return x, L_ref


def simulate_van_loan_ou_run(
    cfg: CoupledEKFConfig,
    T: int,
    b_hip: float,
    sigma_meas: float,
    rng: np.random.Generator,
    x0_mean: np.ndarray,
    P0: np.ndarray,
    F_vl: np.ndarray,
    L_Q_vl: np.ndarray,
    L_P0: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate model-matched (x_true (T, 50), z_obs (T, 27)) using independent Van Loan matrices."""
    x_true = np.empty((T, STATE_DIM), dtype=np.float64)
    z_obs = np.empty((T, MEAS_DIM), dtype=np.float64)
    x_cur = x0_mean + L_P0 @ rng.standard_normal(STATE_DIM)
    for t in range(T):
        if t > 0:
            x_cur = F_vl @ x_cur + L_Q_vl @ rng.standard_normal(STATE_DIM)
        x_true[t] = x_cur
        z_clean = measurement_h_pelvis_local(x_cur, b_hip)
        z_obs[t] = z_clean + sigma_meas * rng.standard_normal(MEAS_DIM)
    return x_true, z_obs


def _build_crossover_or_stance_trajectory(
    fps: float,
    duration_s: float,
    b_hip: float = 0.10,
    crossover: bool = False,
    cross_start_s: float = 0.50,
    cross_dur_s: float = 1.00,
    turn_rate: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build deterministic human turning trajectory:
      - If crossover=True: ankle/foot lateral separation smoothly sweeps +15 -> -15 -> +15 cm
        over cross_dur_s (knees sweep proportionally) with NO swap injected.
      - If crossover=False: matched no-crossover control at steady +15 cm lateral separation.
    Returns (x_true (T, 50), z_clean (T, 27), L_ref (6,)).
    """
    T = int(round(duration_s * fps))
    dt = 1.0 / fps
    t_arr = np.arange(T, dtype=np.float64) * dt
    x0, L_ref = make_anatomical_mean_state(b_hip=b_hip)
    x_true = np.zeros((T, STATE_DIM), dtype=np.float64)

    # Smooth turning pelvis trajectory
    for t in range(T):
        tt = t_arr[t]
        psi = 0.25 + turn_rate * tt
        x_true[t] = x0
        x_true[t, IDX_P] = np.array([0.15 * np.sin(0.5 * tt), 0.95, 0.35 * tt])
        x_true[t, IDX_P_VEL] = np.array([0.075 * np.cos(0.5 * tt), 0.0, 0.35])
        x_true[t, IDX_PSI] = psi
        x_true[t, IDX_OMEGA] = turn_rate

        # Ankle lateral separation: half-sep = +0.075 m (+15 cm total separation)
        # During 1 s crossover: half-sep sweeps +0.075 -> -0.075 -> +0.075 (+15 -> -15 -> +15 cm)
        if crossover and (cross_start_s <= tt <= cross_start_s + cross_dur_s):
            u = (tt - cross_start_s) / cross_dur_s
            half_sep = 0.075 * np.cos(2.0 * np.pi * u)
            dhalf_sep = -0.075 * (2.0 * np.pi / cross_dur_s) * np.sin(2.0 * np.pi * u)
            # Slight AP stride offset during crossover so feet pass cleanly
            ap_off = 0.12 * np.sin(np.pi * u)
            dap_off = 0.12 * (np.pi / cross_dur_s) * np.cos(np.pi * u)
        else:
            half_sep = 0.075
            dhalf_sep = 0.0
            ap_off = 0.0
            dap_off = 0.0

        knee_half = 0.5 * (b_hip + half_sep)
        dknee_half = 0.5 * dhalf_sep

        # L/R knees
        x_true[t, LEG_POS_SLICES[0]] = np.array([+knee_half, -0.43, 0.02 + 0.5 * ap_off])
        x_true[t, LEG_VEL_SLICES[0]] = np.array([+dknee_half, 0.0, 0.5 * dap_off])
        x_true[t, LEG_POS_SLICES[1]] = np.array([-knee_half, -0.43, -0.02 - 0.5 * ap_off])
        x_true[t, LEG_VEL_SLICES[1]] = np.array([-dknee_half, 0.0, -0.5 * dap_off])

        # L/R ankles
        x_true[t, LEG_POS_SLICES[2]] = np.array([+half_sep, -0.86, ap_off])
        x_true[t, LEG_VEL_SLICES[2]] = np.array([+dhalf_sep, 0.0, dap_off])
        x_true[t, LEG_POS_SLICES[3]] = np.array([-half_sep, -0.86, -ap_off])
        x_true[t, LEG_VEL_SLICES[3]] = np.array([-dhalf_sep, 0.0, -dap_off])

        # L/R feet D
        x_true[t, LEG_POS_SLICES[4]] = np.array([+half_sep, -0.92, 0.14 + ap_off])
        x_true[t, LEG_VEL_SLICES[4]] = np.array([+dhalf_sep, 0.0, dap_off])
        x_true[t, LEG_POS_SLICES[5]] = np.array([-half_sep, -0.92, 0.14 - ap_off])
        x_true[t, LEG_VEL_SLICES[5]] = np.array([-dhalf_sep, 0.0, -dap_off])

    # Recompute exact L_ref from frame 0
    for e_i in range(6):
        L_ref[e_i], _ = bone_length_and_jacobian_pelvis_local(x_true[0], e_i, b_hip)

    z_clean = np.array([measurement_h_pelvis_local(x_true[t], b_hip) for t in range(T)], dtype=np.float64)
    return x_true, z_clean, L_ref


# =============================================================================
# Offline Go/No-Go Verification Gate Test Suite (T1 - T8)
# =============================================================================
class TestV2GoNoGoGate(unittest.TestCase):
    """Strict 8-test verification gate run at both 30 Hz and 100 Hz."""

    # -------------------------------------------------------------------------
    # T1: Geometry invariants
    # -------------------------------------------------------------------------
    def test_T1_geometry_invariants(self) -> None:
        rng = np.random.default_rng(101)
        # 1. R(psi) orthonormal, det = 1, right-handed basis, positive omega = left turn
        for psi in rng.uniform(-2.0 * np.pi, 2.0 * np.pi, size=50):
            R = rot_y(float(psi))
            self.assertLess(float(np.max(np.abs(R.T @ R - np.eye(3)))), 1e-12)
            self.assertLess(abs(float(np.linalg.det(R)) - 1.0), 1e-12)
            e_lat, e_y, e_fwd = pelvis_basis(float(psi))
            self.assertLess(float(np.max(np.abs(np.cross(e_lat, e_y) - e_fwd))), 1e-12)

        # Positive omega at psi=0 turns forward [0,0,1] toward +x ([+1,0,0])
        d_fwd_0 = drot_y(0.0) @ np.array([0.0, 0.0, 1.0])
        self.assertLess(float(np.max(np.abs(d_fwd_0 - np.array([1.0, 0.0, 0.0])))), 1e-12)

        # 2. Male & female de Leva CoM weights sum to 1.0 (1e-12)
        for sex in ("male", "female"):
            m = build_de_leva_model(sex, kappa_head=0.30)
            self.assertLess(abs(float(np.sum(m.com_weights_common14)) - 1.0), 1e-12)
            self.assertLess(abs(float(np.sum(m.ub_weights_6)) - 1.0), 1e-12)
            self.assertLess(abs(m.w_pelvis + m.w_ub + 2.0 * (m.w_knee_side + m.w_ankle_side) - 1.0), 1e-12)

        # 3. z_UB and MoS_ML bit-identical under L/R relabeling; invariant to Y-rotation + translation
        common14 = rng.normal(0.0, 0.3, size=(14, 3))
        common14[C_HIP_L] = np.array([0.10, 0.95, 0.0])
        common14[C_HIP_R] = np.array([-0.10, 0.95, 0.0])
        common14[C_ANKLE_L] = np.array([0.12, 0.08, 0.02])
        common14[C_FOOT_L] = np.array([0.12, 0.02, 0.16])
        common14[C_ANKLE_R] = np.array([-0.11, 0.08, -0.03])
        common14[C_FOOT_R] = np.array([-0.11, 0.02, 0.11])
        vel14 = rng.normal(0.0, 0.2, size=(14, 3))

        z_ub_orig = DEFAULT_DE_LEVA_MALE.compute_z_ub(common14)
        common14_sw = common14[COMMON_LR_SWAP_PERM]
        vel14_sw = vel14[COMMON_LR_SWAP_PERM]
        z_ub_sw = DEFAULT_DE_LEVA_MALE.compute_z_ub(common14_sw)
        self.assertTrue(np.array_equal(z_ub_orig, z_ub_sw), "z_UB must be bit-identical under L/R swap")

        com_p = DEFAULT_DE_LEVA_MALE.compute_com_from_common14(common14)
        com_v = DEFAULT_DE_LEVA_MALE.compute_com_from_common14(vel14)
        com_p_sw = DEFAULT_DE_LEVA_MALE.compute_com_from_common14(common14_sw)
        com_v_sw = DEFAULT_DE_LEVA_MALE.compute_com_from_common14(vel14_sw)
        self.assertTrue(np.array_equal(com_p, com_p_sw))
        self.assertTrue(np.array_equal(com_v, com_v_sw))

        psi = 0.42
        mos_orig, _, _ = compute_mos_ml_v2_frame(
            com_p, com_v, psi,
            common14[C_ANKLE_L], common14[C_FOOT_L],
            common14[C_ANKLE_R], common14[C_FOOT_R],
            stature_m=1.75, l_pend=0.95,
        )
        mos_sw, _, _ = compute_mos_ml_v2_frame(
            com_p_sw, com_v_sw, psi,
            common14_sw[C_ANKLE_L], common14_sw[C_FOOT_L],
            common14_sw[C_ANKLE_R], common14_sw[C_FOOT_R],
            stature_m=1.75, l_pend=0.95,
        )
        self.assertTrue(np.array_equal(mos_orig, mos_sw), "MoS_ML must be bit-identical under L/R swap")

        # Rigid Y-rotation + 3D translation invariance
        for _ in range(20):
            dpsi = float(rng.uniform(-np.pi, np.pi))
            trans = rng.uniform(-5.0, 5.0, size=3)
            R_d = rot_y(dpsi)
            c_rot = (common14 @ R_d.T) + trans[None, :]
            v_rot = vel14 @ R_d.T
            cp_r = DEFAULT_DE_LEVA_MALE.compute_com_from_common14(c_rot)
            cv_r = DEFAULT_DE_LEVA_MALE.compute_com_from_common14(v_rot)
            mos_r, _, _ = compute_mos_ml_v2_frame(
                cp_r, cv_r, psi + dpsi,
                c_rot[C_ANKLE_L], c_rot[C_FOOT_L],
                c_rot[C_ANKLE_R], c_rot[C_FOOT_R],
                stature_m=1.75, l_pend=0.95,
            )
            self.assertLess(abs(float(mos_r) - float(mos_orig)), 1e-12)

        # 4. Hand-computed static double-stance MoS_ML reproduced to 1e-12
        # psi = 0 => e_lat = [+1, 0], e_fwd = [0, +1].
        # Ankles at x = +0.15 (L), -0.15 (R), feet pointing straight +z.
        # Box half-width hw = 0.5 * 0.055 * 1.80 = 0.0495 m => B+ = +0.1995, B- = -0.1995.
        # CoM static at x = +0.04, v = 0 => XCoM_x = +0.04 => MoS = min(0.1995-0.04, 0.04-(-0.1995)) = 0.1595 m.
        H = 1.80
        box = FootBoxParams(alpha_a=0.038, alpha_d=0.114, alpha_w=0.055)
        mos_hand, _, _ = compute_mos_ml_v2_frame(
            np.array([0.04, 0.95, 0.0]),
            np.zeros(3),
            0.0,
            np.array([+0.15, 0.08, 0.0]),
            np.array([+0.15, 0.02, 0.15]),
            np.array([-0.15, 0.08, 0.0]),
            np.array([-0.15, 0.02, 0.15]),
            stature_m=H,
            l_pend=0.95,
            box=box,
        )
        expected = (0.15 + 0.5 * 0.055 * H) - 0.04
        self.assertLess(abs(float(mos_hand) - expected), 1e-12)

        # 5. Secondary soft-Hof weights sum to 1.0 identically even when both feet are high in the air
        sh_res = compute_soft_hof_secondary_mos(
            np.array([[0.04, 0.95, 0.0]]), np.zeros((1, 3)), np.array([0.0]),
            np.array([[+0.15, 0.50, 0.0]]), np.array([[+0.15, 0.45, 0.15]]), np.array([[0.0, 0.0, 2.0]]),
            np.array([[-0.15, 0.50, 0.0]]), np.array([[-0.15, 0.45, 0.15]]), np.array([[0.0, 0.0, 2.0]]),
            np.array([0.0]), np.array([0.95]), stature_m=H, box=box,
        )
        w_sum = float(sh_res["w_L"][0] + sh_res["w_R"][0] + sh_res["w_LR"][0])
        self.assertLess(abs(w_sum - 1.0), 1e-12)

        # 6. Quick 2-Cam triangulation + cross-view swap fix + progression axis sanity check
        K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
        P1 = K @ np.hstack([rot_y(0.4), np.array([[0.0], [-0.5], [4.0]])])
        P2 = K @ np.hstack([rot_y(-0.4), np.array([[0.0], [-0.5], [4.0]])])
        pts1 = np.empty((14, 2))
        pts2 = np.empty((14, 2))
        for j in range(14):
            q1 = P1 @ np.append(common14[j], 1.0)
            q2 = P2 @ np.append(common14[j], 1.0)
            pts1[j] = q1[:2] / q1[2]
            pts2[j] = q2[:2] / q2[2]
        # Swap L/R ankles in view 2 only -> triangulation must recover exact unswapped 3D ankles!
        pts2_bad = pts2.copy()
        pts2_bad[C_ANKLE_L], pts2_bad[C_ANKLE_R] = pts2[C_ANKLE_R].copy(), pts2[C_ANKLE_L].copy()
        X_rec, _, _ = triangulate_common14_two_view(P1, P2, pts1, np.ones(14), pts2_bad, np.ones(14))
        self.assertLess(float(np.max(np.abs(X_rec - common14))), 1e-9)

        # Progression axis well-defined at zero speed (equals pelvis lateral axis)
        for fps in FREQS:
            T_p = int(round(2.0 * fps))
            e_lat_prog, min_n = compute_progression_lateral_axis(
                np.zeros((T_p, 2)), np.full(T_p, 0.35), fps=fps, v0=0.20
            )
            self.assertAlmostEqual(min_n, 0.20, places=6)
            expected_lat = np.array([np.cos(0.35), -np.sin(0.35)])
            self.assertLess(float(np.max(np.abs(e_lat_prog - expected_lat[None, :]))), 1e-12)

    # -------------------------------------------------------------------------
    # T2: Analytical Jacobians vs. Central Finite Differences (1000 random states)
    # -------------------------------------------------------------------------
    def test_T2_jacobians(self) -> None:
        rng = np.random.default_rng(202)
        h = 1e-6
        b_hip = 0.11

        max_rel_H_loc = 0.0
        max_rel_V_loc = 0.0
        max_rel_B_loc = 0.0
        max_rel_H_wld = 0.0
        max_rel_B_wld = 0.0

        for _ in range(1000):
            x = rng.normal(0.0, 0.6, size=STATE_DIM)
            x[IDX_PSI] = float(rng.uniform(-np.pi, np.pi))
            x[IDX_OMEGA] = float(rng.uniform(-3.0, 3.0))
            # Ensure bones are well away from degeneracy
            for k in range(N_LEGS):
                x[LEG_POS_SLICES[k]] += np.array([0.12 if k % 2 == 0 else -0.12, -0.35 * (k // 2 + 1), 0.05 * k])

            # 1. Pelvis-local measurement Jacobian H (27x50)
            H_ana = measurement_jacobian_pelvis_local(x, b_hip)
            H_fd = np.empty_like(H_ana)
            for j in range(STATE_DIM):
                xp = x.copy(); xp[j] += h
                xm = x.copy(); xm[j] -= h
                H_fd[:, j] = (measurement_h_pelvis_local(xp, b_hip) - measurement_h_pelvis_local(xm, b_hip)) / (2.0 * h)
            rel = float(np.linalg.norm(H_ana - H_fd) / max(np.linalg.norm(H_fd), 1e-12))
            max_rel_H_loc = max(max_rel_H_loc, rel)

            # 2. Velocity-output Jacobian J_vel (27x50, includes R' u_dot + omega R'' u)
            V_ana = world_velocity_jacobian_pelvis_local(x, b_hip)
            V_fd = np.empty_like(V_ana)
            for j in range(STATE_DIM):
                xp = x.copy(); xp[j] += h
                xm = x.copy(); xm[j] -= h
                V_fd[:, j] = (world_velocity_pelvis_local(xp, b_hip) - world_velocity_pelvis_local(xm, b_hip)) / (2.0 * h)
            rel_v = float(np.linalg.norm(V_ana - V_fd) / max(np.linalg.norm(V_fd), 1e-12))
            max_rel_V_loc = max(max_rel_V_loc, rel_v)

            # 3. Bone-constraint rows (6 edges, pelvis-local & world)
            for e_i in range(6):
                _, J_ana = bone_length_and_jacobian_pelvis_local(x, e_i, b_hip)
                J_fd = np.empty_like(J_ana)
                for j in range(STATE_DIM):
                    xp = x.copy(); xp[j] += h
                    xm = x.copy(); xm[j] -= h
                    cp, _ = bone_length_and_jacobian_pelvis_local(xp, e_i, b_hip)
                    cm, _ = bone_length_and_jacobian_pelvis_local(xm, e_i, b_hip)
                    J_fd[j] = (cp - cm) / (2.0 * h)
                max_rel_B_loc = max(max_rel_B_loc, float(np.linalg.norm(J_ana - J_fd) / max(np.linalg.norm(J_fd), 1e-12)))

                _, Jw_ana = bone_length_and_jacobian_world(x, e_i, b_hip)
                Jw_fd = np.empty_like(Jw_ana)
                for j in range(STATE_DIM):
                    xp = x.copy(); xp[j] += h
                    xm = x.copy(); xm[j] -= h
                    cp, _ = bone_length_and_jacobian_world(xp, e_i, b_hip)
                    cm, _ = bone_length_and_jacobian_world(xm, e_i, b_hip)
                    Jw_fd[j] = (cp - cm) / (2.0 * h)
                max_rel_B_wld = max(max_rel_B_wld, float(np.linalg.norm(Jw_ana - Jw_fd) / max(np.linalg.norm(Jw_fd), 1e-12)))

            # 4. World-frame measurement Jacobian H_w (27x50)
            Hw_ana = measurement_jacobian_world(x, b_hip)
            Hw_fd = np.empty_like(Hw_ana)
            for j in range(STATE_DIM):
                xp = x.copy(); xp[j] += h
                xm = x.copy(); xm[j] -= h
                Hw_fd[:, j] = (measurement_h_world(xp, b_hip) - measurement_h_world(xm, b_hip)) / (2.0 * h)
            max_rel_H_wld = max(max_rel_H_wld, float(np.linalg.norm(Hw_ana - Hw_fd) / max(np.linalg.norm(Hw_fd), 1e-12)))

        self.assertLess(max_rel_H_loc, 1e-6)
        self.assertLess(max_rel_V_loc, 1e-6)
        self.assertLess(max_rel_B_loc, 1e-6)
        self.assertLess(max_rel_H_wld, 1e-6)
        self.assertLess(max_rel_B_wld, 1e-6)

    # -------------------------------------------------------------------------
    # T3: OU Discretization vs. Independent Van Loan, Stationary Variance & CWNA Limit
    # -------------------------------------------------------------------------
    def test_T3_ou_discretization(self) -> None:
        for fps in FREQS:
            dt = 1.0 / fps
            for tau in (0.15, 0.25, 0.50, 1.20):
                for sv in (0.35, 0.80, 1.80):
                    F_cf, Q_cf = ou_block_1d(dt, tau, sv)
                    F_vl, Q_vl = van_loan_ou_1d(dt, tau, sv)
                    rel_F = float(np.linalg.norm(F_cf - F_vl) / np.linalg.norm(F_vl))
                    rel_Q = float(np.linalg.norm(Q_cf - Q_vl) / np.linalg.norm(Q_vl))
                    self.assertLess(rel_F, 1e-10, f"F mismatch at fps={fps}, tau={tau}")
                    self.assertLess(rel_Q, 1e-10, f"Q mismatch at fps={fps}, tau={tau}")

            # Stationary velocity variance P[1,1] -> sigma_v^2 under pure prediction
            tau_s, sv_s = 0.25, 1.35
            F_s, Q_s = ou_block_1d(dt, tau_s, sv_s)
            P = np.diag([0.05, 0.01])
            n_steps = int(round(12.0 * tau_s * fps))
            for _ in range(n_steps):
                P = F_s @ P @ F_s.T + Q_s
            self.assertLess(abs(P[1, 1] - sv_s ** 2) / (sv_s ** 2), 1e-6)

            # CWNA limit: tau -> inf with q = 2*sigma_v^2/tau held fixed
            q_fixed = 4.0
            tau_big = 1e8
            sv_big = float(np.sqrt(0.5 * q_fixed * tau_big))
            _, Q_lim = ou_block_1d(dt, tau_big, sv_big)
            Q_cwna = q_fixed * np.array(
                [[(dt ** 3) / 3.0, (dt ** 2) / 2.0], [(dt ** 2) / 2.0, dt]], dtype=np.float64
            )
            rel_cwna = float(np.linalg.norm(Q_lim - Q_cwna) / np.linalg.norm(Q_cwna))
            self.assertLess(rel_cwna, 1e-6)

    # -------------------------------------------------------------------------
    # T4: Filter Consistency (NEES, NIS, HMM+Outlier Clean Mode, & Adaptive R Step)
    # -------------------------------------------------------------------------
    def test_T4_filter_consistency_and_adaptive_R(self) -> None:
        b_hip = 0.10
        sigma_meas = 0.005  # 5 mm
        N_runs = 100
        T_frames = 300
        x0_mean, _ = make_anatomical_mean_state(b_hip=b_hip)
        P0 = np.diag(
            [1e-4] * 3 + [1e-2] * 3 + [1e-4, 1e-2]
            + [1e-4] * 3 + [1e-2] * 3
            + ([1e-4] * 3 + [1e-2] * 3) * N_LEGS
        )
        L_P0 = np.linalg.cholesky(P0)

        lo_nees = float(chi2.ppf(0.025, STATE_DIM * N_runs) / N_runs)
        hi_nees = float(chi2.ppf(0.975, STATE_DIM * N_runs) / N_runs)
        lo_nis = float(chi2.ppf(0.025, MEAS_DIM * N_runs) / N_runs)
        hi_nis = float(chi2.ppf(0.975, MEAS_DIM * N_runs) / N_runs)

        for fps in FREQS:
            rng = np.random.default_rng(400 + int(fps))
            cfg_clean = CoupledEKFConfig(
                fps=fps,
                sigma_vp=0.40, sigma_omega=0.60, sigma_vub=0.20, sigma_vlimb=0.50,
                r_init=sigma_meas ** 2,
                adapt_r=False,
                hip_tilt_std=0.0,
                use_hmm_outliers=False,
                use_bone_constraint=False,
                use_rollback=False,
            )
            F_vl, Q_vl = van_loan_ou_50d(cfg_clean)
            L_Q_vl = np.linalg.cholesky(Q_vl)

            # 1. Pure EKF NEES (50D) & NIS (27D)
            nees_mat = np.empty((N_runs, T_frames), dtype=np.float64)
            nis_mat = np.empty((N_runs, T_frames), dtype=np.float64)

            for r in range(N_runs):
                x_true, z_obs = simulate_van_loan_ou_run(
                    cfg_clean, T_frames, b_hip, sigma_meas, rng, x0_mean, P0, F_vl, L_Q_vl, L_P0
                )
                trk = CoupledOUEKFTracker(cfg_clean, b_hip=b_hip)
                trk.reset(x0_mean, P0)
                for t in range(T_frames):
                    out = trk.step(z_obs[t], predict_first=(t > 0))
                    err = x_true[t] - out["x_post"]
                    nees_mat[r, t] = float(err @ np.linalg.solve(out["P_post"], err))
                    nis_mat[r, t] = float(out["nis"])

            nees_avg = np.mean(nees_mat, axis=0)
            nis_avg = np.mean(nis_mat, axis=0)
            nees_in_band = float(np.mean((nees_avg >= lo_nees) & (nees_avg <= hi_nees)))
            nis_in_band = float(np.mean((nis_avg >= lo_nis) & (nis_avg <= hi_nis)))
            nees_mean = float(np.mean(nees_avg))
            nis_mean = float(np.mean(nis_avg))

            self.assertGreaterEqual(nees_in_band, 0.90, f"fps={fps} NEES band frac={nees_in_band:.3f}")
            self.assertLessEqual(abs(nees_mean - STATE_DIM) / STATE_DIM, 0.03, f"fps={fps} NEES mean={nees_mean:.2f}")
            self.assertGreaterEqual(nis_in_band, 0.90, f"fps={fps} NIS band frac={nis_in_band:.3f}")
            self.assertLessEqual(abs(nis_mean - MEAS_DIM) / MEAS_DIM, 0.03, f"fps={fps} NIS mean={nis_mean:.2f}")

            # 2. Repeat with HMM + outlier mixture ON (still clean data): NEES mean within +/-5%
            cfg_hmm = CoupledEKFConfig(
                fps=fps,
                sigma_vp=0.40, sigma_omega=0.60, sigma_vub=0.20, sigma_vlimb=0.50,
                r_init=sigma_meas ** 2,
                adapt_r=False,
                hip_tilt_std=0.0,
                use_hmm_outliers=True,
                use_bone_constraint=False,
                use_rollback=True,
            )
            nees_hmm = np.empty((N_runs, T_frames), dtype=np.float64)
            rng_h = np.random.default_rng(450 + int(fps))
            for r in range(N_runs):
                x_true, z_obs = simulate_van_loan_ou_run(
                    cfg_hmm, T_frames, b_hip, sigma_meas, rng_h, x0_mean, P0, F_vl, L_Q_vl, L_P0
                )
                trk = CoupledOUEKFTracker(cfg_hmm, b_hip=b_hip)
                trk.reset(x0_mean, P0)
                for t in range(T_frames):
                    out = trk.step(z_obs[t], predict_first=(t > 0))
                    err = x_true[t] - out["x_post"]
                    nees_hmm[r, t] = float(err @ np.linalg.solve(out["P_post"], err))
            nees_hmm_mean = float(np.mean(nees_hmm))
            self.assertLessEqual(abs(nees_hmm_mean - STATE_DIM) / STATE_DIM, 0.05, f"fps={fps} HMM NEES={nees_hmm_mean:.2f}")

            # 3. Noise step 3.5 mm -> 15 mm: r_hat within +/-10% of truth after 3*tau_R
            tau_r = 2.0
            cfg_adapt = CoupledEKFConfig(
                fps=fps,
                sigma_vp=0.40, sigma_omega=0.60, sigma_vub=0.20, sigma_vlimb=0.50,
                r_init=0.0035 ** 2,
                r_min=0.001 ** 2,
                r_max=0.10 ** 2,
                tau_r=tau_r,
                adapt_r=True,
                hip_tilt_std=0.0,
                use_hmm_outliers=True,
                use_bone_constraint=False,
                use_rollback=True,
            )
            t_step = int(round(3.0 * fps))
            t_check = t_step + int(round(3.0 * tau_r * fps))
            T_ad = t_check + 5
            r_true_new = 0.015 ** 2
            r_hats_at_check = []
            rng_a = np.random.default_rng(480 + int(fps))
            for r in range(25):
                x_cur = x0_mean + L_P0 @ rng_a.standard_normal(STATE_DIM)
                trk = CoupledOUEKFTracker(cfg_adapt, b_hip=b_hip)
                trk.reset(x0_mean, P0)
                for t in range(T_ad):
                    if t > 0:
                        x_cur = F_vl @ x_cur + L_Q_vl @ rng_a.standard_normal(STATE_DIM)
                    sig_t = 0.0035 if t < t_step else 0.015
                    z_t = measurement_h_pelvis_local(x_cur, b_hip) + sig_t * rng_a.standard_normal(MEAS_DIM)
                    out = trk.step(z_t, predict_first=(t > 0))
                    if t == t_check:
                        r_hats_at_check.append(float(out["r_hat"]))
            mean_r_hat = float(np.mean(r_hats_at_check))
            rel_err_var = abs(mean_r_hat - r_true_new) / r_true_new
            self.assertLessEqual(rel_err_var, 0.10, f"fps={fps} r_hat={mean_r_hat:.6e} vs {r_true_new:.6e} (rel={rel_err_var:.3f})")

    # -------------------------------------------------------------------------
    # T5: Raw Monte Carlo Calibration (M=500, 500 runs x 5 frames >= 1s apart)
    # -------------------------------------------------------------------------
    def test_T5_raw_mc_calibration(self) -> None:
        b_hip = 0.10
        sigma_meas = 0.005
        stature_m = 1.75
        l_pend = 0.95
        n_runs = 500
        x0_mean, _ = make_anatomical_mean_state(b_hip=b_hip)
        P0 = np.diag(
            [1e-4] * 3 + [1e-2] * 3 + [1e-4, 1e-2]
            + [1e-4] * 3 + [1e-2] * 3
            + ([1e-4] * 3 + [1e-2] * 3) * N_LEGS
        )
        L_P0 = np.linalg.cholesky(P0)

        for fps in FREQS:
            rng = np.random.default_rng(500 + int(fps))
            # Mild realistic OU velocities so feet stay anatomically valid over 5 s
            cfg = CoupledEKFConfig(
                fps=fps,
                tau_p=0.50, sigma_vp=0.30,
                tau_omega=0.50, sigma_omega=0.45,
                tau_ub=0.30, sigma_vub=0.05,
                tau_limb=0.25, sigma_vlimb=0.08,
                r_init=sigma_meas ** 2,
                adapt_r=False,
                hip_tilt_std=0.0,
                use_hmm_outliers=False,
                use_bone_constraint=False,
                use_rollback=False,
            )
            F_vl, Q_vl = van_loan_ou_50d(cfg)
            L_Q_vl = np.linalg.cholesky(Q_vl)

            eval_times_s = (1.0, 2.0, 3.0, 4.0, 5.0)
            eval_frames = [int(round(ts * fps)) for ts in eval_times_s]
            T_sim = eval_frames[-1] + 1

            covered = np.empty((n_runs, len(eval_frames)), dtype=np.float64)
            z_scores = np.empty((n_runs, len(eval_frames)), dtype=np.float64)

            for r in range(n_runs):
                x_true, z_obs = simulate_van_loan_ou_run(
                    cfg, T_sim, b_hip, sigma_meas, rng, x0_mean, P0, F_vl, L_Q_vl, L_P0
                )
                trk = CoupledOUEKFTracker(cfg, b_hip=b_hip)
                trk.reset(x0_mean, P0)
                eval_set = {f: idx for idx, f in enumerate(eval_frames)}
                for t in range(T_sim):
                    out = trk.step(z_obs[t], predict_first=(t > 0))
                    if t in eval_set:
                        ei = eval_set[t]
                        # Ground-truth MoS from x_true[t]
                        det_gt = extract_world_kinematics_from_state(x_true[t], frame_mode="pelvis_local")
                        y_gt, _, _ = compute_mos_ml_v2_frame(
                            det_gt["com_pos"], det_gt["com_vel"], det_gt["psi"],
                            det_gt["ankle_L"], det_gt["foot_L"], det_gt["ankle_R"], det_gt["foot_R"],
                            stature_m=stature_m, l_pend=l_pend,
                        )
                        mc = evaluate_mos_point_and_mc_frame(
                            out["x_post"], out["P_post"],
                            stature_m=stature_m, l_pend=l_pend,
                            run_id=r, frame_idx=t, n_samples=500,
                        )
                        y_val = float(y_gt)
                        covered[r, ei] = 1.0 if (mc["mos_q05"] <= y_val <= mc["mos_q95"]) else 0.0
                        z_scores[r, ei] = abs(y_val - float(mc["mos_median"])) / max(float(mc["mos_std"]), 1e-9)

            cov_emp = float(np.mean(covered))
            k_raw = float(np.quantile(z_scores.ravel(), 0.90))
            # Run-cluster bootstrap 95% CI for k_raw
            b_rng = np.random.default_rng(599 + int(fps))
            boot_k = np.empty(500, dtype=np.float64)
            for b in range(500):
                b_idx = b_rng.integers(0, n_runs, size=n_runs)
                boot_k[b] = float(np.quantile(z_scores[b_idx].ravel(), 0.90))
            ci_lo, ci_hi = np.percentile(boot_k, [2.5, 97.5])
            print(f"[T5 fps={fps:5.1f}] MC 90% cov={cov_emp:.4f}, k_raw={k_raw:.3f} (95% CI [{ci_lo:.3f}, {ci_hi:.3f}])")

            self.assertGreaterEqual(cov_emp, 0.88, f"fps={fps} MC cov={cov_emp:.4f} < 0.88")
            self.assertLessEqual(cov_emp, 0.92, f"fps={fps} MC cov={cov_emp:.4f} > 0.92")
            self.assertGreaterEqual(k_raw, 1.50, f"fps={fps} k_raw={k_raw:.3f} < 1.50")
            self.assertLessEqual(k_raw, 1.80, f"fps={fps} k_raw={k_raw:.3f} > 1.80")

    # -------------------------------------------------------------------------
    # T6: Swap Detector (3.5, 15, 25 mm white noise x 1000 runs per cell)
    # -------------------------------------------------------------------------
    def test_T6_swap_detector_crossover_power_and_collapse(self) -> None:
        b_hip = 0.10
        noise_levels = (0.0035, 0.015, 0.025)
        n_runs = 1000
        P0 = np.diag(
            [1e-4] * 3 + [1e-2] * 3 + [1e-4, 1e-2]
            + [1e-4] * 3 + [1e-2] * 3
            + ([1e-4] * 3 + [1e-2] * 3) * N_LEGS
        )

        for fps in FREQS:
            x_cross, z_cross, L_ref_c = _build_crossover_or_stance_trajectory(
                fps=fps, duration_s=1.80, b_hip=b_hip, crossover=True, cross_start_s=0.40, cross_dur_s=1.00
            )
            x_ctrl, z_ctrl, L_ref_s = _build_crossover_or_stance_trajectory(
                fps=fps, duration_s=1.80, b_hip=b_hip, crossover=False
            )
            T = len(x_ctrl)
            f_c0 = int(round(0.40 * fps))
            f_c1 = int(round(1.40 * fps))
            # True world foot positions (ankles + feet = indices 15..27 in measurement h)
            gt_feet_cross = z_cross[:, 15:27].reshape(T, 4, 3)
            gt_feet_ctrl = z_ctrl[:, 15:27].reshape(T, 4, 3)

            for sig in noise_levels:
                rng = np.random.default_rng(6000 + int(fps * 10) + int(sig * 1e5))
                cfg = CoupledEKFConfig(
                    fps=fps,
                    r_init=sig ** 2,
                    adapt_r=False,
                    hip_tilt_std=0.0,
                    use_hmm_outliers=True,
                    use_bone_constraint=True,
                    sigma_bone=0.02,
                    use_rollback=True,
                )

                # --- (A) Crossover false alarms & p95 foot error vs control ---
                false_alarm_runs = 0
                cross_foot_errs = []
                ctrl_foot_errs = []

                for r in range(n_runs):
                    noise = sig * rng.standard_normal((T, MEAS_DIM))

                    # Crossover run (NO swap injected)
                    trk_c = CoupledOUEKFTracker(cfg, b_hip=b_hip, L_ref=L_ref_c)
                    trk_c.reset(x_cross[0], P0)
                    any_flip = False
                    for t in range(T):
                        out = trk_c.step(z_cross[t] + noise[t], predict_first=(t > 0))
                        if f_c0 <= t <= f_c1:
                            if out["map_hs"] != 0:
                                any_flip = True
                            est_feet = measurement_h_pelvis_local(out["x_post"], b_hip)[15:27].reshape(4, 3)
                            cross_foot_errs.append(float(np.mean(np.linalg.norm(est_feet - gt_feet_cross[t], axis=-1))))
                    if any_flip:
                        false_alarm_runs += 1

                    # Matched control run (first 200 runs ample for ultra-tight p95 baseline, or all 1000)
                    if r < 250:
                        trk_s = CoupledOUEKFTracker(cfg, b_hip=b_hip, L_ref=L_ref_s)
                        trk_s.reset(x_ctrl[0], P0)
                        for t in range(T):
                            out = trk_s.step(z_ctrl[t] + noise[t], predict_first=(t > 0))
                            if f_c0 <= t <= f_c1:
                                est_feet = measurement_h_pelvis_local(out["x_post"], b_hip)[15:27].reshape(4, 3)
                                ctrl_foot_errs.append(float(np.mean(np.linalg.norm(est_feet - gt_feet_ctrl[t], axis=-1))))

                p95_cross = float(np.percentile(cross_foot_errs, 95.0))
                p95_ctrl = float(np.percentile(ctrl_foot_errs, 95.0))

                # --- (B) Whole-leg swap detection power (0.25-0.75 s at 15 cm separation) ---
                swap_detected_3 = 0
                swap_foot_errs = []
                f_sw0 = int(round(0.45 * fps))
                for r in range(n_runs):
                    sw_dur_s = float(rng.uniform(0.25, 0.75))
                    f_sw1 = min(T - 2, f_sw0 + int(round(sw_dur_s * fps)))
                    z_in = z_ctrl.copy()
                    z_in[f_sw0:f_sw1] = z_in[f_sw0:f_sw1][:, _PERM_INDICES[1]]
                    z_in += sig * rng.standard_normal((T, MEAS_DIM))

                    trk = CoupledOUEKFTracker(cfg, b_hip=b_hip, L_ref=L_ref_s)
                    trk.reset(x_ctrl[0], P0)
                    det_within_3 = False
                    for t in range(T):
                        out = trk.step(z_in[t], predict_first=(t > 0))
                        if f_sw0 <= t < f_sw1:
                            if (t - f_sw0 <= 3) and (out["map_hs"] == 1):
                                det_within_3 = True
                            if t >= f_sw0 + 2:
                                est_feet = measurement_h_pelvis_local(out["x_post"], b_hip)[15:27].reshape(4, 3)
                                swap_foot_errs.append(float(np.mean(np.linalg.norm(est_feet - gt_feet_ctrl[t], axis=-1))))
                    if det_within_3:
                        swap_detected_3 += 1

                p95_swap = float(np.percentile(swap_foot_errs, 95.0))
                power_rate = swap_detected_3 / n_runs

                # --- (C) Leg collapse (R ankle duplicated onto L ankle in normal stride stance) ---
                # Normal human hip-width + stride stance: 20 cm lateral + 15 cm AP (25 cm separation)
                x_col = x_ctrl[: int(round(0.60 * fps))].copy()
                x_col[:, LEG_POS_SLICES[2]] = np.array([+0.10, -0.86, +0.075])
                x_col[:, LEG_POS_SLICES[3]] = np.array([-0.10, -0.86, -0.075])
                x_col[:, LEG_POS_SLICES[4]] = np.array([+0.10, -0.92, +0.215])
                x_col[:, LEG_POS_SLICES[5]] = np.array([-0.10, -0.92, +0.065])
                L_ref_col = np.array(
                    [bone_length_and_jacobian_pelvis_local(x_col[0], e_i, b_hip)[0] for e_i in range(6)],
                    dtype=np.float64,
                )
                z_col_clean = np.array(
                    [measurement_h_pelvis_local(x_col[t], b_hip) for t in range(len(x_col))],
                    dtype=np.float64,
                )
                collapse_caught = 0
                T_col = len(x_col)
                f_col = int(round(0.35 * fps))
                for r in range(n_runs):
                    z_in = z_col_clean.copy()
                    # Duplicate L ankle (15:18) onto R ankle (18:21) at f_col..end
                    z_in[f_col:, 18:21] = z_in[f_col:, 15:18]
                    z_in += sig * rng.standard_normal((T_col, MEAS_DIM))
                    trk = CoupledOUEKFTracker(cfg, b_hip=b_hip, L_ref=L_ref_col)
                    trk.reset(x_col[0], P0)
                    caught = False
                    for t in range(T_col):
                        out = trk.step(z_in[t], predict_first=(t > 0))
                        # leg idx 3 = R ankle
                        if t >= f_col and float(out["beta_map"][3]) > 0.50:
                            caught = True
                    if caught:
                        collapse_caught += 1
                collapse_rate = collapse_caught / n_runs

                print(
                    f"[T6 fps={fps:5.1f} sig={sig*1e3:4.1f}mm] "
                    f"cross_FA={false_alarm_runs}/1000, p95_cross/ctrl={p95_cross*100:.2f}/{p95_ctrl*100:.2f}cm ({p95_cross/p95_ctrl:.2f}x), "
                    f"swap_pow={power_rate:.3f}, p95_swap/ctrl={p95_swap*100:.2f}/{p95_ctrl*100:.2f}cm ({p95_swap/p95_ctrl:.2f}x), "
                    f"collapse={collapse_rate:.3f}"
                )

                self.assertLessEqual(false_alarm_runs, 5, f"Too many crossover false alarms: {false_alarm_runs}/1000")
                self.assertLessEqual(p95_cross, 1.50 * p95_ctrl)
                self.assertGreaterEqual(power_rate, 0.95)
                self.assertLessEqual(p95_swap, 1.50 * p95_ctrl)
                self.assertGreaterEqual(collapse_rate, 0.95)

    # -------------------------------------------------------------------------
    # T7: Rollback & RTS Smoother Exactness (vs. Oracle & Batch Least-Squares)
    # -------------------------------------------------------------------------
    def test_T7_rollback_and_smoother_exactness(self) -> None:
        b_hip = 0.10
        P0 = np.diag(
            [1e-4] * 3 + [1e-2] * 3 + [1e-4, 1e-2]
            + [1e-4] * 3 + [1e-2] * 3
            + ([1e-4] * 3 + [1e-2] * 3) * N_LEGS
        )

        for fps in FREQS:
            # --- (A) Page Rollback Exactness vs. Oracle + Onset Accuracy (100 runs) ---
            x_ctrl, z_ctrl, L_ref_s = _build_crossover_or_stance_trajectory(
                fps=fps, duration_s=1.40, b_hip=b_hip, crossover=False
            )
            T = len(x_ctrl)
            f_sw0 = int(round(0.45 * fps))
            f_sw1 = min(T - 2, f_sw0 + int(round(0.50 * fps)))
            sig = 0.0035
            cfg_rb = CoupledEKFConfig(
                fps=fps, r_init=sig ** 2, adapt_r=False, hip_tilt_std=0.0,
                use_hmm_outliers=True, use_bone_constraint=True, sigma_bone=0.02,
                use_rollback=True, rollback_window=10,
            )

            rng = np.random.default_rng(700 + int(fps))
            onset_ok = 0
            n_rb_runs = 100
            for r in range(n_rb_runs):
                z_in = z_ctrl.copy()
                z_in[f_sw0:f_sw1] = z_in[f_sw0:f_sw1][:, _PERM_INDICES[1]]
                z_in += sig * rng.standard_normal((T, MEAS_DIM))

                trk = CoupledOUEKFTracker(cfg_rb, b_hip=b_hip, L_ref=L_ref_s)
                trk.reset(x_ctrl[0], P0)
                pre_emit_x = []
                for t in range(T):
                    out = trk.step(z_in[t], predict_first=(t > 0))
                    if len(trk.rollback_events) == 0:
                        pre_emit_x.append(out["x_post"].copy())

                self.assertGreater(len(trk.rollback_events), 0, "Expected rollback event on 0.5s swap")
                detect_t, onset_t0, old_hs, new_hs = trk.rollback_events[0]
                self.assertEqual(new_hs, 1)
                if abs(onset_t0 - f_sw0) <= 1:
                    onset_ok += 1

                # Verify emitted outputs before detection were NEVER modified
                for k_pre, x_snap in enumerate(pre_emit_x):
                    self.assertTrue(np.array_equal(trk.emitted_x[k_pre], x_snap))

                # On first 10 runs, verify buffered posteriors t_0..detect_t match exact oracle filter (< 1e-9)
                if r < 10:
                    # Run oracle starting from anchor at onset_t0 - 1 with fixed_hs = new_hs
                    # Note: compare immediately after rollback at detect_t!
                    trk_det = CoupledOUEKFTracker(cfg_rb, b_hip=b_hip, L_ref=L_ref_s)
                    trk_det.reset(x_ctrl[0], P0)
                    for t in range(detect_t + 1):
                        trk_det.step(z_in[t], predict_first=(t > 0))

                    anc_x = trk_det.buffer[onset_t0 - 1].x_post.copy()
                    anc_P = trk_det.buffer[onset_t0 - 1].P_post.copy()
                    trk_oracle = CoupledOUEKFTracker(cfg_rb, b_hip=b_hip, L_ref=L_ref_s)
                    trk_oracle.reset(anc_x, anc_P)
                    for t in range(onset_t0, detect_t + 1):
                        # Only compare if oracle uses the same inlier set (no spurious outliers at 3.5 mm)
                        if not np.any(trk_det.buffer[t].O_star_4[new_hs]):
                            o_out = trk_oracle.step(z_in[t], fixed_hs=new_hs, predict_first=True)
                            self.assertLess(float(np.max(np.abs(trk_det.buffer[t].x_post - o_out["x_post"]))), 1e-9)
                            self.assertLess(float(np.max(np.abs(trk_det.buffer[t].P_post - o_out["P_post"]))), 1e-9)

            self.assertGreaterEqual(onset_ok / n_rb_runs, 0.95, f"fps={fps} onset within +/-1 = {onset_ok}/{n_rb_runs}")

            # --- (B) RTS vs. Exact Batch Least-Squares Information Solution (known constant psi) ---
            T_lin = 12
            sig_lin = 0.01
            psi_known = 0.35
            cfg_lin = CoupledEKFConfig(
                fps=fps,
                sigma_vp=0.40, sigma_omega=0.0, sigma_vub=0.20, sigma_vlimb=0.40,
                r_init=sig_lin ** 2, adapt_r=False, hip_tilt_std=0.0,
                use_hmm_outliers=False, use_bone_constraint=False, use_rollback=False,
            )
            # Zero out yaw/omega prior variance so psi stays exactly psi_known (strictly linear model!)
            x0_lin, _ = make_anatomical_mean_state(b_hip=b_hip)
            x0_lin[IDX_PSI] = psi_known
            x0_lin[IDX_OMEGA] = 0.0
            P0_lin = np.eye(STATE_DIM) * 1e-2
            P0_lin[IDX_PSI, IDX_PSI] = 1e-14
            P0_lin[IDX_OMEGA, IDX_OMEGA] = 1e-14

            # Build exact linear observation z_t = H_lin @ x_t + c_lin + noise
            # where c_lin = h(0_with_psi_known) = [R[:,0]*b, -R[:,0]*b, 0...]
            x_zero_psi = np.zeros(STATE_DIM)
            x_zero_psi[IDX_PSI] = psi_known
            c_lin = measurement_h_pelvis_local(x_zero_psi, b_hip)
            H_lin = measurement_jacobian_pelvis_local(x_zero_psi, b_hip)
            H_lin[:, IDX_PSI] = 0.0  # known constant psi

            # Run filter + RTS on random noisy measurements
            rng_l = np.random.default_rng(750 + int(fps))
            z_lin = np.array([measurement_h_pelvis_local(x0_lin, b_hip) + sig_lin * rng_l.standard_normal(MEAS_DIM) for _ in range(T_lin)])
            trk_lin = CoupledOUEKFTracker(cfg_lin, b_hip=b_hip)
            # Tiny jitter on yaw Q so P_pred is strictly PD for linear solve while keeping psi fixed
            trk_lin.Q[IDX_PSI, IDX_PSI] = 1e-16
            trk_lin.Q[IDX_OMEGA, IDX_OMEGA] = 1e-16
            trk_lin.reset(x0_lin, P0_lin)
            for t in range(T_lin):
                trk_lin.step(z_lin[t], predict_first=(t > 0))
            xs_rts, Ps_rts = trk_lin.run_rts_smoother()

            # Exact batch information matrix on the 48 active (non-yaw) coordinates
            active_idx = [i for i in range(STATE_DIM) if i not in (IDX_PSI, IDX_OMEGA)]
            n_a = len(active_idx)
            Fa = trk_lin.F[np.ix_(active_idx, active_idx)]
            Qa = trk_lin.Q[np.ix_(active_idx, active_idx)]
            Qa_inv = np.linalg.inv(Qa)
            Ha = H_lin[:, active_idx]
            R_inv = np.eye(MEAS_DIM) / (sig_lin ** 2)
            P0a_inv = np.linalg.inv(P0_lin[np.ix_(active_idx, active_idx)])

            N_tot = T_lin * n_a
            Lam = np.zeros((N_tot, N_tot), dtype=np.float64)
            eta = np.zeros(N_tot, dtype=np.float64)

            # Prior at t=0
            Lam[0:n_a, 0:n_a] += P0a_inv
            eta[0:n_a] += P0a_inv @ x0_lin[active_idx]

            # Process transitions t -> t+1
            FtQinv = Fa.T @ Qa_inv
            FtQinvF = FtQinv @ Fa
            for t in range(T_lin - 1):
                s0 = slice(t * n_a, (t + 1) * n_a)
                s1 = slice((t + 1) * n_a, (t + 2) * n_a)
                Lam[s0, s0] += FtQinvF
                Lam[s0, s1] -= FtQinv
                Lam[s1, s0] -= FtQinv.T
                Lam[s1, s1] += Qa_inv

            # Measurements at t = 0..T_lin-1
            HtRinv = Ha.T @ R_inv
            HtRinvH = HtRinv @ Ha
            for t in range(T_lin):
                st = slice(t * n_a, (t + 1) * n_a)
                Lam[st, st] += HtRinvH
                eta[st] += HtRinv @ (z_lin[t] - c_lin)

            x_batch = np.linalg.solve(Lam, eta).reshape(T_lin, n_a)
            P_batch_full = np.linalg.inv(Lam)

            for t in range(T_lin):
                st = slice(t * n_a, (t + 1) * n_a)
                self.assertLess(float(np.max(np.abs(xs_rts[t, active_idx] - x_batch[t]))), 1e-8)
                self.assertLess(
                    float(np.max(np.abs(Ps_rts[t][np.ix_(active_idx, active_idx)] - P_batch_full[st, st]))),
                    1e-8,
                )

            # --- (C) RTS PSD, Variance Contraction, Fixed-Lag == RTS, & Smoothed NEES ---
            cfg_sm = CoupledEKFConfig(
                fps=fps,
                sigma_vp=0.40, sigma_omega=0.60, sigma_vub=0.20, sigma_vlimb=0.50,
                r_init=0.005 ** 2, adapt_r=False, hip_tilt_std=0.0,
                use_hmm_outliers=False, use_bone_constraint=False, use_rollback=False,
            )
            F_vl, Q_vl = van_loan_ou_50d(cfg_sm)
            L_Q_vl = np.linalg.cholesky(Q_vl)
            L_P0 = np.linalg.cholesky(P0)
            x0_m, _ = make_anatomical_mean_state(b_hip=b_hip)
            rng_s = np.random.default_rng(780 + int(fps))

            N_sm = 60
            T_sm = 120
            sm_nees = np.empty((N_sm, T_sm), dtype=np.float64)
            for r in range(N_sm):
                x_tr, z_ob = simulate_van_loan_ou_run(
                    cfg_sm, T_sm, b_hip, 0.005, rng_s, x0_m, P0, F_vl, L_Q_vl, L_P0
                )
                trk = CoupledOUEKFTracker(cfg_sm, b_hip=b_hip)
                trk.reset(x0_m, P0)
                for t in range(T_sm):
                    trk.step(z_ob[t], predict_first=(t > 0))
                xs_all, Ps_all = trk.run_rts_smoother()

                if r == 0:
                    # Endpoint equality P^s_T == P^+_T exactly
                    self.assertLess(float(np.max(np.abs(Ps_all[-1] - trk.buffer[-1].P_post))), 1e-15)
                    # Fixed-lag with L >= T equals full RTS at frame 0 (1e-12)
                    x_fl0, P_fl0 = trk.fixed_lag_estimate(lag_frames=T_sm + 5)
                    self.assertLess(float(np.max(np.abs(x_fl0 - xs_all[0]))), 1e-12)
                    self.assertLess(float(np.max(np.abs(P_fl0 - Ps_all[0]))), 1e-12)
                    # PSD of P^s_t and variance reduction P^+_t - P^s_t >= -1e-10
                    for t in range(T_sm):
                        eig_ps = float(np.min(np.linalg.eigvalsh(Ps_all[t])))
                        self.assertGreaterEqual(eig_ps, -1e-12 * float(np.trace(Ps_all[t])))
                        eig_diff = float(np.min(np.linalg.eigvalsh(trk.buffer[t].P_post - Ps_all[t])))
                        self.assertGreaterEqual(eig_diff, -1e-10)

                for t in range(T_sm):
                    e_s = x_tr[t] - xs_all[t]
                    sm_nees[r, t] = float(e_s @ np.linalg.solve(Ps_all[t], e_s))

            sm_nees_mean = float(np.mean(sm_nees))
            self.assertLessEqual(abs(sm_nees_mean - STATE_DIM) / STATE_DIM, 0.04, f"fps={fps} smoothed NEES={sm_nees_mean:.2f}")

    # -------------------------------------------------------------------------
    # T8: Strict Causality (50 random t*), Fixed-Lag Causality, & Timing (< 5 ms p95)
    # -------------------------------------------------------------------------
    def test_T8_strict_causality_determinism_and_timing(self) -> None:
        b_hip = 0.10
        P0 = np.diag(
            [1e-4] * 3 + [1e-2] * 3 + [1e-4, 1e-2]
            + [1e-4] * 3 + [1e-2] * 3
            + ([1e-4] * 3 + [1e-2] * 3) * N_LEGS
        )

        for fps in FREQS:
            x_ctrl, z_ctrl, L_ref = _build_crossover_or_stance_trajectory(
                fps=fps, duration_s=2.50, b_hip=b_hip, crossover=True
            )
            T = len(x_ctrl)
            rng = np.random.default_rng(800 + int(fps))
            z_base = z_ctrl + 0.006 * rng.standard_normal((T, MEAS_DIM))
            # Inject a mid-clip swap so rollback & HMM & adaptive R & bone constraints ALL fire
            f_sw = T // 3
            z_base[f_sw : f_sw + int(round(0.35 * fps))] = z_base[f_sw : f_sw + int(round(0.35 * fps))][:, _PERM_INDICES[1]]

            cfg = CoupledEKFConfig(
                fps=fps, r_init=0.006 ** 2, adapt_r=True,
                use_hmm_outliers=True, use_bone_constraint=True, use_rollback=True,
            )
            lag_L = max(1, int(round(0.30 * fps)))

            def _run_full(z_seq: np.ndarray, run_id: int = 777) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
                trk = CoupledOUEKFTracker(cfg, b_hip=b_hip, L_ref=L_ref)
                trk.reset(x_ctrl[0], P0)
                xs = np.empty((T, STATE_DIM))
                mos_pt = np.empty(T)
                mos_med = np.empty(T)
                mos_std = np.empty(T)
                fl_x = np.empty((T, STATE_DIM))
                lat_ms = np.empty(T)
                fb_L, fb_R = None, None
                for t in range(T):
                    t0 = time.perf_counter()
                    out = trk.step(z_seq[t], predict_first=(t > 0))
                    mc = evaluate_mos_point_and_mc_frame(
                        out["x_post"], out["P_post"],
                        stature_m=1.75, l_pend=0.95,
                        run_id=run_id, frame_idx=t, n_samples=500,
                        fallback_u_L=fb_L, fallback_u_R=fb_R,
                    )
                    fb_L, fb_R = mc["u_L_mean"], mc["u_R_mean"]
                    lat_ms[t] = (time.perf_counter() - t0) * 1e3
                    xs[t] = out["x_post"]
                    mos_pt[t] = float(mc["mos_point"])
                    mos_med[t] = float(mc["mos_median"])
                    mos_std[t] = float(mc["mos_std"])
                    if t >= lag_L:
                        fl_x[t - lag_L], _ = trk.fixed_lag_estimate(lag_L)
                    else:
                        fl_x[t] = np.nan
                return {
                    "x": xs, "mos_pt": mos_pt, "mos_med": mos_med, "mos_std": mos_std, "fl_x": fl_x
                }, lat_ms

            base_res, lat_ms = _run_full(z_base)

            # Timing gate: p95 latency < 5.0 ms/frame at M=500 (exclude cold frame 0)
            p50_ms = float(np.percentile(lat_ms[1:], 50.0))
            p95_ms = float(np.percentile(lat_ms[1:], 95.0))
            print(f"[T8 fps={fps:5.1f}] Full causal EKF+HMM+MC(500) latency: p50={p50_ms:.2f} ms, p95={p95_ms:.2f} ms")
            self.assertLess(p95_ms, 5.0, f"fps={fps} p95 latency {p95_ms:.2f} ms >= 5.0 ms")

            # Strict bit-exact causality across 50 random t*
            t_stars = rng.integers(5, T - 2, size=50)
            for t_star in t_stars:
                ts = int(t_star)
                z_pert = z_base.copy()
                # Massive future perturbation + swap strictly after ts
                z_pert[ts + 1 :] = z_pert[ts + 1 :][:, _PERM_INDICES[3]] + 50.0
                pert_res, _ = _run_full(z_pert)
                self.assertTrue(np.array_equal(base_res["x"][: ts + 1], pert_res["x"][: ts + 1]))
                self.assertTrue(np.array_equal(base_res["mos_pt"][: ts + 1], pert_res["mos_pt"][: ts + 1]))
                self.assertTrue(np.array_equal(base_res["mos_med"][: ts + 1], pert_res["mos_med"][: ts + 1]))
                self.assertTrue(np.array_equal(base_res["mos_std"][: ts + 1], pert_res["mos_std"][: ts + 1]))
                # Fixed-lag estimate at frame ts - lag_L uses ONLY frames <= ts
                if ts >= lag_L:
                    self.assertTrue(
                        np.array_equal(base_res["fl_x"][: ts - lag_L + 1], pert_res["fl_x"][: ts - lag_L + 1])
                    )


if __name__ == "__main__":
    unittest.main()
