# Milestone 3.1: Reviewer-Proof Ablation, Duration Sweep, Glitch & Anthropometry Sensitivity Suite
# Runs across all 593 KUL-DT-T turning trials (27 unique subjects) without modifying src/imm_filter.py.
# Note: For academic research/informational purposes only; not a medical device.

import json
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    J_PELVIS,
    load_smpl_skeleton,
    smpl_forward_kinematics,
    compute_biomechanics,
    compute_pelvis_heading,
    lowpass_butterworth,
)
from src.imm_filter import (
    LEFT_CHAIN,
    RIGHT_CHAIN,
    CONTRALATERAL_PAIR,
    rot_y_from_yaw,
    drot_y_dyaw,
    _sym_pd,
    _log_mvn_pdf,
    _make_markov_pi,
    _cv_transition_3d,
    _dwna_q_3d,
    run_pelvis_turn_imm,
    reconstruct_turn_aware_imm,
)
from run_48hr_gate import (
    LEFT_LEG_JOINTS,
    RIGHT_LEG_JOINTS,
    inject_limb_swap_and_lag,
    reconstruct_spline,
    reconstruct_cv_kalman,
)
from run_imm_benchmark import compute_mos_ml_sequence

warnings.filterwarnings("ignore")

ALL_LEG_JOINTS = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
SIGMA_MEAS_CLEAN = 0.0035


# =====================================================================
# 1. CONFIGURABLE ABLATION ENGINE (Matches src/imm_filter.py v1.2)
# =====================================================================
def _run_pelvis_single_cv(pelvis_xyz: np.ndarray, yaw_obs: np.ndarray, fps: float = 100.0) -> dict:
    """Ablation baseline: Single-mode linear CV pelvis filter (no Coordinated-Turn Mode 2)."""
    T = len(pelvis_xyz)
    dt = 1.0 / fps
    F = np.eye(6, dtype=np.float64)
    F[0, 2] = F[1, 3] = F[4, 5] = dt

    q = np.zeros((6, 6), dtype=np.float64)
    q_lin = (1.8 ** 2) * np.array([[(dt ** 4) / 4.0, (dt ** 3) / 2.0], [(dt ** 3) / 2.0, dt ** 2]])
    q_ang = (1.5 ** 2) * np.array([[(dt ** 4) / 4.0, (dt ** 3) / 2.0], [(dt ** 3) / 2.0, dt ** 2]])
    for pi, vi in [(0, 2), (1, 3)]:
        q[pi, pi], q[pi, vi], q[vi, pi], q[vi, vi] = q_lin[0, 0], q_lin[0, 1], q_lin[1, 0], q_lin[1, 1]
    q[4, 4], q[4, 5], q[5, 4], q[5, 5] = q_ang[0, 0], q_ang[0, 1], q_ang[1, 0], q_ang[1, 1]

    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 4] = 1.0
    R_obs = np.diag([0.0025 ** 2, 0.0025 ** 2, 0.020 ** 2])

    vx0 = (pelvis_xyz[1, 0] - pelvis_xyz[0, 0]) / dt
    vz0 = (pelvis_xyz[1, 2] - pelvis_xyz[0, 2]) / dt
    w0 = (yaw_obs[1] - yaw_obs[0]) / dt
    x = np.array([pelvis_xyz[0, 0], pelvis_xyz[0, 2], vx0, vz0, yaw_obs[0], w0], dtype=np.float64)
    P = np.diag([0.0025 ** 2, 0.0025 ** 2, 0.12 ** 2, 0.12 ** 2, 0.020 ** 2, 0.25 ** 2])

    Fy = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    Qy = (1.5 ** 2) * np.array([[(dt ** 4) / 4.0, (dt ** 3) / 2.0], [(dt ** 3) / 2.0, dt ** 2]])
    Ry = 0.0025 ** 2
    xy = np.array([pelvis_xyz[0, 1], (pelvis_xyz[1, 1] - pelvis_xyz[0, 1]) / dt], dtype=np.float64)
    Py = np.diag([Ry, 0.08 ** 2])

    pos_3d = np.zeros((T, 3), dtype=np.float64)
    vel_3d = np.zeros((T, 3), dtype=np.float64)
    yaw_out = np.zeros(T, dtype=np.float64)
    w_out = np.zeros(T, dtype=np.float64)

    pos_3d[0], vel_3d[0] = pelvis_xyz[0], [vx0, xy[1], vz0]
    yaw_out[0], w_out[0] = x[4], x[5]
    I6 = np.eye(6, dtype=np.float64)

    for t in range(1, T):
        x = F @ x
        P = _sym_pd(F @ P @ F.T + q)
        z_t = np.array([pelvis_xyz[t, 0], pelvis_xyz[t, 2], yaw_obs[t]], dtype=np.float64)
        S = _sym_pd(H @ P @ H.T + R_obs)
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (z_t - H @ x)
        I_KH = I6 - K @ H
        P = _sym_pd(I_KH @ P @ I_KH.T + K @ R_obs @ K.T)

        xy = Fy @ xy
        Py = Fy @ Py @ Fy.T + Qy
        ky = Py[:, 0] / (Py[0, 0] + Ry)
        xy = xy + ky * (pelvis_xyz[t, 1] - xy[0])
        Py = _sym_pd((np.eye(2) - np.outer(ky, np.array([1.0, 0.0]))) @ Py)

        pos_3d[t] = [x[0], xy[0], x[1]]
        vel_3d[t] = [x[2], xy[1], x[3]]
        yaw_out[t], w_out[t] = x[4], x[5]

    return {"pos_3d": pos_3d, "vel_3d": vel_3d, "yaw": yaw_out, "yaw_rate": w_out}


def _run_local_joint_ablation(
    u_obs: np.ndarray,
    conf: np.ndarray,
    u_parent: np.ndarray,
    u_contra_obs: np.ndarray,
    bone_len_ref: float,
    side_sign: float,
    fps: float,
    use_tier2: bool = True,
    use_maha: bool = True,
    use_reacq_ramp: bool = True,
    use_bone_arc: bool = True,
    sigma_meas: float = SIGMA_MEAS_CLEAN,
) -> np.ndarray:
    """Configurable local 2-mode IMM for clean component ablation."""
    T = len(u_obs)
    dt = 1.0 / fps
    F_cv = _cv_transition_3d(dt)
    Q_modes = [_dwna_q_3d(dt, 3.0), _dwna_q_3d(dt, 11.0)]
    D_coast = [np.diag([1.0, 1.0, 1.0, float(np.exp(-dt / tau)), float(np.exp(-dt / tau)), float(np.exp(-dt / tau))])
               for tau in (0.14, 0.35)]
    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0
    I6, I3 = np.eye(6, dtype=np.float64), np.eye(3, dtype=np.float64)
    Pi = _make_markov_pi(dt, 0.40, 0.40)

    v0 = (u_obs[1] - u_obs[0]) / dt
    x0 = np.concatenate([u_obs[0], v0]).astype(np.float64)
    P0 = np.diag([sigma_meas ** 2] * 3 + [0.15 ** 2] * 3)
    x_m, P_m = [x0.copy(), x0.copy()], [P0.copy(), P0.copy()]
    mu = np.array([0.5, 0.5], dtype=np.float64)

    mean_out = np.zeros((T, 6), dtype=np.float64)
    mean_out[0] = x0

    occ_streak = 0
    reacq_step = 999
    reacq_len = max(int(0.06 * fps), 3)
    consistent_valid_streak = 0
    prev_anat_obs = u_obs[0].copy()

    for t in range(1, T):
        c_bar = np.maximum(mu @ Pi, 1e-8)
        mu_mix = (mu[:, None] * Pi) / c_bar[None, :]
        x_mix, P_mix = [], []
        for j in range(2):
            xj = mu_mix[0, j] * x_m[0] + mu_mix[1, j] * x_m[1]
            Pj = np.zeros((6, 6), dtype=np.float64)
            for i in range(2):
                dx = x_m[i] - xj
                Pj += mu_mix[i, j] * (P_m[i] + np.outer(dx, dx))
            x_mix.append(xj)
            P_mix.append(_sym_pd(Pj))

        x_pred_m = [F_cv @ x_mix[j] for j in range(2)]
        P_pred_m = [_sym_pd(F_cv @ P_mix[j] @ F_cv.T + Q_modes[j]) for j in range(2)]

        x_pred_comb = c_bar[0] * x_pred_m[0] + c_bar[1] * x_pred_m[1]
        P_pred_comb = np.zeros((6, 6), dtype=np.float64)
        for j in range(2):
            dx = x_pred_m[j] - x_pred_comb
            P_pred_comb += c_bar[j] * (P_pred_m[j] + np.outer(dx, dx))
        P_pred_comb = _sym_pd(P_pred_comb)

        z_t = u_obs[t]
        c_t = float(np.clip(conf[t], 0.0, 1.0))

        tier1_fail = c_t < 0.35
        if use_tier2:
            obs_bone = float(np.linalg.norm(z_t - u_parent[t]))
            bone_rel_err = abs(obs_bone - bone_len_ref) / max(bone_len_ref, 0.05)
            contra_dist = float(np.linalg.norm(z_t - u_contra_obs[t]))
            medial_cross = (side_sign * z_t[0]) < -0.015
            tier2_fail = (bone_rel_err > 0.22) or (c_t < 0.85 and (contra_dist < 0.095 or medial_cross))
        else:
            tier2_fail = False

        if (not tier1_fail) and (not tier2_fail) and (c_t >= 0.85):
            if float(np.linalg.norm(z_t - prev_anat_obs)) < 0.08:
                consistent_valid_streak += 1
            else:
                consistent_valid_streak = 1
            prev_anat_obs = z_t.copy()
        else:
            consistent_valid_streak = 0

        r_dyn = (sigma_meas ** 2) * float(np.exp(4.0 * (1.0 - c_t)))
        if use_maha:
            S_gate = _sym_pd(P_pred_comb[:3, :3] + r_dyn * I3)
            innov_gate = z_t - x_pred_comb[:3]
            d_maha_sq = float(innov_gate @ np.linalg.solve(S_gate, innov_gate))
            reacq_unlock = (consistent_valid_streak >= 4) and (c_t >= 0.85) and (not tier2_fail)
            maha_fail = (d_maha_sq > 13.82) and (not reacq_unlock)
        else:
            maha_fail = False

        if tier1_fail or tier2_fail or maha_fail:
            occ_streak += 1
            mu = np.clip(c_bar, 1e-3, 1.0 - 1e-3)
            mu /= np.sum(mu)
            for j in range(2):
                xp = D_coast[j] @ x_pred_m[j]
                Pp = D_coast[j] @ P_pred_m[j] @ D_coast[j].T
                if use_bone_arc:
                    rel = xp[:3] - u_parent[t]
                    dist_p = float(np.linalg.norm(rel))
                    if dist_p > 1e-4:
                        u_dir = rel / dist_p
                        xp[:3] = u_parent[t] + u_dir * (0.15 * dist_p + 0.85 * bone_len_ref)
                        xp[3:] -= 0.75 * float(np.dot(xp[3:], u_dir)) * u_dir
                x_m[j] = xp
                np.clip(Pp, -1.0, 1.0, out=Pp)
                P_m[j] = _sym_pd(Pp)
        else:
            if occ_streak > 0:
                reacq_step = 0
                occ_streak = 0
            if use_reacq_ramp and reacq_step < reacq_len:
                ramp_mult = 1.0 + 8.0 * float(np.exp(-0.75 * reacq_step))
                reacq_step += 1
            else:
                ramp_mult = 1.0

            R_t = (r_dyn * ramp_mult) * I3
            log_liks = np.zeros(2, dtype=np.float64)
            for j in range(2):
                innov_j = z_t - H @ x_pred_m[j]
                S_j = _sym_pd(H @ P_pred_m[j] @ H.T + R_t)
                log_liks[j] = _log_mvn_pdf(innov_j, S_j)
                K_j = P_pred_m[j] @ H.T @ np.linalg.inv(S_j)
                x_m[j] = x_pred_m[j] + K_j @ innov_j
                I_KH = I6 - K_j @ H
                P_m[j] = _sym_pd(I_KH @ P_pred_m[j] @ I_KH.T + K_j @ R_t @ K_j.T)

            log_post = np.log(c_bar) + log_liks
            log_post -= np.max(log_post)
            mu_new = np.exp(log_post)
            mu = np.clip(mu_new / np.sum(mu_new), 1e-3, 1.0 - 1e-3)
            mu /= np.sum(mu)

        mean_out[t] = mu[0] * x_m[0] + mu[1] * x_m[1]

    return mean_out


def run_ablation_variant(
    joints_obs: np.ndarray,
    conf_matrix: np.ndarray,
    fps: float = 100.0,
    use_turn_pelvis: bool = True,
    use_tier2: bool = True,
    use_maha: bool = True,
    use_reacq_ramp: bool = True,
    use_bone_arc: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-body orchestrator for any ablation toggle configuration."""
    T = len(joints_obs)
    dt = 1.0 / fps
    yaw_obs, _ = compute_pelvis_heading(joints_obs)

    if use_turn_pelvis:
        pelvis_res = run_pelvis_turn_imm(joints_obs[:, J_PELVIS, :], yaw_obs, fps=fps)
    else:
        pelvis_res = _run_pelvis_single_cv(joints_obs[:, J_PELVIS, :], yaw_obs, fps=fps)

    p_pos, p_vel = pelvis_res["pos_3d"], pelvis_res["vel_3d"]
    psi, omega = pelvis_res["yaw"], pelvis_res["yaw_rate"]

    R_all = np.zeros((T, 3, 3), dtype=np.float64)
    dR_all = np.zeros((T, 3, 3), dtype=np.float64)
    u_obs_all = np.zeros((T, 22, 3), dtype=np.float64)
    for t in range(T):
        Rt = rot_y_from_yaw(psi[t])
        R_all[t], dR_all[t] = Rt, drot_y_dyaw(psi[t])
        u_obs_all[t] = (joints_obs[t] - p_pos[t][None, :]) @ Rt

    rec_pos = joints_obs.copy()
    rec_vel = np.gradient(lowpass_butterworth(joints_obs, fps, 6.0), dt, axis=0)
    local_pos = u_obs_all.copy()

    def _bone_len(jp, jc):
        good = (conf_matrix[:, jp] >= 0.85) & (conf_matrix[:, jc] >= 0.85)
        if np.sum(good) < 5:
            good = np.ones(T, dtype=bool)
        return float(np.median(np.linalg.norm(joints_obs[good, jc] - joints_obs[good, jp], axis=-1)))

    for chain, side_sign in ((LEFT_CHAIN, 1.0), (RIGHT_CHAIN, -1.0)):
        for jp, jc in chain:
            mean_j = _run_local_joint_ablation(
                u_obs=u_obs_all[:, jc, :],
                conf=conf_matrix[:, jc],
                u_parent=local_pos[:, jp, :],
                u_contra_obs=u_obs_all[:, CONTRALATERAL_PAIR[jc], :],
                bone_len_ref=_bone_len(jp, jc),
                side_sign=side_sign,
                fps=fps,
                use_tier2=use_tier2,
                use_maha=use_maha,
                use_reacq_ramp=use_reacq_ramp,
                use_bone_arc=use_bone_arc,
            )
            local_pos[:, jc, :] = mean_j[:, :3]
            u_pos, u_vel = mean_j[:, :3], mean_j[:, 3:]
            rec_pos[:, jc, :] = p_pos + np.einsum("tij,tj->ti", R_all, u_pos)
            rec_vel[:, jc, :] = (
                p_vel
                + np.einsum("tij,tj->ti", R_all, u_vel)
                + omega[:, None] * np.einsum("tij,tj->ti", dR_all, u_pos)
            )

    return rec_pos, rec_vel


def _compute_perturbed_mos_ml(
    joints: np.ndarray,
    joints_vel: np.ndarray,
    bio_base: dict,
    l_scale: float,
    leg_mass_scale: float,
) -> np.ndarray:
    """Anthropometric sensitivity helper: scales pendulum length l and lower-limb de Leva mass."""
    w = DE_LEVA_JOINT_WEIGHTS.copy()
    w[ALL_LEG_JOINTS] *= leg_mass_scale
    w /= w.sum()

    com = np.einsum("j,tjk->tk", w, joints)
    com_vel = np.einsum("j,tjk->tk", w, joints_vel)
    l_eff = float(np.clip(bio_base["l_pend"] * l_scale, 0.60, 1.30))
    omega0 = float(np.sqrt(9.81 / l_eff))

    bio_tmp = dict(bio_base)
    bio_tmp["xcom_xz"] = com[:, [0, 2]] + com_vel[:, [0, 2]] / omega0
    return compute_mos_ml_sequence(joints, bio_tmp)


# =====================================================================
# 2. PARALLEL WORKER ACROSS ALL 593 TURNS
# =====================================================================
ABLATION_CONFIGS = [
    ("Full 2-Mode Turn-IMM",        dict(use_turn_pelvis=True,  use_tier2=True,  use_maha=True,  use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o Pelvis Turn Mode",        dict(use_turn_pelvis=False, use_tier2=True,  use_maha=True,  use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o Bone-Length Arc Coast",   dict(use_turn_pelvis=True,  use_tier2=True,  use_maha=True,  use_reacq_ramp=True,  use_bone_arc=False)),
    ("w/o Re-Acquisition Ramp",     dict(use_turn_pelvis=True,  use_tier2=True,  use_maha=True,  use_reacq_ramp=False, use_bone_arc=True)),
    ("w/o Mahalanobis Gate",        dict(use_turn_pelvis=True,  use_tier2=True,  use_maha=False, use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o Tier-2 Anat/Cross Gate",  dict(use_turn_pelvis=True,  use_tier2=False, use_maha=True,  use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o Anti-Swap Gate (Conf)",   dict(use_turn_pelvis=True,  use_tier2=False, use_maha=False, use_reacq_ramp=True,  use_bone_arc=True)),
]


def _score_det(rec_pos, rec_vel, j_ref, b_ref, occ_joints, occ_fr, reacq_fr, fps):
    bio_rec = compute_biomechanics(rec_pos, fps, joints_vel=rec_vel, floor_y_ref=b_ref["floor_y"])
    ml_rec = compute_mos_ml_sequence(rec_pos, bio_rec)
    ev = np.concatenate([occ_fr, reacq_fr])

    err_3d = np.linalg.norm(rec_pos[occ_fr] - j_ref[occ_fr], axis=-1) * 1000.0
    occ_mpjpe = float(np.mean(err_3d[:, occ_joints]))
    v_sq = np.sum((bio_rec["com_vel"][:, [0, 2]] - b_ref["com_vel"][:, [0, 2]]) ** 2, axis=-1)
    vel_occ = float(np.sqrt(np.mean(v_sq[occ_fr])) * 100.0)
    vel_reacq = float(np.sqrt(np.mean(v_sq[reacq_fr])) * 100.0)
    mos_mae = float(np.mean(np.abs(ml_rec[ev] - b_ref["mos_ml"][ev])) * 100.0)
    flips = (ml_rec < 0.0) != (b_ref["mos_ml"] < 0.0)
    return {
        "occ_mpjpe": occ_mpjpe,
        "vel_occ": vel_occ,
        "vel_reacq": vel_reacq,
        "mos_ml_mae": mos_mae,
        "flip_occ": float(np.mean(flips[occ_fr]) * 100.0),
        "flip_reacq": float(np.mean(flips[reacq_fr]) * 100.0),
    }, bio_rec


def _worker(task: tuple) -> dict | None:
    idx_seed, subj_id, walk_id, pose, trans, fps, label, j_rest, parents = task
    if len(pose) < int(2.2 * fps):
        return None

    joints = smpl_forward_kinematics(pose, trans, j_rest, parents)
    bio_ref = compute_biomechanics(joints, fps)
    if float(np.rad2deg(np.max(bio_ref["yaw"]) - np.min(bio_ref["yaw"]))) < 75.0:
        return None

    bio_ref["mos_ml"] = compute_mos_ml_sequence(joints, bio_ref)
    raw_glitch = bool(np.max(np.abs(np.diff(bio_ref["yaw"]))) > 0.35)

    dt = 1.0 / fps
    vel_ref = np.gradient(lowpass_butterworth(joints, fps, 6.0), dt, axis=0)

    # Identical peak turn center as Milestone 3 (guarantees >=1.0s buffer on both sides)
    edge_margin = int(1.00 * fps)
    yaw_rate = bio_ref["yaw_rate"]
    peak_t = int(np.argmax(np.abs(yaw_rate[edge_margin:-edge_margin])) + edge_margin)
    occ_joints = LEFT_LEG_JOINTS if yaw_rate[peak_t] < 0 else RIGHT_LEG_JOINTS

    # ---------------------------------------------------------------
    # PART A: Component Ablation on Standard 0.50s Limb-Swap Occlusion
    # ---------------------------------------------------------------
    half_50 = int(0.25 * fps)
    occ_50 = np.arange(peak_t - half_50, peak_t + half_50)
    reacq_50 = np.arange(peak_t + half_50, peak_t + half_50 + int(0.20 * fps))
    eval_50 = np.concatenate([occ_50, reacq_50])

    rng_50 = np.random.default_rng(1000 + idx_seed)
    obs_50, conf_50 = inject_limb_swap_and_lag(joints, occ_50, occ_joints, rng_50)
    valid_50 = conf_50 >= 0.35

    ablation_res = {}
    full_pos, full_vel, full_bio = None, None, None
    for name, cfg in ABLATION_CONFIGS:
        rp, rv = run_ablation_variant(obs_50, conf_50, fps=fps, **cfg)
        sc, b_rec = _score_det(rp, rv, joints, bio_ref, occ_joints, occ_50, reacq_50, fps)
        ablation_res[name] = sc
        if name == "Full 2-Mode Turn-IMM":
            full_pos, full_vel, full_bio = rp, rv, b_rec

    # Baseline CV-Kalman & Spline at 0.50s (also reused for glitch & anthropometry checks)
    cv_pos_50, cv_vel_50 = reconstruct_cv_kalman(obs_50, valid_50, ALL_LEG_JOINTS, fps, sigma_meas=SIGMA_MEAS_CLEAN)
    cv_sc_50, cv_bio_50 = _score_det(cv_pos_50, cv_vel_50, joints, bio_ref, occ_joints, occ_50, reacq_50, fps)
    sp_pos_50, sp_vel_50 = reconstruct_spline(obs_50, valid_50, occ_joints, fps)
    sp_sc_50, _ = _score_det(sp_pos_50, sp_vel_50, joints, bio_ref, occ_joints, occ_50, reacq_50, fps)

    ablation_res["World CV-Kalman (Baseline)"] = cv_sc_50

    # ---------------------------------------------------------------
    # PART B: Occlusion Duration Sweep (0.25s, 0.50s, 0.75s)
    # ---------------------------------------------------------------
    dur_res = {
        "0.50s": {"Spline": sp_sc_50, "CV-Kalman": cv_sc_50, "Turn-IMM": ablation_res["Full 2-Mode Turn-IMM"]}
    }
    for dur_s, seed_off in ((0.25, 20000), (0.75, 30000)):
        hw = int(round(0.5 * dur_s * fps))
        occ_d = np.arange(peak_t - hw, peak_t + hw)
        reacq_d = np.arange(peak_t + hw, peak_t + hw + int(0.20 * fps))
        obs_d, conf_d = inject_limb_swap_and_lag(joints, occ_d, occ_joints, np.random.default_rng(seed_off + idx_seed))
        val_d = conf_d >= 0.35

        sp_p, sp_v = reconstruct_spline(obs_d, val_d, occ_joints, fps)
        cv_p, cv_v = reconstruct_cv_kalman(obs_d, val_d, ALL_LEG_JOINTS, fps, sigma_meas=SIGMA_MEAS_CLEAN)
        im_out = reconstruct_turn_aware_imm(obs_d, conf_d, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)

        dur_res[f"{dur_s:.2f}s"] = {
            "Spline": _score_det(sp_p, sp_v, joints, bio_ref, occ_joints, occ_d, reacq_d, fps)[0],
            "CV-Kalman": _score_det(cv_p, cv_v, joints, bio_ref, occ_joints, occ_d, reacq_d, fps)[0],
            "Turn-IMM": _score_det(im_out["rec_pos"], im_out["rec_vel"], joints, bio_ref, occ_joints, occ_d, reacq_d, fps)[0],
        }

    # ---------------------------------------------------------------
    # PART C: Anthropometric ±10% Perturbation Sensitivity (l & leg mass)
    # ---------------------------------------------------------------
    anthro_res = {}
    for a_tag, l_sc, m_sc in (("-10% (Short/Light)", 0.90, 0.90), ("Nominal (de Leva)", 1.00, 1.00), ("+10% (Tall/Heavy)", 1.10, 1.10)):
        gt_p = _compute_perturbed_mos_ml(joints, vel_ref, bio_ref, l_sc, m_sc)
        cv_p_ml = _compute_perturbed_mos_ml(cv_pos_50, cv_vel_50, cv_bio_50, l_sc, m_sc)
        im_p_ml = _compute_perturbed_mos_ml(full_pos, full_vel, full_bio, l_sc, m_sc)
        anthro_res[a_tag] = {
            "cv_mae": float(np.mean(np.abs(cv_p_ml[eval_50] - gt_p[eval_50])) * 100.0),
            "imm_mae": float(np.mean(np.abs(im_p_ml[eval_50] - gt_p[eval_50])) * 100.0),
            "cv_flip": float(np.mean(((cv_p_ml[eval_50] < 0.0) != (gt_p[eval_50] < 0.0))) * 100.0),
            "imm_flip": float(np.mean(((im_p_ml[eval_50] < 0.0) != (gt_p[eval_50] < 0.0))) * 100.0),
        }

    return {
        "raw_glitch": raw_glitch,
        "ablation": ablation_res,
        "duration": dur_res,
        "anthro": anthro_res,
    }


def main():
    t0 = time.time()
    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")
    with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
        dataset = pickle.load(f)

    tasks = []
    idx_seed = 0
    for subj_id in sorted(dataset.keys()):
        for walk_id in sorted(dataset[subj_id].keys()):
            item = dataset[subj_id][walk_id]
            tasks.append((
                idx_seed, subj_id, walk_id,
                np.asarray(item["pose"]), np.asarray(item["trans"]),
                float(item.get("fps", 100.0)), str(item.get("other", "unknown")),
                j_rest, parents,
            ))
            idx_seed += 1

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Running Milestone 3.1 Ablation & Sensitivity Suite across {len(tasks)} walks ({n_workers} workers)...")

    recs = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_worker, tasks, chunksize=8):
            if res is not None:
                recs.append(res)

    clean_recs = [r for r in recs if not r["raw_glitch"]]
    print(f"Completed N={len(recs)} turning trials ({len(clean_recs)} glitch-free) in {time.time() - t0:.1f}s.\n")

    # ================================================================
    # TABLE 3: COMPONENT ABLATION STUDY (100 Hz, 0.50s Limb-Swap)
    # ================================================================
    order = [name for name, _ in ABLATION_CONFIGS] + ["World CV-Kalman (Baseline)"]
    abl_summary = {}
    print("=" * 116)
    print(f"TABLE 3 — COMPONENT ABLATION STUDY (Native 100 Hz, 0.50s Limb-Swap, N={len(recs)} Turns)")
    print("=" * 116)
    print(f"{'Architecture Variant':<30} | {'Occ MPJPE':>10} | {'Vel (Occ / Reacq)':>19} | {'MoS_ML MAE':>11} | {'ML Flip% (Occ / Reacq)':>23}")
    print("-" * 116)
    for name in order:
        vals = [r["ablation"][name] for r in recs]
        s = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        abl_summary[name] = s
        print(
            f"{name:<30} | {s['occ_mpjpe']:7.1f} mm | "
            f"{s['vel_occ']:6.1f} / {s['vel_reacq']:6.1f} cm/s | "
            f"{s['mos_ml_mae']:8.2f} cm | {s['flip_occ']:7.1f}% / {s['flip_reacq']:7.1f}%"
        )
    print("=" * 116 + "\n")

    # ================================================================
    # TABLE 4: OCCLUSION DURATION STRESS SWEEP (0.25s, 0.50s, 0.75s)
    # ================================================================
    dur_summary = {}
    print("=" * 102)
    print(f"TABLE 4 — OCCLUSION DURATION SWEEP (Limb-Swap/Lag, Native 100 Hz, N={len(recs)} Turns)")
    print("=" * 102)
    print(f"{'Duration':<10} | {'Method':<12} | {'Occ MPJPE':>10} | {'Vel (Occ / Reacq)':>19} | {'MoS_ML MAE':>11} | {'Flip (Occ / Reacq)':>19}")
    print("-" * 102)
    for d_key in ("0.25s", "0.50s", "0.75s"):
        dur_summary[d_key] = {}
        for m_name in ("Spline", "CV-Kalman", "Turn-IMM"):
            vals = [r["duration"][d_key][m_name] for r in recs]
            s = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
            dur_summary[d_key][m_name] = s
            print(
                f"{d_key:<10} | {m_name:<12} | {s['occ_mpjpe']:7.1f} mm | "
                f"{s['vel_occ']:6.1f} / {s['vel_reacq']:6.1f} cm/s | "
                f"{s['mos_ml_mae']:8.2f} cm | {s['flip_occ']:6.1f}% / {s['flip_reacq']:6.1f}%"
            )
        print("-" * 102)
    print()

    # ================================================================
    # TABLE 5: SENSITIVITY AUDITS (Raw MoCap Glitches & ±10% Anthropometry)
    # ================================================================
    glitch_summary = {}
    print("=" * 94)
    print("TABLE 5A — RAW CARE-PD YAW-GLITCH SENSITIVITY AUDIT (All N=593 vs. Glitch-Free N=467)")
    print("=" * 94)
    for subset_name, subset in ((f"All Turns (N={len(recs)})", recs), (f"Glitch-Free (N={len(clean_recs)})", clean_recs)):
        cv_mae = float(np.mean([r["ablation"]["World CV-Kalman (Baseline)"]["mos_ml_mae"] for r in subset]))
        im_mae = float(np.mean([r["ablation"]["Full 2-Mode Turn-IMM"]["mos_ml_mae"] for r in subset]))
        cv_vel = float(np.mean([r["ablation"]["World CV-Kalman (Baseline)"]["vel_reacq"] for r in subset]))
        im_vel = float(np.mean([r["ablation"]["Full 2-Mode Turn-IMM"]["vel_reacq"] for r in subset]))
        glitch_summary[subset_name] = {"cv_mae": cv_mae, "imm_mae": im_mae, "cv_vel_reacq": cv_vel, "imm_vel_reacq": im_vel}
        print(
            f"{subset_name:<24} | MoS_ML MAE: CV={cv_mae:.2f} -> IMM={im_mae:.2f} cm | "
            f"Reacq Vel: CV={cv_vel:.1f} -> IMM={im_vel:.1f} cm/s"
        )
    print("=" * 94 + "\n")

    anthro_summary = {}
    print("=" * 94)
    print(f"TABLE 5B — ANTHROPOMETRIC ±10% SENSITIVITY (Pendulum Length l & Leg Mass, N={len(recs)})")
    print("=" * 94)
    for a_tag in ("-10% (Short/Light)", "Nominal (de Leva)", "+10% (Tall/Heavy)"):
        cv_mae = float(np.mean([r["anthro"][a_tag]["cv_mae"] for r in recs]))
        im_mae = float(np.mean([r["anthro"][a_tag]["imm_mae"] for r in recs]))
        cv_fl = float(np.mean([r["anthro"][a_tag]["cv_flip"] for r in recs]))
        im_fl = float(np.mean([r["anthro"][a_tag]["imm_flip"] for r in recs]))
        anthro_summary[a_tag] = {"cv_mae": cv_mae, "imm_mae": im_mae, "cv_flip": cv_fl, "imm_flip": im_fl}
        print(
            f"{a_tag:<24} | MoS_ML MAE: CV={cv_mae:.2f} -> IMM={im_mae:.2f} cm | "
            f"Eval Flip%: CV={cv_fl:.1f}% -> IMM={im_fl:.1f}%"
        )
    print("=" * 94)

    # ================================================================
    # FIGURE C: COMPONENT ABLATION & DURATION STRESS SWEEP
    # ================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))

    # Panel 1: Horizontal Ablation Bar Chart (MoS_ML MAE)
    labels_short = [
        "Full 2-Mode Turn-IMM",
        "w/o Pelvis Turn Mode",
        "w/o Bone-Arc Coasting",
        "w/o Re-Acq Ramp",
        "w/o Mahalanobis Gate",
        "w/o Tier-2 Anat. Gate",
        "w/o Anti-Swap Gate",
        "World CV-Kalman",
    ]
    maes = [abl_summary[k]["mos_ml_mae"] for k in order]
    colors = ["#2ca02c"] + ["#5c9ad2"] * 5 + ["#ff7f0e", "#d62728"]
    y_pos = np.arange(len(labels_short))
    bars = ax1.barh(y_pos, maes, color=colors, alpha=0.88)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_short, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Turning MoS_ML MAE (cm)")
    ax1.set_title("Component Ablation Study (0.50s Limb-Swap, N=593)")
    ax1.set_xlim(0, max(maes) + 0.9)
    ax1.grid(True, axis="x", alpha=0.25)
    for bar, val in zip(bars, maes):
        ax1.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f} cm", va="center", fontsize=8.3)

    # Panel 2: Occlusion Duration Sweep (0.25s -> 0.50s -> 0.75s)
    durs = [0.25, 0.50, 0.75]
    d_keys = ["0.25s", "0.50s", "0.75s"]
    for m_name, color, marker, ls in (
        ("Offline Spline", "#1f77b4", "s", "-."),
        ("Causal CV-Kalman", "#ff7f0e", "^", ":"),
        ("Proposed Turn-IMM", "#2ca02c", "o", "-"),
    ):
        key_m = "Spline" if "Spline" in m_name else ("CV-Kalman" if "Kalman" in m_name else "Turn-IMM")
        ys = [dur_summary[dk][key_m]["mos_ml_mae"] for dk in d_keys]
        ax2.plot(durs, ys, color=color, marker=marker, ls=ls, lw=2.2, ms=7, label=m_name)
        for xv, yv in zip(durs, ys):
            ax2.text(xv, yv + 0.16, f"{yv:.2f}", ha="center", fontsize=8.3, color=color)

    ax2.set_title("Occlusion Duration Stress Sweep (N=593 Turns)")
    ax2.set_xlabel("Mid-Pivot Limb-Swap Occlusion Duration (s)")
    ax2.set_ylabel("Turning MoS_ML MAE (cm)")
    ax2.set_xticks(durs)
    ax2.set_xticklabels(["0.25 s\n(25 frames)", "0.50 s\n(50 frames)", "0.75 s\n(75 frames)"])
    ax2.set_ylim(0, max(dur_summary[dk][m]["mos_ml_mae"] for dk in d_keys for m in ("Spline", "CV-Kalman", "Turn-IMM")) + 1.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.6)

    Path("outputs").mkdir(exist_ok=True)
    fig_c = Path("outputs/study_ablation_and_duration.png")
    plt.tight_layout()
    plt.savefig(fig_c, dpi=220)
    plt.close(fig)

    json_out = Path("outputs/ablation_sensitivity_summary.json")
    with open(json_out, "w") as f:
        json.dump(
            {
                "n_trials": len(recs),
                "n_glitch_free": len(clean_recs),
                "ablation": abl_summary,
                "duration_sweep": dur_summary,
                "glitch_sensitivity": glitch_summary,
                "anthropometry_sensitivity": anthro_summary,
            },
            f,
            indent=2,
        )

    print(f"\nSaved Figure C -> {fig_c}")
    print(f"Saved JSON     -> {json_out}")
    print(f"Total Runtime  -> {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
