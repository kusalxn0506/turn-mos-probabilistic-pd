# Milestone 3.1 (v2.1): Complete Strictly Causal Ablation, Duration, Realism & Adversarial Suite
# Runs across all 593 KUL-DT-T turning trials (27 unique subjects) directly invoking src/imm_filter.py:
#   - Table 3: Component Ablation (incl. 1-Mode Limb KF + Strong Gated/Damped World CV-Kalman)
#   - Table 4: Occlusion Duration Sweep (0.25 s, 0.50 s, 0.75 s)
#   - Table 5A: Raw CARE-PD Yaw-Glitch Sensitivity (All 593 vs. Glitch-Free 467)
#   - Table 5B: Anthropometric ±10% Perturbation Sensitivity (Pendulum length l & leg mass)
#   - Table 5C: Outer-Swing vs. Inner-Pivot Leg Occlusion Symmetry Audit
#   - Table 5D: Realistic 15 mm AR(1) 22-Joint Monocular Pose Noise Stress Test
#   - Table 5E: Virtual Fixed-Camera Ray-Cast Self-Occlusion (+ 10 mm AR(1) Pose Noise)
#   - Table 5F–J: Adversarial Overconfident Swap (conf=0.95) & 10° AR(1) Pelvis-Yaw Jitter
# Note: For academic research/informational purposes only; not a medical device.

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hashlib
import json
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    J_HEAD,
    J_L_ANKLE,
    J_L_FOOT,
    J_L_KNEE,
    J_PELVIS,
    J_R_ANKLE,
    J_R_FOOT,
    J_R_KNEE,
    load_smpl_skeleton,
    smpl_forward_kinematics,
    compute_biomechanics,
    compute_hof_mos_ml,
    compute_pelvis_heading,
    lowpass_butterworth,
)
from src.imm_filter import (
    reconstruct_turn_aware_imm,
    reconstruct_world_cv_kalman_causal,
)
from src.corruption import (
    ALL_LEG_JOINTS,
    LEFT_LEG_JOINTS,
    RIGHT_LEG_JOINTS,
    add_ar1_pose_noise,
    inject_camera_raycast_occlusion,
    inject_limb_swap_and_lag,
    inject_overconfident_limb_swap,
    inject_pelvis_yaw_ar1_jitter,
    reconstruct_spline,
)

warnings.filterwarnings("ignore")

SIGMA_MEAS_CLEAN = 0.0035

ABLATION_CONFIGS = [
    ("Full 2-Mode Turn-IMM",        dict(use_turn_pelvis=True,  single_mode_limb=False, use_tier2=True,  use_maha=True,  use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o Pelvis Turn Mode",        dict(use_turn_pelvis=False, single_mode_limb=False, use_tier2=True,  use_maha=True,  use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o 2-Mode Limb IMM (1-Mode)",dict(use_turn_pelvis=True,  single_mode_limb=True,  use_tier2=True,  use_maha=True,  use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o Bone-Length Arc Coast",   dict(use_turn_pelvis=True,  single_mode_limb=False, use_tier2=True,  use_maha=True,  use_reacq_ramp=True,  use_bone_arc=False)),
    ("w/o Re-Acquisition Ramp",     dict(use_turn_pelvis=True,  single_mode_limb=False, use_tier2=True,  use_maha=True,  use_reacq_ramp=False, use_bone_arc=True)),
    ("w/o Mahalanobis Gate",        dict(use_turn_pelvis=True,  single_mode_limb=False, use_tier2=True,  use_maha=False, use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o Tier-2 Anat/Cross Gate",  dict(use_turn_pelvis=True,  single_mode_limb=False, use_tier2=False, use_maha=True,  use_reacq_ramp=True,  use_bone_arc=True)),
    ("w/o Anti-Swap Gate (Conf)",   dict(use_turn_pelvis=True,  single_mode_limb=False, use_tier2=False, use_maha=False, use_reacq_ramp=True,  use_bone_arc=True)),
]


def _score_det(rec_pos, rec_bio, j_ref, b_ref, occ_joints, occ_fr, reacq_fr):
    ev = np.concatenate([occ_fr, reacq_fr]) if len(reacq_fr) else occ_fr
    ml_rec = rec_bio["mos_ml"]
    ml_ref = b_ref["mos_ml"]

    err_3d = np.linalg.norm(rec_pos[occ_fr] - j_ref[occ_fr], axis=-1) * 1000.0
    occ_mpjpe = float(np.mean(err_3d[:, occ_joints]))
    v_sq = np.sum((rec_bio["com_vel"][:, [0, 2]] - b_ref["com_vel"][:, [0, 2]]) ** 2, axis=-1)
    vel_occ = float(np.sqrt(np.mean(v_sq[occ_fr])) * 100.0)
    vel_reacq = float(np.sqrt(np.mean(v_sq[reacq_fr])) * 100.0) if len(reacq_fr) else float("nan")
    mos_mae = float(np.mean(np.abs(ml_rec[ev] - ml_ref[ev])) * 100.0)
    flips = (ml_rec < 0.0) != (ml_ref < 0.0)
    return {
        "occ_mpjpe": occ_mpjpe,
        "vel_occ": vel_occ,
        "vel_reacq": vel_reacq,
        "mos_ml_mae": mos_mae,
        "flip_occ": float(np.mean(flips[occ_fr]) * 100.0),
        "flip_reacq": float(np.mean(flips[reacq_fr]) * 100.0) if len(reacq_fr) else float("nan"),
    }


def _compute_perturbed_mos_ml(joints, joints_vel, bio_base, l_scale: float, leg_mass_scale: float) -> np.ndarray:
    w = DE_LEVA_JOINT_WEIGHTS.copy()
    w[ALL_LEG_JOINTS] *= leg_mass_scale
    w /= w.sum()
    com = np.einsum("j,tjk->tk", w, joints)
    com_vel = np.einsum("j,tjk->tk", w, joints_vel)
    l_eff = np.clip(bio_base["l_pend"] * l_scale, 0.60, 1.30)
    omega0 = np.sqrt(9.81 / l_eff)
    bio_tmp = dict(bio_base)
    bio_tmp["xcom_xz"] = com[:, [0, 2]] + (com_vel[:, [0, 2]] / omega0[:, None] if np.ndim(omega0) == 1 else com_vel[:, [0, 2]] / omega0)
    return compute_hof_mos_ml(joints, bio_tmp, mode="outer_lateral")


def _run_four_methods(obs, conf, j_ref, b_ref, occ_fr, reacq_fr, occ_joints, fps, sigma_meas):
    valid = conf >= 0.35
    sp_p, sp_v = reconstruct_spline(obs, valid, occ_joints, fps)
    sp_b = compute_biomechanics(sp_p, fps, joints_vel=sp_v, floor_y_ref=b_ref["floor_y"], l_pend_ref=b_ref["l_pend"], compute_convex_mos=False)

    cv = reconstruct_world_cv_kalman_causal(obs, conf, fps=fps, sigma_meas=sigma_meas, use_tier2_gate=False, coast_tau=None)
    cv_b = compute_biomechanics(cv["rec_pos"], fps, joints_vel=cv["rec_vel"], floor_y_ref=cv["floor_y_causal"], l_pend_ref=cv["l_pend_causal"], compute_convex_mos=False)

    gcv = reconstruct_world_cv_kalman_causal(obs, conf, fps=fps, sigma_meas=sigma_meas, use_tier2_gate=True, coast_tau=0.14)
    gcv_b = compute_biomechanics(gcv["rec_pos"], fps, joints_vel=gcv["rec_vel"], floor_y_ref=gcv["floor_y_causal"], l_pend_ref=gcv["l_pend_causal"], compute_convex_mos=False)

    imm = reconstruct_turn_aware_imm(obs, conf, fps=fps, sigma_meas=sigma_meas)
    imm_b = compute_biomechanics(
        imm["rec_pos"], fps, joints_vel=imm["rec_vel"],
        floor_y_ref=imm["floor_y_causal"], l_pend_ref=imm["l_pend_causal"],
        heading_xz_ref=imm["pelvis"]["heading_xz"], compute_convex_mos=False,
    )
    return {
        "Spline": _score_det(sp_p, sp_b, j_ref, b_ref, occ_joints, occ_fr, reacq_fr),
        "CV-Kalman": _score_det(cv["rec_pos"], cv_b, j_ref, b_ref, occ_joints, occ_fr, reacq_fr),
        "Gated-CV": _score_det(gcv["rec_pos"], gcv_b, j_ref, b_ref, occ_joints, occ_fr, reacq_fr),
        "Turn-IMM": _score_det(imm["rec_pos"], imm_b, j_ref, b_ref, occ_joints, occ_fr, reacq_fr),
    }, (cv, cv_b, imm, imm_b)


def _worker(task: tuple) -> dict | None:
    idx_seed, subj_id, walk_id, pose, trans, fps, label, j_rest, parents = task
    if len(pose) < int(2.2 * fps):
        return None

    joints = smpl_forward_kinematics(pose, trans, j_rest, parents)
    bio_ref = compute_biomechanics(joints, fps, compute_convex_mos=False)
    if float(np.rad2deg(np.max(bio_ref["yaw"]) - np.min(bio_ref["yaw"]))) < 75.0:
        return None

    raw_glitch = bool(np.max(np.abs(np.diff(bio_ref["yaw"]))) > 0.35)
    dt = 1.0 / fps
    vel_ref = np.gradient(lowpass_butterworth(joints, fps, 6.0), dt, axis=0)

    edge_margin = int(1.00 * fps)
    yaw_rate = bio_ref["yaw_rate"]
    peak_t = int(np.argmax(np.abs(yaw_rate[edge_margin:-edge_margin])) + edge_margin)
    oj_outer = LEFT_LEG_JOINTS if yaw_rate[peak_t] < 0 else RIGHT_LEG_JOINTS
    oj_inner = RIGHT_LEG_JOINTS if yaw_rate[peak_t] < 0 else LEFT_LEG_JOINTS

    # ---------------------------------------------------------------
    # PART A: Component Ablation on Standard 0.50 s Limb-Swap Occlusion
    # ---------------------------------------------------------------
    half_50 = int(0.25 * fps)
    occ_50 = np.arange(peak_t - half_50, peak_t + half_50)
    reacq_50 = np.arange(peak_t + half_50, peak_t + half_50 + int(0.20 * fps))
    eval_50 = np.concatenate([occ_50, reacq_50])

    obs_50, conf_50 = inject_limb_swap_and_lag(joints, occ_50, oj_outer, np.random.default_rng(1000 + idx_seed))
    four_50, (cv_50, cv_bio_50, imm_50, imm_bio_50) = _run_four_methods(
        obs_50, conf_50, joints, bio_ref, occ_50, reacq_50, oj_outer, fps, SIGMA_MEAS_CLEAN
    )

    ablation_res = {"Full 2-Mode Turn-IMM": four_50["Turn-IMM"]}
    for name, cfg in ABLATION_CONFIGS[1:]:
        o_v = reconstruct_turn_aware_imm(obs_50, conf_50, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN, **cfg)
        b_v = compute_biomechanics(
            o_v["rec_pos"], fps, joints_vel=o_v["rec_vel"],
            floor_y_ref=o_v["floor_y_causal"], l_pend_ref=o_v["l_pend_causal"],
            heading_xz_ref=o_v["pelvis"]["heading_xz"], compute_convex_mos=False,
        )
        ablation_res[name] = _score_det(o_v["rec_pos"], b_v, joints, bio_ref, oj_outer, occ_50, reacq_50)

    ablation_res["Gated+Damped World CV"] = four_50["Gated-CV"]
    ablation_res["World CV-Kalman (Baseline)"] = four_50["CV-Kalman"]

    # ---------------------------------------------------------------
    # PART B: Occlusion Duration Sweep (0.25 s, 0.50 s, 0.75 s)
    # ---------------------------------------------------------------
    dur_res = {"0.50s": four_50}
    for dur_s, seed_off in ((0.25, 20000), (0.75, 30000)):
        hw = int(round(0.5 * dur_s * fps))
        occ_d = np.arange(peak_t - hw, peak_t + hw)
        reacq_d = np.arange(peak_t + hw, peak_t + hw + int(0.20 * fps))
        obs_d, conf_d = inject_limb_swap_and_lag(joints, occ_d, oj_outer, np.random.default_rng(seed_off + idx_seed))
        dur_res[f"{dur_s:.2f}s"], _ = _run_four_methods(
            obs_d, conf_d, joints, bio_ref, occ_d, reacq_d, oj_outer, fps, SIGMA_MEAS_CLEAN
        )

    # ---------------------------------------------------------------
    # PART C: Anthropometric ±10% Perturbation Sensitivity
    # ---------------------------------------------------------------
    anthro_res = {}
    for a_tag, l_sc, m_sc in (("-10% (Short/Light)", 0.90, 0.90), ("Nominal (de Leva)", 1.00, 1.00), ("+10% (Tall/Heavy)", 1.10, 1.10)):
        gt_p = _compute_perturbed_mos_ml(joints, vel_ref, bio_ref, l_sc, m_sc)
        cv_p_ml = _compute_perturbed_mos_ml(cv_50["rec_pos"], cv_50["rec_vel"], cv_bio_50, l_sc, m_sc)
        im_p_ml = _compute_perturbed_mos_ml(imm_50["rec_pos"], imm_50["rec_vel"], imm_bio_50, l_sc, m_sc)
        anthro_res[a_tag] = {
            "cv_mae": float(np.mean(np.abs(cv_p_ml[eval_50] - gt_p[eval_50])) * 100.0),
            "imm_mae": float(np.mean(np.abs(im_p_ml[eval_50] - gt_p[eval_50])) * 100.0),
            "cv_flip": float(np.mean(((cv_p_ml[eval_50] < 0.0) != (gt_p[eval_50] < 0.0))) * 100.0),
            "imm_flip": float(np.mean(((im_p_ml[eval_50] < 0.0) != (gt_p[eval_50] < 0.0))) * 100.0),
        }

    # ---------------------------------------------------------------
    # PART D: Inner-Pivot Leg Occlusion Symmetry Check (0.50 s)
    # ---------------------------------------------------------------
    obs_in, conf_in = inject_limb_swap_and_lag(joints, occ_50, oj_inner, np.random.default_rng(40000 + idx_seed))
    inner_res, _ = _run_four_methods(obs_in, conf_in, joints, bio_ref, occ_50, reacq_50, oj_inner, fps, SIGMA_MEAS_CLEAN)

    # ---------------------------------------------------------------
    # PART E: Realistic 15 mm AR(1) 22-Joint Pose Noise + 0.50 s Limb-Swap
    # ---------------------------------------------------------------
    obs_15 = add_ar1_pose_noise(obs_50, 0.015, 0.85, np.random.default_rng(50000 + idx_seed))
    noise15_res, _ = _run_four_methods(obs_15, conf_50, joints, bio_ref, occ_50, reacq_50, oj_outer, fps, 0.015)

    # ---------------------------------------------------------------
    # PART F: Virtual Fixed-Camera Ray-Cast Self-Occlusion + 10 mm AR(1) Noise
    # ---------------------------------------------------------------
    obs_rc, conf_rc, occ_mask, dom_j = inject_camera_raycast_occlusion(joints, fps, np.random.default_rng(60000 + idx_seed))
    raycast_res = None
    rc_dur_s = float(np.sum(occ_mask) / fps)
    if np.sum(occ_mask) >= 12:
        obs_rc_n = add_ar1_pose_noise(obs_rc, 0.010, 0.85, np.random.default_rng(70000 + idx_seed))
        occ_idx = np.where(occ_mask)[0]
        reacq_mask = np.zeros(len(joints), dtype=bool)
        for k in range(1, int(0.20 * fps) + 1):
            shifted = np.roll(occ_mask, k)
            shifted[:k] = False
            reacq_mask |= shifted
        reacq_mask &= ~occ_mask
        reacq_idx = np.where(reacq_mask)[0]
        raycast_res, _ = _run_four_methods(obs_rc_n, conf_rc, joints, bio_ref, occ_idx, reacq_idx, dom_j, fps, 0.010)

    # ---------------------------------------------------------------
    # PART G–K: Adversarial Overconfident Swap (0.95) + 10° AR(1) Yaw
    # ---------------------------------------------------------------
    obs_ovc, conf_ovc = inject_overconfident_limb_swap(
        joints, occ_50, oj_outer, np.random.default_rng(1000 + idx_seed), conf_val=0.95, hard_swap=False
    )
    ovc95_res, _ = _run_four_methods(obs_ovc, conf_ovc, joints, bio_ref, occ_50, reacq_50, oj_outer, fps, SIGMA_MEAS_CLEAN)

    obs_hovc, conf_hovc = inject_overconfident_limb_swap(
        joints, occ_50, oj_outer, np.random.default_rng(85000 + idx_seed), conf_val=0.95, hard_swap=True
    )
    hovc95_res, _ = _run_four_methods(obs_hovc, conf_hovc, joints, bio_ref, occ_50, reacq_50, oj_outer, fps, SIGMA_MEAS_CLEAN)

    obs_yh, dy_h = inject_pelvis_yaw_ar1_jitter(
        obs_50, std_deg=10.0, phi=0.92, rng=np.random.default_rng(90000 + idx_seed), whole_body=False
    )
    yaw_hip_res, (_, _, imm_yh, _) = _run_four_methods(obs_yh, conf_50, joints, bio_ref, occ_50, reacq_50, oj_outer, fps, SIGMA_MEAS_CLEAN)
    raw_yaw_mae_deg = float(np.mean(np.abs(np.rad2deg(dy_h))))
    imm_yaw_mae_deg = float(np.mean(np.abs(np.rad2deg(imm_yh["pelvis"]["yaw"] - bio_ref["yaw"]))))

    obs_yw, _ = inject_pelvis_yaw_ar1_jitter(
        obs_50, std_deg=10.0, phi=0.92, rng=np.random.default_rng(90000 + idx_seed), whole_body=True
    )
    yaw_all_res, _ = _run_four_methods(obs_yw, conf_50, joints, bio_ref, occ_50, reacq_50, oj_outer, fps, SIGMA_MEAS_CLEAN)

    obs_comb, _ = inject_pelvis_yaw_ar1_jitter(
        obs_ovc, std_deg=10.0, phi=0.92, rng=np.random.default_rng(90000 + idx_seed), whole_body=False
    )
    comb_ovc_yaw_res, _ = _run_four_methods(obs_comb, conf_ovc, joints, bio_ref, occ_50, reacq_50, oj_outer, fps, SIGMA_MEAS_CLEAN)

    # ---------------------------------------------------------------
    # PART L: Clean-Turn Zero-Corruption False-Positive Gate Audit
    # ---------------------------------------------------------------
    conf_clean = np.ones((len(joints), 22), dtype=np.float64)
    imm_clean = reconstruct_turn_aware_imm(joints, conf_clean, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
    imm_clean_bio = compute_biomechanics(
        imm_clean["rec_pos"], fps, joints_vel=imm_clean["rec_vel"],
        floor_y_ref=imm_clean["floor_y_causal"], l_pend_ref=imm_clean["l_pend_causal"],
        heading_xz_ref=imm_clean["pelvis"]["heading_xz"], compute_convex_mos=False,
    )
    yaw_c = bio_ref["yaw"]
    cy, sy = np.cos(yaw_c), np.sin(yaw_c)
    pel_xz = joints[:, J_PELVIS, [0, 2]]
    lf_x = (joints[:, J_L_FOOT, 0] - pel_xz[:, 0]) * cy - (joints[:, J_L_FOOT, 2] - pel_xz[:, 1]) * sy
    rf_x = (joints[:, J_R_FOOT, 0] - pel_xz[:, 0]) * cy - (joints[:, J_R_FOOT, 2] - pel_xz[:, 1]) * sy
    cross_m = (lf_x < -0.015) | (rf_x > 0.015)
    narrow_m = (
        (np.linalg.norm(joints[:, J_L_FOOT] - joints[:, J_R_FOOT], axis=-1) < 0.14)
        | (np.linalg.norm(joints[:, J_L_ANKLE] - joints[:, J_R_ANKLE], axis=-1) < 0.14)
    )
    legs_all = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
    g_any = imm_clean["gated_mask"][:, legs_all].any(axis=1)
    buf_c = max(int(0.25 * fps), 4)
    sl_c = slice(buf_c, len(joints) - buf_c)
    clean_fp = {
        "n_frames": int(len(joints) - 2 * buf_c),
        "n_gated": int(g_any[sl_c].sum()),
        "n_cross": int(cross_m[sl_c].sum()),
        "n_gated_cross": int((g_any[sl_c] & cross_m[sl_c]).sum()),
        "n_narrow": int(narrow_m[sl_c].sum()),
        "n_gated_narrow": int((g_any[sl_c] & narrow_m[sl_c]).sum()),
        "clean_mos_mae_cm": float(np.mean(np.abs(imm_clean_bio["mos_ml"][sl_c] - bio_ref["mos_ml"][sl_c])) * 100.0),
    }

    # ---------------------------------------------------------------
    # PART M: Gate Threshold +/-20% Sensitivity Sweep (0.50 s Swap)
    # ---------------------------------------------------------------
    thresh_sens = {}
    for t_name, kw in (
        ("Nominal", {}),
        ("Thresholds -20%", {"maha_gate_chi2": 11.06, "bone_tol_rel": 0.176, "contra_min_dist": 0.076}),
        ("Thresholds +20%", {"maha_gate_chi2": 16.58, "bone_tol_rel": 0.264, "contra_min_dist": 0.114}),
    ):
        im_t = reconstruct_turn_aware_imm(obs_50, conf_50, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN, **kw)
        ib_t = compute_biomechanics(
            im_t["rec_pos"], fps, joints_vel=im_t["rec_vel"],
            floor_y_ref=im_t["floor_y_causal"], l_pend_ref=im_t["l_pend_causal"],
            heading_xz_ref=im_t["pelvis"]["heading_xz"], compute_convex_mos=False,
        )
        thresh_sens[t_name] = _score_det(im_t["rec_pos"], ib_t, joints, bio_ref, oj_outer, occ_50, reacq_50)

    return {
        "idx_seed": idx_seed,
        "raw_glitch": raw_glitch,
        "ablation": ablation_res,
        "duration": dur_res,
        "anthro": anthro_res,
        "inner_pivot": inner_res,
        "noise_15mm_ar1": noise15_res,
        "raycast_10mm": raycast_res,
        "raycast_dur_s": rc_dur_s,
        "overconfident_swap_95": ovc95_res,
        "hard_overconfident_swap_95": hovc95_res,
        "pelvis_yaw_10deg": yaw_hip_res,
        "whole_body_yaw_10deg": yaw_all_res,
        "overconfident_plus_yaw10": comb_ovc_yaw_res,
        "raw_yaw_mae_deg": raw_yaw_mae_deg,
        "imm_yaw_mae_deg": imm_yaw_mae_deg,
        "clean_fp": clean_fp,
        "thresh_sens": thresh_sens,
    }


def _elc_adv_worker(task: tuple) -> list[dict]:
    """Reproducible E-LC 120 Hz adversarial stress + clean false-positive audit (1st walk per subject)."""
    w_idx, subj_id, walk_id, pose, trans, fps_native, j_rest, parents = task
    wh = int(round(3.0 * fps_native))
    gd = int(round(3.5 * fps_native))
    if len(pose) < 2 * gd + 10:
        return []
    jf = smpl_forward_kinematics(pose, trans, j_rest, parents)
    if not bool(np.mean(jf[:, J_HEAD, 1]) > np.mean(jf[:, J_L_FOOT, 1])):
        return []
    wf = float(np.percentile(np.minimum(jf[:, J_L_FOOT, 1], jf[:, J_R_FOOT, 1]), 5))
    th = jf[:, J_HEAD, 1] - jf[:, J_PELVIS, 1]
    ph = jf[:, J_PELVIS, 1] - wf
    com = lowpass_butterworth(np.einsum("j,tjk->tk", DE_LEVA_JOINT_WEIGHTS, jf), fps_native, 6.0)
    spd = np.linalg.norm(np.gradient(com[:, [0, 2]], 1.0 / fps_native, axis=0), axis=-1)
    yaw, _ = compute_pelvis_heading(jf)
    yr = np.gradient(lowpass_butterworth(yaw, fps_native, 2.5), 1.0 / fps_native)
    ar = np.abs(yr).copy()
    ar[:gd] = 0.0
    ar[-gd:] = 0.0

    pks = []
    while True:
        pk = int(np.argmax(ar))
        if ar[pk] < np.deg2rad(35.0):
            break
        s0, s1 = pk - wh, pk + wh
        span = float(np.rad2deg(np.max(yaw[s0:s1]) - np.min(yaw[s0:s1])))
        ev0, ev1 = pk - int(round(0.25 * fps_native)), pk + int(round(0.45 * fps_native))
        if (
            span >= 75.0
            and float(np.percentile(th[s0:s1], 5)) >= 0.35
            and float(np.percentile(ph[s0:s1], 5)) >= 0.65
            and float(np.mean(spd[ev0:ev1])) >= 0.10
        ):
            pks.append(pk)
        ar[max(0, pk - int(round(6.0 * fps_native))) : min(len(ar), pk + int(round(6.0 * fps_native)))] = 0.0

    hw = int(round(0.25 * fps_native))
    reacq_len = int(round(0.20 * fps_native))
    out = []
    for bi, pk in enumerate(sorted(pks)):
        jb = jf[pk - wh : pk + wh]
        bio_ref = compute_biomechanics(jb, fps_native, floor_y_ref=None, compute_convex_mos=False)
        oj = LEFT_LEG_JOINTS if yr[pk] < 0 else RIGHT_LEG_JOINTS
        occ = np.arange(wh - hw, wh + hw)
        reacq = np.arange(wh + hw, wh + hw + reacq_len)
        seed = 40000 + w_idx * 50 + bi

        obs_std, conf_std = inject_limb_swap_and_lag(jb, occ, oj, np.random.default_rng(seed))
        obs_ovc, conf_ovc = inject_overconfident_limb_swap(jb, occ, oj, np.random.default_rng(seed), conf_val=0.95, hard_swap=False)
        obs_hovc, conf_hovc = inject_overconfident_limb_swap(jb, occ, oj, np.random.default_rng(seed + 85000), conf_val=0.95, hard_swap=True)
        obs_yh, _ = inject_pelvis_yaw_ar1_jitter(obs_std, std_deg=10.0, phi=0.92, rng=np.random.default_rng(seed + 90000), whole_body=False)
        obs_comb, _ = inject_pelvis_yaw_ar1_jitter(obs_ovc, std_deg=10.0, phi=0.92, rng=np.random.default_rng(seed + 90000), whole_body=False)

        r_ovc, _ = _run_four_methods(obs_ovc, conf_ovc, jb, bio_ref, occ, reacq, oj, fps_native, SIGMA_MEAS_CLEAN)
        r_hovc, _ = _run_four_methods(obs_hovc, conf_hovc, jb, bio_ref, occ, reacq, oj, fps_native, SIGMA_MEAS_CLEAN)
        r_yh, _ = _run_four_methods(obs_yh, conf_std, jb, bio_ref, occ, reacq, oj, fps_native, SIGMA_MEAS_CLEAN)
        r_comb, _ = _run_four_methods(obs_comb, conf_ovc, jb, bio_ref, occ, reacq, oj, fps_native, SIGMA_MEAS_CLEAN)

        im_cl = reconstruct_turn_aware_imm(jb, np.ones((len(jb), 22), dtype=np.float64), fps=fps_native, sigma_meas=SIGMA_MEAS_CLEAN)
        legs_all = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
        buf = max(int(0.25 * fps_native), 4)
        sl = slice(buf, len(jb) - buf)
        yaw_c = bio_ref["yaw"]
        cy, sy = np.cos(yaw_c), np.sin(yaw_c)
        pel_xz = jb[:, J_PELVIS, [0, 2]]
        lf_x = (jb[:, J_L_FOOT, 0] - pel_xz[:, 0]) * cy - (jb[:, J_L_FOOT, 2] - pel_xz[:, 1]) * sy
        rf_x = (jb[:, J_R_FOOT, 0] - pel_xz[:, 0]) * cy - (jb[:, J_R_FOOT, 2] - pel_xz[:, 1]) * sy
        cross_m = (lf_x < -0.015) | (rf_x > 0.015)
        narrow_m = (
            (np.linalg.norm(jb[:, J_L_FOOT] - jb[:, J_R_FOOT], axis=-1) < 0.14)
            | (np.linalg.norm(jb[:, J_L_ANKLE] - jb[:, J_R_ANKLE], axis=-1) < 0.14)
        )
        g_any = im_cl["gated_mask"][:, legs_all].any(axis=1)
        out.append({
            "subj_id": subj_id,
            "overconfident_swap_95": r_ovc,
            "hard_overconfident_swap_95": r_hovc,
            "pelvis_yaw_10deg": r_yh,
            "overconfident_plus_yaw10": r_comb,
            "clean_fp": {
                "n_frames": int(len(jb) - 2 * buf),
                "n_gated": int(g_any[sl].sum()),
                "n_cross": int(cross_m[sl].sum()),
                "n_gated_cross": int((g_any[sl] & cross_m[sl]).sum()),
                "n_narrow": int(narrow_m[sl].sum()),
                "n_gated_narrow": int((g_any[sl] & narrow_m[sl]).sum()),
            },
        })
    return out


def _plot_figure_c(abl_summary: dict, dur_summary: dict, order: list[str], fig_c: Path) -> None:
    """Render Figure C (Component Ablation & Duration Stress Sweep, 300 DPI)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    labels_short = [
        "Full 2-Mode Turn-IMM",
        "w/o Pelvis Turn Mode",
        "1-Mode Limb KF",
        "w/o Bone-Arc Coast",
        "w/o Re-Acq Ramp",
        "w/o Mahalanobis Gate",
        "w/o Tier-2 Anat. Gate",
        "w/o Anti-Swap Gate",
        "Gated+Damped World CV",
        "World CV-Kalman",
    ]
    maes = [abl_summary[k]["mos_ml_mae"] for k in order]
    colors = ["#2ca02c"] + ["#5c9ad2"] * 6 + ["#ff7f0e", "#e377c2", "#d62728"]
    y_pos = np.arange(len(labels_short))
    bars = ax1.barh(y_pos, maes, color=colors, alpha=0.88)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_short, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Turning Outer-Lateral $\mathrm{MoS}_{\mathrm{ML}}$ MAE (cm)")
    ax1.set_title("Strictly Causal Component Ablation (0.50 s Swap, N=593)")
    ax1.set_xlim(0, max(maes) + 1.0)
    ax1.grid(True, axis="x", alpha=0.25)
    for bar, val in zip(bars, maes):
        ax1.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f} cm", va="center", fontsize=8.1)

    durs = [0.25, 0.50, 0.75]
    d_keys = ["0.25s", "0.50s", "0.75s"]
    for m_lbl, m_key, color, marker, ls, y_off in (
        ("Offline Spline", "Spline", "#1f77b4", "s", "-.", 0.22),
        ("World CV-Kalman", "CV-Kalman", "#ff7f0e", "^", ":", -0.42),
        ("Gated+Damped World CV", "Gated-CV", "#9467bd", "d", "--", 0.22),
        ("Proposed Turn-IMM", "Turn-IMM", "#2ca02c", "o", "-", 0.22),
    ):
        ys = [dur_summary[dk][m_key]["mos_ml_mae"] for dk in d_keys]
        ax2.plot(durs, ys, color=color, marker=marker, ls=ls, lw=2.1, ms=6.5, label=m_lbl)
        for idx_x, (xv, yv) in enumerate(zip(durs, ys)):
            # Avoid visual overlap where curves cross near 0.50 s
            dy = y_off
            dx = 0.0
            if m_key == "CV-Kalman" and idx_x == 1:
                dy = 0.22
            elif m_key == "Gated-CV" and idx_x == 1:
                dy = 0.20
                dx = -0.025
            elif m_key == "Spline" and idx_x == 1:
                dy = -0.44
                dx = 0.020
            ax2.text(xv + dx, yv + dy, f"{yv:.2f}", ha="center", fontsize=8.0, color=color, fontweight="bold")

    ax2.set_title("Occlusion Duration Stress Sweep (N=593 Turns)")
    ax2.set_xlabel("Mid-Pivot Limb-Swap Occlusion Duration (s)")
    ax2.set_ylabel(r"Turning Outer-Lateral $\mathrm{MoS}_{\mathrm{ML}}$ MAE (cm)")
    ax2.set_xticks(durs)
    ax2.set_xticklabels(["0.25 s\n(25 frames)", "0.50 s\n(50 frames)", "0.75 s\n(75 frames)"])
    ax2.set_ylim(0, max(dur_summary[dk][m]["mos_ml_mae"] for dk in d_keys for m in ("Spline", "CV-Kalman", "Gated-CV", "Turn-IMM")) + 1.2)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.3)

    Path("outputs").mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(fig_c, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    import sys
    if "--replot-only" in sys.argv:
        data = json.loads(Path("outputs/ablation_sensitivity_summary.json").read_text())
        order = list(data["ablation"].keys())
        _plot_figure_c(data["ablation"], data["duration_sweep"], order, Path("outputs/study_ablation_and_duration.png"))
        print("Replotted Figure C -> outputs/study_ablation_and_duration.png")
        return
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

    n_workers = min(10, os.cpu_count() or 4)
    tasks_ordered = sorted(tasks, key=lambda x: -len(x[3]))
    print(f"Running Milestone 3.1 (v2.1) Strictly Causal Ablation & Realism Suite across {len(tasks)} walks ({n_workers} workers, LPT)...")

    recs = []
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_worker, tasks_ordered, chunksize=1):
            done += 1
            if res is not None:
                recs.append(res)
            if done % 50 == 0 or done == len(tasks):
                print(f"  Processed {done}/{len(tasks)} walks -> {len(recs)} valid turns ({time.time() - t0:.1f}s)", flush=True)

    recs.sort(key=lambda r: r["idx_seed"])

    clean_recs = [r for r in recs if not r["raw_glitch"]]
    rc_recs = [r for r in recs if r["raycast_10mm"] is not None]
    print(f"\nCompleted N={len(recs)} turns ({len(clean_recs)} glitch-free; {len(rc_recs)} natural camera ray-cast self-occlusions) in {time.time() - t0:.1f}s.\n")

    # TABLE 3: COMPONENT ABLATION
    order = [name for name, _ in ABLATION_CONFIGS] + ["Gated+Damped World CV", "World CV-Kalman (Baseline)"]
    abl_summary = {}
    print("=" * 116)
    print(f"TABLE 3 — STRICTLY CAUSAL COMPONENT ABLATION (100 Hz, 0.50 s Limb-Swap, Hof Outer-Lateral, N={len(recs)})")
    print("=" * 116)
    print(f"{'Architecture Variant':<32} | {'Occ MPJPE':>10} | {'Vel (Occ / Reacq)':>19} | {'Hof MoS MAE':>11} | {'ML Flip% (Occ / Reacq)':>23}")
    print("-" * 116)
    for name in order:
        vals = [r["ablation"][name] for r in recs]
        s = {k: float(np.nanmean([v[k] for v in vals])) for k in vals[0].keys()}
        abl_summary[name] = s
        print(
            f"{name:<32} | {s['occ_mpjpe']:7.1f} mm | "
            f"{s['vel_occ']:6.1f} / {s['vel_reacq']:6.1f} cm/s | "
            f"{s['mos_ml_mae']:8.2f} cm | {s['flip_occ']:7.2f}% / {s['flip_reacq']:7.2f}%"
        )
    print("=" * 116 + "\n")

    # TABLE 4: DURATION SWEEP
    dur_summary = {}
    print("=" * 106)
    print(f"TABLE 4 — OCCLUSION DURATION SWEEP (Limb-Swap/Lag, 100 Hz, N={len(recs)} Turns)")
    print("=" * 106)
    for d_key in ("0.25s", "0.50s", "0.75s"):
        dur_summary[d_key] = {}
        for m_name in ("Spline", "CV-Kalman", "Gated-CV", "Turn-IMM"):
            vals = [r["duration"][d_key][m_name] for r in recs]
            s = {k: float(np.nanmean([v[k] for v in vals])) for k in vals[0].keys()}
            dur_summary[d_key][m_name] = s
            print(
                f"{d_key:<7} | {m_name:<12} | {s['occ_mpjpe']:7.1f} mm | "
                f"{s['vel_occ']:6.1f} / {s['vel_reacq']:6.1f} cm/s | "
                f"{s['mos_ml_mae']:8.2f} cm | {s['flip_occ']:6.2f}% / {s['flip_reacq']:6.2f}%"
            )
        print("-" * 106)

    # TABLE 5A/B: GLITCH & ANTHROPOMETRY
    glitch_summary = {}
    for subset_name, subset in ((f"All Turns (N={len(recs)})", recs), (f"Glitch-Free (N={len(clean_recs)})", clean_recs)):
        glitch_summary[subset_name] = {
            "cv_mae": float(np.mean([r["ablation"]["World CV-Kalman (Baseline)"]["mos_ml_mae"] for r in subset])),
            "gcv_mae": float(np.mean([r["ablation"]["Gated+Damped World CV"]["mos_ml_mae"] for r in subset])),
            "imm_mae": float(np.mean([r["ablation"]["Full 2-Mode Turn-IMM"]["mos_ml_mae"] for r in subset])),
            "cv_vel_reacq": float(np.mean([r["ablation"]["World CV-Kalman (Baseline)"]["vel_reacq"] for r in subset])),
            "imm_vel_reacq": float(np.mean([r["ablation"]["Full 2-Mode Turn-IMM"]["vel_reacq"] for r in subset])),
        }

    anthro_summary = {}
    for a_tag in ("-10% (Short/Light)", "Nominal (de Leva)", "+10% (Tall/Heavy)"):
        anthro_summary[a_tag] = {
            "cv_mae": float(np.mean([r["anthro"][a_tag]["cv_mae"] for r in recs])),
            "imm_mae": float(np.mean([r["anthro"][a_tag]["imm_mae"] for r in recs])),
            "cv_flip": float(np.mean([r["anthro"][a_tag]["cv_flip"] for r in recs])),
            "imm_flip": float(np.mean([r["anthro"][a_tag]["imm_flip"] for r in recs])),
        }

    # TABLE 5C–J: REALISM & ADVERSARIAL STRESS AUDITS
    realism_summary = {}
    print("\n" + "=" * 108)
    print("TABLE 5C–J — REALISM & ADVERSARIAL STRESS AUDITS (Confidence-Free Gate + Pelvis-Yaw Stress Tests)")
    print("=" * 108)
    for title, rkey, subset in (
        ("Inner-Pivot Leg (0.50 s, 0 mm)", "inner_pivot", recs),
        ("15 mm AR(1) 22-Joint Noise + Swap", "noise_15mm_ar1", recs),
        (f"Camera Ray-Cast + 10 mm AR(1) (N={len(rc_recs)})", "raycast_10mm", rc_recs),
        ("Overconfident Smooth Limb-Swap (conf=0.95 flat)", "overconfident_swap_95", recs),
        ("Overconfident Hard Swap (conf=0.95 flat)", "hard_overconfident_swap_95", recs),
        ("Noisy Pelvis-Yaw 10 deg AR(1) + Std Swap", "pelvis_yaw_10deg", recs),
        ("Whole-Body Yaw 10 deg AR(1) + Std Swap", "whole_body_yaw_10deg", recs),
        ("Combined Overconfident (0.95) + 10 deg Pelvis-Yaw", "overconfident_plus_yaw10", recs),
    ):
        realism_summary[rkey] = {}
        print(f"--- {title} ---")
        for m_name in ("Spline", "CV-Kalman", "Gated-CV", "Turn-IMM"):
            vals = [r[rkey][m_name] for r in subset]
            s = {k: float(np.nanmean([v[k] for v in vals])) for k in vals[0].keys()}
            realism_summary[rkey][m_name] = s
            print(
                f"  {m_name:<12} | MPJPE {s['occ_mpjpe']:6.1f} mm | "
                f"Vel {s['vel_occ']:5.1f}/{s['vel_reacq']:5.1f} cm/s | "
                f"Hof MoS MAE {s['mos_ml_mae']:5.2f} cm | Flip {s['flip_occ']:5.2f}/{s['flip_reacq']:5.2f}%"
            )
    raw_yaw_deg = float(np.mean([r["raw_yaw_mae_deg"] for r in recs]))
    imm_yaw_deg = float(np.mean([r["imm_yaw_mae_deg"] for r in recs]))
    print(f"  [Pelvis-Yaw 10 deg AR(1) Heading MAE: Raw Hip Axis = {raw_yaw_deg:.2f} deg -> Turn-IMM Fused = {imm_yaw_deg:.2f} deg]")
    print("=" * 108)

    # TABLE 5K: THRESHOLD +/-20% SENSITIVITY SWEEP (KUL N=593)
    thresh_summary = {}
    print("\n--- Gate Threshold +/-20% Sensitivity Sweep (KUL-DT-T, N=593) ---")
    for t_name in ("Nominal", "Thresholds -20%", "Thresholds +20%"):
        vals = [r["thresh_sens"][t_name] for r in recs]
        s = {k: float(np.nanmean([v[k] for v in vals])) for k in vals[0].keys()}
        thresh_summary[t_name] = s
        print(f"  {t_name:<18} | MPJPE {s['occ_mpjpe']:5.1f} mm | Vel {s['vel_occ']:4.1f}/{s['vel_reacq']:4.1f} cm/s | MoS MAE {s['mos_ml_mae']:5.2f} cm | Flip {s['flip_occ']:4.2f}/{s['flip_reacq']:4.2f}%")

    # TABLE 5L: CLEAN-TURN ZERO-CORRUPTION FALSE-POSITIVE GATE AUDIT
    def _agg_fp(fp_list):
        nf = sum(x["n_frames"] for x in fp_list)
        ng = sum(x["n_gated"] for x in fp_list)
        nc = sum(x["n_cross"] for x in fp_list)
        ngc = sum(x["n_gated_cross"] for x in fp_list)
        nn = sum(x["n_narrow"] for x in fp_list)
        ngn = sum(x["n_gated_narrow"] for x in fp_list)
        return {
            "n_turns": len(fp_list),
            "n_frames": nf,
            "gated_pct": float(100.0 * ng / max(nf, 1)),
            "crossover_frames": nc,
            "crossover_gated_pct": float(100.0 * ngc / max(nc, 1)),
            "narrow_frames": nn,
            "narrow_gated_pct": float(100.0 * ngn / max(nn, 1)),
        }

    clean_fp_summary = {
        "kul_all_593": _agg_fp([r["clean_fp"] for r in recs]),
        "kul_glitch_free": _agg_fp([r["clean_fp"] for r in clean_recs]),
    }
    print("\n--- Clean-Turn Zero-Corruption Gate Audit (KUL-DT-T) ---")
    for k_fp, v_fp in clean_fp_summary.items():
        print(f"  {k_fp:<18}: overall={v_fp['gated_pct']:.2f}% | crossover={v_fp['crossover_gated_pct']:.2f}% ({v_fp['crossover_frames']} fr) | narrow={v_fp['narrow_gated_pct']:.2f}% ({v_fp['narrow_frames']} fr)")

    # PART N: REPRODUCIBLE E-LC 120 Hz ADVERSARIAL STRESS + CLEAN FP AUDIT (First Walk per Subject)
    elc_adv_summary = {}
    elc_path = Path("data/E-LC.pkl")
    if elc_path.exists():
        print("\nRunning Reproducible E-LC 120 Hz Adversarial Stress Audit (first unique walk per subject)...")
        with open(elc_path, "rb") as f:
            elc_raw = pickle.load(f)
        seen_h, elc_tasks, wi = set(), [], 0
        for sid in sorted(elc_raw.keys()):
            for wid in sorted(elc_raw[sid].keys()):
                it = elc_raw[sid][wid]
                p_arr, t_arr = np.asarray(it["pose"], dtype=np.float64), np.asarray(it["trans"], dtype=np.float64)
                h = hashlib.md5(p_arr[:500].astype(np.float32).tobytes() + t_arr[:500].astype(np.float32).tobytes()).hexdigest()
                if h in seen_h:
                    continue
                seen_h.add(h)
                elc_tasks.append((wi, sid, wid, p_arr, t_arr, float(it.get("fps", 120.0)), j_rest, parents))
                wi += 1
                break
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            elc_recs = [b for bl in pool.map(_elc_adv_worker, elc_tasks, chunksize=1) for b in bl]
        elc_adv_summary["n_bouts"] = len(elc_recs)
        elc_adv_summary["n_subjects"] = len({r["subj_id"] for r in elc_recs})
        for rkey in ("overconfident_swap_95", "hard_overconfident_swap_95", "pelvis_yaw_10deg", "overconfident_plus_yaw10"):
            elc_adv_summary[rkey] = {}
            print(f"--- E-LC 120 Hz ({len(elc_recs)} bouts, {elc_adv_summary['n_subjects']} subj): {rkey} ---")
            for m_name in ("Spline", "CV-Kalman", "Gated-CV", "Turn-IMM"):
                vals = [r[rkey][m_name] for r in elc_recs]
                s = {k: float(np.nanmean([v[k] for v in vals])) for k in vals[0].keys()}
                elc_adv_summary[rkey][m_name] = s
                print(f"  {m_name:<12} | MPJPE {s['occ_mpjpe']:6.1f} mm | Vel {s['vel_occ']:5.1f}/{s['vel_reacq']:5.1f} cm/s | MoS MAE {s['mos_ml_mae']:5.2f} cm | Flip {s['flip_occ']:5.2f}/{s['flip_reacq']:5.2f}%")
        clean_fp_summary["elc_first_walk"] = _agg_fp([r["clean_fp"] for r in elc_recs])
        v_efp = clean_fp_summary["elc_first_walk"]
        print(f"  E-LC Clean FP ({v_efp['n_turns']} bouts): overall={v_efp['gated_pct']:.3f}% | crossover={v_efp['crossover_gated_pct']:.2f}% | narrow={v_efp['narrow_gated_pct']:.2f}%")

    # FIGURE C: COMPONENT ABLATION & DURATION STRESS SWEEP (300 DPI)
    Path("outputs").mkdir(exist_ok=True)
    fig_c = Path("outputs/study_ablation_and_duration.png")
    _plot_figure_c(abl_summary, dur_summary, order, fig_c)

    def _sanitize_json(obj):
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            v = float(obj)
            return None if not np.isfinite(v) else v
        return obj

    json_out = Path("outputs/ablation_sensitivity_summary.json")
    with open(json_out, "w") as f:
        json.dump(
            _sanitize_json({
                "mos_ml_mode": "outer_lateral",
                "strictly_causal": True,
                "n_trials": len(recs),
                "n_glitch_free": len(clean_recs),
                "n_raycast_triggered": len(rc_recs),
                "mean_raycast_occ_s": float(np.mean([r["raycast_dur_s"] for r in rc_recs])),
                "ablation": abl_summary,
                "duration_sweep": dur_summary,
                "glitch_sensitivity": glitch_summary,
                "anthropometry_sensitivity": anthro_summary,
                "realism_audits": realism_summary,
                "threshold_sensitivity": thresh_summary,
                "clean_turn_false_positive_audit": clean_fp_summary,
                "elc_adversarial_audits": elc_adv_summary,
                "pelvis_yaw_10deg_yaw_mae_deg": {
                    "raw_hip": raw_yaw_deg,
                    "turn_imm": imm_yaw_deg,
                },
            }),
            f,
            indent=2,
            allow_nan=False,
        )

    print(f"\nSaved Figure C -> {fig_c}")
    print(f"Saved JSON     -> {json_out}")
    print(f"Total Runtime  -> {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
