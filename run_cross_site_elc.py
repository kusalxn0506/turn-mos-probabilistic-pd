# Milestone 3.2 (v2.1): Strictly Causal Cross-Site External Validation on Emory Levodopa Challenge (E-LC)
# Enforces:
#   - Exact/prefix deduplication across native gravity-aligned E-LC.pkl (160 unique walks, 59 subjects)
#   - Full 593-trial KUL-DT-T source conformal calibration (all 27 Belgian subjects, M=500)
#   - Upright ambulatory turning filter (span >= 75 deg, torso >= 0.35 m, pelvis >= 0.65 m, speed >= 0.10 m/s)
#   - Classical Hof (2005/2008) Outer-Lateral MoS_ML + 100% strictly causal online tracking
#   - Four methods (Offline Spline, World CV-Kalman, Gated+Damped World CV, Frozen Turn-IMM)
#   - Frozen Zero-Shot KUL->E-LC vs. In-Site 57-Subject LOSO with per-subject coverage tracking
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
from scipy.stats import mannwhitneyu, spearmanr

from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    J_HEAD,
    J_PELVIS,
    J_L_FOOT,
    J_R_FOOT,
    load_smpl_skeleton,
    smpl_forward_kinematics,
    compute_biomechanics,
    compute_pelvis_heading,
    lowpass_butterworth,
)
from src.imm_filter import (
    reconstruct_turn_aware_imm,
    reconstruct_world_cv_kalman_causal,
)
from src.mc_mos import (
    propagate_mc_mos,
    compute_empirical_crps,
    compute_roc_auc,
    compute_pr_auc,
    causal_disturbed_mask,
)
from src.corruption import (
    LEFT_LEG_JOINTS,
    RIGHT_LEG_JOINTS,
    inject_limb_swap_and_lag,
    reconstruct_spline,
)

warnings.filterwarnings("ignore")

SIGMA_MEAS_CLEAN = 0.0035
MC_SAMPLES = 500
SIGMA_FLOOR = 0.003
METHOD_ORDER = ("Spline", "CV-Kalman", "Gated-CV", "Turn-IMM")


# =====================================================================
# 1. FULL-COHORT SOURCE CALIBRATION WORKER (All 593 KUL-DT-T Turns)
# =====================================================================
def _kul_cal_worker(task: tuple) -> dict | None:
    """Computes M=500 strictly causal normalized nonconformity scores on KUL-DT-T (100 & 33.3 Hz)."""
    idx_seed, pose, trans, fps_native, j_rest, parents = task
    if len(pose) < int(2.2 * fps_native):
        return None

    joints_100 = smpl_forward_kinematics(pose, trans, j_rest, parents)
    bio_100 = compute_biomechanics(joints_100, fps_native, compute_convex_mos=False)
    if float(np.rad2deg(np.max(bio_100["yaw"]) - np.min(bio_100["yaw"]))) < 75.0:
        return None

    yaw_rate_100 = bio_100["yaw_rate"]
    half_win = int(0.25 * fps_native)
    margin = half_win + int(0.75 * fps_native)
    peak_t = int(np.argmax(np.abs(yaw_rate_100[margin:-margin])) + margin)
    occ_joints = LEFT_LEG_JOINTS if yaw_rate_100[peak_t] < 0 else RIGHT_LEG_JOINTS
    occ_100 = np.arange(peak_t - half_win, peak_t + half_win)
    reacq_100 = np.arange(peak_t + half_win, peak_t + half_win + int(0.20 * fps_native))

    obs_100, conf_100 = inject_limb_swap_and_lag(
        joints_100, occ_100, occ_joints, np.random.default_rng(1000 + idx_seed)
    )

    out = {}
    for rate_key, stride in (("high", 1), ("low", 3)):
        fps = fps_native / float(stride)
        j_ref = joints_100[::stride]
        j_obs = obs_100[::stride]
        c_obs = conf_100[::stride]
        b_ref = bio_100 if stride == 1 else compute_biomechanics(
            j_ref, fps, floor_y_ref=bio_100["floor_y"], compute_convex_mos=False
        )
        ml_ref = b_ref["mos_ml"]

        imm_out = reconstruct_turn_aware_imm(j_obs, c_obs, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
        mc_out = propagate_mc_mos(
            imm_out,
            n_samples=MC_SAMPLES,
            sigma_meas=SIGMA_MEAS_CLEAN,
            seed=5000 + idx_seed * 2 + (0 if stride == 1 else 1),
        )
        dm = causal_disturbed_mask(imm_out["gated_mask"], tail_frames=max(int(round(0.20 * fps)), 3))
        resid = np.abs(ml_ref - mc_out["median"])
        scale = np.maximum(mc_out["std"], SIGMA_FLOOR)
        s_norm = resid / scale

        occ_fr = np.unique(occ_100 // stride)
        reacq_fr = np.unique(reacq_100 // stride)
        reacq_fr = reacq_fr[(reacq_fr < len(j_ref)) & (~np.isin(reacq_fr, occ_fr))]
        ev_fr = np.concatenate([occ_fr, reacq_fr])

        vis_mask = np.ones(len(j_ref), dtype=bool)
        vis_mask[ev_fr] = False
        buf = max(int(0.25 * fps), 4)
        vis_mask[:buf] = False
        vis_mask[-buf:] = False
        vis_clean = np.where(vis_mask & (~dm))[0][:: (5 if stride == 1 else 2)]

        out[rate_key] = {
            "clean": s_norm[vis_clean].astype(np.float32),
            "dist": s_norm[dm].astype(np.float32) if np.any(dm) else np.array([], dtype=np.float32),
        }
    return out


# =====================================================================
# 2. UPRIGHT AMBULATORY E-LC TURNING EXTRACTION & CROSS-SITE WORKER
# =====================================================================
def _process_elc_walk(task: tuple) -> list[dict]:
    walk_idx, subj_id, walk_id, pose, trans, fps_native, label, med_state, j_rest, parents = task

    win_half = int(round(3.0 * fps_native))
    guard_edge = int(round(3.5 * fps_native))
    if len(pose) < 2 * guard_edge + 10:
        return []

    joints_full = smpl_forward_kinematics(pose, trans, j_rest, parents)
    if not bool(np.mean(joints_full[:, J_HEAD, 1]) > np.mean(joints_full[:, J_L_FOOT, 1])):
        return []

    min_toe_y = np.minimum(joints_full[:, J_L_FOOT, 1], joints_full[:, J_R_FOOT, 1])
    walk_floor_y = float(np.percentile(min_toe_y, 5))

    torso_h_full = joints_full[:, J_HEAD, 1] - joints_full[:, J_PELVIS, 1]
    pelvis_h_full = joints_full[:, J_PELVIS, 1] - walk_floor_y
    com_full = lowpass_butterworth(np.einsum("j,tjk->tk", DE_LEVA_JOINT_WEIGHTS, joints_full), fps_native, 6.0)
    speed_full = np.linalg.norm(np.gradient(com_full[:, [0, 2]], 1.0 / fps_native, axis=0), axis=-1)

    yaw_full, _ = compute_pelvis_heading(joints_full)
    yaw_smooth = lowpass_butterworth(yaw_full, fps_native, 2.5)
    yaw_rate_full = np.gradient(yaw_smooth, 1.0 / fps_native)
    abs_rate = np.abs(yaw_rate_full).copy()

    abs_rate[:guard_edge] = 0.0
    abs_rate[-guard_edge:] = 0.0

    suppress_rad = int(round(6.0 * fps_native))
    min_peak_rate = float(np.deg2rad(35.0))
    half_occ = int(round(0.25 * fps_native))
    reacq_len = int(round(0.20 * fps_native))
    selected_peaks = []

    while True:
        pk = int(np.argmax(abs_rate))
        if abs_rate[pk] < min_peak_rate:
            break

        s0, s1 = pk - win_half, pk + win_half
        seg_yaw = yaw_full[s0:s1]
        span_deg = float(np.rad2deg(np.max(seg_yaw) - np.min(seg_yaw)))

        ev0, ev1 = pk - half_occ, pk + half_occ + reacq_len
        min_torso_h = float(np.percentile(torso_h_full[s0:s1], 5))
        min_pelvis_h = float(np.percentile(pelvis_h_full[s0:s1], 5))
        mean_eval_spd = float(np.mean(speed_full[ev0:ev1]))

        if span_deg >= 75.0 and min_torso_h >= 0.35 and min_pelvis_h >= 0.65 and mean_eval_spd >= 0.10:
            selected_peaks.append((pk, span_deg))

        lo_sup = max(0, pk - suppress_rad)
        hi_sup = min(len(abs_rate), pk + suppress_rad)
        abs_rate[lo_sup:hi_sup] = 0.0

    selected_peaks.sort(key=lambda x: x[0])

    bout_records = []
    for bout_i, (pk_full, span_deg) in enumerate(selected_peaks):
        s0, s1 = pk_full - win_half, pk_full + win_half
        j_120 = joints_full[s0:s1]
        # Use local bout physical floor height (prevents 60s TUG lab-floor drift from sinking GT floor by 5-8 cm)
        bio_120 = compute_biomechanics(j_120, fps_native, floor_y_ref=None, compute_convex_mos=False)
        bout_floor_y = bio_120["floor_y"]
        raw_glitch = bool(np.max(np.abs(np.diff(bio_120["yaw"]))) > 0.35)

        pk_local = win_half
        occ_joints = LEFT_LEG_JOINTS if yaw_rate_full[pk_full] < 0 else RIGHT_LEG_JOINTS
        occ_120 = np.arange(pk_local - half_occ, pk_local + half_occ)
        reacq_120 = np.arange(pk_local + half_occ, pk_local + half_occ + reacq_len)

        bout_seed = 40000 + walk_idx * 50 + bout_i
        obs_120, conf_120 = inject_limb_swap_and_lag(
            j_120, occ_120, occ_joints, np.random.default_rng(bout_seed)
        )

        rec = {
            "subj_id": subj_id,
            "walk_id": f"{walk_id}_turn{bout_i + 1}",
            "label": label,
            "medication": med_state,
            "yaw_span_deg": span_deg,
            "raw_glitch": raw_glitch,
        }

        for tag, stride in (("120hz", 1), ("30hz", 4)):
            fps = fps_native / float(stride)
            j_ref = j_120[::stride]
            j_obs = obs_120[::stride]
            c_obs = conf_120[::stride]
            valid_swap = c_obs >= 0.35

            b_ref = bio_120 if stride == 1 else compute_biomechanics(
                j_ref, fps, floor_y_ref=bout_floor_y, compute_convex_mos=False
            )
            ml_ref = b_ref["mos_ml"]

            occ_fr = np.unique(occ_120 // stride)
            reacq_fr = np.unique(reacq_120 // stride)
            reacq_fr = reacq_fr[(reacq_fr < len(j_ref)) & (~np.isin(reacq_fr, occ_fr))]
            eval_fr = np.concatenate([occ_fr, reacq_fr])

            vis_mask = np.ones(len(j_ref), dtype=bool)
            vis_mask[eval_fr] = False
            buf = max(int(round(0.40 * fps)), 6)
            vis_mask[:buf] = False
            vis_mask[-buf:] = False
            vis_sub = np.where(vis_mask)[0][:: (2 if stride == 1 else 1)]
            whole_fr = np.arange(buf, len(j_ref) - buf)
            pk_r = int(round(pk_local / stride))
            half_3s = max(int(round(1.5 * fps)), 1)
            turn3s_fr = np.arange(max(buf, pk_r - half_3s), min(len(j_ref) - buf, pk_r + half_3s))

            # 1. Offline Spline
            sp_pos, sp_vel = reconstruct_spline(j_obs, valid_swap, occ_joints, fps)
            sp_bio = compute_biomechanics(
                sp_pos, fps, joints_vel=sp_vel,
                floor_y_ref=bout_floor_y, l_pend_ref=b_ref["l_pend"],
                compute_convex_mos=False,
            )

            # 2. Strictly Causal World CV-Kalman
            cv_out = reconstruct_world_cv_kalman_causal(
                j_obs, c_obs, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN,
                use_tier2_gate=False, coast_tau=None,
            )
            cv_bio = compute_biomechanics(
                cv_out["rec_pos"], fps, joints_vel=cv_out["rec_vel"],
                floor_y_ref=cv_out["floor_y_causal"], l_pend_ref=cv_out["l_pend_causal"],
                compute_convex_mos=False,
            )

            # 3. Strictly Causal Gated + Damped World CV-Kalman
            gcv_out = reconstruct_world_cv_kalman_causal(
                j_obs, c_obs, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN,
                use_tier2_gate=True, coast_tau=0.14,
            )
            gcv_bio = compute_biomechanics(
                gcv_out["rec_pos"], fps, joints_vel=gcv_out["rec_vel"],
                floor_y_ref=gcv_out["floor_y_causal"], l_pend_ref=gcv_out["l_pend_causal"],
                compute_convex_mos=False,
            )

            # 4. Frozen Strictly Causal Turn-IMM + M=500 Monte Carlo Soft-BoS
            imm_out = reconstruct_turn_aware_imm(j_obs, c_obs, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
            imm_bio = compute_biomechanics(
                imm_out["rec_pos"], fps, joints_vel=imm_out["rec_vel"],
                floor_y_ref=imm_out["floor_y_causal"], l_pend_ref=imm_out["l_pend_causal"],
                heading_xz_ref=imm_out["pelvis"]["heading_xz"],
                compute_convex_mos=False,
            )

            mc_out = propagate_mc_mos(
                imm_out,
                n_samples=MC_SAMPLES,
                sigma_meas=SIGMA_MEAS_CLEAN,
                seed=100000 + bout_seed * 2 + (0 if stride == 1 else 1),
            )
            dist_mask = causal_disturbed_mask(
                imm_out["gated_mask"], tail_frames=max(int(round(0.20 * fps)), 3)
            )

            def _det(rp, rb):
                rml = rb["mos_ml"]
                err_3d = np.linalg.norm(rp[occ_fr] - j_ref[occ_fr], axis=-1) * 1000.0
                v_sq = np.sum((rb["com_vel"][:, [0, 2]] - b_ref["com_vel"][:, [0, 2]]) ** 2, axis=-1)
                fl = (rml < 0.0) != (ml_ref < 0.0)
                return {
                    "occ_mpjpe": float(np.mean(err_3d[:, occ_joints])),
                    "vel_occ": float(np.sqrt(np.mean(v_sq[occ_fr])) * 100.0),
                    "vel_reacq": float(np.sqrt(np.mean(v_sq[reacq_fr])) * 100.0),
                    "mos_ml_mae": float(np.mean(np.abs(rml[eval_fr] - ml_ref[eval_fr])) * 100.0),
                    "flip_occ": float(np.mean(fl[occ_fr]) * 100.0),
                    "flip_reacq": float(np.mean(fl[reacq_fr]) * 100.0),
                    "min_mos_ml_cm": float(np.percentile(rml[eval_fr], 5) * 100.0),
                    "min_mos_ml_turn3s_cm": float(np.percentile(rml[turn3s_fr], 5) * 100.0),
                    "min_mos_ml_whole_cm": float(np.percentile(rml[whole_fr], 5) * 100.0),
                }

            rec[tag] = {
                "det": {
                    "Spline": _det(sp_pos, sp_bio),
                    "CV-Kalman": _det(cv_out["rec_pos"], cv_bio),
                    "Gated-CV": _det(gcv_out["rec_pos"], gcv_bio),
                    "Turn-IMM": _det(imm_out["rec_pos"], imm_bio),
                },
                "gt_min_mos_ml_cm": float(np.percentile(ml_ref[eval_fr], 5) * 100.0),
                "gt_min_mos_ml_turn3s_cm": float(np.percentile(ml_ref[turn3s_fr], 5) * 100.0),
                "gt_min_mos_ml_whole_cm": float(np.percentile(ml_ref[whole_fr], 5) * 100.0),
                "mos_ref": ml_ref.astype(np.float32),
                "mc_med": mc_out["median"].astype(np.float32),
                "mc_std": mc_out["std"].astype(np.float32),
                "mc_q05": mc_out["q05"].astype(np.float32),
                "mc_q95": mc_out["q95"].astype(np.float32),
                "mc_q025": mc_out["q025"].astype(np.float32),
                "mc_q975": mc_out["q975"].astype(np.float32),
                "mc_p_u": mc_out["p_unstable"].astype(np.float32),
                "cv_mos_ml": cv_bio["mos_ml"].astype(np.float32),
                "dist_mask": dist_mask,
                "occ_fr": occ_fr.astype(np.int32),
                "eval_fr": eval_fr.astype(np.int32),
                "vis_sub": vis_sub.astype(np.int32),
                "samples_eval": mc_out["samples"][eval_fr].astype(np.float32),
                "samples_vis": mc_out["samples"][vis_sub].astype(np.float32),
            }

        bout_records.append(rec)

    return bout_records


# =====================================================================
# 3. ZERO-SHOT CROSS-SITE TRANSFER & IN-SITE LOSO CALIBRATION
# =====================================================================
def _conf_q(arr: np.ndarray, alpha: float) -> float:
    n = len(arr)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(arr, level))


def _cluster_weighted_q(subj_arrays: list[np.ndarray], alpha: float) -> float:
    """Equal-subject-weight cluster conformal quantile across S held-in subjects."""
    valid = [a for a in subj_arrays if len(a) > 0]
    n_s = len(valid)
    vals = np.concatenate(valid)
    wts = np.concatenate([np.full(len(a), 1.0 / (n_s * len(a)), dtype=np.float64) for a in valid])
    order = np.argsort(vals)
    vals_s = vals[order]
    cdf = np.cumsum(wts[order])
    level = 1.0 - alpha
    idx = int(np.searchsorted(cdf, level, side="left"))
    return float(vals_s[min(idx, len(vals_s) - 1)])


def evaluate_elc_calibration(records: list[dict], tag: str, zeroshot_mults: tuple[float, float, float, float]) -> dict:
    subjects = sorted({r["subj_id"] for r in records})
    subj_c = {s: [] for s in subjects}
    subj_d = {s: [] for s in subjects}

    for r in records:
        d = r[tag]
        s_id = r["subj_id"]
        resid = np.abs(d["mos_ref"].astype(np.float64) - d["mc_med"].astype(np.float64))
        scale = np.maximum(d["mc_std"].astype(np.float64), SIGMA_FLOOR)
        s_norm = resid / scale
        dm = d["dist_mask"]
        vis_clean = d["vis_sub"][~dm[d["vis_sub"]]]
        if len(vis_clean) > 0:
            subj_c[s_id].append(s_norm[vis_clean])
        if np.any(dm):
            subj_d[s_id].append(s_norm[dm])

    subj_c_cat = {s: (np.concatenate(v) if v else np.array([], dtype=np.float64)) for s, v in subj_c.items()}
    subj_d_cat = {s: (np.concatenate(v) if v else np.array([], dtype=np.float64)) for s, v in subj_d.items()}

    loso_mults = {}
    loso_cw_mults = {}
    for s_hold in subjects:
        sc_c_list = [v for s, v in subj_c_cat.items() if s != s_hold and len(v) > 0]
        sc_d_list = [v for s, v in subj_d_cat.items() if s != s_hold and len(v) > 0]
        sc_c = np.concatenate(sc_c_list)
        sc_d = np.concatenate(sc_d_list)
        loso_mults[s_hold] = (_conf_q(sc_c, 0.10), _conf_q(sc_c, 0.05), _conf_q(sc_d, 0.10), _conf_q(sc_d, 0.05))
        loso_cw_mults[s_hold] = (
            _cluster_weighted_q(sc_c_list, 0.10), _cluster_weighted_q(sc_c_list, 0.05),
            _cluster_weighted_q(sc_d_list, 0.10), _cluster_weighted_q(sc_d_list, 0.05),
        )

    agg = {
        reg: {
            k: []
            for k in (
                "y", "med", "cv", "subj", "label", "med_state",
                "lo90_raw", "hi90_raw", "lo95_raw", "hi95_raw", "p_u_raw", "crps_raw",
                "lo90_zs", "hi90_zs", "lo95_zs", "hi95_zs", "p_u_zs", "crps_zs",
                "lo90_loso", "hi90_loso", "lo95_loso", "hi95_loso", "p_u_loso", "crps_loso",
                "lo90_cw", "hi90_cw", "lo95_cw", "hi95_cw", "p_u_cw", "crps_cw",
            )
        }
        for reg in ("vis", "eval", "occ")
    }

    for r in records:
        d = r[tag]
        m_zs = zeroshot_mults
        m_lo = loso_mults[r["subj_id"]]
        m_cw = loso_cw_mults[r["subj_id"]]

        for reg, idx_key, samp_key in (("vis", "vis_sub", "samples_vis"), ("eval", "eval_fr", "samples_eval")):
            idx = d[idx_key]
            y = d["mos_ref"][idx].astype(np.float64)
            med = d["mc_med"][idx].astype(np.float64)
            std = np.maximum(d["mc_std"][idx].astype(np.float64), SIGMA_FLOOR)
            cv = d["cv_mos_ml"][idx].astype(np.float64)
            dm = d["dist_mask"][idx]
            samps = d[samp_key].astype(np.float64)

            def _apply(mults):
                q90_c, q95_c, q90_d, q95_d = mults
                k90 = np.where(dm, q90_d, q90_c)
                k95 = np.where(dm, q95_d, q95_c)
                sp_m = k90 / 1.64485
                s_cal = med[:, None] + sp_m[:, None] * (samps - med[:, None])
                return (
                    med - k90 * std, med + k90 * std,
                    med - k95 * std, med + k95 * std,
                    np.mean(s_cal < 0.0, axis=1),
                    compute_empirical_crps(s_cal, y),
                )

            zs_vals = _apply(m_zs)
            lo_vals = _apply(m_lo)
            cw_vals = _apply(m_cw)

            entry = {
                "y": y, "med": med, "cv": cv,
                "subj": np.full(len(y), r["subj_id"], dtype=object),
                "label": np.full(len(y), r["label"], dtype=object),
                "med_state": np.full(len(y), r["medication"], dtype=object),
                "lo90_raw": d["mc_q05"][idx].astype(np.float64),
                "hi90_raw": d["mc_q95"][idx].astype(np.float64),
                "lo95_raw": d["mc_q025"][idx].astype(np.float64),
                "hi95_raw": d["mc_q975"][idx].astype(np.float64),
                "p_u_raw": d["mc_p_u"][idx].astype(np.float64),
                "crps_raw": compute_empirical_crps(samps, y),
                "lo90_zs": zs_vals[0], "hi90_zs": zs_vals[1],
                "lo95_zs": zs_vals[2], "hi95_zs": zs_vals[3],
                "p_u_zs": zs_vals[4], "crps_zs": zs_vals[5],
                "lo90_loso": lo_vals[0], "hi90_loso": lo_vals[1],
                "lo95_loso": lo_vals[2], "hi95_loso": lo_vals[3],
                "p_u_loso": lo_vals[4], "crps_loso": lo_vals[5],
                "lo90_cw": cw_vals[0], "hi90_cw": cw_vals[1],
                "lo95_cw": cw_vals[2], "hi95_cw": cw_vals[3],
                "p_u_cw": cw_vals[4], "crps_cw": cw_vals[5],
            }
            for k, v in entry.items():
                agg[reg][k].append(v)

            if reg == "eval":
                n_occ = len(d["occ_fr"])
                for k, v in entry.items():
                    agg["occ"][k].append(v[:n_occ])

    return {reg: {k: np.concatenate(v) for k, v in data.items()} for reg, data in agg.items()}


def summarize_mode(data: dict, mode_suf: str, mask: np.ndarray | None = None) -> dict:
    if mask is None:
        mask = np.ones(len(data["y"]), dtype=bool)
    y = data["y"][mask]
    med = data["med"][mask]
    cv = data["cv"][mask]
    subjs = data["subj"][mask]
    lo90, hi90 = data[f"lo90_{mode_suf}"][mask], data[f"hi90_{mode_suf}"][mask]
    lo95, hi95 = data[f"lo95_{mode_suf}"][mask], data[f"hi95_{mode_suf}"][mask]
    p_u = data[f"p_u_{mode_suf}"][mask]
    crps = data[f"crps_{mode_suf}"][mask]

    y_u = (y < 0.0).astype(np.float64)
    imm_flip = (med < 0.0) != (y < 0.0)
    cv_flip = (cv < 0.0) != (y < 0.0)
    u_sc = 1.0 - np.abs(2.0 * p_u - 1.0)

    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b in range(10):
        in_b = (p_u >= bins[b]) & (p_u <= bins[b + 1] if b == 9 else p_u < bins[b + 1])
        if np.any(in_b):
            ece += (np.sum(in_b) / len(p_u)) * abs(float(np.mean(y_u[in_b])) - float(np.mean(p_u[in_b])))

    in90 = (y >= lo90) & (y <= hi90)
    subj_covs = [float(np.mean(in90[subjs == s]) * 100.0) for s in sorted(set(subjs))]

    flagged = (lo90 < 0.0) & (hi90 > 0.0)
    acc = ~flagged
    safe_flip = float(np.mean(imm_flip[acc]) * 100.0) if np.any(acc) else 0.0

    raw_flip_rate = float(np.mean(imm_flip))
    flip_auprc = float(compute_pr_auc(imm_flip, u_sc))
    flip_auprc_lift = float(flip_auprc / raw_flip_rate) if (raw_flip_rate > 0.0 and not np.isnan(flip_auprc)) else None
    p_bar = float(np.mean(y_u))
    brier_mc = float(np.mean((p_u - y_u) ** 2))
    brier_clim = float(p_bar * (1.0 - p_bar))
    bss = float(1.0 - brier_mc / brier_clim) if brier_clim > 1e-12 else None
    unstable_auprc = float(compute_pr_auc(y_u > 0.5, p_u))

    return {
        "n_frames": int(len(y)),
        "neg_base_rate": float(p_bar * 100.0),
        "picp90": float(np.mean(in90) * 100.0),
        "picp95": float(np.mean((y >= lo95) & (y <= hi95)) * 100.0),
        "subj_picp90_mean": float(np.mean(subj_covs)),
        "subj_picp90_std": float(np.std(subj_covs)),
        "subj_picp90_iqr": [float(np.percentile(subj_covs, 25)), float(np.percentile(subj_covs, 75))],
        "mpiw90": float(np.mean(hi90 - lo90) * 100.0),
        "mpiw95": float(np.mean(hi95 - lo95) * 100.0),
        "crps_cm": float(np.mean(crps) * 100.0),
        "brier_cv": float(np.mean(cv_flip)),
        "brier_mc": brier_mc,
        "brier_clim": brier_clim,
        "brier_skill_score": bss,
        "ece": float(ece),
        "unstable_auprc": None if np.isnan(unstable_auprc) else unstable_auprc,
        "flip_auroc": float(compute_roc_auc(imm_flip, u_sc)),
        "flip_auprc": None if np.isnan(flip_auprc) else flip_auprc,
        "flip_auprc_lift": flip_auprc_lift,
        "raw_flip": float(raw_flip_rate * 100.0),
        "safe_flip": safe_flip,
        "flag_rate": float(np.mean(flagged) * 100.0),
    }


def evaluate_elc_clinical(records: list[dict], tag: str) -> dict:
    by_subj = {}
    gt_b, med_b = [], []
    m_b = {m: [] for m in METHOD_ORDER}

    for r in records:
        d = r[tag]
        s_id = r["subj_id"]
        g_v = d["gt_min_mos_ml_cm"]
        gt_b.append(g_v)
        med_b.append(r["medication"])
        by_subj.setdefault(s_id, {"gt": [], **{m: [] for m in METHOD_ORDER}})
        by_subj[s_id]["gt"].append(g_v)
        for m in METHOD_ORDER:
            v = d["det"][m]["min_mos_ml_cm"]
            m_b[m].append(v)
            by_subj[s_id][m].append(v)

    s_gt = np.array([np.mean(v["gt"]) for v in by_subj.values()])
    gt_arr = np.array(gt_b)
    med_arr = np.array(med_b, dtype=object)

    res = {"n_subjects": len(by_subj), "subject_retention": {}}
    for m in METHOD_ORDER:
        s_m = np.array([np.mean(v[m]) for v in by_subj.values()])
        res["subject_retention"][m] = {
            "subj_spearman": float(spearmanr(s_gt, s_m).statistic),
            "bout_spearman": float(spearmanr(gt_arr, m_b[m]).statistic),
            "subj_mae_cm": float(np.mean(np.abs(s_m - s_gt))),
        }

    on_mask = np.array([str(m).upper() == "ON" for m in med_arr], dtype=bool)
    off_mask = np.array([str(m).upper() == "OFF" for m in med_arr], dtype=bool)
    if np.sum(on_mask) >= 10 and np.sum(off_mask) >= 10:
        med_audit = {}
        for name, arr in (("Ground-Truth", gt_arr), *[(m, np.array(m_b[m])) for m in METHOD_ORDER]):
            v_on, v_off = arr[on_mask], arr[off_mask]
            pooled = np.sqrt(0.5 * (np.var(v_on, ddof=1) + np.var(v_off, ddof=1)))
            d_eff = float((np.mean(v_off) - np.mean(v_on)) / max(pooled, 1e-8))
            _, p_val = mannwhitneyu(v_off, v_on, alternative="two-sided")
            med_audit[name] = {
                "off_mean": float(np.mean(v_off)),
                "on_mean": float(np.mean(v_on)),
                "cohens_d_off_minus_on": d_eff,
                "mwu_p": float(p_val),
            }
        res["medication_audit"] = med_audit
    return res


def main():
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 8)
    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")

    print(f"[Step 1/2] Strictly Causal KUL-DT-T Source Conformal Calibration (M={MC_SAMPLES}, {n_workers} workers)...")
    with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
        kul_data = pickle.load(f)

    kul_tasks = []
    seed_i = 0
    for s_id in sorted(kul_data.keys()):
        for w_id in sorted(kul_data[s_id].keys()):
            item = kul_data[s_id][w_id]
            kul_tasks.append((
                seed_i, np.asarray(item["pose"]), np.asarray(item["trans"]),
                float(item.get("fps", 100.0)), j_rest, parents,
            ))
            seed_i += 1

    kul_scores = {"high": {"clean": [], "dist": []}, "low": {"clean": [], "dist": []}}
    kul_done, kul_valid = 0, 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_kul_cal_worker, kul_tasks, chunksize=6):
            kul_done += 1
            if res is not None:
                kul_valid += 1
                for rk in ("high", "low"):
                    if len(res[rk]["clean"]) > 0:
                        kul_scores[rk]["clean"].append(res[rk]["clean"])
                    if len(res[rk]["dist"]) > 0:
                        kul_scores[rk]["dist"].append(res[rk]["dist"])
            if kul_done % 200 == 0 or kul_done == len(kul_tasks):
                print(f"  KUL-DT-T {kul_done}/{len(kul_tasks)} walks -> {kul_valid} turns calibrated ({time.time() - t0:.1f}s)", flush=True)

    zeroshot_mults = {}
    for rk, label_r in (("high", "KUL 100Hz -> E-LC 120Hz"), ("low", "KUL 33.3Hz -> E-LC 30.0Hz")):
        sc_c = np.concatenate(kul_scores[rk]["clean"])
        sc_d = np.concatenate(kul_scores[rk]["dist"])
        zeroshot_mults[rk] = (_conf_q(sc_c, 0.10), _conf_q(sc_c, 0.05), _conf_q(sc_d, 0.10), _conf_q(sc_d, 0.05))
        print(
            f"  Frozen {label_r} (N={kul_valid}): clean(90/95)=({zeroshot_mults[rk][0]:.3f}, {zeroshot_mults[rk][1]:.3f}) | "
            f"disturbed(90/95)=({zeroshot_mults[rk][2]:.3f}, {zeroshot_mults[rk][3]:.3f})"
        )
    print(f"  Source calibration complete in {time.time() - t0:.1f}s.\n")

    print(f"[Step 2/2] Strictly Causal Cross-Site Validation on Deduplicated E-LC (M={MC_SAMPLES}, {n_workers} workers)...")
    with open("data/E-LC.pkl", "rb") as f:
        elc_data = pickle.load(f)

    elc_tasks, seen_hashes, dup_skipped, w_idx = [], set(), 0, 0
    for s_id in sorted(elc_data.keys()):
        for w_id in sorted(elc_data[s_id].keys()):
            item = elc_data[s_id][w_id]
            p_arr = np.asarray(item["pose"])
            t_arr = np.asarray(item["trans"])
            h = hashlib.md5(p_arr[:500].astype(np.float32).tobytes() + t_arr[:500].astype(np.float32).tobytes()).hexdigest()
            if h in seen_hashes:
                dup_skipped += 1
                continue
            seen_hashes.add(h)
            elc_tasks.append((
                w_idx, s_id, w_id, p_arr, t_arr, float(item.get("fps", 120.0)),
                str(item.get("other", "unknown")), str(item.get("medication", "unknown")),
                j_rest, parents,
            ))
            w_idx += 1

    print(f"  Deduplicated E-LC walks: {len(elc_tasks)} unique walks ({dup_skipped} duplicates excluded).")
    records, done_w, t_elc = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for bout_list in pool.map(_process_elc_walk, elc_tasks, chunksize=2):
            done_w += 1
            records.extend(bout_list)
            if done_w % 25 == 0 or done_w == len(elc_tasks):
                print(f"  E-LC {done_w}/{len(elc_tasks)} walks -> {len(records)} upright turns ({time.time() - t_elc:.1f}s)", flush=True)

    n_subjs = len({r["subj_id"] for r in records})
    n_glitch = sum(1 for r in records if r["raw_glitch"])
    pheno_counts = {lbl: sum(1 for r in records if r["label"] == lbl) for lbl in sorted({r["label"] for r in records})}
    med_counts = {m: sum(1 for r in records if r["medication"] == m) for m in sorted({r["medication"] for r in records})}
    print(f"\nE-LC Cohort: {len(records)} disjoint turns across {n_subjs} Emory subjects ({n_glitch} yaw-glitches).\n")

    export = {
        "mos_ml_mode": "outer_lateral",
        "strictly_causal": True,
        "source_kul_turns": kul_valid,
        "mc_samples": MC_SAMPLES,
        "unique_elc_walks": len(elc_tasks),
        "duplicates_excluded": dup_skipped,
        "n_bouts": len(records),
        "n_subjects": n_subjs,
        "n_raw_glitches": n_glitch,
        "phenotypes": pheno_counts,
        "medication": med_counts,
        "zeroshot_mults": {k: list(v) for k, v in zeroshot_mults.items()},
    }

    det_by_rate, agg_by_rate = {}, {}
    for tag, rk, rate_str in (("120hz", "high", "Native 120 Hz"), ("30hz", "low", "Exact Clinical 30.0 Hz")):
        det_sum = {}
        print("=" * 116)
        print(f"CROSS-SITE TABLE A — E-LC STRICTLY CAUSAL RECONSTRUCTION ({rate_str}, N={len(records)} Turns, {n_subjs} Subjects)")
        print("=" * 116)
        for m_name in METHOD_ORDER:
            vals = [r[tag]["det"][m_name] for r in records]
            d_m = {k: float(np.mean([v[k] for v in vals])) for k in ("occ_mpjpe", "vel_occ", "vel_reacq", "mos_ml_mae", "flip_occ", "flip_reacq")}
            det_sum[m_name] = d_m
            print(
                f"{m_name:<16} | {d_m['occ_mpjpe']:7.1f} mm | "
                f"{d_m['vel_occ']:6.1f} / {d_m['vel_reacq']:6.1f} cm/s | "
                f"{d_m['mos_ml_mae']:8.2f} cm | {d_m['flip_occ']:7.2f}% / {d_m['flip_reacq']:7.2f}%"
            )
        print("=" * 116 + "\n")
        det_by_rate[tag] = det_sum

        agg = evaluate_elc_calibration(records, tag, zeroshot_mults[rk])
        agg_by_rate[tag] = agg

        prob_sum = {}
        print("=" * 138)
        print(f"CROSS-SITE TABLE B — ZERO-SHOT (KUL->E-LC) vs. IN-SITE {n_subjs}-SUBJECT LOSO ({rate_str}, N={len(records)} Turns)")
        print("=" * 138)
        for row_lbl, reg_k, m_suf in (
            ("Raw Turn-IMM MC (Visible)", "vis", "raw"),
            ("Raw Turn-IMM MC (Occ+Reacq)", "eval", "raw"),
            ("Zero-Shot KUL->E-LC (Visible)", "vis", "zs"),
            ("Zero-Shot KUL->E-LC (Occ+Reacq)", "eval", "zs"),
            ("Zero-Shot KUL->E-LC (Occ Only)", "occ", "zs"),
            ("In-Site E-LC LOSO (Visible)", "vis", "loso"),
            ("In-Site E-LC LOSO (Occ+Reacq)", "eval", "loso"),
            ("In-Site E-LC LOSO (Occ Only)", "occ", "loso"),
            ("In-Site Cluster-Weighted LOSO (Visible)", "vis", "cw"),
            ("In-Site Cluster-Weighted LOSO (Occ+Reacq)", "eval", "cw"),
        ):
            s = summarize_mode(agg[reg_k], m_suf)
            prob_sum[row_lbl] = s
            bss_str = f"{s['brier_skill_score']:+.2f}" if s["brier_skill_score"] is not None else " n/a"
            print(
                f"{row_lbl:<41} | {s['picp90']:5.1f}/{s['picp95']:5.1f}% | "
                f"S90={s['subj_picp90_mean']:4.1f}({s['subj_picp90_std']:4.1f}) | "
                f"{s['mpiw90']:4.1f}/{s['mpiw95']:4.1f}cm | CRPS={s['crps_cm']:4.2f} | "
                f"Br {s['brier_cv']:.4f}->{s['brier_mc']:.4f} | ECE={s['ece']:.3f} (neg={s['neg_base_rate']:4.2f}%, BSS={bss_str}) | "
                f"ROC/PR={s['flip_auroc']:.3f}/{(s['flip_auprc'] or 0.0):.3f} | {s['raw_flip']:4.2f}%->{s['safe_flip']:4.2f}% ({s['flag_rate']:4.1f}%)"
            )

        for ph in sorted(pheno_counts.keys()):
            mask_ph = agg["eval"]["label"] == ph
            if np.sum(mask_ph) >= 30:
                prob_sum[f"Zero-Shot Phenotype: {ph}"] = summarize_mode(agg["eval"], "zs", mask=mask_ph)
        for ms in sorted(med_counts.keys()):
            mask_ms = agg["eval"]["med_state"] == ms
            if np.sum(mask_ms) >= 30:
                prob_sum[f"Zero-Shot Med: {ms}"] = summarize_mode(agg["eval"], "zs", mask=mask_ms)
        print("=" * 138 + "\n")

        clin = evaluate_elc_clinical(records, tag)
        print(f"E-LC Clinical Retention ({rate_str}, n={clin['n_subjects']} Subjects):")
        for m_name, vals in clin["subject_retention"].items():
            print(f"  {m_name:<12}: Subj ρ={vals['subj_spearman']:.3f} | Bout ρ={vals['bout_spearman']:.3f} | Subj MAE={vals['subj_mae_cm']:.2f} cm")
        export[tag] = {"deterministic": det_sum, "probabilistic": prob_sum, "clinical": clin}

    # FIGURE D: Two-Continent Generalization & Zero-Shot Reliability (300 DPI)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    kul_json = Path("outputs/full_study_summary.json")
    if kul_json.exists():
        with open(kul_json) as f:
            kul_prev = json.load(f)
        k100, k33 = kul_prev["100hz"]["deterministic"], kul_prev["33hz"]["deterministic"]
        groups = [
            f"KUL-DT-T\n100 Hz\n(N={kul_prev['n_trials']})",
            f"KUL-DT-T\n33.3 Hz\n(N={kul_prev['n_trials']})",
            f"E-LC\n120 Hz\n(N={len(records)})",
            f"E-LC\n30.0 Hz\n(N={len(records)})",
        ]
        sp_vals = [k100["Spline"]["mos_ml_mae"], k33["Spline"]["mos_ml_mae"], det_by_rate["120hz"]["Spline"]["mos_ml_mae"], det_by_rate["30hz"]["Spline"]["mos_ml_mae"]]
        cv_vals = [k100["CV-Kalman"]["mos_ml_mae"], k33["CV-Kalman"]["mos_ml_mae"], det_by_rate["120hz"]["CV-Kalman"]["mos_ml_mae"], det_by_rate["30hz"]["CV-Kalman"]["mos_ml_mae"]]
        gc_vals = [k100["Gated-CV"]["mos_ml_mae"], k33["Gated-CV"]["mos_ml_mae"], det_by_rate["120hz"]["Gated-CV"]["mos_ml_mae"], det_by_rate["30hz"]["Gated-CV"]["mos_ml_mae"]]
        im_vals = [k100["Turn-IMM"]["mos_ml_mae"], k33["Turn-IMM"]["mos_ml_mae"], det_by_rate["120hz"]["Turn-IMM"]["mos_ml_mae"], det_by_rate["30hz"]["Turn-IMM"]["mos_ml_mae"]]
    else:
        groups = [f"E-LC\n120 Hz\n(N={len(records)})", f"E-LC\n30.0 Hz\n(N={len(records)})"]
        sp_vals = [det_by_rate["120hz"]["Spline"]["mos_ml_mae"], det_by_rate["30hz"]["Spline"]["mos_ml_mae"]]
        cv_vals = [det_by_rate["120hz"]["CV-Kalman"]["mos_ml_mae"], det_by_rate["30hz"]["CV-Kalman"]["mos_ml_mae"]]
        gc_vals = [det_by_rate["120hz"]["Gated-CV"]["mos_ml_mae"], det_by_rate["30hz"]["Gated-CV"]["mos_ml_mae"]]
        im_vals = [det_by_rate["120hz"]["Turn-IMM"]["mos_ml_mae"], det_by_rate["30hz"]["Turn-IMM"]["mos_ml_mae"]]

    x = np.arange(len(groups))
    w = 0.20
    b1 = ax1.bar(x - 1.5 * w, sp_vals, w, color="#1f77b4", alpha=0.85, label="Offline Spline")
    b2 = ax1.bar(x - 0.5 * w, cv_vals, w, color="#ff7f0e", alpha=0.85, label="World CV-Kalman")
    b3 = ax1.bar(x + 0.5 * w, gc_vals, w, color="#9467bd", alpha=0.85, label="Gated+Damped World CV")
    b4 = ax1.bar(x + 1.5 * w, im_vals, w, color="#2ca02c", alpha=0.90, label="Proposed Turn-IMM (External)")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.4)
    ax1.set_ylabel(r"Turning Outer-Lateral $\mathrm{MoS}_{\mathrm{ML}}$ MAE (cm)")
    ax1.set_title("Two-Continent Strictly Causal Generalization")
    ax1.set_ylim(0, max(sp_vals + cv_vals + gc_vals + im_vals) + 2.0)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.6, ncol=2)

    ax2.plot([0, 1], [0, 1], "k--", lw=1.3, label="Perfect Calibration")
    for lbl, d_ev, suf, col, mk in (
        ("Raw MC (E-LC 120 Hz)", agg_by_rate["120hz"]["eval"], "raw", "#ff7f0e", "s"),
        ("Zero-Shot KUL→E-LC (120 Hz)", agg_by_rate["120hz"]["eval"], "zs", "#2ca02c", "o"),
        ("Zero-Shot KUL→E-LC (30.0 Hz)", agg_by_rate["30hz"]["eval"], "zs", "#1f77b4", "^"),
        ("In-Site E-LC LOSO (120 Hz)", agg_by_rate["120hz"]["eval"], "loso", "#6a3d9a", "d"),
    ):
        p_u = d_ev[f"p_u_{suf}"]
        y_u = (d_ev["y"] < 0.0).astype(np.float64)
        bins = np.linspace(0.0, 1.0, 11)
        xs, ys = [], []
        for b in range(10):
            in_b = (p_u >= bins[b]) & (p_u <= bins[b + 1] if b == 9 else p_u < bins[b + 1])
            if np.sum(in_b) >= 15:
                xs.append(float(np.mean(p_u[in_b])))
                ys.append(float(np.mean(y_u[in_b])))
        s = summarize_mode(d_ev, suf)
        ax2.plot(xs, ys, color=col, marker=mk, lw=1.9, ms=5.5, label=f"{lbl} (ECE={s['ece']:.3f})")

    ax2.set_title(f"Zero-Shot Cross-Site Reliability on E-LC (N={len(records)})")
    ax2.set_xlabel(r"Predicted Lateral Instability Probability $P(\mathrm{MoS}_{\mathrm{ML}} < 0)$")
    ax2.set_ylabel(r"Empirical Frequency (True $\mathrm{MoS}_{\mathrm{ML}} < 0$)")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.9)

    Path("outputs").mkdir(exist_ok=True)
    fig_d = Path("outputs/cross_site_elc_validation.png")
    plt.tight_layout()
    plt.savefig(fig_d, dpi=300, bbox_inches="tight")
    plt.close(fig)

    def _sanitize_json(obj):
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj

    json_d = Path("outputs/cross_site_elc_summary.json")
    with open(json_d, "w") as f:
        json.dump(_sanitize_json(export), f, indent=2, allow_nan=False)

    print(f"Saved Figure D -> {fig_d}")
    print(f"Saved JSON     -> {json_d}")
    print(f"Total Runtime  -> {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
