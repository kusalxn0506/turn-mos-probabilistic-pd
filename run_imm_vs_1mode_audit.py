# Item #2 Audit: 2-Mode Turn-IMM vs. 1-Mode Pelvis-Local KF Across Two Continents
# Evaluates 4 variants on KUL-DT-T (N=593 turns, 27 subjects, 100 & 33.3 Hz) and
# 3 variants on deduplicated external E-LC (N=561 bouts, 57 subjects, 120 & 30.0 Hz)
# under M=500 Monte Carlo Soft-BoS propagation, split conformal calibration, Q1/Q4 yaw-rate
# stratification, yaw-rate RMSE, uncertainty flare, 4 KUL stress regimes, and 1-core latency.
# Note: For academic research/informational purposes only; not a medical device.

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gc
import hashlib
import json
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    J_HEAD,
    J_L_FOOT,
    J_PELVIS,
    J_R_FOOT,
    compute_biomechanics,
    compute_pelvis_heading,
    load_smpl_skeleton,
    lowpass_butterworth,
    smpl_forward_kinematics,
)
from src.imm_filter import reconstruct_turn_aware_imm
from src.mc_mos import (
    causal_disturbed_mask,
    compute_empirical_crps,
    compute_pr_auc,
    compute_roc_auc,
    propagate_mc_mos,
)
from src.corruption import (
    LEFT_LEG_JOINTS,
    RIGHT_LEG_JOINTS,
    add_ar1_pose_noise,
    inject_limb_swap_and_lag,
    inject_overconfident_limb_swap,
    inject_pelvis_yaw_ar1_jitter,
)

warnings.filterwarnings("ignore")

SIGMA_MEAS_CLEAN = 0.0035
MC_SAMPLES = 500
SIGMA_FLOOR = 0.003

VARIANTS_KUL = [
    ("full_2x2",        dict(use_turn_pelvis=True,  single_mode_limb=False)),
    ("pelvis_imm_1limb",dict(use_turn_pelvis=True,  single_mode_limb=True)),
    ("1pelvis_limb_imm",dict(use_turn_pelvis=False, single_mode_limb=False)),
    ("pure_1x1",        dict(use_turn_pelvis=False, single_mode_limb=True)),
]
VARIANTS_ELC = [VARIANTS_KUL[0], VARIANTS_KUL[1], VARIANTS_KUL[3]]


# =====================================================================
# 1. SHARED HELPERS (Exact Slicing, Conformal Quantiles & Prob Summary)
# =====================================================================
def _conf_q(arr: np.ndarray, alpha: float) -> float:
    n = len(arr)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(arr, level))


def _slice_imm_out(imm_out: dict, idx: np.ndarray) -> dict:
    """Slice exact evaluated/disturbed frames to avoid redundant MC particle draws."""
    p = imm_out["pelvis"]
    return {
        "rec_pos": imm_out["rec_pos"][idx],
        "rec_vel": imm_out["rec_vel"][idx],
        "pelvis": {
            "state_xz_yaw": p["state_xz_yaw"][idx],
            "cov_xz_yaw": p["cov_xz_yaw"][idx],
            "y_cov": p["y_cov"][idx],
            "pos_3d": p["pos_3d"][idx],
            "vel_3d": p["vel_3d"][idx],
        },
        "local_means": imm_out["local_means"][idx],
        "local_covs": imm_out["local_covs"][idx],
        "floor_y_causal": imm_out["floor_y_causal"][idx],
        "l_pend_causal": imm_out["l_pend_causal"][idx],
    }


def _summarize_prob_arrays(
    y: np.ndarray,
    med: np.ndarray,
    subjs: np.ndarray,
    lo90: np.ndarray,
    hi90: np.ndarray,
    lo95: np.ndarray,
    hi95: np.ndarray,
    p_u: np.ndarray,
    crps: np.ndarray,
    std_raw: np.ndarray,
) -> dict:
    y_u = (y < 0.0).astype(np.float64)
    flip = (med < 0.0) != (y < 0.0)
    u_score = 1.0 - np.abs(2.0 * p_u - 1.0)

    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n_tot = len(p_u)
    for b in range(10):
        in_b = (p_u >= bins[b]) & (p_u <= bins[b + 1] if b == 9 else p_u < bins[b + 1])
        if np.any(in_b):
            ece += (np.sum(in_b) / n_tot) * abs(float(np.mean(y_u[in_b])) - float(np.mean(p_u[in_b])))

    in90 = (y >= lo90) & (y <= hi90)
    subj_covs = [float(np.mean(in90[subjs == s]) * 100.0) for s in sorted(set(subjs))]
    flagged = (lo90 < 0.0) & (hi90 > 0.0)
    acc = ~flagged
    safe_flip = float(np.mean(flip[acc]) * 100.0) if np.any(acc) else 0.0

    raw_flip_rate = float(np.mean(flip))
    flip_auprc = float(compute_pr_auc(flip, u_score))
    flip_auprc_lift = float(flip_auprc / raw_flip_rate) if (raw_flip_rate > 0.0 and not np.isnan(flip_auprc)) else float("nan")

    return {
        "n_frames": int(n_tot),
        "picp90": float(np.mean(in90) * 100.0),
        "picp95": float(np.mean((y >= lo95) & (y <= hi95)) * 100.0),
        "subj_picp90_mean": float(np.mean(subj_covs)),
        "subj_picp90_std": float(np.std(subj_covs)),
        "mpiw90": float(np.mean(hi90 - lo90) * 100.0),
        "mpiw95": float(np.mean(hi95 - lo95) * 100.0),
        "med_std_cm": float(np.median(std_raw) * 100.0),
        "crps_cm": float(np.mean(crps) * 100.0),
        "brier_mc": float(np.mean((p_u - y_u) ** 2)),
        "ece": float(ece),
        "flip_auroc": float(compute_roc_auc(flip, u_score)),
        "flip_auprc": flip_auprc,
        "flip_auprc_lift": flip_auprc_lift,
        "raw_flip": float(raw_flip_rate * 100.0),
        "safe_flip": safe_flip,
        "flag_rate": float(np.mean(flagged) * 100.0),
    }


def _extract_rate_payload(
    j_ref: np.ndarray,
    j_obs: np.ndarray,
    c_obs: np.ndarray,
    b_ref: dict,
    fps: float,
    cfg: dict,
    occ_fr: np.ndarray,
    reacq_fr: np.ndarray,
    occ_joints: tuple,
    vis_sub: np.ndarray,
    valid_clip: np.ndarray,
    mc_seed: int,
) -> dict:
    """Shared deterministic + sliced M=500 MC extraction for one clip & rate."""
    eval_fr = np.concatenate([occ_fr, reacq_fr])
    ml_ref = b_ref["mos_ml"]

    imm_out = reconstruct_turn_aware_imm(j_obs, c_obs, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN, **cfg)
    imm_bio = compute_biomechanics(
        imm_out["rec_pos"],
        fps,
        joints_vel=imm_out["rec_vel"],
        floor_y_ref=imm_out["floor_y_causal"],
        l_pend_ref=imm_out["l_pend_causal"],
        heading_xz_ref=imm_out["pelvis"]["heading_xz"],
        compute_convex_mos=False,
    )
    dist_mask = causal_disturbed_mask(
        imm_out["gated_mask"], tail_frames=max(int(round(0.20 * fps)), 3)
    )
    dist_idx = np.where(dist_mask)[0]
    u_idx = np.unique(np.concatenate([vis_sub, eval_fr, dist_idx]))
    mc_sub = propagate_mc_mos(
        _slice_imm_out(imm_out, u_idx),
        n_samples=MC_SAMPLES,
        sigma_meas=SIGMA_MEAS_CLEAN,
        seed=mc_seed,
    )

    rec_ml = imm_bio["mos_ml"]
    err_3d = np.linalg.norm(imm_out["rec_pos"][occ_fr] - j_ref[occ_fr], axis=-1) * 1000.0
    v_sq = np.sum((imm_bio["com_vel"][:, [0, 2]] - b_ref["com_vel"][:, [0, 2]]) ** 2, axis=-1)
    flips = (rec_ml < 0.0) != (ml_ref < 0.0)
    yr_err = np.rad2deg(imm_out["pelvis"]["yaw_rate"] - b_ref["yaw_rate"])

    s_norm_u = np.abs(ml_ref[u_idx] - mc_sub["median"]) / np.maximum(mc_sub["std"], SIGMA_FLOOR)
    vis_clean = vis_sub[~dist_mask[vis_sub]]
    pos_vis = np.searchsorted(u_idx, vis_sub)
    pos_eval = np.searchsorted(u_idx, eval_fr)
    pos_vclean = np.searchsorted(u_idx, vis_clean)
    pos_dist = np.searchsorted(u_idx, dist_idx) if len(dist_idx) > 0 else np.array([], dtype=np.int64)

    return {
        "gt_min_mos_ml_cm": float(np.percentile(ml_ref[eval_fr], 5) * 100.0),
        "n_occ": int(len(occ_fr)),
        "det": {
            "occ_mpjpe": float(np.mean(err_3d[:, occ_joints])),
            "vel_occ": float(np.sqrt(np.mean(v_sq[occ_fr])) * 100.0),
            "vel_reacq": float(np.sqrt(np.mean(v_sq[reacq_fr])) * 100.0),
            "mos_ml_mae": float(np.mean(np.abs(rec_ml[eval_fr] - ml_ref[eval_fr])) * 100.0),
            "yaw_rate_rmse_eval": float(np.sqrt(np.mean(yr_err[eval_fr] ** 2))),
            "yaw_rate_rmse_clip": float(np.sqrt(np.mean(yr_err[valid_clip] ** 2))),
            "flip_occ": float(np.mean(flips[occ_fr]) * 100.0),
            "flip_reacq": float(np.mean(flips[reacq_fr]) * 100.0),
            "min_mos_ml_cm": float(np.percentile(rec_ml[eval_fr], 5) * 100.0),
        },
        "y_vis": ml_ref[vis_sub].astype(np.float32),
        "y_eval": ml_ref[eval_fr].astype(np.float32),
        "s_clean": s_norm_u[pos_vclean].astype(np.float32),
        "s_dist_all": s_norm_u[pos_dist].astype(np.float32) if len(pos_dist) > 0 else np.array([], dtype=np.float32),
        "med_vis": mc_sub["median"][pos_vis].astype(np.float32),
        "std_vis": mc_sub["std"][pos_vis].astype(np.float32),
        "q05_vis": mc_sub["q05"][pos_vis].astype(np.float32),
        "q95_vis": mc_sub["q95"][pos_vis].astype(np.float32),
        "q025_vis": mc_sub["q025"][pos_vis].astype(np.float32),
        "q975_vis": mc_sub["q975"][pos_vis].astype(np.float32),
        "pu_raw_vis": mc_sub["p_unstable"][pos_vis].astype(np.float32),
        "crps_raw_vis": compute_empirical_crps(mc_sub["samples"][pos_vis], ml_ref[vis_sub]).astype(np.float32),
        "dm_vis": dist_mask[vis_sub],
        "samps_vis": mc_sub["samples"][pos_vis].astype(np.float32),
        "med_eval": mc_sub["median"][pos_eval].astype(np.float32),
        "std_eval": mc_sub["std"][pos_eval].astype(np.float32),
        "q05_eval": mc_sub["q05"][pos_eval].astype(np.float32),
        "q95_eval": mc_sub["q95"][pos_eval].astype(np.float32),
        "q025_eval": mc_sub["q025"][pos_eval].astype(np.float32),
        "q975_eval": mc_sub["q975"][pos_eval].astype(np.float32),
        "pu_raw_eval": mc_sub["p_unstable"][pos_eval].astype(np.float32),
        "crps_raw_eval": compute_empirical_crps(mc_sub["samples"][pos_eval], ml_ref[eval_fr]).astype(np.float32),
        "dm_eval": dist_mask[eval_fr],
        "samps_eval": mc_sub["samples"][pos_eval].astype(np.float32),
    }


def _latency_bench(joints_seq: np.ndarray, rates: tuple[tuple[str, int, float], ...]) -> dict:
    out = {}
    for rate_tag, stride, fps in rates:
        j_seq = joints_seq[::stride][:600]
        c_seq = np.ones((len(j_seq), 22), dtype=np.float64) * 0.98
        out[rate_tag] = {}
        for v_name, cfg in VARIANTS_ELC:
            _ = reconstruct_turn_aware_imm(j_seq[:50], c_seq[:50], fps=fps, sigma_meas=SIGMA_MEAS_CLEAN, **cfg)
            t0 = time.perf_counter()
            im = reconstruct_turn_aware_imm(j_seq, c_seq, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN, **cfg)
            t1 = time.perf_counter()
            _ = propagate_mc_mos(im, n_samples=MC_SAMPLES, sigma_meas=SIGMA_MEAS_CLEAN, seed=1)
            t2 = time.perf_counter()
            n_fr = len(j_seq)
            out[rate_tag][v_name] = {
                "tracker_ms_per_fr": float((t1 - t0) * 1000.0 / n_fr),
                "total_500mc_ms_per_fr": float((t2 - t0) * 1000.0 / n_fr),
                "n_frames": int(n_fr),
            }
    return out


# =====================================================================
# 2. KUL-DT-T WORKERS & SUMMARIZER (N=593 Turns, 27 Subjects)
# =====================================================================
def _kul_single_variant_worker(task: tuple) -> dict | None:
    idx_seed, subj_id, _, pose, trans, fps_native, cfg, j_rest, parents = task
    if len(pose) < int(2.2 * fps_native):
        return None

    joints_100 = smpl_forward_kinematics(pose, trans, j_rest, parents)
    bio_100 = compute_biomechanics(joints_100, fps_native, compute_convex_mos=False)
    if float(np.rad2deg(np.max(bio_100["yaw"]) - np.min(bio_100["yaw"]))) < 75.0:
        return None

    half_win_100 = int(0.25 * fps_native)
    edge_margin_100 = half_win_100 + int(0.75 * fps_native)
    yaw_rate_100 = bio_100["yaw_rate"]
    peak_t_100 = int(np.argmax(np.abs(yaw_rate_100[edge_margin_100:-edge_margin_100])) + edge_margin_100)
    peak_abs_yr_deg = float(np.rad2deg(np.max(np.abs(yaw_rate_100[peak_t_100 - half_win_100 : peak_t_100 + half_win_100]))))
    occ_joints = LEFT_LEG_JOINTS if yaw_rate_100[peak_t_100] < 0 else RIGHT_LEG_JOINTS

    occ_100 = np.arange(peak_t_100 - half_win_100, peak_t_100 + half_win_100)
    reacq_100 = np.arange(peak_t_100 + half_win_100, peak_t_100 + half_win_100 + int(0.20 * fps_native))
    obs_100, conf_100 = inject_limb_swap_and_lag(
        joints_100, occ_100, occ_joints, np.random.default_rng(1000 + idx_seed)
    )

    out = {"subj_id": subj_id, "peak_yr_deg_s": peak_abs_yr_deg, "rates": {}}
    for tag, stride in (("100hz", 1), ("33hz", 3)):
        fps = fps_native / float(stride)
        j_ref = joints_100[::stride]
        j_obs = obs_100[::stride]
        c_obs = conf_100[::stride]
        b_ref = bio_100 if stride == 1 else compute_biomechanics(
            j_ref, fps, floor_y_ref=bio_100["floor_y"], compute_convex_mos=False
        )

        occ_fr = np.unique(occ_100 // stride)
        reacq_fr = np.unique(reacq_100 // stride)
        reacq_fr = reacq_fr[(reacq_fr < len(j_ref)) & (~np.isin(reacq_fr, occ_fr))]
        eval_fr = np.concatenate([occ_fr, reacq_fr])

        vis_mask = np.ones(len(j_ref), dtype=bool)
        vis_mask[eval_fr] = False
        buf = max(int(0.25 * fps), 4)
        vis_mask[:buf] = False
        vis_mask[-buf:] = False
        valid_clip = np.arange(buf, len(j_ref) - buf)
        vis_sub = np.where(vis_mask)[0][:: (5 if stride == 1 else 2)]

        out["rates"][tag] = _extract_rate_payload(
            j_ref, j_obs, c_obs, b_ref, fps, cfg, occ_fr, reacq_fr, occ_joints,
            vis_sub, valid_clip, 5000 + idx_seed * 2 + (0 if stride == 1 else 1),
        )
    return out


def _summarize_kul_variant(records: list[dict], q25: float, q75: float) -> tuple[dict, dict]:
    subjects = sorted({r["subj_id"] for r in records})
    var_out = {}
    zs_mults = {}

    for tag in ("100hz", "33hz"):
        det_all = [r["rates"][tag]["det"] for r in records]
        det_q1 = [r["rates"][tag]["det"] for r in records if r["peak_yr_deg_s"] <= q25]
        det_q4 = [r["rates"][tag]["det"] for r in records if r["peak_yr_deg_s"] >= q75]

        def _mean_det(items):
            return {k: float(np.mean([x[k] for x in items])) for k in items[0].keys()}

        by_s = {}
        for r in records:
            s = r["subj_id"]
            by_s.setdefault(s, {"gt": [], "rec": []})
            by_s[s]["gt"].append(r["rates"][tag]["gt_min_mos_ml_cm"])
            by_s[s]["rec"].append(r["rates"][tag]["det"]["min_mos_ml_cm"])
        s_gt = np.array([np.mean(v["gt"]) for v in by_s.values()])
        s_rec = np.array([np.mean(v["rec"]) for v in by_s.values()])
        subj_rho = float(spearmanr(s_gt, s_rec).statistic)
        subj_mae = float(np.mean(np.abs(s_rec - s_gt)))

        sc_clean_s = {s: [] for s in subjects}
        sc_dist_s = {s: [] for s in subjects}
        for r in records:
            s = r["subj_id"]
            rd = r["rates"][tag]
            if len(rd["s_clean"]) > 0:
                sc_clean_s[s].append(rd["s_clean"].astype(np.float64))
            if len(rd["s_dist_all"]) > 0:
                sc_dist_s[s].append(rd["s_dist_all"].astype(np.float64))

        cat_c = {s: (np.concatenate(v) if v else np.array([], dtype=np.float64)) for s, v in sc_clean_s.items()}
        cat_d = {s: (np.concatenate(v) if v else np.array([], dtype=np.float64)) for s, v in sc_dist_s.items()}
        all_c = np.concatenate([v for v in cat_c.values() if len(v) > 0])
        all_d = np.concatenate([v for v in cat_d.values() if len(v) > 0])
        zs_mults[tag] = [_conf_q(all_c, 0.10), _conf_q(all_c, 0.05), _conf_q(all_d, 0.10), _conf_q(all_d, 0.05)]

        loso_m = {}
        for s_h in subjects:
            c_tr = np.concatenate([v for s, v in cat_c.items() if s != s_h and len(v) > 0])
            d_tr = np.concatenate([v for s, v in cat_d.items() if s != s_h and len(v) > 0])
            loso_m[s_h] = (_conf_q(c_tr, 0.10), _conf_q(c_tr, 0.05), _conf_q(d_tr, 0.10), _conf_q(d_tr, 0.05))

        agg = {
            reg: {
                k: [] for k in (
                    "y", "med", "subj", "std",
                    "lo90_raw", "hi90_raw", "lo95_raw", "hi95_raw", "pu_raw", "crps_raw",
                    "lo90_cal", "hi90_cal", "lo95_cal", "hi95_cal", "pu_cal", "crps_cal",
                )
            }
            for reg in ("vis", "eval", "occ", "q4_eval", "q4_vis", "q1_vis")
        }

        for r in records:
            s = r["subj_id"]
            rd = r["rates"][tag]
            q90_c, q95_c, q90_d, q95_d = loso_m[s]
            is_q4 = r["peak_yr_deg_s"] >= q75
            is_q1 = r["peak_yr_deg_s"] <= q25

            for base_reg, y_key, m_key, s_key, dm_key, sa_key, q05k, q95k, q025k, q975k, puk, crpsk in (
                ("vis", "y_vis", "med_vis", "std_vis", "dm_vis", "samps_vis", "q05_vis", "q95_vis", "q025_vis", "q975_vis", "pu_raw_vis", "crps_raw_vis"),
                ("eval", "y_eval", "med_eval", "std_eval", "dm_eval", "samps_eval", "q05_eval", "q95_eval", "q025_eval", "q975_eval", "pu_raw_eval", "crps_raw_eval"),
            ):
                y = rd[y_key].astype(np.float64)
                med = rd[m_key].astype(np.float64)
                std_raw = rd[s_key].astype(np.float64)
                std_eff = np.maximum(std_raw, SIGMA_FLOOR)
                dm = rd[dm_key]
                samps = rd[sa_key].astype(np.float64)

                k90 = np.where(dm, q90_d, q90_c)
                k95 = np.where(dm, q95_d, q95_c)
                sp_m = k90 / 1.64485
                samps_cal = med[:, None] + sp_m[:, None] * (samps - med[:, None])

                entry = {
                    "y": y, "med": med, "subj": np.full(len(y), s, dtype=object), "std": std_raw,
                    "lo90_raw": rd[q05k].astype(np.float64), "hi90_raw": rd[q95k].astype(np.float64),
                    "lo95_raw": rd[q025k].astype(np.float64), "hi95_raw": rd[q975k].astype(np.float64),
                    "pu_raw": rd[puk].astype(np.float64), "crps_raw": rd[crpsk].astype(np.float64),
                    "lo90_cal": med - k90 * std_eff, "hi90_cal": med + k90 * std_eff,
                    "lo95_cal": med - k95 * std_eff, "hi95_cal": med + k95 * std_eff,
                    "pu_cal": np.mean(samps_cal < 0.0, axis=1),
                    "crps_cal": compute_empirical_crps(samps_cal, y),
                }
                for k, arr in entry.items():
                    agg[base_reg][k].append(arr)
                if base_reg == "eval":
                    n_occ = rd["n_occ"]
                    for k, arr in entry.items():
                        agg["occ"][k].append(arr[:n_occ])
                    if is_q4:
                        for k, arr in entry.items():
                            agg["q4_eval"][k].append(arr)
                if base_reg == "vis":
                    if is_q4:
                        for k, arr in entry.items():
                            agg["q4_vis"][k].append(arr)
                    if is_q1:
                        for k, arr in entry.items():
                            agg["q1_vis"][k].append(arr)

        cat_agg = {reg: {k: np.concatenate(v) for k, v in d.items()} for reg, d in agg.items()}

        def _summ(reg, cal: bool):
            d = cat_agg[reg]
            suf = "cal" if cal else "raw"
            return _summarize_prob_arrays(
                d["y"], d["med"], d["subj"],
                d[f"lo90_{suf}"], d[f"hi90_{suf}"], d[f"lo95_{suf}"], d[f"hi95_{suf}"],
                d[f"pu_{suf}"], d[f"crps_{suf}"], d["std"],
            )

        raw_vis = _summ("vis", False)
        raw_occ = _summ("occ", False)
        raw_q4_vis = _summ("q4_vis", False)
        raw_q1_vis = _summ("q1_vis", False)

        var_out[tag] = {
            "det_overall": _mean_det(det_all),
            "det_q1_slow": _mean_det(det_q1),
            "det_q4_fast": _mean_det(det_q4),
            "subj_spearman_rho": subj_rho,
            "subj_mae_cm": subj_mae,
            "prob": {
                "Raw Visible": raw_vis,
                "Raw Occ+Reacq": _summ("eval", False),
                "Raw Occ Only": raw_occ,
                "Raw Q4 Fast (Occ+Re)": _summ("q4_eval", False),
                "LOSO Visible": _summ("vis", True),
                "LOSO Occ+Reacq": _summ("eval", True),
                "LOSO Occ Only": _summ("occ", True),
                "LOSO Q4 Fast (Occ+Re)": _summ("q4_eval", True),
            },
            "flare": {
                "raw_std_vis_med_cm": raw_vis["med_std_cm"],
                "raw_std_occ_med_cm": raw_occ["med_std_cm"],
                "flare_occ_to_vis": raw_occ["med_std_cm"] / max(raw_vis["med_std_cm"], 1e-6),
                "raw_std_q1_vis_cm": raw_q1_vis["med_std_cm"],
                "raw_std_q4_vis_cm": raw_q4_vis["med_std_cm"],
                "flare_q4_to_q1_vis": raw_q4_vis["med_std_cm"] / max(raw_q1_vis["med_std_cm"], 1e-6),
                "mean_loso_mults": [float(np.mean([m[i] for m in loso_m.values()])) for i in range(4)],
                "full_kul_mults": zs_mults[tag],
            },
        }
    return var_out, zs_mults


def _kul_stress_worker(task: tuple) -> dict | None:
    idx_seed, _, _, pose, trans, fps, j_rest, parents = task
    if len(pose) < int(2.2 * fps):
        return None
    joints = smpl_forward_kinematics(pose, trans, j_rest, parents)
    bio_ref = compute_biomechanics(joints, fps, compute_convex_mos=False)
    if float(np.rad2deg(np.max(bio_ref["yaw"]) - np.min(bio_ref["yaw"]))) < 75.0:
        return None

    edge_margin = int(1.00 * fps)
    yaw_rate = bio_ref["yaw_rate"]
    peak_t = int(np.argmax(np.abs(yaw_rate[edge_margin:-edge_margin])) + edge_margin)
    oj_outer = LEFT_LEG_JOINTS if yaw_rate[peak_t] < 0 else RIGHT_LEG_JOINTS

    hw50 = int(0.25 * fps)
    occ50 = np.arange(peak_t - hw50, peak_t + hw50)
    re50 = np.arange(peak_t + hw50, peak_t + hw50 + int(0.20 * fps))
    obs50, conf50 = inject_limb_swap_and_lag(joints, occ50, oj_outer, np.random.default_rng(1000 + idx_seed))

    hw75 = int(round(0.375 * fps))
    occ75 = np.arange(peak_t - hw75, peak_t + hw75)
    re75 = np.arange(peak_t + hw75, peak_t + hw75 + int(0.20 * fps))
    obs75, conf75 = inject_limb_swap_and_lag(joints, occ75, oj_outer, np.random.default_rng(30000 + idx_seed))

    obs15 = add_ar1_pose_noise(obs50, 0.015, 0.85, np.random.default_rng(50000 + idx_seed))
    obs_yh, _ = inject_pelvis_yaw_ar1_jitter(obs50, std_deg=10.0, phi=0.92, rng=np.random.default_rng(90000 + idx_seed), whole_body=False)
    obs_ovc, conf_ovc = inject_overconfident_limb_swap(joints, occ50, oj_outer, np.random.default_rng(1000 + idx_seed), conf_val=0.95, hard_swap=False)

    scenarios = {
        "long_075s": (obs75, conf75, occ75, re75, SIGMA_MEAS_CLEAN),
        "ar1_15mm": (obs15, conf50, occ50, re50, 0.015),
        "pelvis_yaw_10deg": (obs_yh, conf50, occ50, re50, SIGMA_MEAS_CLEAN),
        "overconfident_95": (obs_ovc, conf_ovc, occ50, re50, SIGMA_MEAS_CLEAN),
    }

    res = {}
    for sc_name, (o_s, c_s, o_fr, r_fr, sig) in scenarios.items():
        ev = np.concatenate([o_fr, r_fr])
        res[sc_name] = {}
        for v_name, cfg in VARIANTS_ELC:
            im = reconstruct_turn_aware_imm(o_s, c_s, fps=fps, sigma_meas=sig, **cfg)
            imb = compute_biomechanics(
                im["rec_pos"], fps, joints_vel=im["rec_vel"],
                floor_y_ref=im["floor_y_causal"], l_pend_ref=im["l_pend_causal"],
                heading_xz_ref=im["pelvis"]["heading_xz"], compute_convex_mos=False,
            )
            e3 = np.linalg.norm(im["rec_pos"][o_fr] - joints[o_fr], axis=-1) * 1000.0
            vsq = np.sum((imb["com_vel"][:, [0, 2]] - bio_ref["com_vel"][:, [0, 2]]) ** 2, axis=-1)
            fl = (imb["mos_ml"] < 0.0) != (bio_ref["mos_ml"] < 0.0)
            res[sc_name][v_name] = {
                "occ_mpjpe": float(np.mean(e3[:, oj_outer])),
                "vel_occ": float(np.sqrt(np.mean(vsq[o_fr])) * 100.0),
                "mos_ml_mae": float(np.mean(np.abs(imb["mos_ml"][ev] - bio_ref["mos_ml"][ev])) * 100.0),
                "flip_occ": float(np.mean(fl[o_fr]) * 100.0),
            }
    return res


# =====================================================================
# 3. E-LC WORKERS & SUMMARIZER (N=561 Bouts, 57 Subjects)
# =====================================================================
def _elc_single_variant_worker(task: tuple) -> list[dict]:
    walk_idx, subj_id, _, pose, trans, fps_native, cfg, j_rest, parents = task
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
        abs_rate[max(0, pk - suppress_rad) : min(len(abs_rate), pk + suppress_rad)] = 0.0

    selected_peaks.sort(key=lambda x: x[0])

    bouts = []
    for bout_i, (pk_full, _) in enumerate(selected_peaks):
        s0, s1 = pk_full - win_half, pk_full + win_half
        j_120 = joints_full[s0:s1]
        bio_120 = compute_biomechanics(j_120, fps_native, floor_y_ref=None, compute_convex_mos=False)
        bout_floor_y = bio_120["floor_y"]

        pk_local = win_half
        peak_yr_deg = float(np.rad2deg(np.max(np.abs(bio_120["yaw_rate"][pk_local - half_occ : pk_local + half_occ]))))
        occ_joints = LEFT_LEG_JOINTS if yaw_rate_full[pk_full] < 0 else RIGHT_LEG_JOINTS
        occ_120 = np.arange(pk_local - half_occ, pk_local + half_occ)
        reacq_120 = np.arange(pk_local + half_occ, pk_local + half_occ + reacq_len)

        bout_seed = 40000 + walk_idx * 50 + bout_i
        obs_120, conf_120 = inject_limb_swap_and_lag(
            j_120, occ_120, occ_joints, np.random.default_rng(bout_seed)
        )

        rec = {"subj_id": subj_id, "peak_yr_deg_s": peak_yr_deg, "rates": {}}
        for tag, stride in (("120hz", 1), ("30hz", 4)):
            fps = fps_native / float(stride)
            j_ref = j_120[::stride]
            j_obs = obs_120[::stride]
            c_obs = conf_120[::stride]
            b_ref = bio_120 if stride == 1 else compute_biomechanics(
                j_ref, fps, floor_y_ref=bout_floor_y, compute_convex_mos=False
            )

            occ_fr = np.unique(occ_120 // stride)
            reacq_fr = np.unique(reacq_120 // stride)
            reacq_fr = reacq_fr[(reacq_fr < len(j_ref)) & (~np.isin(reacq_fr, occ_fr))]
            eval_fr = np.concatenate([occ_fr, reacq_fr])

            vis_mask = np.ones(len(j_ref), dtype=bool)
            vis_mask[eval_fr] = False
            buf = max(int(round(0.40 * fps)), 6)
            vis_mask[:buf] = False
            vis_mask[-buf:] = False
            valid_clip = np.arange(buf, len(j_ref) - buf)
            vis_sub = np.where(vis_mask)[0][:: (2 if stride == 1 else 1)]

            rec["rates"][tag] = _extract_rate_payload(
                j_ref, j_obs, c_obs, b_ref, fps, cfg, occ_fr, reacq_fr, occ_joints,
                vis_sub, valid_clip, 100000 + bout_seed * 2 + (0 if stride == 1 else 1),
            )
        bouts.append(rec)
    return bouts


def _summarize_elc_variant(records: list[dict], var_zs_mults: dict, q75: float) -> dict:
    subjects = sorted({r["subj_id"] for r in records})
    var_out = {}

    for tag, src_tag in (("120hz", "100hz"), ("30hz", "33hz")):
        det_all = [r["rates"][tag]["det"] for r in records]
        det_q4 = [r["rates"][tag]["det"] for r in records if r["peak_yr_deg_s"] >= q75]

        def _mean_det(items):
            return {k: float(np.mean([x[k] for x in items])) for k in items[0].keys()}

        by_s = {}
        for r in records:
            s = r["subj_id"]
            by_s.setdefault(s, {"gt": [], "rec": []})
            by_s[s]["gt"].append(r["rates"][tag]["gt_min_mos_ml_cm"])
            by_s[s]["rec"].append(r["rates"][tag]["det"]["min_mos_ml_cm"])
        s_gt = np.array([np.mean(v["gt"]) for v in by_s.values()])
        s_rec = np.array([np.mean(v["rec"]) for v in by_s.values()])
        subj_rho = float(spearmanr(s_gt, s_rec).statistic)
        subj_mae = float(np.mean(np.abs(s_rec - s_gt)))

        sc_clean_s = {s: [] for s in subjects}
        sc_dist_s = {s: [] for s in subjects}
        for r in records:
            s = r["subj_id"]
            rd = r["rates"][tag]
            if len(rd["s_clean"]) > 0:
                sc_clean_s[s].append(rd["s_clean"].astype(np.float64))
            if len(rd["s_dist_all"]) > 0:
                sc_dist_s[s].append(rd["s_dist_all"].astype(np.float64))
        cat_c = {s: (np.concatenate(v) if v else np.array([], dtype=np.float64)) for s, v in sc_clean_s.items()}
        cat_d = {s: (np.concatenate(v) if v else np.array([], dtype=np.float64)) for s, v in sc_dist_s.items()}

        loso_m = {}
        for s_h in subjects:
            c_tr = np.concatenate([v for s, v in cat_c.items() if s != s_h and len(v) > 0])
            d_tr = np.concatenate([v for s, v in cat_d.items() if s != s_h and len(v) > 0])
            loso_m[s_h] = (_conf_q(c_tr, 0.10), _conf_q(c_tr, 0.05), _conf_q(d_tr, 0.10), _conf_q(d_tr, 0.05))

        m_zs = tuple(var_zs_mults[src_tag])

        agg = {
            reg: {
                k: [] for k in (
                    "y", "med", "subj", "std",
                    "lo90_raw", "hi90_raw", "lo95_raw", "hi95_raw", "pu_raw", "crps_raw",
                    "lo90_zs", "hi90_zs", "lo95_zs", "hi95_zs", "pu_zs", "crps_zs",
                    "lo90_loso", "hi90_loso", "lo95_loso", "hi95_loso", "pu_loso", "crps_loso",
                )
            }
            for reg in ("vis", "eval", "occ")
        }
        for r in records:
            s = r["subj_id"]
            rd = r["rates"][tag]
            m_lo = loso_m[s]

            for base_reg, y_key, m_key, s_key, dm_key, sa_key, q05k, q95k, q025k, q975k, puk, crpsk in (
                ("vis", "y_vis", "med_vis", "std_vis", "dm_vis", "samps_vis", "q05_vis", "q95_vis", "q025_vis", "q975_vis", "pu_raw_vis", "crps_raw_vis"),
                ("eval", "y_eval", "med_eval", "std_eval", "dm_eval", "samps_eval", "q05_eval", "q95_eval", "q025_eval", "q975_eval", "pu_raw_eval", "crps_raw_eval"),
            ):
                y = rd[y_key].astype(np.float64)
                med = rd[m_key].astype(np.float64)
                std_raw = rd[s_key].astype(np.float64)
                std_eff = np.maximum(std_raw, SIGMA_FLOOR)
                dm = rd[dm_key]
                samps = rd[sa_key].astype(np.float64)

                def _apply(mults):
                    q90c, q95c, q90d, q95d = mults
                    k90 = np.where(dm, q90d, q90c)
                    k95 = np.where(dm, q95d, q95c)
                    sp = k90 / 1.64485
                    sc = med[:, None] + sp[:, None] * (samps - med[:, None])
                    return (
                        med - k90 * std_eff, med + k90 * std_eff,
                        med - k95 * std_eff, med + k95 * std_eff,
                        np.mean(sc < 0.0, axis=1),
                        compute_empirical_crps(sc, y),
                    )

                zsv = _apply(m_zs)
                lov = _apply(m_lo)
                entry = {
                    "y": y, "med": med, "subj": np.full(len(y), s, dtype=object), "std": std_raw,
                    "lo90_raw": rd[q05k].astype(np.float64), "hi90_raw": rd[q95k].astype(np.float64),
                    "lo95_raw": rd[q025k].astype(np.float64), "hi95_raw": rd[q975k].astype(np.float64),
                    "pu_raw": rd[puk].astype(np.float64), "crps_raw": rd[crpsk].astype(np.float64),
                    "lo90_zs": zsv[0], "hi90_zs": zsv[1], "lo95_zs": zsv[2], "hi95_zs": zsv[3], "pu_zs": zsv[4], "crps_zs": zsv[5],
                    "lo90_loso": lov[0], "hi90_loso": lov[1], "lo95_loso": lov[2], "hi95_loso": lov[3], "pu_loso": lov[4], "crps_loso": lov[5],
                }
                for k, arr in entry.items():
                    agg[base_reg][k].append(arr)
                if base_reg == "eval":
                    n_occ = rd["n_occ"]
                    for k, arr in entry.items():
                        agg["occ"][k].append(arr[:n_occ])

        cat_agg = {reg: {k: np.concatenate(v) for k, v in d.items()} for reg, d in agg.items()}

        def _s(reg, mode):
            d = cat_agg[reg]
            return _summarize_prob_arrays(
                d["y"], d["med"], d["subj"],
                d[f"lo90_{mode}"], d[f"hi90_{mode}"], d[f"lo95_{mode}"], d[f"hi95_{mode}"],
                d[f"pu_{mode}"], d[f"crps_{mode}"], d["std"],
            )

        raw_vis = _s("vis", "raw")
        raw_occ = _s("occ", "raw")
        var_out[tag] = {
            "det_overall": _mean_det(det_all),
            "det_q4_fast": _mean_det(det_q4),
            "subj_spearman_rho": subj_rho,
            "subj_mae_cm": subj_mae,
            "prob": {
                "Raw Visible": raw_vis,
                "Raw Occ+Reacq": _s("eval", "raw"),
                "Zero-Shot Visible": _s("vis", "zs"),
                "Zero-Shot Occ+Reacq": _s("eval", "zs"),
                "In-Site LOSO Visible": _s("vis", "loso"),
                "In-Site LOSO Occ+Reacq": _s("eval", "loso"),
            },
            "flare_occ_to_vis": raw_occ["med_std_cm"] / max(raw_vis["med_std_cm"], 1e-6),
        }
    return var_out


# =====================================================================
# 4. MAIN ORCHESTRATOR (Checkpointed Variant-by-Variant Passes)
# =====================================================================
def _print_summary(payload: dict) -> None:
    kul_v = payload["kul"]["variants"]
    elc_v = payload["elc"]["variants"]
    print("\n" + "=" * 112)
    print("ITEM #2 SUMMARY — 2-MODE TURN-IMM vs. 1-MODE PELVIS-LOCAL KF")
    print("=" * 112)
    print(f"{'Cohort & Rate':<18} | {'Variant':<18} | {'MoS MAE':>8} | {'Q4 Fast':>8} | {'YawRMSE':>8} | {'Subj ρ':>7} | {'LOSO MPIW90/95':>15}")
    print("-" * 112)
    for tag in ("100hz", "33hz"):
        for v_name, _ in VARIANTS_KUL:
            d = kul_v[v_name][tag]
            p = d["prob"]["LOSO Occ+Reacq"]
            print(
                f"{'KUL ' + tag:<18} | {v_name:<18} | {d['det_overall']['mos_ml_mae']:6.3f}cm | "
                f"{d['det_q4_fast']['mos_ml_mae']:6.3f}cm | {d['det_overall']['yaw_rate_rmse_eval']:6.2f}° | "
                f"{d['subj_spearman_rho']:7.3f} | {p['mpiw90']:5.2f} / {p['mpiw95']:5.2f}cm"
            )
    print("-" * 112)
    for tag in ("120hz", "30hz"):
        for v_name, _ in VARIANTS_ELC:
            d = elc_v[v_name][tag]
            p = d["prob"]["In-Site LOSO Occ+Reacq"]
            print(
                f"{'E-LC ' + tag:<18} | {v_name:<18} | {d['det_overall']['mos_ml_mae']:6.3f}cm | "
                f"{d['det_q4_fast']['mos_ml_mae']:6.3f}cm | {d['det_overall']['yaw_rate_rmse_eval']:6.2f}° | "
                f"{d['subj_spearman_rho']:7.3f} | {p['mpiw90']:5.2f} / {p['mpiw95']:5.2f}cm"
            )
    print("=" * 112)


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    return obj


def main():
    import sys
    fresh = "--fresh" in sys.argv
    t0 = time.time()
    n_workers = min(10, os.cpu_count() or 4)
    Path("outputs").mkdir(exist_ok=True)
    out_path = Path("outputs/imm_vs_1mode_audit.json")
    payload = json.loads(out_path.read_text()) if (out_path.exists() and not fresh) else {
        "mos_ml_mode": "outer_lateral",
        "strictly_causal": True,
        "mc_samples": MC_SAMPLES,
        "kul": {"variants": {}, "zs_mults_by_var": {}},
        "elc": {"variants": {}},
    }

    def _save():
        out_path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False))

    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")

    # 1. KUL-DT-T (593 turns)
    with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
        kul_data = pickle.load(f)
    kul_tasks, idx_seed, long_kul = [], 0, None
    for subj_id in sorted(kul_data.keys()):
        for walk_id in sorted(kul_data[subj_id].keys()):
            item = kul_data[subj_id][walk_id]
            p_arr, t_arr = np.asarray(item["pose"]), np.asarray(item["trans"])
            if long_kul is None and len(p_arr) >= 1800:
                long_kul = smpl_forward_kinematics(p_arr[:1800], t_arr[:1800], j_rest, parents)
            kul_tasks.append((
                idx_seed, subj_id, walk_id, p_arr, t_arr, float(item.get("fps", 100.0)), j_rest, parents
            ))
            idx_seed += 1
    del kul_data
    gc.collect()
    kul_lpt = sorted(kul_tasks, key=lambda x: -len(x[3]))

    q25 = payload["kul"].get("q25_yr_deg_s")
    q75 = payload["kul"].get("q75_yr_deg_s")
    for v_idx, (v_name, cfg) in enumerate(VARIANTS_KUL):
        if v_name in payload["kul"]["variants"] and v_name in payload["kul"]["zs_mults_by_var"] and q25 is not None:
            print(f"[KUL {v_idx + 1}/4] Skipping completed `{v_name}`.", flush=True)
            continue
        t_v = time.time()
        print(f"[KUL {v_idx + 1}/4] Running `{v_name}` ({n_workers} workers)...", flush=True)
        tasks_v = [(t[0], t[1], t[2], t[3], t[4], t[5], cfg, t[6], t[7]) for t in kul_lpt]
        recs = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for r in pool.map(_kul_single_variant_worker, tasks_v, chunksize=6):
                if r is not None:
                    recs.append(r)
        if q25 is None:
            payload["kul"]["n_turns"] = len(recs)
            payload["kul"]["n_subjects"] = len({r["subj_id"] for r in recs})
            yr_vals = np.array([r["peak_yr_deg_s"] for r in recs])
            q25 = float(np.percentile(yr_vals, 25))
            q75 = float(np.percentile(yr_vals, 75))
            payload["kul"]["q25_yr_deg_s"] = q25
            payload["kul"]["q75_yr_deg_s"] = q75
        v_res, v_mults = _summarize_kul_variant(recs, q25, q75)
        payload["kul"]["variants"][v_name] = v_res
        payload["kul"]["zs_mults_by_var"][v_name] = v_mults
        _save()
        print(f"  Saved `{v_name}` ({time.time() - t_v:.1f}s)", flush=True)
        del recs, tasks_v
        gc.collect()

    if "stress" not in payload["kul"]:
        print(f"[KUL Stress] Running 4 regimes x 3 variants ({n_workers} workers)...", flush=True)
        stress_recs = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for r in pool.map(_kul_stress_worker, kul_lpt, chunksize=6):
                if r is not None:
                    stress_recs.append(r)
        stress_sum = {}
        for sc in ("long_075s", "ar1_15mm", "pelvis_yaw_10deg", "overconfident_95"):
            stress_sum[sc] = {}
            for v_name, _ in VARIANTS_ELC:
                items = [r[sc][v_name] for r in stress_recs]
                stress_sum[sc][v_name] = {k: float(np.mean([x[k] for x in items])) for k in items[0]}
        payload["kul"]["stress"] = stress_sum
        _save()
        del stress_recs
        gc.collect()

    if "latency" not in payload["kul"] and long_kul is not None:
        payload["kul"]["latency"] = _latency_bench(long_kul, (("100hz", 1, 100.0), ("33hz", 3, 33.333333)))
        _save()
    del kul_tasks, kul_lpt, long_kul
    gc.collect()

    # 2. E-LC (561 bouts, 57 subjects)
    with open("data/E-LC.pkl", "rb") as f:
        elc_data = pickle.load(f)
    elc_tasks, seen_hashes, w_idx, long_elc = [], set(), 0, None
    for s_id in sorted(elc_data.keys()):
        for w_id in sorted(elc_data[s_id].keys()):
            item = elc_data[s_id][w_id]
            p_arr, t_arr = np.asarray(item["pose"]), np.asarray(item["trans"])
            h = hashlib.md5(p_arr[:500].astype(np.float32).tobytes() + t_arr[:500].astype(np.float32).tobytes()).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            if long_elc is None or (len(p_arr) >= 2400 and len(long_elc) < 2400):
                long_elc = smpl_forward_kinematics(p_arr[:2400], t_arr[:2400], j_rest, parents)
            elc_tasks.append((w_idx, s_id, w_id, p_arr, t_arr, float(item.get("fps", 120.0)), j_rest, parents))
            w_idx += 1
    del elc_data
    gc.collect()
    elc_lpt = sorted(elc_tasks, key=lambda x: -len(x[3]))

    elc_q75 = payload["elc"].get("q75_yr_deg_s")
    for v_idx, (v_name, cfg) in enumerate(VARIANTS_ELC):
        if v_name in payload["elc"]["variants"] and elc_q75 is not None:
            print(f"[E-LC {v_idx + 1}/3] Skipping completed `{v_name}`.", flush=True)
            continue
        t_v = time.time()
        print(f"[E-LC {v_idx + 1}/3] Running `{v_name}` ({n_workers} workers)...", flush=True)
        tasks_v = [(t[0], t[1], t[2], t[3], t[4], t[5], cfg, t[6], t[7]) for t in elc_lpt]
        recs = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for bl in pool.map(_elc_single_variant_worker, tasks_v, chunksize=2):
                recs.extend(bl)
        if elc_q75 is None:
            payload["elc"]["n_bouts"] = len(recs)
            payload["elc"]["n_subjects"] = len({r["subj_id"] for r in recs})
            elc_q75 = float(np.percentile([r["peak_yr_deg_s"] for r in recs], 75))
            payload["elc"]["q75_yr_deg_s"] = elc_q75
        payload["elc"]["variants"][v_name] = _summarize_elc_variant(recs, payload["kul"]["zs_mults_by_var"][v_name], elc_q75)
        _save()
        print(f"  Saved `{v_name}` ({time.time() - t_v:.1f}s)", flush=True)
        del recs, tasks_v
        gc.collect()

    if "latency" not in payload["elc"] and long_elc is not None:
        payload["elc"]["latency"] = _latency_bench(long_elc, (("120hz", 1, 120.0), ("30hz", 4, 30.0)))
        _save()

    _print_summary(payload)
    print(f"Saved Item #2 audit -> {out_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
