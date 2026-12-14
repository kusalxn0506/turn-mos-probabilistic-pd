"""
Reproducible Biomechanical Mechanism Audit for Cautious En-Bloc Parkinsonian Turning (v2.2).

Quantifies Ground-Truth turning kinematics across all 1,154 CARE-PD turning bouts
(KUL-DT-T Belgium: 593 turns / 27 subjects; Emory E-LC USA: 561 turns / 57 subjects,
including 17 paired OFF/ON subjects contributing 273 bouts) to verify the biomechanical
mechanism behind larger positive outer-lateral MoS_ML in Freezers and OFF-Levodopa bouts.

Explicitly reports BOTH:
  - Raw unclustered bout means and subject-averaged group means (exact arithmetic diffs)
  - Subject-clustered REML Random-Intercept LMM slopes (beta +/- SE, ML LRT p, ICC)
  - Paired-17 E-LC within-subject LMM and Mundlak within-between decomposition

Outputs strict RFC-8259 JSON to outputs/biomechanical_mechanism_audit.json.
Note: For academic biomechanics research only; not a medical device.
"""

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

import numpy as np

from run_clinical_stats_audit import (
    fit_mundlak_within_between_lmm,
    fit_random_intercept_lmm,
)
from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    J_HEAD,
    J_L_FOOT,
    J_L_SHOULDER,
    J_PELVIS,
    J_R_FOOT,
    J_R_SHOULDER,
    compute_biomechanics,
    compute_hof_mos_ml,
    compute_pelvis_heading,
    load_smpl_skeleton,
    lowpass_butterworth,
    smpl_forward_kinematics,
)

warnings.filterwarnings("ignore")

METRICS = (
    ("hof_mos_ml_p5_eval_cm", "Dynamic Hof MoS_ML p5 (0.7s eval, cm)"),
    ("hof_mos_ml_p5_whole_cm", "Dynamic Hof MoS_ML p5 (whole turn, cm)"),
    ("static_pos_margin_p5_eval_cm", "Static Position-Only Margin p5 (0.7s eval, cm)"),
    ("peak_yaw_rate_dps", "Peak Pelvis Yaw Rate (deg/s)"),
    ("mean_yaw_rate_dps", "Mean Pelvis Yaw Rate (0.7s eval, deg/s)"),
    ("com_speed_cms", "Horizontal CoM Speed (0.7s eval, cm/s)"),
    ("lat_vel_excursion_cm", "Lateral Velocity Term |v_ML|/omega0 (0.7s eval, cm)"),
    ("double_stance_pct", "Double-Limb Support Weight w_LR (0.7s eval, %)"),
    ("shoulder_pelvis_twist_deg", "Axial Shoulder-Pelvis Twist |dpsi| (0.7s eval, deg)"),
)


def _extract_bout_mechanism(joints: np.ndarray, fps: float, eval_fr: np.ndarray, floor_y_ref=None) -> dict:
    """Compute exact Ground-Truth kinematic mechanism descriptors for one turning bout."""
    bio = compute_biomechanics(joints, fps, floor_y_ref=floor_y_ref, compute_convex_mos=False)
    T = len(joints)
    buf = max(int(0.25 * fps), 4)
    full_fr = np.arange(buf, T - buf)

    # Static position-only outer-lateral margin (v_CoM = 0 -> XCoM = CoM)
    bio_static = dict(bio)
    bio_static["xcom_xz"] = bio["com"][:, [0, 2]]
    mos_static = compute_hof_mos_ml(joints, bio_static, mode="outer_lateral")

    # Pelvis heading and lateral velocity excursion |v_ML| / omega_0
    heading_xz = bio["heading_xz"]
    lat_axis = np.stack([heading_xz[:, 1], -heading_xz[:, 0]], axis=-1)
    v_xz = bio["com_vel"][:, [0, 2]]
    com_spd = np.linalg.norm(v_xz, axis=-1)
    v_ml = np.sum(v_xz * lat_axis, axis=-1)
    omega0 = np.asarray(bio["omega0"], dtype=np.float64)
    lat_vel_term = np.abs(v_ml) / omega0

    # Shoulder-pelvis axial twist |wrap(psi_shoulder - psi_pelvis)|
    sh_vec = joints[:, J_L_SHOULDER, [0, 2]] - joints[:, J_R_SHOULDER, [0, 2]]
    psi_sh = np.arctan2(-sh_vec[:, 1], sh_vec[:, 0])
    psi_pel = bio["yaw"]
    dpsi = ((psi_sh - psi_pel + np.pi) % (2.0 * np.pi)) - np.pi
    twist_deg = np.rad2deg(np.abs(dpsi))

    yaw_rate_dps = np.rad2deg(np.abs(bio["yaw_rate"]))
    w_lr_pct = bio["mode_weights"][:, 0] * 100.0

    return {
        "hof_mos_ml_p5_eval_cm": float(np.percentile(bio["mos_ml"][eval_fr], 5) * 100.0),
        "hof_mos_ml_p5_whole_cm": float(np.percentile(bio["mos_ml"][full_fr], 5) * 100.0),
        "static_pos_margin_p5_eval_cm": float(np.percentile(mos_static[eval_fr], 5) * 100.0),
        "peak_yaw_rate_dps": float(np.max(yaw_rate_dps[eval_fr])),
        "mean_yaw_rate_dps": float(np.mean(yaw_rate_dps[eval_fr])),
        "com_speed_cms": float(np.mean(com_spd[eval_fr]) * 100.0),
        "lat_vel_excursion_cm": float(np.mean(lat_vel_term[eval_fr]) * 100.0),
        "double_stance_pct": float(np.mean(w_lr_pct[eval_fr])),
        "shoulder_pelvis_twist_deg": float(np.mean(twist_deg[eval_fr])),
    }


def _kul_worker(args):
    sid, wid, pose, trans, fps, label, j_rest, parents = args
    if len(pose) < int(2.2 * fps):
        return None
    joints = smpl_forward_kinematics(pose, trans, j_rest, parents)
    bio = compute_biomechanics(joints, fps, compute_convex_mos=False)
    if np.rad2deg(np.max(bio["yaw"]) - np.min(bio["yaw"])) < 75.0:
        return None
    hw = int(0.25 * fps)
    em = hw + int(0.75 * fps)
    pk = int(np.argmax(np.abs(bio["yaw_rate"][em:-em])) + em)
    eval_fr = np.arange(pk - hw, pk + hw + int(0.20 * fps))
    rec = _extract_bout_mechanism(joints, fps, eval_fr)
    rec["subj_id"] = sid
    rec["walk_id"] = wid
    rec["label"] = label
    return rec


def _elc_worker(args):
    sid, wid, pose, trans, fps, med, j_rest, parents = args
    wh = int(round(3.0 * fps))
    gd = int(round(3.5 * fps))
    if len(pose) < 2 * gd + 10:
        return []
    jf = smpl_forward_kinematics(pose, trans, j_rest, parents)
    if not bool(np.mean(jf[:, J_HEAD, 1]) > np.mean(jf[:, J_L_FOOT, 1])):
        return []

    walk_floor = float(np.percentile(np.minimum(jf[:, J_L_FOOT, 1], jf[:, J_R_FOOT, 1]), 5))
    th = jf[:, J_HEAD, 1] - jf[:, J_PELVIS, 1]
    ph = jf[:, J_PELVIS, 1] - walk_floor
    com = lowpass_butterworth(np.einsum("j,tjk->tk", DE_LEVA_JOINT_WEIGHTS, jf), fps, 6.0)
    spd = np.linalg.norm(np.gradient(com[:, [0, 2]], 1.0 / fps, axis=0), axis=-1)
    yaw, _ = compute_pelvis_heading(jf)
    yr = np.gradient(lowpass_butterworth(yaw, fps, 2.5), 1.0 / fps)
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
        ev0, ev1 = pk - int(round(0.25 * fps)), pk + int(round(0.45 * fps))
        if (
            span >= 75.0
            and float(np.percentile(th[s0:s1], 5)) >= 0.35
            and float(np.percentile(ph[s0:s1], 5)) >= 0.65
            and float(np.mean(spd[ev0:ev1])) >= 0.10
        ):
            pks.append(pk)
        ar[max(0, pk - int(round(6.0 * fps))) : min(len(ar), pk + int(round(6.0 * fps)))] = 0.0

    bouts = []
    hw = int(round(0.25 * fps))
    reacq = int(round(0.20 * fps))
    for bi, pk in enumerate(sorted(pks)):
        jb = jf[pk - wh : pk + wh]
        eval_fr = np.arange(wh - hw, wh + hw + reacq)
        rec = _extract_bout_mechanism(jb, fps, eval_fr, floor_y_ref=None)
        rec["subj_id"] = sid
        rec["walk_id"] = f"{wid}_turn{bi + 1}"
        rec["medication"] = med
        bouts.append(rec)
    return bouts


def _summarize_metric(recs: list[dict], key: str, x: np.ndarray, groups: list[str], g1_name: str, g0_name: str, include_mundlak: bool = False) -> dict:
    y = np.array([r[key] for r in recs], dtype=np.float64)
    y1, y0 = y[x == 1.0], y[x == 0.0]

    # Subject-averaged means within each group
    s1_vals, s0_vals = [], []
    for s in sorted(set(groups)):
        idx1 = [i for i, g in enumerate(groups) if g == s and x[i] == 1.0]
        idx0 = [i for i, g in enumerate(groups) if g == s and x[i] == 0.0]
        if idx1:
            s1_vals.append(float(np.mean(y[idx1])))
        if idx0:
            s0_vals.append(float(np.mean(y[idx0])))

    lmm = fit_random_intercept_lmm(y, x, groups)
    out = {
        f"{g1_name}_bout_mean": float(np.mean(y1)),
        f"{g1_name}_bout_sd": float(np.std(y1, ddof=1)),
        f"{g0_name}_bout_mean": float(np.mean(y0)),
        f"{g0_name}_bout_sd": float(np.std(y0, ddof=1)),
        "raw_bout_diff": float(np.mean(y1) - np.mean(y0)),
        f"{g1_name}_subj_mean": float(np.mean(s1_vals)),
        f"{g0_name}_subj_mean": float(np.mean(s0_vals)),
        "raw_subj_diff": float(np.mean(s1_vals) - np.mean(s0_vals)),
        "lmm": lmm,
    }
    if include_mundlak:
        out["mundlak"] = fit_mundlak_within_between_lmm(y, x, groups)
    return out


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def main():
    t0 = time.time()
    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")
    n_workers = min(8, os.cpu_count() or 4)

    # 1. KUL-DT-T (593 turns, 27 subjects: Freezer vs Non-Freezer)
    with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
        kul_raw = pickle.load(f)
    ktasks = [
        (sid, wid, np.asarray(it["pose"], dtype=np.float64), np.asarray(it["trans"], dtype=np.float64),
         float(it.get("fps", 100.0)), str(it.get("other", "unknown")), j_rest, parents)
        for sid in sorted(kul_raw.keys())
        for wid, it in sorted(kul_raw[sid].items())
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        kul_recs = [r for r in pool.map(_kul_worker, ktasks, chunksize=8) if r is not None]

    # 2. E-LC (561 turns, 57 subjects: OFF vs ON Levodopa)
    with open("data/E-LC.pkl", "rb") as f:
        elc_raw = pickle.load(f)
    seen_h, etasks = set(), []
    for sid in sorted(elc_raw.keys()):
        for wid, it in sorted(elc_raw[sid].items()):
            p_arr = np.asarray(it["pose"], dtype=np.float64)
            t_arr = np.asarray(it["trans"], dtype=np.float64)
            h = hashlib.md5(p_arr[:500].astype(np.float32).tobytes() + t_arr[:500].astype(np.float32).tobytes()).hexdigest()
            if h in seen_h:
                continue
            seen_h.add(h)
            med = str(it.get("medication", "unknown")).lower()
            if med not in ("off", "on"):
                continue
            etasks.append((sid, wid, p_arr, t_arr, float(it.get("fps", 120.0)), med, j_rest, parents))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        elc_recs = [b for bl in pool.map(_elc_worker, etasks, chunksize=2) for b in bl]

    x_k = np.array([1.0 if r["label"] == "freezer" else 0.0 for r in kul_recs], dtype=np.float64)
    g_k = [r["subj_id"] for r in kul_recs]

    x_e = np.array([1.0 if r["medication"] == "off" else 0.0 for r in elc_recs], dtype=np.float64)
    g_e = [r["subj_id"] for r in elc_recs]
    subjs_off = {r["subj_id"] for r in elc_recs if r["medication"] == "off"}
    subjs_on = {r["subj_id"] for r in elc_recs if r["medication"] == "on"}
    paired_subjs = sorted(subjs_off & subjs_on)
    elc_paired = [r for r in elc_recs if r["subj_id"] in paired_subjs]
    x_ep = np.array([1.0 if r["medication"] == "off" else 0.0 for r in elc_paired], dtype=np.float64)
    g_ep = [r["subj_id"] for r in elc_paired]

    out = {
        "n_kul_turns": len(kul_recs),
        "n_kul_subjects": len(set(g_k)),
        "n_elc_turns": len(elc_recs),
        "n_elc_subjects": len(set(g_e)),
        "n_elc_paired_subjects": len(paired_subjs),
        "n_elc_paired_turns": len(elc_paired),
        "kul_dt_t_100hz": {},
        "e_lc_120hz_full": {},
        "e_lc_120hz_paired17": {},
    }

    print(f"\n=== KUL-DT-T BIOMECHANICAL MECHANISM (N={len(kul_recs)}, {len(set(g_k))} subj) ===")
    print(f"{'Metric':<46s} | {'Raw Frz vs NF (Diff)':>25s} | {'LMM beta +/- SE (LRT p)':>28s}")
    print("-" * 105)
    for k, lbl in METRICS:
        sk = _summarize_metric(kul_recs, k, x_k, g_k, "freezer", "nonfreezer", include_mundlak=False)
        out["kul_dt_t_100hz"][k] = sk
        print(f"{lbl:<46s} | {sk['freezer_bout_mean']:6.2f} vs {sk['nonfreezer_bout_mean']:6.2f} ({sk['raw_bout_diff']:+6.2f}) | {sk['lmm']['beta_cm']:+7.2f} +/- {sk['lmm']['se_cm']:5.2f} ({sk['lmm']['lrt_p']:.2e})")

    print(f"\n=== E-LC 120Hz FULL BIOMECHANICAL MECHANISM (N={len(elc_recs)}, {len(set(g_e))} subj) ===")
    print(f"{'Metric':<46s} | {'Raw OFF vs ON (Diff)':>25s} | {'LMM beta +/- SE (LRT p)':>28s} | {'Paired-17 beta (p)':>22s}")
    print("-" * 130)
    for k, lbl in METRICS:
        se = _summarize_metric(elc_recs, k, x_e, g_e, "off", "on", include_mundlak=True)
        sep = _summarize_metric(elc_paired, k, x_ep, g_ep, "off", "on", include_mundlak=False)
        out["e_lc_120hz_full"][k] = se
        out["e_lc_120hz_paired17"][k] = sep
        print(
            f"{lbl:<46s} | {se['off_bout_mean']:6.2f} vs {se['on_bout_mean']:6.2f} ({se['raw_bout_diff']:+6.2f}) | "
            f"{se['lmm']['beta_cm']:+7.2f} +/- {se['lmm']['se_cm']:5.2f} ({se['lmm']['lrt_p']:.2e}) | "
            f"{sep['lmm']['beta_cm']:+7.2f} ({sep['lmm']['lrt_p']:.2e})"
        )

    out_path = Path("outputs/biomechanical_mechanism_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(_sanitize_json(out), f, indent=2, allow_nan=False)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
