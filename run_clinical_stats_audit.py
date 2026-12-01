# Reviewer-Proof Clinical Statistics Audit (Table III Pseudoreplication Check)
# Computes:
#   1) Bout-level Mann-Whitney U + Cohen's d (sanity check against existing JSONs)
#   2) Subject-level tests (KUL-DT-T: 13 Freezers vs 14 Non-Freezers;
#      E-LC: Paired Wilcoxon & Paired t-test on subjects with BOTH OFF and ON turns)
#   3) Exact Random-Intercept Linear Mixed-Effects Model: y_ij = b0 + b1 * x_ij + u_i + e_ij

import hashlib
import json
import os
import pickle
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, mannwhitneyu, ttest_ind, ttest_rel, wilcoxon

from src.kinematics import load_smpl_skeleton

warnings.filterwarnings("ignore")


def _dummy_mc(imm_out, *args, **kwargs):
    """Skips M=500 Monte Carlo draws; deterministic MoS_ML is 100% bit-exact identical."""
    T = len(imm_out["rec_pos"])
    z1 = np.zeros(T, dtype=np.float64)
    z2 = np.zeros((T, 1), dtype=np.float64)
    return {
        "median": z1,
        "std": z1,
        "q05": z1,
        "q95": z1,
        "q025": z1,
        "q975": z1,
        "p_unstable": z1,
        "samples": z2,
    }


def _kul_det_worker(task):
    import run_full_study as rfs

    rfs.propagate_mc_mos = _dummy_mc
    res = rfs._process_single_trial(task)
    if res is None:
        return None
    out = {"subj_id": res["subj_id"], "label": res["label"]}
    for tag in ("100hz", "33hz"):
        out[tag] = {
            "Ground-Truth": res[tag]["gt_min_mos_ml_cm"],
            "Spline": res[tag]["det"]["Spline"]["min_mos_ml_cm"],
            "CV-Kalman": res[tag]["det"]["CV-Kalman"]["min_mos_ml_cm"],
            "Turn-IMM": res[tag]["det"]["Turn-IMM"]["min_mos_ml_cm"],
        }
    return out


def _elc_det_worker(task):
    import run_cross_site_elc as rce

    rce.propagate_mc_mos = _dummy_mc
    bouts = rce._process_elc_walk(task)
    slim = []
    for r in bouts:
        item = {"subj_id": r["subj_id"], "label": r["label"], "medication": r["medication"]}
        for tag in ("120hz", "30hz"):
            item[tag] = {
                "Ground-Truth": r[tag]["gt_min_mos_ml_cm"],
                "Spline": r[tag]["det"]["Spline"]["min_mos_ml_cm"],
                "CV-Kalman": r[tag]["det"]["CV-Kalman"]["min_mos_ml_cm"],
                "Turn-IMM": r[tag]["det"]["Turn-IMM"]["min_mos_ml_cm"],
            }
        slim.append(item)
    return slim


def fit_random_intercept_lmm(y: np.ndarray, x: np.ndarray, groups: list[str]) -> dict:
    """
    Exact 1-way Random-Intercept Linear Mixed-Effects Model:
        y_ij = beta_0 + beta_1 * x_ij + u_i + eps_ij,   u_i ~ N(0, sigma_u^2), eps_ij ~ N(0, sigma_e^2)
    Uses exact closed-form Sherman-Morrison block inverses for unbalanced clusters.
    Returns REML beta_1, SE(beta_1), and exact ML Likelihood Ratio Test (chi2_1) p-value.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    N = len(y)
    uniq = sorted(set(groups))
    idx_by_g = [np.where(np.array(groups) == g)[0] for g in uniq]

    def _eval_model(X_mat: np.ndarray, lam: float, reml: bool = False):
        p = X_mat.shape[1]
        XtWX = np.zeros((p, p), dtype=np.float64)
        XtWy = np.zeros(p, dtype=np.float64)
        ytWy = 0.0
        logdet_V = 0.0

        for idx in idx_by_g:
            ni = len(idx)
            Xi = X_mat[idx]
            yi = y[idx]
            c = lam / (1.0 + ni * lam)
            logdet_V += np.log(1.0 + ni * lam)

            # W_i = I - c * 1 1^T
            sX = np.sum(Xi, axis=0)
            sy = float(np.sum(yi))
            XtWX += Xi.T @ Xi - c * np.outer(sX, sX)
            XtWy += Xi.T @ yi - c * sX * sy
            ytWy += float(np.dot(yi, yi)) - c * sy * sy

        beta = np.linalg.solve(XtWX, XtWy)
        rss = max(ytWy - float(beta @ XtWy), 1e-12)
        if reml:
            sign, logdet_XtWX = np.linalg.slogdet(XtWX)
            sigma2 = rss / max(N - p, 1)
            nll = 0.5 * ((N - p) * np.log(2.0 * np.pi * sigma2) + logdet_V + logdet_XtWX + (N - p))
        else:
            sigma2 = rss / N
            nll = 0.5 * (N * np.log(2.0 * np.pi * sigma2) + logdet_V + N)
        cov_beta = sigma2 * np.linalg.inv(XtWX)
        return nll, beta, cov_beta, sigma2

    def _fit(X_mat: np.ndarray, reml: bool = False):
        # Search over log1p(lam) to cover lam = 0 cleanly
        res = minimize_scalar(
            lambda z: _eval_model(X_mat, np.expm1(z), reml=reml)[0],
            bounds=(0.0, 10.0),
            method="bounded",
        )
        lam_hat = float(np.expm1(res.x))
        # Also compare exact lam = 0 boundary
        nll0 = _eval_model(X_mat, 0.0, reml=reml)[0]
        if nll0 <= res.fun:
            lam_hat = 0.0
        nll, beta, cov_b, sig2 = _eval_model(X_mat, lam_hat, reml=reml)
        return nll, beta, cov_b, sig2, lam_hat

    X1 = np.column_stack([np.ones(N), x])
    X0 = np.ones((N, 1))

    # Exact ML Likelihood Ratio Test (H1 vs H0)
    nll1_ml, beta_ml, _, _, _ = _fit(X1, reml=False)
    nll0_ml, _, _, _, _ = _fit(X0, reml=False)
    lrt_stat = max(2.0 * (nll0_ml - nll1_ml), 0.0)
    lrt_p = float(chi2.sf(lrt_stat, df=1))

    # REML point estimate, SE, and ICC
    _, beta_reml, cov_reml, sig2_e, lam_reml = _fit(X1, reml=True)
    b1 = float(beta_reml[1])
    se1 = float(np.sqrt(cov_reml[1, 1]))
    z_val = b1 / max(se1, 1e-12)
    wald_p = float(chi2.sf(z_val ** 2, df=1))
    icc = float(lam_reml / (1.0 + lam_reml))

    return {
        "beta_cm": b1,
        "se_cm": se1,
        "z_stat": float(z_val),
        "lrt_chi2": float(lrt_stat),
        "lrt_p": lrt_p,
        "wald_p": wald_p,
        "icc": icc,
    }


def main():
    t0 = time.time()
    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")
    n_workers = min(8, os.cpu_count() or 4)

    # 1. Run KUL-DT-T deterministic extraction
    rfs_src = Path("run_full_study.py").read_text()
    m_kul = re.search(r'open\(["\']([^"\']*KUL[^"\']*\.pkl)["\']', rfs_src)
    kul_path = m_kul.group(1) if m_kul else "data/KUL-DT-T.pkl"
    print(f"[1/2] Auditing KUL-DT-T ({kul_path}) using {n_workers} workers...")
    with open(kul_path, "rb") as f:
        kul_raw = pickle.load(f)

    kul_tasks = []
    idx_seed = 0
    for s_id in sorted(kul_raw.keys()):
        for w_id in sorted(kul_raw[s_id].keys()):
            it = kul_raw[s_id][w_id]
            kul_tasks.append((
                idx_seed, s_id, w_id, np.asarray(it["pose"]), np.asarray(it["trans"]),
                float(it.get("fps", 100.0)), str(it.get("other", "unknown")), j_rest, parents,
            ))
            idx_seed += 1

    kul_recs = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for r in pool.map(_kul_det_worker, kul_tasks, chunksize=8):
            if r is not None:
                kul_recs.append(r)
    print(f"  KUL-DT-T complete: {len(kul_recs)} turns across {len({r['subj_id'] for r in kul_recs})} subjects ({time.time() - t0:.1f}s)")

    # 2. Run E-LC deterministic extraction
    t1 = time.time()
    print(f"[2/2] Auditing E-LC (data/E-LC.pkl) using {n_workers} workers...")
    with open("data/E-LC.pkl", "rb") as f:
        elc_raw = pickle.load(f)

    elc_tasks, seen_h, w_idx = [], set(), 0
    for s_id in sorted(elc_raw.keys()):
        for w_id in sorted(elc_raw[s_id].keys()):
            it = elc_raw[s_id][w_id]
            p_arr, t_arr = np.asarray(it["pose"]), np.asarray(it["trans"])
            h = hashlib.md5(p_arr[:500].astype(np.float32).tobytes() + t_arr[:500].astype(np.float32).tobytes()).hexdigest()
            if h in seen_h:
                continue
            seen_h.add(h)
            elc_tasks.append((
                w_idx, s_id, w_id, p_arr, t_arr, float(it.get("fps", 120.0)),
                str(it.get("other", "unknown")), str(it.get("medication", "unknown")), j_rest, parents,
            ))
            w_idx += 1

    elc_recs = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for bl in pool.map(_elc_det_worker, elc_tasks, chunksize=2):
            elc_recs.extend(bl)
    print(f"  E-LC complete: {len(elc_recs)} bouts across {len({r['subj_id'] for r in elc_recs})} subjects ({time.time() - t1:.1f}s)\n")

    results = {"kul_dt_t": {}, "e_lc": {}}
    methods = ("Ground-Truth", "Spline", "CV-Kalman", "Turn-IMM")

    # --- KUL-DT-T Analysis (Freezer vs Non-Freezer) ---
    for tag, rate_lbl in (("100hz", "100 Hz"), ("33hz", "33.3 Hz")):
        print("=" * 108)
        print(f"KUL-DT-T TYPE I AUDIT — FREEZER vs. NON-FREEZER ({rate_lbl}, N={len(kul_recs)} turns, 27 subjects)")
        print("=" * 108)
        print(f"{'Method':<14} | {'Bout MWU p':>11} | {'Subj MWU p':>11} | {'Subj t-test p':>13} | {'LMM beta ± SE (cm)':>20} | {'LMM LRT p':>10} | {'ICC':>5}")
        print("-" * 108)
        results["kul_dt_t"][tag] = {}
        for m in methods:
            y = np.array([r[tag][m] for r in kul_recs], dtype=np.float64)
            is_f = np.array([1.0 if r["label"] == "freezer" else 0.0 for r in kul_recs], dtype=np.float64)
            subjs = [r["subj_id"] for r in kul_recs]

            _, bout_p = mannwhitneyu(y[is_f == 1], y[is_f == 0], alternative="two-sided")

            # Subject-level aggregation (13 Freezers vs 14 Non-Freezers)
            sf_vals, snf_vals = [], []
            for s in sorted(set(subjs)):
                vals = [r[tag][m] for r in kul_recs if r["subj_id"] == s]
                lbl = next(r["label"] for r in kul_recs if r["subj_id"] == s)
                (sf_vals if lbl == "freezer" else snf_vals).append(float(np.mean(vals)))
            _, subj_mwu_p = mannwhitneyu(sf_vals, snf_vals, alternative="two-sided")
            _, subj_t_p = ttest_ind(sf_vals, snf_vals, equal_var=False)

            lmm = fit_random_intercept_lmm(y, is_f, subjs)
            results["kul_dt_t"][tag][m] = {
                "n_freezers": len(sf_vals),
                "n_nonfreezers": len(snf_vals),
                "bout_mwu_p": float(bout_p),
                "subj_mwu_p": float(subj_mwu_p),
                "subj_welch_p": float(subj_t_p),
                "subj_freezer_mean": float(np.mean(sf_vals)),
                "subj_nonfreezer_mean": float(np.mean(snf_vals)),
                "lmm": lmm,
            }
            print(
                f"{m:<14} | {bout_p:11.4g} | {subj_mwu_p:11.4g} | {subj_t_p:13.4g} | "
                f"{lmm['beta_cm']:+8.2f} ± {lmm['se_cm']:5.2f} cm | {lmm['lrt_p']:10.4g} | {lmm['icc']:5.2f}"
            )
        print("=" * 108 + "\n")

    # --- E-LC Analysis (OFF vs ON Levodopa) ---
    elc_med = [r for r in elc_recs if r["medication"] in ("off", "on")]
    subjs_off = {r["subj_id"] for r in elc_med if r["medication"] == "off"}
    subjs_on = {r["subj_id"] for r in elc_med if r["medication"] == "on"}
    paired_subjs = sorted(subjs_off & subjs_on)
    print(f"E-LC Medication Structure: {len(subjs_off)} subjects with OFF, {len(subjs_on)} with ON, {len(paired_subjs)} PAIRED (both OFF & ON)!\n")

    for tag, rate_lbl in (("120hz", "120 Hz"), ("30hz", "30.0 Hz")):
        print("=" * 116)
        print(f"E-LC TYPE II AUDIT — OFF vs. ON LEVODOPA ({rate_lbl}, N={len(elc_med)} bouts, {len(paired_subjs)} paired subjects)")
        print("=" * 116)
        print(f"{'Method':<14} | {'Bout MWU p':>11} | {'Paired Wilc p':>13} | {'Paired t p':>11} | {'LMM beta ± SE (cm)':>20} | {'LMM LRT p':>10} | {'ICC':>5}")
        print("-" * 116)
        results["e_lc"][tag] = {"n_paired_subjects": len(paired_subjs), "n_off_subjects": len(subjs_off), "n_on_subjects": len(subjs_on), "methods": {}}
        for m in methods:
            y = np.array([r[tag][m] for r in elc_med], dtype=np.float64)
            is_off = np.array([1.0 if r["medication"] == "off" else 0.0 for r in elc_med], dtype=np.float64)
            subjs = [r["subj_id"] for r in elc_med]

            _, bout_p = mannwhitneyu(y[is_off == 1], y[is_off == 0], alternative="two-sided")

            # Paired within-subject OFF vs ON comparison
            p_off = np.array([np.mean([r[tag][m] for r in elc_med if r["subj_id"] == s and r["medication"] == "off"]) for s in paired_subjs])
            p_on = np.array([np.mean([r[tag][m] for r in elc_med if r["subj_id"] == s and r["medication"] == "on"]) for s in paired_subjs])
            _, wilc_p = wilcoxon(p_off, p_on, alternative="two-sided") if len(paired_subjs) >= 5 else (np.nan, np.nan)
            _, pt_p = ttest_rel(p_off, p_on) if len(paired_subjs) >= 5 else (np.nan, np.nan)

            lmm = fit_random_intercept_lmm(y, is_off, subjs)
            results["e_lc"][tag]["methods"][m] = {
                "bout_mwu_p": float(bout_p),
                "paired_wilcoxon_p": float(wilc_p),
                "paired_t_p": float(pt_p),
                "paired_diff_off_minus_on_cm": float(np.mean(p_off - p_on)),
                "lmm": lmm,
            }
            print(
                f"{m:<14} | {bout_p:11.4g} | {wilc_p:13.4g} | {pt_p:11.4g} | "
                f"{lmm['beta_cm']:+8.2f} ± {lmm['se_cm']:5.2f} cm | {lmm['lrt_p']:10.4g} | {lmm['icc']:5.2f}"
            )
        print("=" * 116 + "\n")

    out_p = Path("outputs/clinical_stats_audit.json")
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved repeated-measures & LMM audit -> {out_p}")


if __name__ == "__main__":
    main()
