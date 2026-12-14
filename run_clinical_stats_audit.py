# Reviewer-Proof Clinical Statistics Audit (v2.1 — Classical Hof Outer-Lateral, REML & Mundlak LMM)
# Computes across all 5 methods (Ground-Truth, Spline, CV-Kalman, Gated-CV, Turn-IMM):
#   1) Bout-level Mann-Whitney U
#   2) Subject-level tests (KUL-DT-T: 13 Freezers vs 14 Non-Freezers;
#      E-LC: Paired Wilcoxon & Paired t-test on subjects with BOTH OFF and ON turns)
#   3) Exact Random-Intercept Linear Mixed-Effects Model: y_ij = b0 + b1 * x_ij + u_i + e_ij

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
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, mannwhitneyu, spearmanr, ttest_ind, ttest_rel, wilcoxon

from src.kinematics import load_smpl_skeleton

warnings.filterwarnings("ignore")

METHODS = ("Ground-Truth", "Spline", "CV-Kalman", "Gated-CV", "Turn-IMM")


def _dummy_mc(imm_out, *args, **kwargs):
    """Skips M=500 Monte Carlo draws; deterministic MoS_ML is 100% bit-exact identical."""
    T = len(imm_out["rec_pos"])
    z1 = np.zeros(T, dtype=np.float64)
    z2 = np.zeros((T, 1), dtype=np.float64)
    return {
        "median": z1, "std": z1, "q05": z1, "q95": z1,
        "q025": z1, "q975": z1, "p_unstable": z1, "samples": z2,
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
            "eval_0.7s": {
                "Ground-Truth": res[tag]["gt_min_mos_ml_cm"],
                "Spline": res[tag]["det"]["Spline"]["min_mos_ml_cm"],
                "CV-Kalman": res[tag]["det"]["CV-Kalman"]["min_mos_ml_cm"],
                "Gated-CV": res[tag]["det"]["Gated-CV"]["min_mos_ml_cm"],
                "Turn-IMM": res[tag]["det"]["Turn-IMM"]["min_mos_ml_cm"],
            },
            "turn_3s": {
                "Ground-Truth": res[tag]["gt_min_mos_ml_turn3s_cm"],
                "Spline": res[tag]["det"]["Spline"]["min_mos_ml_turn3s_cm"],
                "CV-Kalman": res[tag]["det"]["CV-Kalman"]["min_mos_ml_turn3s_cm"],
                "Gated-CV": res[tag]["det"]["Gated-CV"]["min_mos_ml_turn3s_cm"],
                "Turn-IMM": res[tag]["det"]["Turn-IMM"]["min_mos_ml_turn3s_cm"],
            },
            "whole_turn": {
                "Ground-Truth": res[tag]["gt_min_mos_ml_whole_cm"],
                "Spline": res[tag]["det"]["Spline"]["min_mos_ml_whole_cm"],
                "CV-Kalman": res[tag]["det"]["CV-Kalman"]["min_mos_ml_whole_cm"],
                "Gated-CV": res[tag]["det"]["Gated-CV"]["min_mos_ml_whole_cm"],
                "Turn-IMM": res[tag]["det"]["Turn-IMM"]["min_mos_ml_whole_cm"],
            },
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
                "eval_0.7s": {
                    "Ground-Truth": r[tag]["gt_min_mos_ml_cm"],
                    "Spline": r[tag]["det"]["Spline"]["min_mos_ml_cm"],
                    "CV-Kalman": r[tag]["det"]["CV-Kalman"]["min_mos_ml_cm"],
                    "Gated-CV": r[tag]["det"]["Gated-CV"]["min_mos_ml_cm"],
                    "Turn-IMM": r[tag]["det"]["Turn-IMM"]["min_mos_ml_cm"],
                },
                "turn_3s": {
                    "Ground-Truth": r[tag]["gt_min_mos_ml_turn3s_cm"],
                    "Spline": r[tag]["det"]["Spline"]["min_mos_ml_turn3s_cm"],
                    "CV-Kalman": r[tag]["det"]["CV-Kalman"]["min_mos_ml_turn3s_cm"],
                    "Gated-CV": r[tag]["det"]["Gated-CV"]["min_mos_ml_turn3s_cm"],
                    "Turn-IMM": r[tag]["det"]["Turn-IMM"]["min_mos_ml_turn3s_cm"],
                },
                "whole_turn": {
                    "Ground-Truth": r[tag]["gt_min_mos_ml_whole_cm"],
                    "Spline": r[tag]["det"]["Spline"]["min_mos_ml_whole_cm"],
                    "CV-Kalman": r[tag]["det"]["CV-Kalman"]["min_mos_ml_whole_cm"],
                    "Gated-CV": r[tag]["det"]["Gated-CV"]["min_mos_ml_whole_cm"],
                    "Turn-IMM": r[tag]["det"]["Turn-IMM"]["min_mos_ml_whole_cm"],
                },
            }
        slim.append(item)
    return slim


def fit_random_intercept_lmm(y: np.ndarray, x: np.ndarray, groups: list[str]) -> dict:
    """
    Exact 1-way Random-Intercept Linear Mixed-Effects Model:
        y_ij = beta_0 + beta_1 * x_ij + u_i + eps_ij,   u_i ~ N(0, sigma_u^2), eps_ij ~ N(0, sigma_e^2)
    Uses exact closed-form Sherman-Morrison block inverses for unbalanced clusters.
    Returns REML beta_1, SE(beta_1), ICC, and exact ML Likelihood Ratio Test (chi2_1) p-value.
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

            sX = np.sum(Xi, axis=0)
            sy = float(np.sum(yi))
            XtWX += Xi.T @ Xi - c * np.outer(sX, sX)
            XtWy += Xi.T @ yi - c * sX * sy
            ytWy += float(np.dot(yi, yi)) - c * sy * sy

        beta = np.linalg.solve(XtWX, XtWy)
        rss = max(ytWy - float(beta @ XtWy), 1e-12)
        if reml:
            _, logdet_XtWX = np.linalg.slogdet(XtWX)
            sigma2 = rss / max(N - p, 1)
            nll = 0.5 * ((N - p) * np.log(2.0 * np.pi * sigma2) + logdet_V + logdet_XtWX + (N - p))
        else:
            sigma2 = rss / N
            nll = 0.5 * (N * np.log(2.0 * np.pi * sigma2) + logdet_V + N)
        cov_beta = sigma2 * np.linalg.inv(XtWX)
        return nll, beta, cov_beta, sigma2

    def _fit(X_mat: np.ndarray, reml: bool = False):
        res = minimize_scalar(
            lambda z: _eval_model(X_mat, np.expm1(z), reml=reml)[0],
            bounds=(0.0, 10.0),
            method="bounded",
        )
        lam_hat = float(np.expm1(res.x))
        nll0 = _eval_model(X_mat, 0.0, reml=reml)[0]
        if nll0 <= res.fun:
            lam_hat = 0.0
        nll, beta, cov_b, sig2 = _eval_model(X_mat, lam_hat, reml=reml)
        return nll, beta, cov_b, sig2, lam_hat

    X1 = np.column_stack([np.ones(N), x])
    X0 = np.ones((N, 1))

    nll1_ml, _, _, _, _ = _fit(X1, reml=False)
    nll0_ml, _, _, _, _ = _fit(X0, reml=False)
    lrt_stat = max(2.0 * (nll0_ml - nll1_ml), 0.0)
    lrt_p = float(chi2.sf(lrt_stat, df=1))

    _, beta_reml, cov_reml, _, lam_reml = _fit(X1, reml=True)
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


def fit_mundlak_within_between_lmm(y: np.ndarray, x: np.ndarray, groups: list[str]) -> dict:
    """
    Exact Mundlak / Begg-Parides Within-Between Random-Intercept LMM:
        y_ij = beta_0 + beta_within * (x_ij - x_bar_i) + beta_between * x_bar_i + u_i + eps_ij
    Separates pure within-subject treatment effect (identified strictly from subjects with both
    OFF and ON bouts) from between-subject baseline confounding across the full unbalanced cohort.
    Uses exact closed-form Sherman-Morrison block inverses (REML estimates + ML LRT p-values).
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    N = len(y)
    g_arr = np.array(groups)
    uniq = sorted(set(groups))
    idx_by_g = [np.where(g_arr == g)[0] for g in uniq]

    x_bar = np.zeros(N, dtype=np.float64)
    for idx in idx_by_g:
        x_bar[idx] = float(np.mean(x[idx]))
    x_within = x - x_bar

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
            sX = np.sum(Xi, axis=0)
            sy = float(np.sum(yi))
            XtWX += Xi.T @ Xi - c * np.outer(sX, sX)
            XtWy += Xi.T @ yi - c * sX * sy
            ytWy += float(np.dot(yi, yi)) - c * sy * sy
        beta = np.linalg.solve(XtWX, XtWy)
        rss = max(ytWy - float(beta @ XtWy), 1e-12)
        if reml:
            _, logdet_XtWX = np.linalg.slogdet(XtWX)
            sigma2 = rss / max(N - p, 1)
            nll = 0.5 * ((N - p) * np.log(2.0 * np.pi * sigma2) + logdet_V + logdet_XtWX + (N - p))
        else:
            sigma2 = rss / N
            nll = 0.5 * (N * np.log(2.0 * np.pi * sigma2) + logdet_V + N)
        cov_beta = sigma2 * np.linalg.inv(XtWX)
        return nll, beta, cov_beta, sigma2

    def _fit(X_mat: np.ndarray, reml: bool = False):
        res = minimize_scalar(
            lambda z: _eval_model(X_mat, np.expm1(z), reml=reml)[0],
            bounds=(0.0, 10.0),
            method="bounded",
        )
        lam_hat = float(np.expm1(res.x))
        nll0 = _eval_model(X_mat, 0.0, reml=reml)[0]
        if nll0 <= res.fun:
            lam_hat = 0.0
        nll, beta, cov_b, sig2 = _eval_model(X_mat, lam_hat, reml=reml)
        return nll, beta, cov_b, sig2, lam_hat

    X_full = np.column_stack([np.ones(N), x_within, x_bar])
    X_no_w = np.column_stack([np.ones(N), x_bar])
    X_no_b = np.column_stack([np.ones(N), x_within])

    nll_full, _, _, _, _ = _fit(X_full, reml=False)
    nll_no_w, _, _, _, _ = _fit(X_no_w, reml=False)
    nll_no_b, _, _, _, _ = _fit(X_no_b, reml=False)
    lrt_w_stat = max(2.0 * (nll_no_w - nll_full), 0.0)
    lrt_b_stat = max(2.0 * (nll_no_b - nll_full), 0.0)

    _, beta_r, cov_r, _, lam_r = _fit(X_full, reml=True)
    bw, seb_w = float(beta_r[1]), float(np.sqrt(cov_r[1, 1]))
    bb, seb_b = float(beta_r[2]), float(np.sqrt(cov_r[2, 2]))
    return {
        "beta_within_cm": bw,
        "se_within_cm": seb_w,
        "lrt_within_chi2": float(lrt_w_stat),
        "lrt_within_p": float(chi2.sf(lrt_w_stat, df=1)),
        "wald_within_p": float(chi2.sf((bw / max(seb_w, 1e-12)) ** 2, df=1)),
        "beta_between_cm": bb,
        "se_between_cm": seb_b,
        "lrt_between_chi2": float(lrt_b_stat),
        "lrt_between_p": float(chi2.sf(lrt_b_stat, df=1)),
        "wald_between_p": float(chi2.sf((bb / max(seb_b, 1e-12)) ** 2, df=1)),
        "icc": float(lam_r / (1.0 + lam_r)),
    }


def main():
    t0 = time.time()
    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")
    n_workers = min(8, os.cpu_count() or 4)

    print(f"[1/2] Auditing KUL-DT-T (data/KUL-DT-T_canonical.pkl) using {n_workers} workers...")
    with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
        kul_raw = pickle.load(f)

    kul_tasks, idx_seed = [], 0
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

    results = {
        "mos_ml_mode": "outer_lateral",
        "strictly_causal": True,
        "outcome_definition": "5th percentile of outer-lateral Hof MoS_ML within the specified turn window (cm)",
        "windows": {},
        "kul_dt_t": {},
        "e_lc": {},
    }

    elc_med = [r for r in elc_recs if r["medication"] in ("off", "on")]
    subjs_off = {r["subj_id"] for r in elc_med if r["medication"] == "off"}
    subjs_on = {r["subj_id"] for r in elc_med if r["medication"] == "on"}
    paired_subjs = sorted(subjs_off & subjs_on)
    paired_set = set(paired_subjs)
    elc_paired = [r for r in elc_med if r["subj_id"] in paired_set]
    n_p_off = sum(1 for r in elc_paired if r["medication"] == "off")
    n_p_on = sum(1 for r in elc_paired if r["medication"] == "on")
    print(
        f"E-LC Medication Structure: {len(subjs_off)} OFF, {len(subjs_on)} ON, "
        f"{len(paired_subjs)} PAIRED subjects ({len(elc_paired)} bouts: {n_p_off} OFF / {n_p_on} ON).\n"
    )

    for win_key, win_lbl in (
        ("eval_0.7s", "0.70 s Mid-Pivot Occ+Reacq Window"),
        ("turn_3s", "3.0 s Peak-Turn Window (+/-1.5 s)"),
        ("whole_turn", "Whole Turn (~5.5 s Clip)"),
    ):
        win_res = {"kul_dt_t": {}, "e_lc": {}}
        for tag, rate_lbl in (("100hz", "100 Hz"), ("33hz", "33.3 Hz")):
            print("=" * 124)
            print(f"KUL-DT-T CLINICAL AUDIT [{win_lbl}] — FREEZER vs. NON-FREEZER ({rate_lbl}, N={len(kul_recs)} turns, 27 subj)")
            print("=" * 124)
            print(f"{'Method':<14} | {'Subj ρ':>6} | {'Subj MAE':>8} | {'Subj MWU p':>10} | {'LMM beta ± SE (cm)':>20} | {'LMM LRT p':>10} | {'ICC':>5}")
            print("-" * 124)
            win_res["kul_dt_t"][tag] = {}
            uniq_k = sorted({r["subj_id"] for r in kul_recs})
            gt_s_k = np.array([np.mean([r[tag][win_key]["Ground-Truth"] for r in kul_recs if r["subj_id"] == s]) for s in uniq_k])
            for m in METHODS:
                y = np.array([r[tag][win_key][m] for r in kul_recs], dtype=np.float64)
                is_f = np.array([1.0 if r["label"] == "freezer" else 0.0 for r in kul_recs], dtype=np.float64)
                subjs = [r["subj_id"] for r in kul_recs]

                _, bout_p = mannwhitneyu(y[is_f == 1], y[is_f == 0], alternative="two-sided")
                sf_vals, snf_vals, all_s = [], [], []
                for s in uniq_k:
                    vals = [r[tag][win_key][m] for r in kul_recs if r["subj_id"] == s]
                    lbl = next(r["label"] for r in kul_recs if r["subj_id"] == s)
                    mv = float(np.mean(vals))
                    all_s.append(mv)
                    (sf_vals if lbl == "freezer" else snf_vals).append(mv)
                all_s = np.array(all_s)
                s_rho = 1.0 if m == "Ground-Truth" else float(spearmanr(gt_s_k, all_s).statistic)
                s_mae = 0.0 if m == "Ground-Truth" else float(np.mean(np.abs(all_s - gt_s_k)))
                _, subj_mwu_p = mannwhitneyu(sf_vals, snf_vals, alternative="two-sided")
                _, subj_t_p = ttest_ind(sf_vals, snf_vals, equal_var=False)

                lmm = fit_random_intercept_lmm(y, is_f, subjs)
                win_res["kul_dt_t"][tag][m] = {
                    "n_freezers": len(sf_vals), "n_nonfreezers": len(snf_vals),
                    "bout_mwu_p": float(bout_p), "subj_mwu_p": float(subj_mwu_p), "subj_welch_p": float(subj_t_p),
                    "subj_freezer_mean": float(np.mean(sf_vals)), "subj_nonfreezer_mean": float(np.mean(snf_vals)),
                    "subj_spearman_vs_gt": s_rho, "subj_mae_vs_gt_cm": s_mae,
                    "lmm": lmm,
                }
                print(
                    f"{m:<14} | {s_rho:6.3f} | {s_mae:5.2f} cm | {subj_mwu_p:10.4g} | "
                    f"{lmm['beta_cm']:+8.2f} ± {lmm['se_cm']:5.2f} cm | {lmm['lrt_p']:10.4g} | {lmm['icc']:5.2f}"
                )
            print("=" * 124 + "\n")

        for tag, rate_lbl in (("120hz", "120 Hz"), ("30hz", "30.0 Hz")):
            print("=" * 136)
            print(f"E-LC CLINICAL AUDIT [{win_lbl}] — OFF vs. ON ({rate_lbl}, Full N={len(elc_med)} | Paired-{len(paired_subjs)} N={len(elc_paired)})")
            print("=" * 136)
            print(
                f"{'Method':<14} | {'Full LMM β±SE (LRT p)':>28} | {'Paired-17 LMM β±SE (LRT p)':>28} | "
                f"{'Mundlak β_w / β_b (p_w / p_b)':>32} | {'Wilc p':>7} | {'Δρ / ΔMAE':>13}"
            )
            print("-" * 136)
            win_res["e_lc"][tag] = {
                "n_total_med_bouts": len(elc_med),
                "n_paired_subjects": len(paired_subjs),
                "n_paired_bouts": len(elc_paired),
                "n_paired_off_bouts": n_p_off,
                "n_paired_on_bouts": n_p_on,
                "n_off_subjects": len(subjs_off),
                "n_on_subjects": len(subjs_on),
                "methods": {},
            }

            gt_p_off = np.array([np.mean([r[tag][win_key]["Ground-Truth"] for r in elc_med if r["subj_id"] == s and r["medication"] == "off"]) for s in paired_subjs])
            gt_p_on = np.array([np.mean([r[tag][win_key]["Ground-Truth"] for r in elc_med if r["subj_id"] == s and r["medication"] == "on"]) for s in paired_subjs])
            gt_delta = gt_p_off - gt_p_on

            for m in METHODS:
                y = np.array([r[tag][win_key][m] for r in elc_med], dtype=np.float64)
                is_off = np.array([1.0 if r["medication"] == "off" else 0.0 for r in elc_med], dtype=np.float64)
                subjs = [r["subj_id"] for r in elc_med]

                y_p = np.array([r[tag][win_key][m] for r in elc_paired], dtype=np.float64)
                is_off_p = np.array([1.0 if r["medication"] == "off" else 0.0 for r in elc_paired], dtype=np.float64)
                subjs_p = [r["subj_id"] for r in elc_paired]

                _, bout_p = mannwhitneyu(y[is_off == 1], y[is_off == 0], alternative="two-sided")
                p_off = np.array([np.mean([r[tag][win_key][m] for r in elc_med if r["subj_id"] == s and r["medication"] == "off"]) for s in paired_subjs])
                p_on = np.array([np.mean([r[tag][win_key][m] for r in elc_med if r["subj_id"] == s and r["medication"] == "on"]) for s in paired_subjs])
                p_delta = p_off - p_on
                _, wilc_p = wilcoxon(p_off, p_on, alternative="two-sided") if len(paired_subjs) >= 5 else (np.nan, np.nan)
                _, pt_p = ttest_rel(p_off, p_on) if len(paired_subjs) >= 5 else (np.nan, np.nan)
                delta_rho = 1.0 if m == "Ground-Truth" else float(spearmanr(gt_delta, p_delta).statistic)
                delta_mae = 0.0 if m == "Ground-Truth" else float(np.mean(np.abs(p_delta - gt_delta)))

                lmm = fit_random_intercept_lmm(y, is_off, subjs)
                lmm_paired = fit_random_intercept_lmm(y_p, is_off_p, subjs_p)
                mundlak = fit_mundlak_within_between_lmm(y, is_off, subjs)

                win_res["e_lc"][tag]["methods"][m] = {
                    "bout_mwu_p": float(bout_p),
                    "paired_wilcoxon_p": float(wilc_p),
                    "paired_t_p": float(pt_p),
                    "paired_diff_off_minus_on_cm": float(np.mean(p_delta)),
                    "paired_diff_sd_cm": float(np.std(p_delta, ddof=1)),
                    "paired_diff_median_cm": float(np.median(p_delta)),
                    "paired_diff_iqr_cm": [float(np.percentile(p_delta, 25)), float(np.percentile(p_delta, 75))],
                    "paired_n_positive_off_gt_on": int(np.sum(p_delta > 0.0)),
                    "paired_delta_spearman_vs_gt": delta_rho,
                    "paired_delta_mae_vs_gt_cm": delta_mae,
                    "lmm": lmm,
                    "lmm_paired17": lmm_paired,
                    "lmm_mundlak": mundlak,
                }
                print(
                    f"{m:<14} | {lmm['beta_cm']:+5.2f}±{lmm['se_cm']:4.2f} ({lmm['lrt_p']:9.3g}) | "
                    f"{lmm_paired['beta_cm']:+5.2f}±{lmm_paired['se_cm']:4.2f} ({lmm_paired['lrt_p']:9.3g}) | "
                    f"{mundlak['beta_within_cm']:+5.2f}/{mundlak['beta_between_cm']:+5.2f} ({mundlak['lrt_within_p']:6.3g}/{mundlak['lrt_between_p']:6.3g}) | "
                    f"{wilc_p:7.4f} | {delta_rho:+6.3f}/{delta_mae:4.2f}"
                )
            print("=" * 136 + "\n")

        results["windows"][win_key] = win_res

    # Backward-compatible top-level mirrors point to eval_0.7s
    results["kul_dt_t"] = results["windows"]["eval_0.7s"]["kul_dt_t"]
    results["e_lc"] = results["windows"]["eval_0.7s"]["e_lc"]

    def _sanitize_json(obj):
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            v = float(obj)
            return None if not np.isfinite(v) else v
        return obj

    out_p = Path("outputs/clinical_stats_audit.json")
    with open(out_p, "w") as f:
        json.dump(_sanitize_json(results), f, indent=2, allow_nan=False)
    print(f"Saved multi-window repeated-measures & LMM audit -> {out_p}")


if __name__ == "__main__":
    main()
