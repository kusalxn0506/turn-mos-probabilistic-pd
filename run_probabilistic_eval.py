# Milestone 2.2: Strictly Causal Probabilistic Hof Outer-Lateral MoS_ML & Hero Figure
# Evaluates Raw Turn-IMM MC vs. Causal LOSO Split Conformal MC on 24 unique CARE-PD subjects
# using Classical Hof (2005/2008) Outer-Lateral MoS_ML and 100% strictly causal estimation.
# Note: For academic research/informational purposes only; not a medical device.

import pickle
import warnings
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.kinematics import (
    load_smpl_skeleton,
    smpl_forward_kinematics,
    compute_biomechanics,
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
)

warnings.filterwarnings("ignore")

SIGMA_MEAS_CLEAN = 0.0035


def select_subject_stratified_trials(turn_trials: list, n_per_group: int = 12) -> list:
    """Sample 1-2 trials per unique subject (balanced across freezer / nonfreezer cohorts)."""
    selected = []
    for target_label in ["freezer", "nonfreezer"]:
        by_subj = {}
        for item in turn_trials:
            if item["label"] == target_label:
                by_subj.setdefault(item["subj_id"], []).append(item)

        group_picks = []
        round_idx = 0
        subj_keys = sorted(by_subj.keys())
        while len(group_picks) < n_per_group and subj_keys:
            added_any = False
            for s_id in subj_keys:
                if round_idx < len(by_subj[s_id]):
                    group_picks.append(by_subj[s_id][round_idx])
                    added_any = True
                    if len(group_picks) >= n_per_group:
                        break
            if not added_any:
                break
            round_idx += 1
        selected.extend(group_picks)
    return selected


def summarize_probabilistic_regime(
    records: list[dict],
    idx_key: str,
    use_conformal: bool = False,
) -> dict:
    """Aggregate PICP-90/95, MPIW-90/95, CRPS, Brier, Flip-Detection AUROC, and Abstention."""
    y_all, med_all = [], []
    lo90_all, hi90_all, lo95_all, hi95_all = [], [], [], []
    p_u_all, u_score_all, crps_all = [], [], []
    cv_flip_all = []

    for rec in records:
        idx = rec[idx_key]
        y_ref = rec["mos_ml_ref"][idx]
        med = rec["mc"]["median"][idx]

        if use_conformal:
            lo90 = rec["conf"]["lo90"][idx]
            hi90 = rec["conf"]["hi90"][idx]
            lo95 = rec["conf"]["lo95"][idx]
            hi95 = rec["conf"]["hi95"][idx]
            p_u = rec["conf"]["p_unstable"][idx]
            u_sc = rec["conf"]["decision_uncert"][idx]
            crps = rec["conf"]["crps"][idx]
        else:
            lo90 = rec["mc"]["q05"][idx]
            hi90 = rec["mc"]["q95"][idx]
            lo95 = rec["mc"]["q025"][idx]
            hi95 = rec["mc"]["q975"][idx]
            p_u = rec["mc"]["p_unstable"][idx]
            u_sc = rec["mc"]["decision_uncert"][idx]
            crps = compute_empirical_crps(rec["mc"]["samples"][idx], y_ref)

        cv_flip = (rec["cv_mos_ml"][idx] < 0.0) != (y_ref < 0.0)

        y_all.append(y_ref)
        med_all.append(med)
        lo90_all.append(lo90)
        hi90_all.append(hi90)
        lo95_all.append(lo95)
        hi95_all.append(hi95)
        p_u_all.append(p_u)
        u_score_all.append(u_sc)
        crps_all.append(crps)
        cv_flip_all.append(cv_flip)

    y_all = np.concatenate(y_all)
    med_all = np.concatenate(med_all)
    lo90_all = np.concatenate(lo90_all)
    hi90_all = np.concatenate(hi90_all)
    lo95_all = np.concatenate(lo95_all)
    hi95_all = np.concatenate(hi95_all)
    p_u_all = np.concatenate(p_u_all)
    u_score_all = np.concatenate(u_score_all)
    crps_all = np.concatenate(crps_all)
    cv_flip_all = np.concatenate(cv_flip_all)

    y_unstable = (y_all < 0.0).astype(np.float64)
    imm_flip = (med_all < 0.0) != (y_all < 0.0)

    picp90 = float(np.mean((y_all >= lo90_all) & (y_all <= hi90_all)) * 100.0)
    picp95 = float(np.mean((y_all >= lo95_all) & (y_all <= hi95_all)) * 100.0)
    mpiw90 = float(np.mean(hi90_all - lo90_all) * 100.0)
    mpiw95 = float(np.mean(hi95_all - lo95_all) * 100.0)
    crps_cm = float(np.mean(crps_all) * 100.0)
    brier_mc = float(np.mean((p_u_all - y_unstable) ** 2))
    brier_cv = float(np.mean(cv_flip_all))

    auroc_flip = compute_roc_auc(imm_flip, u_score_all)
    auprc_flip = compute_pr_auc(imm_flip, u_score_all)
    raw_flip_frac = float(np.mean(imm_flip))
    auprc_lift = float(auprc_flip / raw_flip_frac) if (raw_flip_frac > 0.0 and not np.isnan(auprc_flip)) else float("nan")

    flagged = (lo90_all < 0.0) & (hi90_all > 0.0)
    accepted = ~flagged
    flag_rate = float(np.mean(flagged) * 100.0)
    raw_flip_rate = float(raw_flip_frac * 100.0)
    residual_flip = float(np.mean(imm_flip[accepted]) * 100.0) if np.any(accepted) else 0.0

    return {
        "picp90": picp90,
        "picp95": picp95,
        "mpiw90": mpiw90,
        "mpiw95": mpiw95,
        "crps_cm": crps_cm,
        "brier_mc": brier_mc,
        "brier_cv": brier_cv,
        "auroc_flip": auroc_flip,
        "auprc_flip": auprc_flip,
        "auprc_lift": auprc_lift,
        "raw_flip": raw_flip_rate,
        "flag_rate": flag_rate,
        "residual_flip": residual_flip,
    }


def apply_causal_loso_conformal(records: list[dict]) -> None:
    """
    Leave-One-Subject-Out (LOSO) normalized split conformal calibration conditioned strictly
    on the filter's causal `disturbed_mask` (zero oracle occlusion label or subject leakage).
    Uses unclamped spread_mult = k90 / 1.64485 so both visible and occluded densities calibrate.
    """
    n_subj = len(records)
    sigma_floor = 0.003

    for i in range(n_subj):
        scores_clean, scores_dist = [], []
        for j in range(n_subj):
            if j == i:
                continue
            r_j = records[j]
            resid = np.abs(r_j["mos_ml_ref"] - r_j["mc"]["median"])
            scale = np.maximum(r_j["mc"]["std"], sigma_floor)
            s_norm = resid / scale
            d_mask = r_j["disturbed_mask"]
            vis_clean = r_j["vis_frames"][~d_mask[r_j["vis_frames"]]]
            if len(vis_clean) > 0:
                scores_clean.append(s_norm[vis_clean][::5])
            if np.any(d_mask):
                scores_dist.append(s_norm[d_mask])

        sc_clean = np.concatenate(scores_clean)
        sc_dist = np.concatenate(scores_dist)

        def _conf_q(arr: np.ndarray, alpha: float) -> float:
            n = len(arr)
            level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
            return float(np.quantile(arr, level))

        q90_c, q95_c = _conf_q(sc_clean, 0.10), _conf_q(sc_clean, 0.05)
        q90_d, q95_d = _conf_q(sc_dist, 0.10), _conf_q(sc_dist, 0.05)

        r_i = records[i]
        d_i = r_i["disturbed_mask"]
        med_i = r_i["mc"]["median"]
        std_i = np.maximum(r_i["mc"]["std"], sigma_floor)

        k90 = np.where(d_i, q90_d, q90_c)
        k95 = np.where(d_i, q95_d, q95_c)

        lo90 = med_i - k90 * std_i
        hi90 = med_i + k90 * std_i
        lo95 = med_i - k95 * std_i
        hi95 = med_i + k95 * std_i

        # Unclamped scale factor ensures calibrated probabilities match calibrated intervals in both regimes
        spread_mult = k90 / 1.64485
        cal_samples = med_i[:, None] + spread_mult[:, None] * (r_i["mc"]["samples"] - med_i[:, None])
        p_u_cal = np.mean(cal_samples < 0.0, axis=1)
        u_sc_cal = 1.0 - np.abs(2.0 * p_u_cal - 1.0)
        crps_cal = compute_empirical_crps(cal_samples, r_i["mos_ml_ref"])

        r_i["conf"] = {
            "lo90": lo90,
            "hi90": hi90,
            "lo95": lo95,
            "hi95": hi95,
            "p_unstable": p_u_cal,
            "decision_uncert": u_sc_cal,
            "crps": crps_cal,
        }


def main():
    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")
    with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
        dataset = pickle.load(f)

    turn_trials = []
    for subj_id, walks in dataset.items():
        for walk_id, item in walks.items():
            pose = np.asarray(item["pose"])
            trans = np.asarray(item["trans"])
            fps = float(item.get("fps", 100.0))
            label = str(item.get("other", "unknown"))

            if len(pose) < int(2.2 * fps):
                continue

            joints = smpl_forward_kinematics(pose, trans, j_rest, parents)
            bio_ref = compute_biomechanics(joints, fps, compute_convex_mos=False)
            yaw_span_deg = float(np.rad2deg(np.max(bio_ref["yaw"]) - np.min(bio_ref["yaw"])))
            if yaw_span_deg >= 75.0:
                turn_trials.append({
                    "subj_id": subj_id,
                    "walk_id": walk_id,
                    "joints": joints,
                    "bio": bio_ref,
                    "fps": fps,
                    "label": label,
                })

    eval_set = select_subject_stratified_trials(turn_trials, n_per_group=12)
    unique_subjs = len({t["subj_id"] for t in eval_set})
    print(f"Running Strictly Causal Hof Outer-Lateral MC (M=500) on {len(eval_set)} trials ({unique_subjs} unique subjects)...")

    rng = np.random.default_rng(42)
    records = []

    for idx_t, trial in enumerate(eval_set):
        joints_ref = trial["joints"]
        bio_ref = trial["bio"]
        fps = trial["fps"]
        half_win = int(0.25 * fps)
        edge_margin = half_win + int(0.75 * fps)

        yaw_rate = bio_ref["yaw_rate"]
        peak_t = int(np.argmax(np.abs(yaw_rate[edge_margin:-edge_margin])) + edge_margin)
        occ_joints = LEFT_LEG_JOINTS if yaw_rate[peak_t] < 0 else RIGHT_LEG_JOINTS

        occ_frames = np.arange(peak_t - half_win, peak_t + half_win)
        reacq_frames = np.arange(peak_t + half_win, peak_t + half_win + int(0.20 * fps))
        eval_frames = np.concatenate([occ_frames, reacq_frames])

        vis_mask = np.ones(len(joints_ref), dtype=bool)
        vis_mask[eval_frames] = False
        vis_mask[: int(0.25 * fps)] = False
        vis_mask[-int(0.25 * fps) :] = False
        vis_frames = np.where(vis_mask)[0]

        corrupted_obs, conf_swap = inject_limb_swap_and_lag(joints_ref, occ_frames, occ_joints, rng)

        # Strictly causal Turn-IMM + M=500 Hof Outer-Lateral MC (zero oracle floor_y / l_pend!)
        imm_swap = reconstruct_turn_aware_imm(corrupted_obs, conf_swap, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
        mc_out = propagate_mc_mos(imm_swap, n_samples=500, sigma_meas=SIGMA_MEAS_CLEAN, seed=100 + idx_t)

        # Strictly causal World CV-Kalman baseline
        cv_out = reconstruct_world_cv_kalman_causal(corrupted_obs, conf_swap, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
        cv_bio = compute_biomechanics(
            cv_out["rec_pos"], fps, joints_vel=cv_out["rec_vel"],
            floor_y_ref=cv_out["floor_y_causal"], l_pend_ref=cv_out["l_pend_causal"],
            compute_convex_mos=False,
        )

        records.append({
            "trial": trial,
            "occ_frames": occ_frames,
            "reacq_frames": reacq_frames,
            "eval_frames": eval_frames,
            "vis_frames": vis_frames,
            "mos_ml_ref": bio_ref["mos_ml"],
            "imm": imm_swap,
            "mc": mc_out,
            "cv_mos_ml": cv_bio["mos_ml"],
            "disturbed_mask": causal_disturbed_mask(imm_swap["gated_mask"], tail_frames=int(0.20 * fps)),
        })

    apply_causal_loso_conformal(records)

    print("\n" + "=" * 126)
    print("MILESTONE 2.2: STRICTLY CAUSAL HOF OUTER-LATERAL PROBABILISTIC MoS_ML (Limb-Swap/Lag, 24 Unique Subjects)")
    print("=" * 126)
    print(
        f"{'Method & Regime':<33} | {'PICP 90/95':>12} | {'MPIW 90/95':>12} | {'CRPS':>7} | "
        f"{'Brier (CV->MC)':>15} | {'ROC / PR':>11} | {'Flip: Raw->Safe (Flag%)':>23}"
    )
    print("-" * 128)

    for label, key, use_c in (
        ("Raw Turn-IMM MC (Visible)", "vis_frames", False),
        ("Raw Turn-IMM MC (Occ+Reacq)", "eval_frames", False),
        ("LOSO Conformal MC (Visible)", "vis_frames", True),
        ("LOSO Conformal MC (Occ+Reacq)", "eval_frames", True),
        ("LOSO Conformal MC (Occ Only)", "occ_frames", True),
    ):
        s = summarize_probabilistic_regime(records, key, use_conformal=use_c)
        print(
            f"{label:<33} | "
            f"{s['picp90']:5.1f}/{s['picp95']:5.1f}% | "
            f"{s['mpiw90']:4.1f}/{s['mpiw95']:4.1f} cm | "
            f"{s['crps_cm']:4.2f} cm | "
            f"{s['brier_cv']:.3f} -> {s['brier_mc']:.3f} | "
            f"{s['auroc_flip']:5.3f}/{s['auprc_flip']:5.3f} | "
            f"{s['raw_flip']:4.1f}% -> {s['residual_flip']:4.1f}% ({s['flag_rate']:4.1f}%)"
        )
    print("=" * 128)

    # Select clean, glitch-free illustrative turn where genuine mid-pivot instability occurs
    plot_rec = None
    best_vis_score = -1e9
    for rec in records:
        if float(np.max(np.abs(np.diff(rec["trial"]["bio"]["yaw"])))) > 0.35:
            continue
        ev = rec["eval_frames"]
        vis = rec["vis_frames"]
        y_ev = rec["mos_ml_ref"][ev]
        lo_ev = rec["conf"]["lo90"][ev]
        hi_ev = rec["conf"]["hi90"][ev]
        lo_v = rec["conf"]["lo90"][vis]
        hi_v = rec["conf"]["hi90"][vis]
        near_zero = 2.0 if np.min(y_ev) < 0.0 else (1.0 if np.min(y_ev) < 0.03 else 0.0)
        cov_ev = float(np.mean((y_ev >= lo_ev) & (y_ev <= hi_ev)))
        flag_ev = float(np.mean((lo_ev < 0.0) & (hi_ev > 0.0)))
        flag_vis = float(np.mean((lo_v < 0.0) & (hi_v > 0.0)))
        vis_score = near_zero + cov_ev + 1.5 * flag_ev - 2.0 * flag_vis
        if vis_score > best_vis_score:
            best_vis_score = vis_score
            plot_rec = rec

    if plot_rec is not None:
        tr = plot_rec["trial"]
        fps = tr["fps"]
        t_sec = np.arange(len(plot_rec["mos_ml_ref"])) / fps
        occ_fr = plot_rec["occ_frames"]
        reacq_fr = plot_rec["reacq_frames"]

        m_ref = plot_rec["mos_ml_ref"] * 100.0
        m_med = plot_rec["mc"]["median"] * 100.0
        m_cv = plot_rec["cv_mos_ml"] * 100.0
        lo90 = plot_rec["conf"]["lo90"] * 100.0
        hi90 = plot_rec["conf"]["hi90"] * 100.0
        lo95 = plot_rec["conf"]["lo95"] * 100.0
        hi95 = plot_rec["conf"]["hi95"] * 100.0
        p_u = plot_rec["conf"]["p_unstable"]
        flagged = (plot_rec["conf"]["lo90"] < 0.0) & (plot_rec["conf"]["hi90"] > 0.0)

        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(10.5, 8.4), sharex=True, gridspec_kw={"height_ratios": [0.9, 1.65, 1.0]}
        )

        ax1.plot(t_sec, np.rad2deg(tr["bio"]["yaw"] - tr["bio"]["yaw"][0]), color="black", lw=1.9, label="Pelvis Heading (deg)")
        ax1.axvspan(occ_fr[0] / fps, occ_fr[-1] / fps, color="#d62728", alpha=0.16, label="0.50 s Limb-Swap Occlusion")
        ax1.axvspan(reacq_fr[0] / fps, reacq_fr[-1] / fps, color="#ff7f0e", alpha=0.14, label="0.20 s Re-Acquisition")
        ax1.set_ylabel("Turn Angle (deg)")
        ax1.set_title(
            f"Strictly Causal Conformal Hof Outer-Lateral MoS — Subject {tr['subj_id']} ({tr['walk_id']}, {tr['label']})",
            fontsize=11.3,
        )
        ax1.grid(True, alpha=0.25)
        ax1_r = ax1.twinx()
        ax1_r.fill_between(
            t_sec, 0.0, plot_rec["imm"]["pelvis"]["turn_prob"],
            color="#9467bd", alpha=0.18, label=r"IMM Turn Prob $\mu_2$"
        )
        ax1_r.set_ylabel(r"Turn Prob $\mu_2$", color="#6a3d9a")
        ax1_r.set_ylim(0.0, 1.05)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, framealpha=0.92)

        ax2.axhline(0.0, color="#d62728", ls="--", lw=1.2, label=r"Outer-Lateral Boundary ($\mathrm{MoS}_{\mathrm{ML}} = 0$)")
        ax2.fill_between(t_sec, lo95, hi95, color="#2ca02c", alpha=0.16, label="95% Conformal MC Interval")
        ax2.fill_between(t_sec, lo90, hi90, color="#2ca02c", alpha=0.28, label="90% Conformal MC Interval")
        ax2.plot(t_sec, m_ref, color="black", lw=2.0, label=r"Ground-Truth Hof $\mathrm{MoS}_{\mathrm{ML}}$")
        ax2.plot(t_sec, m_cv, color="#ff7f0e", lw=1.4, ls=":", alpha=0.9, label="Causal CV-Kalman (Swapped)")
        ax2.plot(t_sec, m_med, color="#1b7837", lw=1.8, ls="-", label="Turn-IMM MC Median (Causal)")
        ax2.axvspan(occ_fr[0] / fps, occ_fr[-1] / fps, color="#d62728", alpha=0.14)
        ax2.axvspan(reacq_fr[0] / fps, reacq_fr[-1] / fps, color="#ff7f0e", alpha=0.12)
        ax2.set_ylabel(r"Outer-Lateral $\mathrm{MoS}_{\mathrm{ML}}$ (cm)")
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="lower left", fontsize=8.0, ncol=2, framealpha=0.92)

        ax3.fill_between(
            t_sec, 0.0, 1.0, where=flagged, color="#ffbf00", alpha=0.30, label="Flagged Uncertain (90% CI straddles 0)"
        )
        ax3.plot(
            t_sec, (plot_rec["mos_ml_ref"] < 0.0).astype(float),
            color="black", ls=":", lw=1.4, label=r"True Lateral Exceedance ($\mathrm{MoS}_{\mathrm{ML}} < 0$)"
        )
        ax3.plot(
            t_sec, p_u, color="#6a3d9a", lw=2.0,
            label=r"Predicted Risk $P(\mathrm{MoS}_{\mathrm{ML}} < 0 \mid \mathbf{z}_{1:t})$"
        )
        ax3.axvspan(occ_fr[0] / fps, occ_fr[-1] / fps, color="#d62728", alpha=0.12)
        ax3.set_ylabel(r"$P(\mathrm{MoS}_{\mathrm{ML}} < 0)$")
        ax3.set_xlabel("Time (s)")
        ax3.set_ylim(-0.05, 1.08)
        ax3.grid(True, alpha=0.25)
        ax3.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.26),
            fontsize=8.3, ncol=3, frameon=True, framealpha=0.95
        )

        Path("outputs").mkdir(exist_ok=True)
        out_path = Path("outputs/mc_probabilistic_mos.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"\nSaved Publication Probabilistic Figure -> {out_path}")


if __name__ == "__main__":
    main()
