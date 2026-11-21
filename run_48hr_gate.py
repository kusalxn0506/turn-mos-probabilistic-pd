# Updated 48-hour feasibility gate runner with all reviewer fixes (v2.1)
# Note: This is for informational purposes only. For medical advice or diagnosis,
# consult a professional. AI responses may include mistakes.

import pickle
import warnings
from pathlib import Path
import numpy as np
import scipy.interpolate as interp
import matplotlib.pyplot as plt

from src.kinematics import (
    load_smpl_skeleton,
    smpl_forward_kinematics,
    compute_biomechanics,
    lowpass_butterworth,
)

warnings.filterwarnings("ignore")

# Identical 3-joint far-side leg set across ALL baselines (Knee, Ankle, Foot)
LEFT_LEG_JOINTS = [4, 7, 10]
RIGHT_LEG_JOINTS = [5, 8, 11]
CONTRALATERAL_MAP = {4: 5, 7: 8, 10: 11, 5: 4, 8: 7, 11: 10}


def select_subject_stratified_trials(turn_trials: list, n_per_group: int = 12) -> list:
    """Sample 1-2 trials per unique subject rather than taking 10 from Subject P001."""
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


def inject_limb_swap_and_lag(
    joints_ref: np.ndarray,
    mask_frames: np.ndarray,
    occ_joints: list[int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate realistic monocular crossover occlusion with temporally coherent AR(1) confidence:
      1) Initial ~25% of window: brief confidence dip (<0.35) as the legs first cross.
      2) Remaining ~75% of window: detector latches onto the visible contralateral stance leg
         with deceptive high confidence (~0.55-0.75), defeating naive confidence thresholding
         without creating artificial 100 Hz checkerboard masks.
    """
    corrupted = joints_ref.copy()
    conf = np.ones((len(joints_ref), 22), dtype=np.float64)
    t_entry = int(mask_frames[0])
    n_occ = len(mask_frames)

    # Temporally correlated noise per occluded joint (smooth AR(1) drift + confidence)
    for j_occ in occ_joints:
        j_near = CONTRALATERAL_MAP[j_occ]
        c_state = 0.25
        pos_jitter = np.zeros(3, dtype=np.float64)

        for idx, t in enumerate(mask_frames):
            frac = (idx + 1) / max(n_occ, 1)
            alpha = min(1.0, frac / 0.45)

            # Smooth spatial jitter (AR(1) with ~1.5 cm stationary std)
            pos_jitter = 0.85 * pos_jitter + rng.normal(0.0, 0.008, 3)

            corrupted[t, j_occ] = (
                (1.0 - 0.70 * alpha) * joints_ref[t_entry, j_occ]
                + (0.70 * alpha) * joints_ref[t, j_near]
                + pos_jitter
            )

            # Target confidence dips early (<0.35), then locks onto swapped limb (~0.65)
            c_target = 0.22 if frac < 0.25 else 0.65
            c_state = 0.85 * c_state + 0.15 * c_target + rng.normal(0.0, 0.02)
            conf[t, j_occ] = float(np.clip(c_state, 0.05, 0.90))

    return corrupted, conf


def reconstruct_spline(
    joints_obs: np.ndarray,
    valid_mask: np.ndarray,
    occ_joints: list[int],
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Offline non-causal Cubic Spline over frames marked valid (conf >= 0.35)."""
    rec = joints_obs.copy()
    dt = 1.0 / fps
    # Parameterize strictly in seconds so cs(t_all, 1) returns true m/s (not m/frame)
    t_all = np.arange(len(rec), dtype=np.float64) * dt
    vel = np.gradient(lowpass_butterworth(rec, fps, 6.0), dt, axis=0)

    for j in occ_joints:
        v_idx = valid_mask[:, j].copy()
        v_idx[0] = True
        v_idx[-1] = True
        for d in range(3):
            cs = interp.CubicSpline(t_all[v_idx], rec[v_idx, j, d])
            rec[:, j, d] = cs(t_all)
            vel[:, j, d] = cs(t_all, 1)  # Exact analytical velocity in m/s
    return rec, vel


def reconstruct_cv_kalman(
    joints_obs: np.ndarray,
    valid_mask: np.ndarray,
    occ_joints: list[int],
    fps: float,
    sigma_acc: float = 3.5,
    sigma_meas: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Causal Constant-Velocity Kalman Filter starting predict-update at t = 1,
    using Discrete White-Noise Acceleration (DWNA) Q(dt), and outputting direct state velocity.
    Note: Unoccluded joints retain reference-consistent velocities so velocity error isolates
    the 3 occluded joints cleanly.
    """
    rec = joints_obs.copy()
    dt = 1.0 / fps
    vel = np.gradient(lowpass_butterworth(joints_obs, fps, 6.0), dt, axis=0)

    f_mat = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    h_mat = np.array([[1.0, 0.0]], dtype=np.float64)
    # Discrete White-Noise Acceleration (DWNA) Q(dt) — scales consistently across 30 Hz & 100 Hz
    q_mat = (sigma_acc ** 2) * np.array(
        [[(dt ** 4) / 4.0, (dt ** 3) / 2.0], [(dt ** 3) / 2.0, dt ** 2]],
        dtype=np.float64,
    )
    r_base = sigma_meas ** 2

    for j in occ_joints:
        for d in range(3):
            v0 = (joints_obs[1, j, d] - joints_obs[0, j, d]) / dt
            x = np.array([joints_obs[0, j, d], v0], dtype=np.float64)
            p_cov = np.diag([r_base, 0.25])

            rec[0, j, d] = x[0]
            vel[0, j, d] = x[1]

            # Start predict-update loop strictly at t = 1
            for t in range(1, len(rec)):
                x = f_mat @ x
                p_cov = f_mat @ p_cov @ f_mat.T + q_mat

                if valid_mask[t, j]:
                    innov = joints_obs[t, j, d] - x[0]
                    s_val = p_cov[0, 0] + r_base
                    k_gain = p_cov[:, 0] / s_val
                    x = x + k_gain * innov
                    p_cov = (np.eye(2) - np.outer(k_gain, h_mat[0])) @ p_cov

                rec[t, j, d] = x[0]
                vel[t, j, d] = x[1]

    return rec, vel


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

            # Require >= 2.2s so 0.75s clean buffer fits on both sides of 0.50s occlusion
            if len(pose) < int(2.2 * fps):
                continue

            joints = smpl_forward_kinematics(pose, trans, j_rest, parents)
            bio_quick = compute_biomechanics(joints, fps)
            yaw_span_deg = float(np.rad2deg(np.max(bio_quick["yaw"]) - np.min(bio_quick["yaw"])))
            if yaw_span_deg >= 75.0:
                turn_trials.append({
                    "subj_id": subj_id,
                    "walk_id": walk_id,
                    "joints": joints,
                    "bio": bio_quick,
                    "fps": fps,
                    "label": label,
                })

    n_f = sum(1 for t in turn_trials if t["label"] == "freezer")
    n_nf = sum(1 for t in turn_trials if t["label"] == "nonfreezer")
    eval_set = select_subject_stratified_trials(turn_trials, n_per_group=12)
    unique_subjs = len({t["subj_id"] for t in eval_set})
    print(f"Valid Turning Trials (>=75 deg, >=2.2s): {len(turn_trials)} ({n_f} Freezer | {n_nf} Non-Freezer)")
    print(f"Running Subject-Stratified 48-Hr Gate on {len(eval_set)} trials across {unique_subjs} unique subjects...\n")

    method_specs = [
        ("Spline (Clean Mask)", "Offline"),
        ("Spline (Limb-Swap/Lag)", "Offline"),
        ("CV-Kalman (Clean Mask)", "Causal"),
        ("CV-Kalman (Limb-Swap/Lag)", "Causal"),
    ]
    results = {
        name: {
            "mode": mode,
            "occ_mpjpe": [],
            "full_mpjpe": [],
            "vel_occ": [],
            "vel_reacq": [],
            "flip_occ": [],
            "flip_reacq": [],
        }
        for name, mode in method_specs
    }

    rng = np.random.default_rng(42)
    best_case = None
    best_score = -1.0

    for trial in eval_set:
        joints_ref = trial["joints"]
        bio_ref = trial["bio"]
        fps = trial["fps"]
        half_win = int(0.25 * fps)               # 0.50s total occlusion window
        edge_margin = half_win + int(0.75 * fps) # 0.75s clean buffer from clip start/end

        # Locate peak turn rate on 2.5 Hz smoothed yaw
        yaw_rate = bio_ref["yaw_rate"]
        abs_rate = np.abs(yaw_rate)
        peak_t = int(np.argmax(abs_rate[edge_margin:-edge_margin]) + edge_margin)

        # Select far-side swing leg consistently (3 joints) based on turn direction
        occ_joints = LEFT_LEG_JOINTS if yaw_rate[peak_t] < 0 else RIGHT_LEG_JOINTS

        occ_frames = np.arange(peak_t - half_win, peak_t + half_win)
        reacq_frames = np.arange(peak_t + half_win, peak_t + half_win + int(0.20 * fps))

        # 1. Clean Mask validity (True = observed, False = occluded)
        valid_clean = np.ones((len(joints_ref), 22), dtype=bool)
        for j in occ_joints:
            valid_clean[occ_frames, j] = False

        # 2. Limb-Swap/Lag corrupted observations + naive confidence threshold (conf >= 0.35 trusted)
        corrupted_obs, sim_conf = inject_limb_swap_and_lag(joints_ref, occ_frames, occ_joints, rng)
        valid_swap = sim_conf >= 0.35

        runs = [
            ("Spline (Clean Mask)", *reconstruct_spline(joints_ref, valid_clean, occ_joints, fps)),
            ("Spline (Limb-Swap/Lag)", *reconstruct_spline(corrupted_obs, valid_swap, occ_joints, fps)),
            ("CV-Kalman (Clean Mask)", *reconstruct_cv_kalman(joints_ref, valid_clean, occ_joints, fps)),
            ("CV-Kalman (Limb-Swap/Lag)", *reconstruct_cv_kalman(corrupted_obs, valid_swap, occ_joints, fps)),
        ]

        mos_traces = {}
        for name, rec_pos, rec_vel in runs:
            bio_rec = compute_biomechanics(
                rec_pos, fps, joints_vel=rec_vel, floor_y_ref=bio_ref["floor_y"]
            )
            mos_rec = bio_rec["mos"]
            mos_ref = bio_ref["mos"]
            mos_traces[name] = mos_rec

            # Report BOTH Occluded-Joint MPJPE (3 joints) and Full-Body MPJPE (22 joints)
            err_3d = np.linalg.norm(rec_pos[occ_frames] - joints_ref[occ_frames], axis=-1) * 1000.0
            occ_mpjpe = float(np.mean(err_3d[:, occ_joints]))
            full_mpjpe = float(np.mean(err_3d))

            # Separate During-Occlusion vs. Re-Acquisition velocity & decision-flip rates
            v_diff_sq = np.sum((bio_rec["com_vel"][:, [0, 2]] - bio_ref["com_vel"][:, [0, 2]]) ** 2, axis=-1)
            vel_occ = float(np.sqrt(np.mean(v_diff_sq[occ_frames])) * 100.0)
            vel_reacq = float(np.sqrt(np.mean(v_diff_sq[reacq_frames])) * 100.0)

            flip_bool = (mos_rec < 0.0) != (mos_ref < 0.0)
            flip_occ = float(np.mean(flip_bool[occ_frames]) * 100.0)
            flip_reacq = float(np.mean(flip_bool[reacq_frames]) * 100.0)

            r = results[name]
            r["occ_mpjpe"].append(occ_mpjpe)
            r["full_mpjpe"].append(full_mpjpe)
            r["vel_occ"].append(vel_occ)
            r["vel_reacq"].append(vel_reacq)
            r["flip_occ"].append(flip_occ)
            r["flip_reacq"].append(flip_reacq)

        score = results["CV-Kalman (Limb-Swap/Lag)"]["flip_occ"][-1] + results["Spline (Limb-Swap/Lag)"]["flip_occ"][-1]
        if score > best_score:
            best_score = score
            best_case = (trial, occ_frames, reacq_frames, mos_traces)

    print("=" * 116)
    print(f"{'Method':<26} | {'Type':<7} | {'Occ MPJPE':>10} | {'Full MPJPE':>10} | {'Vel (Occ/Reacq)':>17} | {'Flip% (Occ / Reacq)':>20}")
    print("-" * 116)
    for name, _ in method_specs:
        r = results[name]
        print(
            f"{name:<26} | {r['mode']:<7} | "
            f"{np.mean(r['occ_mpjpe']):7.1f} mm | "
            f"{np.mean(r['full_mpjpe']):7.1f} mm | "
            f"{np.mean(r['vel_occ']):5.1f} / {np.mean(r['vel_reacq']):5.1f} cm/s | "
            f"{np.mean(r['flip_occ']):6.1f}% / {np.mean(r['flip_reacq']):6.1f}%"
        )
    print("=" * 116)

    if best_case is not None:
        tr, occ_fr, reacq_fr, m_dict = best_case
        fps = tr["fps"]
        yaw = tr["bio"]["yaw"]
        m_ref = tr["bio"]["mos"]
        t_sec = np.arange(len(m_ref)) / fps

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.0, 6.4), sharex=True)
        ax1.plot(t_sec, np.rad2deg(yaw - yaw[0]), color="black", lw=2.0, label="Unwrapped Pelvis Heading")
        ax1.axvspan(occ_fr[0] / fps, occ_fr[-1] / fps, color="#d62728", alpha=0.18, label="0.50s Pivot Leg Occlusion")
        ax1.axvspan(reacq_fr[0] / fps, reacq_fr[-1] / fps, color="#ff7f0e", alpha=0.15, label="0.20s Re-Acquisition Window")
        ax1.set_ylabel("Turn Angle (deg)")
        ax1.set_title(f"Patched 48-Hr Gate — Subject {tr['subj_id']} ({tr['walk_id']}, Phenotype: {tr['label']})")
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="best", fontsize=8.5)

        ax2.axhline(0.0, color="#d62728", ls="--", lw=1.3, label="Stability Boundary (MoS = 0)")
        ax2.plot(t_sec, m_ref * 100.0, color="black", lw=2.2, label="Ground-Truth Soft-BoS MoS")
        ax2.plot(t_sec, m_dict["Spline (Limb-Swap/Lag)"] * 100.0, color="#1f77b4", ls="-.", lw=1.6, label="Spline (Limb-Swap)")
        ax2.plot(t_sec, m_dict["CV-Kalman (Clean Mask)"] * 100.0, color="#ff7f0e", ls=":", lw=2.0, label="CV-Kalman (Clean Mask)")
        ax2.plot(t_sec, m_dict["CV-Kalman (Limb-Swap/Lag)"] * 100.0, color="#2ca02c", ls="--", lw=1.7, label="CV-Kalman (Limb-Swap)")
        ax2.axvspan(occ_fr[0] / fps, occ_fr[-1] / fps, color="#d62728", alpha=0.18)
        ax2.axvspan(reacq_fr[0] / fps, reacq_fr[-1] / fps, color="#ff7f0e", alpha=0.15)
        ax2.set_ylabel("Margin of Stability (cm)")
        ax2.set_xlabel("Time (s)")
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="best", fontsize=8.5)

        Path("outputs").mkdir(exist_ok=True)
        out_path = Path("outputs/gate_proof_plot_v2.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=220)
        print(f"\nSaved Reviewer-Hardened Proof Figure -> {out_path}")


if __name__ == "__main__":
    main()
