# Milestone 3.3 (v2.0): Single-Core True Frame-by-Frame Streaming Latency & Causality Verification
# Verifies bit-exact causality invariance (0.0 future leakage) and measures exact single-frame
# online streaming latency (TurnIMMOnlineTracker.step + propagate_mc_mos_frame + conformal gate).

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import pickle
import platform
import time
import warnings
from pathlib import Path

import numpy as np

from src.kinematics import (
    compute_pelvis_heading,
    load_smpl_skeleton,
    lowpass_butterworth,
    smpl_forward_kinematics,
)
from src.imm_filter import (
    LEG_JOINTS,
    TurnIMMOnlineTracker,
    reconstruct_turn_aware_imm,
    reconstruct_world_cv_kalman_causal,
)
from src.mc_mos import propagate_mc_mos, propagate_mc_mos_frame
from src.corruption import (
    LEFT_LEG_JOINTS,
    RIGHT_LEG_JOINTS,
    inject_limb_swap_and_lag,
)

warnings.filterwarnings("ignore")

SIGMA_MEAS_CLEAN = 0.0035
SIGMA_FLOOR = 0.003
N_TRIALS_BENCH = 20
N_WARMUP = 2


def verify_bit_exact_causality(obs: np.ndarray, conf: np.ndarray, fps: float) -> dict:
    """Assert bit-exact zero future leakage across Turn-IMM, MC-MoS, and Gated World CV-Kalman."""
    t_cut = len(obs) // 2
    obs_pert = obs.copy()
    obs_pert[t_cut + 1 :] += 99.0
    conf_pert = conf.copy()
    conf_pert[t_cut + 1 :] = 0.05

    a = reconstruct_turn_aware_imm(obs, conf, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
    b = reconstruct_turn_aware_imm(obs_pert, conf_pert, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
    imm_diff = max(
        float(np.max(np.abs(a[k][: t_cut + 1] - b[k][: t_cut + 1])))
        for k in ("rec_pos", "rec_vel", "local_covs", "floor_y_causal", "l_pend_causal")
    )

    mca = propagate_mc_mos(a, n_samples=200, seed=42)
    mcb = propagate_mc_mos(b, n_samples=200, seed=42)
    mc_diff = max(
        float(np.max(np.abs(mca[k][: t_cut + 1] - mcb[k][: t_cut + 1])))
        for k in ("median", "std", "p_unstable")
    )

    cva = reconstruct_world_cv_kalman_causal(obs, conf, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN, use_tier2_gate=True, coast_tau=0.14)
    cvb = reconstruct_world_cv_kalman_causal(obs_pert, conf_pert, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN, use_tier2_gate=True, coast_tau=0.14)
    cv_diff = max(
        float(np.max(np.abs(cva[k][: t_cut + 1] - cvb[k][: t_cut + 1])))
        for k in ("rec_pos", "rec_vel", "floor_y_causal", "l_pend_causal")
    )

    assert imm_diff == 0.0 and mc_diff == 0.0 and cv_diff == 0.0, (
        f"Causality leak detected: imm={imm_diff}, mc={mc_diff}, cv={cv_diff}"
    )
    return {"imm_max_diff": imm_diff, "mc_max_diff": mc_diff, "cv_max_diff": cv_diff, "verified": True}


def load_benchmark_clips(n_clips: int = N_TRIALS_BENCH + N_WARMUP) -> list[dict]:
    """Loads real 120 Hz turning clips from native E-LC.pkl for streaming timing."""
    j_rest, parents = load_smpl_skeleton("models/smpl/SMPL_NEUTRAL.pkl")
    with open("data/E-LC.pkl", "rb") as f:
        d = pickle.load(f)

    clips = []
    seed = 777
    for s_id in sorted(d.keys()):
        if len(clips) >= n_clips:
            break
        w_id = sorted(d[s_id].keys())[0]
        it = d[s_id][w_id]
        pose = np.asarray(it["pose"])
        trans = np.asarray(it["trans"])
        fps = float(it.get("fps", 120.0))
        guard = int(round(3.5 * fps))
        wh = int(round(3.0 * fps))
        if len(pose) < 2 * guard + 10:
            continue

        j_full = smpl_forward_kinematics(pose, trans, j_rest, parents)
        yaw_full, _ = compute_pelvis_heading(j_full)
        yr = np.gradient(lowpass_butterworth(yaw_full, fps, 2.5), 1.0 / fps)
        ar = np.abs(yr).copy()
        ar[:guard] = 0.0
        ar[-guard:] = 0.0
        pk = int(np.argmax(ar))

        j_120 = j_full[pk - wh : pk + wh]
        half_occ = int(round(0.25 * fps))
        occ_joints = LEFT_LEG_JOINTS if yr[pk] < 0 else RIGHT_LEG_JOINTS
        occ_120 = np.arange(wh - half_occ, wh + half_occ)

        obs_120, conf_120 = inject_limb_swap_and_lag(
            j_120, occ_120, occ_joints, np.random.default_rng(seed)
        )
        seed += 1

        clips.append({"id": f"{s_id}/{w_id}", "obs_120": obs_120, "conf_120": conf_120, "fps_native": fps})
    return clips


def benchmark_rate(clips: list[dict], stride: int, mults: tuple[float, float, float, float]) -> dict:
    q90_c, q95_c, q90_d, q95_d = mults
    records = {
        "cv_kalman": [],
        "turn_imm": [],
        "mc_100": [],
        "mc_250": [],
        "mc_500": [],
        "conformal_gate": [],
        "end_to_end_100": [],
        "end_to_end_250": [],
        "end_to_end_500": [],
    }
    total_frames = 0

    for idx, clip in enumerate(clips):
        fps = clip["fps_native"] / float(stride)
        j_obs = clip["obs_120"][::stride]
        c_obs = clip["conf_120"][::stride]
        n_fr = len(j_obs)
        tail = max(int(round(0.20 * fps)), 3)

        # 1. Strictly Causal World CV-Kalman baseline
        t0 = time.perf_counter()
        _ = reconstruct_world_cv_kalman_causal(j_obs, c_obs, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
        dt_cv = (time.perf_counter() - t0) * 1000.0 / n_fr

        # 2. True Frame-by-Frame Streaming Turn-IMM (TurnIMMOnlineTracker.step)
        tracker = TurnIMMOnlineTracker(fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
        frame_outs = []
        t0 = time.perf_counter()
        for t in range(n_fr):
            frame_outs.append(tracker.step(j_obs[t], c_obs[t]))
        dt_imm = (time.perf_counter() - t0) * 1000.0 / n_fr

        # 3. True Frame-by-Frame Streaming MC-MoS (M in {100, 250, 500})
        dt_mc = {}
        mc_last_list = []
        for m_val in (100, 250, 500):
            rng = np.random.default_rng(9000 + idx * 10 + m_val)
            outs_m = []
            t0 = time.perf_counter()
            for t in range(n_fr):
                outs_m.append(propagate_mc_mos_frame(frame_outs[t], n_samples=m_val, rng=rng))
            dt_mc[m_val] = (time.perf_counter() - t0) * 1000.0 / n_fr
            mc_last_list = outs_m

        # 4. True Frame-by-Frame Streaming Causal Disturbed Counter + Conformal Gate
        countdown = 0
        t0 = time.perf_counter()
        for t in range(n_fr):
            if np.any(frame_outs[t]["gated"][LEG_JOINTS]):
                countdown = tail
                dm_t = True
            elif countdown > 0:
                dm_t = True
                countdown -= 1
            else:
                dm_t = False
            k90 = q90_d if dm_t else q90_c
            k95 = q95_d if dm_t else q95_c
            sd = max(mc_last_list[t]["std"], SIGMA_FLOOR)
            med = mc_last_list[t]["median"]
            lo90, hi90 = med - k90 * sd, med + k90 * sd
            _ = (med - k95 * sd, med + k95 * sd, (lo90 < 0.0) and (hi90 > 0.0))
        dt_conf = (time.perf_counter() - t0) * 1000.0 / n_fr

        if idx < N_WARMUP:
            continue

        total_frames += n_fr
        records["cv_kalman"].append(dt_cv)
        records["turn_imm"].append(dt_imm)
        records["mc_100"].append(dt_mc[100])
        records["mc_250"].append(dt_mc[250])
        records["mc_500"].append(dt_mc[500])
        records["conformal_gate"].append(dt_conf)
        records["end_to_end_100"].append(dt_imm + dt_mc[100] + dt_conf)
        records["end_to_end_250"].append(dt_imm + dt_mc[250] + dt_conf)
        records["end_to_end_500"].append(dt_imm + dt_mc[500] + dt_conf)

    summary = {"fps": clips[0]["fps_native"] / float(stride), "n_clips": N_TRIALS_BENCH, "total_frames": total_frames, "stages": {}}
    for k, vals in records.items():
        arr = np.asarray(vals, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        summary["stages"][k] = {
            "mean_ms_per_frame": mean_ms,
            "median_ms_per_frame": float(np.median(arr)),
            "p95_ms_per_frame": float(np.percentile(arr, 95)),
            "throughput_hz": float(1000.0 / max(mean_ms, 1e-9)),
        }
    return summary


def main():
    print(f"Loading {N_TRIALS_BENCH + N_WARMUP} real E-LC turning clips ({N_WARMUP} warmup + {N_TRIALS_BENCH} timed)...")
    clips = load_benchmark_clips()

    causality = verify_bit_exact_causality(clips[0]["obs_120"], clips[0]["conf_120"], clips[0]["fps_native"])
    print(f"[PASS] Bit-exact causality invariance verified: {causality}")

    res_120 = benchmark_rate(clips, stride=1, mults=(1.12, 1.45, 2.39, 3.18))
    res_30 = benchmark_rate(clips, stride=4, mults=(1.01, 1.23, 1.96, 2.55))

    out = {
        "hardware": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "threads": 1,
        },
        "causality_audit": causality,
        "120hz": res_120,
        "30hz": res_30,
    }

    for tag, res, budget in (("120 Hz MoCap", res_120, 1000.0 / 120.0), ("30.0 Hz Clinical Video", res_30, 1000.0 / 30.0)):
        print("\n" + "=" * 94)
        print(f"SINGLE-CORE TRUE STREAMING LATENCY — {tag} (Budget: {budget:.2f} ms/fr | {res['total_frames']} frames)")
        print("=" * 94)
        print(f"{'Stage / Pipeline':<24} | {'Mean (ms/fr)':>13} | {'Median':>10} | {'P95':>10} | {'Throughput':>12} | {'RT Headroom':>11}")
        print("-" * 94)
        for k in ("cv_kalman", "turn_imm", "mc_100", "mc_250", "mc_500", "conformal_gate", "end_to_end_100", "end_to_end_250", "end_to_end_500"):
            s = res["stages"][k]
            rt = budget / s["mean_ms_per_frame"]
            print(
                f"{k:<24} | {s['mean_ms_per_frame']:10.3f} ms | {s['median_ms_per_frame']:7.3f} ms | "
                f"{s['p95_ms_per_frame']:7.3f} ms | {s['throughput_hz']:9.1f} Hz | {rt:9.1f}x RT"
            )
        print("=" * 94)

    Path("outputs").mkdir(exist_ok=True)
    out_path = Path("outputs/latency_summary.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved streaming latency summary -> {out_path}")


if __name__ == "__main__":
    main()
