# Milestone 3.3: Single-Core Causal CPU Latency & Throughput Benchmark
# Measures exact per-frame latency (ms/frame) and real-time throughput (Hz)
# for CV-Kalman, Turn-IMM, MC-MoS (M=100, 250, 500), and Conformal Gating.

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
    J_L_FOOT,
    J_R_FOOT,
    compute_pelvis_heading,
    load_smpl_skeleton,
    lowpass_butterworth,
    smpl_forward_kinematics,
)
from src.imm_filter import reconstruct_turn_aware_imm
from src.mc_mos import causal_disturbed_mask, propagate_mc_mos
from run_48hr_gate import (
    LEFT_LEG_JOINTS,
    RIGHT_LEG_JOINTS,
    inject_limb_swap_and_lag,
    reconstruct_cv_kalman,
)
from run_cross_site_elc import _compute_fast_bio

warnings.filterwarnings("ignore")

ALL_LEG_JOINTS = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
SIGMA_MEAS_CLEAN = 0.0035
SIGMA_FLOOR = 0.003
N_TRIALS_BENCH = 20
N_WARMUP = 2


def load_benchmark_clips(n_clips: int = N_TRIALS_BENCH + N_WARMUP) -> list[dict]:
    """Loads real 120 Hz turning clips from native E-LC.pkl for timing."""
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
        floor_y = float(np.percentile(np.minimum(j_full[:, J_L_FOOT, 1], j_full[:, J_R_FOOT, 1]), 5))
        yaw_full, _ = compute_pelvis_heading(j_full)
        yr = np.gradient(lowpass_butterworth(yaw_full, fps, 2.5), 1.0 / fps)
        ar = np.abs(yr).copy()
        ar[:guard] = 0.0
        ar[-guard:] = 0.0
        pk = int(np.argmax(ar))

        j_120 = j_full[pk - wh : pk + wh]
        bio_120 = _compute_fast_bio(j_120, fps, floor_y_ref=floor_y)
        half_occ = int(round(0.25 * fps))
        occ_joints = LEFT_LEG_JOINTS if yr[pk] < 0 else RIGHT_LEG_JOINTS
        occ_120 = np.arange(wh - half_occ, wh + half_occ)

        obs_120, conf_120 = inject_limb_swap_and_lag(
            j_120, occ_120, occ_joints, np.random.default_rng(seed)
        )
        seed += 1

        clips.append(
            {
                "id": f"{s_id}/{w_id}",
                "obs_120": obs_120,
                "conf_120": conf_120,
                "floor_y": floor_y,
                "l_pend": bio_120["l_pend"],
                "fps_native": fps,
            }
        )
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
        valid = c_obs >= 0.35
        n_fr = len(j_obs)
        tail = max(int(round(0.20 * fps)), 3)

        # 1. CV-Kalman baseline
        t0 = time.perf_counter()
        _ = reconstruct_cv_kalman(j_obs, valid, ALL_LEG_JOINTS, fps, sigma_meas=SIGMA_MEAS_CLEAN)
        dt_cv = (time.perf_counter() - t0) * 1000.0 / n_fr

        # 2. Turn-IMM causal state estimation
        t0 = time.perf_counter()
        imm_out = reconstruct_turn_aware_imm(j_obs, c_obs, fps=fps, sigma_meas=SIGMA_MEAS_CLEAN)
        dt_imm = (time.perf_counter() - t0) * 1000.0 / n_fr

        # 3. MC-MoS propagation across M in {100, 250, 500}
        dt_mc = {}
        mc_last = None
        for m_val in (100, 250, 500):
            t0 = time.perf_counter()
            mc_out = propagate_mc_mos(
                imm_out,
                floor_y=clip["floor_y"],
                l_pend=clip["l_pend"],
                n_samples=m_val,
                sigma_meas=SIGMA_MEAS_CLEAN,
                seed=9000 + idx * 10 + m_val,
            )
            dt_mc[m_val] = (time.perf_counter() - t0) * 1000.0 / n_fr
            mc_last = mc_out

        # 4. Causal disturbed mask + split-conformal bounds + safety gate
        t0 = time.perf_counter()
        dm = causal_disturbed_mask(imm_out["gated_mask"], tail_frames=tail)
        k90 = np.where(dm, q90_d, q90_c)
        k95 = np.where(dm, q95_d, q95_c)
        std = np.maximum(mc_last["std"], SIGMA_FLOOR)
        lo90, hi90 = mc_last["median"] - k90 * std, mc_last["median"] + k90 * std
        _ = (mc_last["median"] - k95 * std, mc_last["median"] + k95 * std, (lo90 < 0.0) & (hi90 > 0.0))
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

    res_120 = benchmark_rate(clips, stride=1, mults=(1.121, 1.447, 2.388, 3.176))
    res_30 = benchmark_rate(clips, stride=4, mults=(1.013, 1.227, 1.958, 2.554))

    out = {
        "hardware": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "threads": 1,
        },
        "120hz": res_120,
        "30hz": res_30,
    }

    for tag, res, budget in (("120 Hz MoCap", res_120, 1000.0 / 120.0), ("30.0 Hz Clinical Video", res_30, 1000.0 / 30.0)):
        print("\n" + "=" * 92)
        print(f"SINGLE-CORE CPU LATENCY — {tag} (Budget: {budget:.2f} ms/frame | {res['total_frames']} frames)")
        print("=" * 92)
        print(f"{'Stage / Pipeline':<24} | {'Mean (ms/fr)':>13} | {'Median':>10} | {'P95':>10} | {'Throughput':>12} | {'RT Headroom':>11}")
        print("-" * 92)
        for k in ("cv_kalman", "turn_imm", "mc_100", "mc_250", "mc_500", "conformal_gate", "end_to_end_100", "end_to_end_250", "end_to_end_500"):
            s = res["stages"][k]
            rt = budget / s["mean_ms_per_frame"]
            print(
                f"{k:<24} | {s['mean_ms_per_frame']:10.3f} ms | {s['median_ms_per_frame']:7.3f} ms | "
                f"{s['p95_ms_per_frame']:7.3f} ms | {s['throughput_hz']:9.1f} Hz | {rt:9.1f}x RT"
            )
        print("=" * 92)

    Path("outputs").mkdir(exist_ok=True)
    out_path = Path("outputs/latency_summary.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved latency summary -> {out_path}")


if __name__ == "__main__":
    main()
