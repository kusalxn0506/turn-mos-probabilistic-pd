# Track B5: Post-Freeze Rendered-Video + Off-the-Shelf Pose Estimator Benchmark
#
# Protocol Locked Prior to Execution Without Tracker Re-Tuning:
# - Tracker Codebase: Strictly frozen at Track A commit `27eb262` (`TurnIMMOnlineTracker`, ZERO edits).
# - Zero Synthetic Corruption: 100% of pose errors, visibility drops, depth drift, and L/R leg swaps
#   originate organically from Google MediaPipe `PoseLandmarker Heavy` (VIDEO mode) running on
#   pure-NumPy Lambertian-shaded SMPL Linear Blend Skinning (LBS) mesh renderings (`512x512`, uniform
#   neutral trousers on both legs with zero L/R color cue).
# - Rendered-Video Subject Cohort (N = 40 distinct subjects drawn from CARE-PD, 1 turn/subject):
#     * 20 KUL-DT-T subjects at 33.33 Hz (excluding the 5 geometry-pilot subjects P001, P003,
#       P004, P005, P007; underlying people overlap Stage 1 MoCap, while videos & detector errors are unseen).
#     * 20 E-LC subjects at 30.00 Hz (10 OFF + 10 ON levodopa, deduplicated walks).
# - Two Calibrated Clinical Camera Modalities (4.4 s clips centered on peak yaw rate):
#     * Modality A (`1cam_mono`): Single corridor camera (+15 deg oblique, 3.6 m, 1.35 m height) ->
#       MediaPipe 3D world landmarks + strictly causal per-frame 2D-3D linear PnP lift (`sigma_meas = 0.025 m`).
#     * Modality B (`2cam_triangulated`): Dual OpenCap-style corridor cameras (-30/+30 deg, 3.6 m) ->
#       independent MediaPipe 2D landmarks + strictly causal visibility-weighted DLT SVD triangulation (`sigma_meas = 0.015 m`).
# - Pre-Registered Win / Evaluation Criteria (Reported Honestly Regardless of Outcome):
#     1. Causal Point Accuracy & Stability: Does frozen `Turn-IMM` beat causal `World CV-Kalman` and
#        steelmanned `Maha-Gated-CV` on turning `MoS_ML` MAE, P95 error, and catastrophic bout rate (>15 cm)?
#     2. Natural Detector Failure Frames: On frames where raw MediaPipe organically swaps L/R ankles
#        (>4 cm closer to contralateral ankle in pelvis frame) or drops ankle visibility < 0.50, does
#        `Turn-IMM` reduce `MoS_ML` MAE vs. raw and causal baselines?
#     3. Probabilistic Calibration & Abstention (M=500 MC + Equal-Subject-Weight LOSO Split Conformal):
#        Does conformal `Turn-IMM` achieve ~90% subject-averaged coverage (85-95%) and suppress silent
#        `MoS_ML < 0` sign flips (`Raw -> Safe`), while honestly separating irreducible monocular depth
#        bias from trackable occlusion?
#
# Note: Run with `venv/bin/python run_rendered_pose_benchmark.py` (Python 3.12 + mediapipe + opencv).
#       For academic research/informational purposes only; not a medical device.

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import gc
import hashlib
import json
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy.stats import spearmanr

from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    J_HEAD,
    J_L_ANKLE,
    J_L_COLLAR,
    J_L_ELBOW,
    J_L_FOOT,
    J_L_HIP,
    J_L_KNEE,
    J_L_SHOULDER,
    J_L_WRIST,
    J_NECK,
    J_PELVIS,
    J_R_ANKLE,
    J_R_COLLAR,
    J_R_ELBOW,
    J_R_FOOT,
    J_R_HIP,
    J_R_KNEE,
    J_R_SHOULDER,
    J_R_WRIST,
    J_SPINE1,
    J_SPINE2,
    J_SPINE3,
    _SafeSMPLUnpickler,
    compute_biomechanics,
    compute_pelvis_heading,
    lowpass_butterworth,
    rodrigues_batch,
    smpl_forward_kinematics,
)
from src.imm_filter import (
    reconstruct_turn_aware_imm,
    reconstruct_world_cv_kalman_causal,
)
from src.mc_mos import (
    causal_disturbed_mask,
    compute_empirical_crps,
    compute_pr_auc,
    compute_roc_auc,
    propagate_mc_mos,
)

warnings.filterwarnings("ignore")

SMPL_PKL_PATH = "models/smpl/SMPL_NEUTRAL.pkl"
MP_MODEL_PATH = "models/mediapipe/pose_landmarker_heavy.task"
PILOT_EXCLUDED_KUL = {"P001", "P003", "P004", "P005", "P007"}

SIGMA_1CAM = 0.025
SIGMA_2CAM = 0.015
MC_SAMPLES = 500
SIGMA_FLOOR = 0.005


# =====================================================================
# 1. PURE-NUMPY SMPL LBS MESH RENDERER (NEUTRAL CLOTHING, ZERO L/R CUE)
# =====================================================================
def load_smpl_mesh(smpl_pkl_path: str) -> dict:
    with open(smpl_pkl_path, "rb") as f:
        smpl = _SafeSMPLUnpickler(f, encoding="latin1").load()

    def _to_np(obj):
        if isinstance(obj, np.ndarray):
            return obj
        if hasattr(obj, "toarray"):
            return obj.toarray()
        if hasattr(obj, "r"):
            return np.asarray(obj.r)
        if hasattr(obj, "x"):
            return np.asarray(obj.x)
        return np.asarray(obj)

    v_template = _to_np(smpl["v_template"]).astype(np.float64)
    weights = _to_np(smpl["weights"]).astype(np.float64)
    faces = _to_np(smpl["f"]).astype(np.int32)
    j_reg = _to_np(smpl["J_regressor"]).astype(np.float64)
    j_rest = j_reg @ v_template
    parents = _to_np(smpl["kintree_table"])[0].astype(int)
    parents[0] = -1

    # Identical trouser & shoe colors on both legs (strictly zero L/R color cue)
    dom_j = np.argmax(weights, axis=1)
    v_color = np.full((len(v_template), 3), [135, 168, 196], dtype=np.float64)
    for j in (0, 1, 2, 4, 5, 7, 8):
        v_color[dom_j == j] = [62, 68, 82]       # neutral charcoal clinical trousers
    for j in (10, 11):
        v_color[dom_j == j] = [48, 45, 44]       # neutral dark shoes
    for j in (12, 15, 18, 19, 20, 21, 22, 23):
        v_color[dom_j == j] = [210, 172, 146]    # neutral skin
    face_colors = v_color[faces].mean(axis=1)
    return {
        "v_template": v_template,
        "weights": weights,
        "faces": faces,
        "face_colors": face_colors,
        "j_rest": j_rest,
        "parents": parents,
    }


def smpl_lbs_single(pose_72: np.ndarray, trans_3: np.ndarray, mesh: dict) -> np.ndarray:
    rvecs = pose_72.reshape(24, 3)
    R_local = rodrigues_batch(rvecs)
    j_rest = mesh["j_rest"]
    parents = mesh["parents"]

    R_glob = np.zeros((24, 3, 3), dtype=np.float64)
    t_glob = np.zeros((24, 3), dtype=np.float64)
    G_rel = np.zeros((24, 4, 4), dtype=np.float64)
    G_rel[:, 3, 3] = 1.0

    R_glob[0] = R_local[0]
    t_glob[0] = j_rest[0] + trans_3
    for j in range(1, 24):
        p = parents[j]
        R_glob[j] = R_glob[p] @ R_local[j]
        t_glob[j] = t_glob[p] + R_glob[p] @ (j_rest[j] - j_rest[p])

    for j in range(24):
        G_rel[j, :3, :3] = R_glob[j]
        G_rel[j, :3, 3] = t_glob[j] - R_glob[j] @ j_rest[j]

    T_v = (mesh["weights"] @ G_rel.reshape(24, 16)).reshape(-1, 4, 4)
    v_h = np.concatenate([mesh["v_template"], np.ones((len(mesh["v_template"]), 1))], axis=1)
    return np.einsum("nij,nj->ni", T_v[:, :3, :], v_h)


def make_corridor_camera(
    joints_seq: np.ndarray,
    floor_y: float,
    angle_deg: float,
    img_size: int = 512,
    dist: float = 3.6,
    elev_m: float = 1.35,
) -> dict:
    center_xz = np.median(joints_seq[:, 0, [0, 2]], axis=0)
    # Anchor corridor axis using approach vector (first quarter -> mid)
    d = joints_seq[len(joints_seq) // 2, 0, [0, 2]] - joints_seq[0, 0, [0, 2]]
    if np.linalg.norm(d) < 0.05:
        _, h_xz = compute_pelvis_heading(joints_seq[:10])
        d = np.mean(h_xz, axis=0)
    d = d / max(np.linalg.norm(d), 1e-6)
    ang = np.deg2rad(angle_deg)
    c, s = np.cos(ang), np.sin(ang)
    cam_dir_xz = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])

    cam_pos = np.array([center_xz[0] + dist * cam_dir_xz[0], floor_y + elev_m, center_xz[1] + dist * cam_dir_xz[1]])
    look_at = np.array([center_xz[0], floor_y + 0.92, center_xz[1]])

    z_axis = look_at - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, np.array([0.0, 1.0, 0.0]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    R_cam = np.vstack([x_axis, y_axis, z_axis])
    t_cam = -R_cam @ cam_pos
    fx = fy = float(img_size) * 1.15
    cx = cy = img_size / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    P = K @ np.hstack([R_cam, t_cam[:, None]])
    return {
        "K": K,
        "R_cam": R_cam,
        "t_cam": t_cam,
        "P": P,
        "cam_pos": cam_pos,
        "img_size": img_size,
        "floor_y": floor_y,
    }


def render_background(cam: dict) -> np.ndarray:
    sz = cam["img_size"]
    img = np.full((sz, sz, 3), 232, dtype=np.uint8)
    for r in range(sz):
        val = int(238 - 18 * (r / sz))
        img[r, :, :] = (val, val + 2, val + 5)

    K, R = cam["K"], cam["R_cam"]
    fy, cam_pos = cam["floor_y"], cam["cam_pos"]
    u_g = (np.arange(sz) - K[0, 2]) / K[0, 0]
    v_g = (np.arange(sz) - K[1, 2]) / K[1, 1]
    uu, vv = np.meshgrid(u_g, v_g)
    rays_w = np.stack([uu, vv, np.ones_like(uu)], axis=-1) @ R
    denom = rays_w[:, :, 1]
    mask = denom < -1e-4
    s = np.where(mask, (fy - cam_pos[1]) / np.where(mask, denom, -1.0), -1.0)
    valid = mask & (s > 0.2) & (s < 18.0)
    wx = cam_pos[0] + s * rays_w[:, :, 0]
    wz = cam_pos[2] + s * rays_w[:, :, 2]
    tile = ((np.floor(wx * 2.0).astype(int) + np.floor(wz * 2.0).astype(int)) & 1) == 0
    floor_rgb = np.where(tile[:, :, None], np.array([196, 198, 202]), np.array([184, 187, 192])).astype(np.uint8)
    img[valid] = floor_rgb[valid]
    return img


def render_smpl_frame(v_world: np.ndarray, mesh: dict, cam: dict, bg: np.ndarray) -> np.ndarray:
    img = bg.copy()
    K, R, t = cam["K"], cam["R_cam"], cam["t_cam"]
    faces = mesh["faces"]

    v_cam = (v_world @ R.T) + t[None, :]
    z = v_cam[:, 2]
    u = K[0, 0] * (v_cam[:, 0] / np.maximum(z, 0.1)) + K[0, 2]
    v = K[1, 1] * (v_cam[:, 1] / np.maximum(z, 0.1)) + K[1, 2]
    pts2d = np.stack([u, v], axis=-1)

    v0, v1, v2 = v_cam[faces[:, 0]], v_cam[faces[:, 1]], v_cam[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)

    vis = (np.sum(normals * (-v0), axis=1) > 0.0) & (v0[:, 2] > 0.3)
    vis_idx = np.where(vis)[0]
    if len(vis_idx) == 0:
        return img

    f_depth = (v0[vis_idx, 2] + v1[vis_idx, 2] + v2[vis_idx, 2]) / 3.0
    order = vis_idx[np.argsort(-f_depth)]

    light1 = np.array([-0.35, -0.65, -0.67])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([0.45, -0.35, -0.82])
    light2 /= np.linalg.norm(light2)
    n_ord = normals[order]
    diff = 0.55 * np.clip(n_ord @ light1, 0.0, 1.0) + 0.25 * np.clip(n_ord @ light2, 0.0, 1.0)
    shade = np.clip(0.32 + diff, 0.20, 1.15)
    cols = np.clip(mesh["face_colors"][order] * shade[:, None], 0, 255).astype(np.uint8)
    tris = np.round(pts2d[faces[order]]).astype(np.int32)

    for k in range(len(order)):
        cv2.fillConvexPoly(img, tris[k], (int(cols[k, 0]), int(cols[k, 1]), int(cols[k, 2])), lineType=cv2.LINE_8)
    return img


# =====================================================================
# 2. MEDIAPIPE 33 -> SMPL-22 STRICTLY CAUSAL GEOMETRIC LIFTING
# =====================================================================
def _map_mp33_to_smpl22(X_w: np.ndarray, vis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    j22 = np.zeros((22, 3), dtype=np.float64)
    c22 = np.zeros(22, dtype=np.float64)

    pelvis = 0.5 * (X_w[23] + X_w[24])
    sh_mid = 0.5 * (X_w[11] + X_w[12])
    ear_mid = 0.5 * (X_w[7] + X_w[8])

    j22[J_PELVIS], c22[J_PELVIS] = pelvis, min(vis[23], vis[24])
    for ji, mi in (
        (J_L_HIP, 23), (J_R_HIP, 24),
        (J_L_KNEE, 25), (J_R_KNEE, 26),
        (J_L_ANKLE, 27), (J_R_ANKLE, 28),
        (J_L_SHOULDER, 11), (J_R_SHOULDER, 12),
        (J_L_ELBOW, 13), (J_R_ELBOW, 14),
        (J_L_WRIST, 15), (J_R_WRIST, 16),
    ):
        j22[ji], c22[ji] = X_w[mi], vis[mi]

    j22[J_L_FOOT], c22[J_L_FOOT] = 0.30 * X_w[29] + 0.70 * X_w[31], min(vis[29], vis[31])
    j22[J_R_FOOT], c22[J_R_FOOT] = 0.30 * X_w[30] + 0.70 * X_w[32], min(vis[30], vis[32])

    c_trunk = min(vis[11], vis[12], vis[23], vis[24])
    j22[J_SPINE1], c22[J_SPINE1] = 0.75 * pelvis + 0.25 * sh_mid, c_trunk
    j22[J_SPINE2], c22[J_SPINE2] = 0.50 * pelvis + 0.50 * sh_mid, c_trunk
    j22[J_SPINE3], c22[J_SPINE3] = 0.25 * pelvis + 0.75 * sh_mid, c_trunk
    j22[J_NECK], c22[J_NECK] = 0.85 * sh_mid + 0.15 * ear_mid, min(vis[11], vis[12])
    j22[J_L_COLLAR], c22[J_L_COLLAR] = 0.5 * (j22[J_NECK] + X_w[11]), vis[11]
    j22[J_R_COLLAR], c22[J_R_COLLAR] = 0.5 * (j22[J_NECK] + X_w[12]), vis[12]
    j22[J_HEAD], c22[J_HEAD] = ear_mid, max(vis[7], vis[8], vis[0])
    return j22, np.clip(c22, 0.05, 0.99)


def lift_1cam_pnp(res, cam: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return None, None
    lm2d, lm3d = res.pose_landmarks[0], res.pose_world_landmarks[0]
    sz = cam["img_size"]
    K, R_cam, t_cam = cam["K"], cam["R_cam"], cam["t_cam"]

    X_rel = np.array([[p.x, p.y, p.z] for p in lm3d], dtype=np.float64)
    uv = np.array([[p.x * sz, p.y * sz] for p in lm2d], dtype=np.float64)
    vis = np.array([p.visibility for p in lm2d], dtype=np.float64)

    core = (11, 12, 13, 14, 23, 24, 25, 26, 27, 28)
    A_rows, b_rows = [], []
    for i in core:
        w = np.sqrt(max(vis[i], 0.05))
        xn = (uv[i, 0] - K[0, 2]) / K[0, 0]
        yn = (uv[i, 1] - K[1, 2]) / K[1, 1]
        Xi, Yi, Zi = X_rel[i]
        A_rows.append([w, 0.0, -w * xn])
        b_rows.append(w * (xn * Zi - Xi))
        A_rows.append([0.0, w, -w * yn])
        b_rows.append(w * (yn * Zi - Yi))
    T_cam, _, _, _ = np.linalg.lstsq(np.asarray(A_rows), np.asarray(b_rows), rcond=None)
    X_w = ((X_rel + T_cam[None, :]) - t_cam[None, :]) @ R_cam
    return _map_mp33_to_smpl22(X_w, vis)


def lift_2cam_dlt(res1, res2, c1: dict, c2: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not res1.pose_landmarks or not res2.pose_landmarks:
        return None, None
    lm1, lm2 = res1.pose_landmarks[0], res2.pose_landmarks[0]
    sz = c1["img_size"]
    P1, P2 = c1["P"], c2["P"]
    X_w = np.zeros((33, 3), dtype=np.float64)
    vis = np.zeros(33, dtype=np.float64)
    for i in range(33):
        u1, v1, w1 = lm1[i].x * sz, lm1[i].y * sz, max(lm1[i].visibility, 0.05)
        u2, v2, w2 = lm2[i].x * sz, lm2[i].y * sz, max(lm2[i].visibility, 0.05)
        A = np.vstack([
            w1 * (u1 * P1[2] - P1[0]),
            w1 * (v1 * P1[2] - P1[1]),
            w2 * (u2 * P2[2] - P2[0]),
            w2 * (v2 * P2[2] - P2[1]),
        ])
        _, _, Vt = np.linalg.svd(A)
        Xh = Vt[-1]
        X_w[i] = Xh[:3] / (Xh[3] if abs(Xh[3]) > 1e-12 else 1.0)
        vis[i] = min(lm1[i].visibility, lm2[i].visibility)
    return _map_mp33_to_smpl22(X_w, vis)


def _causal_floor_and_vel(joints: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal backward-diff velocity + 3.0 s rolling causal floor/pendulum for Raw-Causal baseline."""
    T = len(joints)
    vel = np.zeros_like(joints)
    vel[1:] = (joints[1:] - joints[:-1]) * fps
    buf = max(int(round(3.0 * fps)), 30)
    floor_y = np.zeros(T, dtype=np.float64)
    l_pend = np.zeros(T, dtype=np.float64)
    for t in range(T):
        w0 = max(0, t - buf + 1)
        fy = float(np.percentile(joints[w0:t + 1, [J_L_ANKLE, J_R_ANKLE, J_L_FOOT, J_R_FOOT], 1], 5))
        floor_y[t] = fy
        l_pend[t] = max(float(joints[t, J_PELVIS, 1] - fy), 0.50)
    return vel, floor_y, l_pend


# =====================================================================
# 3. PER-BOUT WORKER (RENDERS VIDEO + RUNS MEDIAPIPE + EVALUATES TRACKERS)
# =====================================================================
_WORKER_MESH = None


def _init_worker():
    global _WORKER_MESH
    _WORKER_MESH = load_smpl_mesh(SMPL_PKL_PATH)


def _eval_modality(
    j_obs: np.ndarray,
    c_obs: np.ndarray,
    j_gt: np.ndarray,
    b_gt: dict,
    fps: float,
    sigma_meas: float,
    pk_sl: slice,
    seed: int,
) -> dict:
    T = len(j_gt)
    ml_gt = b_gt["mos_ml"]

    # Natural MediaPipe detector failure mask (ZERO synthetic labels!)
    # True whenever L/R ankles swap in pelvis-centered coords (>4 cm closer to contralateral GT)
    # OR MediaPipe's own ankle visibility drops below 0.50.
    l_rel = j_obs[:, J_L_ANKLE] - j_obs[:, J_PELVIS]
    r_rel = j_obs[:, J_R_ANKLE] - j_obs[:, J_PELVIS]
    gl_rel = j_gt[:, J_L_ANKLE] - j_gt[:, J_PELVIS]
    gr_rel = j_gt[:, J_R_ANKLE] - j_gt[:, J_PELVIS]
    nat_swap = (
        (np.linalg.norm(l_rel - gr_rel, axis=-1) < np.linalg.norm(l_rel - gl_rel, axis=-1) - 0.04)
        | (np.linalg.norm(r_rel - gl_rel, axis=-1) < np.linalg.norm(r_rel - gr_rel, axis=-1) - 0.04)
    )
    nat_lowvis = (c_obs[:, J_L_ANKLE] < 0.50) | (c_obs[:, J_R_ANKLE] < 0.50)
    nat_fail = nat_swap | nat_lowvis

    # Strictly causal Raw-Causal baseline (backward diff, causal floor)
    v_raw, fy_raw, lp_raw = _causal_floor_and_vel(j_obs, fps)
    b_raw_c = compute_biomechanics(
        j_obs, fps, joints_vel=v_raw, floor_y_ref=fy_raw, l_pend_ref=lp_raw, compute_convex_mos=False
    )
    # Non-causal Raw-Offline reference (6 Hz zero-phase Butterworth)
    b_raw_off = compute_biomechanics(j_obs, fps, compute_convex_mos=False)

    # Frozen causal trackers (same sigma_meas across all 3)
    cv_out = reconstruct_world_cv_kalman_causal(j_obs, c_obs, fps=fps, sigma_meas=sigma_meas, use_tier2_gate=False)
    gcv_out = reconstruct_world_cv_kalman_causal(j_obs, c_obs, fps=fps, sigma_meas=sigma_meas, use_tier2_gate=True, coast_tau=0.14)
    imm_out = reconstruct_turn_aware_imm(j_obs, c_obs, fps=fps, sigma_meas=sigma_meas)

    mc_out = propagate_mc_mos(imm_out, n_samples=MC_SAMPLES, sigma_meas=sigma_meas, seed=seed)
    dm = causal_disturbed_mask(imm_out["gated_mask"], tail_frames=max(int(round(0.20 * fps)), 3))

    def _metrics(pos, bio, gated_mask=None):
        err_ml = np.abs(bio["mos_ml"] - ml_gt) * 100.0
        feet_mm = np.linalg.norm(pos[:, [7, 8, 10, 11]] - j_gt[:, [7, 8, 10, 11]], axis=-1) * 1000.0
        v_sq = np.sum((bio["com_vel"][:, [0, 2]] - b_gt["com_vel"][:, [0, 2]]) ** 2, axis=-1)
        flips = (bio["mos_ml"] < 0.0) != (ml_gt < 0.0)
        return {
            "feet_mpjpe_mm": float(np.mean(feet_mm)),
            "vel_rmse_cm_s": float(np.sqrt(np.mean(v_sq)) * 100.0),
            "mos_mae_all_cm": float(np.mean(err_ml)),
            "mos_p95_all_cm": float(np.percentile(err_ml, 95)),
            "mos_mae_peak_cm": float(np.mean(err_ml[pk_sl])),
            "mos_mae_fail_cm": float(np.mean(err_ml[nat_fail])) if np.any(nat_fail) else float("nan"),
            "mos_mae_swap_cm": float(np.mean(err_ml[nat_swap])) if np.any(nat_swap) else float("nan"),
            "flip_all_pct": float(np.mean(flips) * 100.0),
            "bout_p5_mos_cm": float(np.percentile(bio["mos_ml"][pk_sl], 5) * 100.0),
            "gated_pct": float(np.mean(gated_mask) * 100.0) if gated_mask is not None else 0.0,
            "catastrophic_gt15cm": bool(float(np.mean(err_ml)) > 15.0),
        }

    b_cv = compute_biomechanics(
        cv_out["rec_pos"], fps, joints_vel=cv_out["rec_vel"],
        floor_y_ref=cv_out["floor_y_causal"], l_pend_ref=cv_out["l_pend_causal"], compute_convex_mos=False
    )
    b_gcv = compute_biomechanics(
        gcv_out["rec_pos"], fps, joints_vel=gcv_out["rec_vel"],
        floor_y_ref=gcv_out["floor_y_causal"], l_pend_ref=gcv_out["l_pend_causal"], compute_convex_mos=False
    )
    b_imm = compute_biomechanics(
        imm_out["rec_pos"], fps, joints_vel=imm_out["rec_vel"],
        floor_y_ref=imm_out["floor_y_causal"], l_pend_ref=imm_out["l_pend_causal"],
        heading_xz_ref=imm_out["pelvis"]["heading_xz"], compute_convex_mos=False
    )

    # Warmup trim (first 0.35s) for probabilistic evaluation
    w0 = max(int(round(0.35 * fps)), 8)
    sl_eval = slice(w0, T)
    return {
        "n_frames": int(T),
        "n_swap_frames": int(np.sum(nat_swap)),
        "n_lowvis_frames": int(np.sum(nat_lowvis)),
        "n_fail_frames": int(np.sum(nat_fail)),
        "gt_p5_mos_cm": float(np.percentile(ml_gt[pk_sl], 5) * 100.0),
        "methods": {
            "Raw-Causal": _metrics(j_obs, b_raw_c),
            "Raw-Offline": _metrics(j_obs, b_raw_off),
            "CV-Kalman": _metrics(cv_out["rec_pos"], b_cv),
            "Maha-Gated-CV": _metrics(gcv_out["rec_pos"], b_gcv, gcv_out.get("gated_mask")),
            "Turn-IMM": _metrics(imm_out["rec_pos"], b_imm, imm_out.get("gated_mask")),
        },
        "prob_raw": {
            "y": ml_gt[sl_eval].astype(np.float32),
            "med": mc_out["median"][sl_eval].astype(np.float32),
            "std": mc_out["std"][sl_eval].astype(np.float32),
            "samps": mc_out["samples"][sl_eval].astype(np.float32),
            "dm": dm[sl_eval].astype(bool),
            "nat_fail": nat_fail[sl_eval].astype(bool),
        },
    }


def _process_bout_worker(task: tuple) -> dict:
    idx_b, cohort, subj_id, walk_id, pose_w, trans_w, fps, save_strip = task
    mesh = _WORKER_MESH
    T = len(pose_w)
    j_gt = smpl_forward_kinematics(pose_w, trans_w, mesh["j_rest"], mesh["parents"])
    b_gt = compute_biomechanics(j_gt, fps, compute_convex_mos=False)
    floor_y = float(np.percentile(j_gt[:, [J_L_ANKLE, J_R_ANKLE, J_L_FOOT, J_R_FOOT], 1], 2))

    c_pk = int(np.argmax(np.abs(b_gt["yaw_rate"])))
    pk_sl = slice(max(0, c_pk - int(round(0.75 * fps))), min(T, c_pk + int(round(0.75 * fps))))

    # Build calibrated corridor cameras:
    # Modality A: 1-Cam oblique (+15 deg)
    # Modality B: 2-Cam OpenCap-style (-30 deg, +30 deg)
    cam_m = make_corridor_camera(j_gt, floor_y, +15.0)
    cam_l = make_corridor_camera(j_gt, floor_y, -30.0)
    cam_r = make_corridor_camera(j_gt, floor_y, +30.0)
    bg_m, bg_l, bg_r = render_background(cam_m), render_background(cam_l), render_background(cam_r)

    def _mk_lm():
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MP_MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.3,
            min_pose_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        return mp_vision.PoseLandmarker.create_from_options(opts)

    lm_m, lm_l, lm_r = _mk_lm(), _mk_lm(), _mk_lm()

    j_1c = np.zeros((T, 22, 3), dtype=np.float64)
    c_1c = np.zeros((T, 22), dtype=np.float64)
    j_2c = np.zeros((T, 22, 3), dtype=np.float64)
    c_2c = np.zeros((T, 22), dtype=np.float64)
    det_1c, det_2c = 0, 0
    strip_frames = {}
    strip_targets = {int(T * 0.25), int(T * 0.50), int(T * 0.72)} if save_strip else set()

    for t in range(T):
        ts_ms = int(round(t * 1000.0 / fps))
        v_w = smpl_lbs_single(pose_w[t], trans_w[t], mesh)

        rgb_m = render_smpl_frame(v_w, mesh, cam_m, bg_m)
        res_m = lm_m.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_m), ts_ms)
        jm, cm = lift_1cam_pnp(res_m, cam_m)
        if jm is not None:
            j_1c[t], c_1c[t] = jm, cm
            det_1c += 1
        else:
            j_1c[t] = j_1c[t - 1] if t > 0 else j_gt[t]
            c_1c[t] = 0.05

        rgb_l = render_smpl_frame(v_w, mesh, cam_l, bg_l)
        rgb_r = render_smpl_frame(v_w, mesh, cam_r, bg_r)
        res_l = lm_l.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_l), ts_ms)
        res_r = lm_r.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_r), ts_ms)
        j2, c2 = lift_2cam_dlt(res_l, res_r, cam_l, cam_r)
        if j2 is not None:
            j_2c[t], c_2c[t] = j2, c2
            det_2c += 1
        else:
            j_2c[t] = j_2c[t - 1] if t > 0 else j_gt[t]
            c_2c[t] = 0.05

        if t in strip_targets:
            vis_im = rgb_m.copy()
            if res_m.pose_landmarks:
                for pi, p in enumerate(res_m.pose_landmarks[0]):
                    px, py = int(p.x * 512), int(p.y * 512)
                    col = (35, 195, 75) if pi % 2 == 1 else (235, 130, 35)
                    if p.visibility < 0.50:
                        col = (225, 35, 35)
                    cv2.circle(vis_im, (px, py), 4, col, -1)
            strip_frames[t] = vis_im

    lm_m.close()
    lm_l.close()
    lm_r.close()

    res_1c = _eval_modality(j_1c, c_1c, j_gt, b_gt, fps, SIGMA_1CAM, pk_sl, seed=91000 + idx_b * 2)
    res_2c = _eval_modality(j_2c, c_2c, j_gt, b_gt, fps, SIGMA_2CAM, pk_sl, seed=91001 + idx_b * 2)
    res_1c["detection_rate_pct"] = float(100.0 * det_1c / T)
    res_2c["detection_rate_pct"] = float(100.0 * det_2c / T)

    return {
        "cohort": cohort,
        "subj_id": subj_id,
        "walk_id": walk_id,
        "fps": fps,
        "peak_yr_deg_s": float(np.rad2deg(np.max(np.abs(b_gt["yaw_rate"])))),
        "1cam_mono": res_1c,
        "2cam_triangulated": res_2c,
        "strip_frames": strip_frames,
    }


# =====================================================================
# 4. EQUAL-SUBJECT-WEIGHT LOSO SPLIT CONFORMAL & AGGREGATION
# =====================================================================
def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v_s, w_s = values[order], weights[order]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    idx = int(np.searchsorted(cdf, min(max(q, 0.0), 1.0), side="left"))
    return float(v_s[min(idx, len(v_s) - 1)])


def _summarize_modality(recs: list[dict], mod_key: str) -> dict:
    methods = ("Raw-Causal", "Raw-Offline", "CV-Kalman", "Maha-Gated-CV", "Turn-IMM")
    gt_p5 = np.array([r[mod_key]["gt_p5_mos_cm"] for r in recs], dtype=np.float64)
    n_tot_fr = int(sum(r[mod_key]["n_frames"] for r in recs))
    n_swap_fr = int(sum(r[mod_key]["n_swap_frames"] for r in recs))
    n_lowvis_fr = int(sum(r[mod_key]["n_lowvis_frames"] for r in recs))
    n_fail_fr = int(sum(r[mod_key]["n_fail_frames"] for r in recs))

    det_summary = {}
    for m in methods:
        ms = [r[mod_key]["methods"][m] for r in recs]
        pred_p5 = np.array([x["bout_p5_mos_cm"] for x in ms], dtype=np.float64)
        rho_p5, p_p5 = spearmanr(gt_p5, pred_p5)
        fail_vals = [x["mos_mae_fail_cm"] for x in ms if np.isfinite(x["mos_mae_fail_cm"])]
        swap_vals = [x["mos_mae_swap_cm"] for x in ms if np.isfinite(x["mos_mae_swap_cm"])]
        det_summary[m] = {
            "feet_mpjpe_mm": float(np.mean([x["feet_mpjpe_mm"] for x in ms])),
            "vel_rmse_cm_s": float(np.mean([x["vel_rmse_cm_s"] for x in ms])),
            "mos_mae_all_cm": float(np.mean([x["mos_mae_all_cm"] for x in ms])),
            "mos_p95_all_cm": float(np.mean([x["mos_p95_all_cm"] for x in ms])),
            "mos_mae_peak_cm": float(np.mean([x["mos_mae_peak_cm"] for x in ms])),
            "mos_mae_natural_fail_cm": float(np.mean(fail_vals)) if fail_vals else None,
            "mos_mae_natural_swap_cm": float(np.mean(swap_vals)) if swap_vals else None,
            "flip_all_pct": float(np.mean([x["flip_all_pct"] for x in ms])),
            "bout_p5_spearman_rho": float(rho_p5),
            "bout_p5_spearman_p": float(p_p5),
            "bout_p5_mae_cm": float(np.mean(np.abs(pred_p5 - gt_p5))),
            "gated_pct": float(np.mean([x["gated_pct"] for x in ms])),
            "catastrophic_bouts_gt15cm": int(sum(1 for x in ms if x["catastrophic_gt15cm"])),
        }

    # Equal-subject-weight LOSO Split Conformal across all 40 distinct subjects
    subjs_all = [r["subj_id"] for r in recs]
    scores_clean = {}
    scores_dist = {}
    for r in recs:
        pr = r[mod_key]["prob_raw"]
        s_norm = np.abs(pr["y"] - pr["med"]) / np.maximum(pr["std"], SIGMA_FLOOR)
        scores_clean[r["subj_id"]] = s_norm[~pr["dm"]]
        scores_dist[r["subj_id"]] = s_norm[pr["dm"]]

    y_all, med_all, s_arr = [], [], []
    lo90_all, hi90_all, lo95_all, hi95_all = [], [], [], []
    pu_all, crps_all = [], []
    q90_c_list, q90_d_list = [], []

    for r in recs:
        sid = r["subj_id"]
        pr = r[mod_key]["prob_raw"]
        # Held-in equal-subject-weighted calibration scores (excluding held-out subject sid)
        vc, wc, vd, wd = [], [], [], []
        for s_in in subjs_all:
            if s_in == sid:
                continue
            sc = scores_clean[s_in]
            if len(sc) > 0:
                vc.append(sc)
                wc.append(np.full(len(sc), 1.0 / len(sc)))
            sd = scores_dist[s_in]
            if len(sd) > 0:
                vd.append(sd)
                wd.append(np.full(len(sd), 1.0 / len(sd)))
        vc_a, wc_a = np.concatenate(vc), np.concatenate(wc)
        q90_c = _weighted_quantile(vc_a, wc_a, 0.90)
        q95_c = _weighted_quantile(vc_a, wc_a, 0.95)
        if vd and sum(len(x) for x in vd) >= 25:
            vd_a, wd_a = np.concatenate(vd), np.concatenate(wd)
            q90_d = _weighted_quantile(vd_a, wd_a, 0.90)
            q95_d = _weighted_quantile(vd_a, wd_a, 0.95)
        else:
            q90_d, q95_d = q90_c, q95_c
        q90_c_list.append(q90_c)
        q90_d_list.append(q90_d)

        dm = pr["dm"]
        std = np.maximum(pr["std"], SIGMA_FLOOR)
        med = pr["med"]
        y = pr["y"]
        q90 = np.where(dm, q90_d, q90_c)
        q95 = np.where(dm, q95_d, q95_c)
        lo90 = med - q90 * std
        hi90 = med + q90 * std
        lo95 = med - q95 * std
        hi95 = med + q95 * std

        # Scale MC deviations by regime-matched conformal scale ratio (q90 / 1.64485)
        scale_fac = np.maximum(q90 / 1.6448536, 0.25)
        samps_cal = med[:, None] + scale_fac[:, None] * (pr["samps"] - med[:, None])
        pu = np.mean(samps_cal < 0.0, axis=1)
        crps = compute_empirical_crps(samps_cal, y)

        y_all.append(y)
        med_all.append(med)
        s_arr.extend([sid] * len(y))
        lo90_all.append(lo90)
        hi90_all.append(hi90)
        lo95_all.append(lo95)
        hi95_all.append(hi95)
        pu_all.append(pu)
        crps_all.append(crps)

    y_all = np.concatenate(y_all)
    med_all = np.concatenate(med_all)
    s_arr = np.asarray(s_arr)
    lo90_all, hi90_all = np.concatenate(lo90_all), np.concatenate(hi90_all)
    lo95_all, hi95_all = np.concatenate(lo95_all), np.concatenate(hi95_all)
    pu_all, crps_all = np.concatenate(pu_all), np.concatenate(crps_all)

    in90 = (y_all >= lo90_all) & (y_all <= hi90_all)
    in95 = (y_all >= lo95_all) & (y_all <= hi95_all)
    subj_covs = [float(np.mean(in90[s_arr == s]) * 100.0) for s in sorted(set(s_arr))]
    y_u = (y_all < 0.0).astype(np.float64)
    neg_base = float(np.mean(y_u))
    brier = float(np.mean((pu_all - y_u) ** 2))
    brier_clim = float(neg_base * (1.0 - neg_base))
    bss = float(1.0 - brier / brier_clim) if brier_clim > 1e-12 else None

    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b in range(10):
        in_b = (pu_all >= bins[b]) & (pu_all <= bins[b + 1] if b == 9 else pu_all < bins[b + 1])
        if np.any(in_b):
            ece += (np.sum(in_b) / len(pu_all)) * abs(float(np.mean(y_u[in_b])) - float(np.mean(pu_all[in_b])))

    flip = (med_all < 0.0) != (y_all < 0.0)
    u_score = 1.0 - np.abs(2.0 * pu_all - 1.0)
    flagged = (lo90_all < 0.0) & (hi90_all > 0.0)
    acc = ~flagged
    safe_flip = float(np.mean(flip[acc]) * 100.0) if np.any(acc) else 0.0

    prob_summary = {
        "n_frames": int(len(y_all)),
        "picp90_pooled": float(np.mean(in90) * 100.0),
        "picp95_pooled": float(np.mean(in95) * 100.0),
        "subj_picp90_mean": float(np.mean(subj_covs)),
        "subj_picp90_std": float(np.std(subj_covs)),
        "mpiw90_cm": float(np.mean(hi90_all - lo90_all) * 100.0),
        "mpiw95_cm": float(np.mean(hi95_all - lo95_all) * 100.0),
        "crps_cm": float(np.mean(crps_all) * 100.0),
        "neg_base_rate_pct": float(neg_base * 100.0),
        "brier": brier,
        "brier_clim": brier_clim,
        "brier_skill_score": bss,
        "ece": float(ece),
        "raw_flip_pct": float(np.mean(flip) * 100.0),
        "safe_flip_pct": safe_flip,
        "flag_rate_pct": float(np.mean(flagged) * 100.0),
        "flip_auroc": float(compute_roc_auc(flip, u_score)),
        "flip_auprc": float(compute_pr_auc(flip, u_score)),
        "mean_q90_clean": float(np.mean(q90_c_list)),
        "mean_q90_dist": float(np.mean(q90_d_list)),
    }

    return {
        "n_bouts": len(recs),
        "n_frames_total": n_tot_fr,
        "detection_rate_pct": float(np.mean([r[mod_key]["detection_rate_pct"] for r in recs])),
        "natural_swap_frames": n_swap_fr,
        "natural_swap_pct": float(100.0 * n_swap_fr / max(n_tot_fr, 1)),
        "natural_lowvis_frames": n_lowvis_fr,
        "natural_lowvis_pct": float(100.0 * n_lowvis_fr / max(n_tot_fr, 1)),
        "natural_fail_frames": n_fail_fr,
        "natural_fail_pct": float(100.0 * n_fail_fr / max(n_tot_fr, 1)),
        "deterministic": det_summary,
        "loso_conformal_turn_imm": prob_summary,
    }


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    return obj


# =====================================================================
# 5. MAIN ORCHESTRATOR
# =====================================================================
def _select_untouched_bouts(mesh: dict) -> list[tuple]:
    tasks = []
    # A. 20 Untouched KUL-DT-T Subjects (excluding 5 pilot subjects)
    with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
        kul = pickle.load(f)
    kul_picked = 0
    for sid in sorted(kul.keys()):
        if sid in PILOT_EXCLUDED_KUL:
            continue
        for wid in sorted(kul[sid].keys()):
            it = kul[sid][wid]
            pose = np.asarray(it["pose"], dtype=np.float64)
            trans = np.asarray(it["trans"], dtype=np.float64)
            fps0 = float(it.get("fps", 100.0))
            if len(pose) < 300:
                continue
            stride = 3
            p_ds, t_ds, fps = pose[::stride], trans[::stride], fps0 / stride
            j_gt = smpl_forward_kinematics(p_ds, t_ds, mesh["j_rest"], mesh["parents"])
            b_gt = compute_biomechanics(j_gt, fps, compute_convex_mos=False)
            yaw_unw = np.rad2deg(np.unwrap(b_gt["yaw"]))
            net_turn = float(np.max(yaw_unw) - np.min(yaw_unw))
            pk_yr = float(np.rad2deg(np.max(np.abs(b_gt["yaw_rate"]))))
            if net_turn >= 120.0 and pk_yr >= 70.0:
                t_pk = int(np.argmax(np.abs(b_gt["yaw_rate"])))
                half = int(round(2.2 * fps))
                s0, s1 = max(0, t_pk - half), min(len(p_ds), t_pk + half)
                if s1 - s0 >= int(round(3.0 * fps)):
                    tasks.append((len(tasks), "KUL-DT-T", f"KUL_{sid}", wid, p_ds[s0:s1], t_ds[s0:s1], fps, kul_picked == 0))
                    kul_picked += 1
                    break
        if kul_picked >= 20:
            break
    del kul
    gc.collect()

    # B. 20 Untouched E-LC Subjects (10 OFF + 10 ON, deduplicated walks)
    with open("data/E-LC.pkl", "rb") as f:
        elc = pickle.load(f)
    seen_h = set()
    elc_by_med = {"OFF": 0, "ON": 0}
    used_elc_subj = set()
    for sid in sorted(elc.keys()):
        if sid in used_elc_subj:
            continue
        for wid in sorted(elc[sid].keys()):
            it = elc[sid][wid]
            pose = np.asarray(it["pose"], dtype=np.float64)
            trans = np.asarray(it["trans"], dtype=np.float64)
            fps0 = float(it.get("fps", 120.0))
            h = hashlib.md5(pose[:500].astype(np.float32).tobytes() + trans[:500].astype(np.float32).tobytes()).hexdigest()
            if h in seen_h:
                continue
            seen_h.add(h)
            med = str(it.get("medication", "")).upper()
            if "OFF" in wid.upper() or med == "OFF":
                med_key = "OFF"
            elif "ON" in wid.upper() or med == "ON":
                med_key = "ON"
            else:
                med_key = "OFF" if elc_by_med["OFF"] <= elc_by_med["ON"] else "ON"
            if elc_by_med[med_key] >= 10:
                continue
            stride = 4  # 120 -> 30 Hz
            p_ds, t_ds, fps = pose[::stride], trans[::stride], fps0 / stride
            if len(p_ds) < int(round(5.0 * fps)):
                continue
            j_full = smpl_forward_kinematics(p_ds, t_ds, mesh["j_rest"], mesh["parents"])
            if not bool(np.mean(j_full[:, J_HEAD, 1]) > np.mean(j_full[:, J_L_FOOT, 1])):
                continue
            floor_y = float(np.percentile(np.minimum(j_full[:, J_L_FOOT, 1], j_full[:, J_R_FOOT, 1]), 5))
            torso_h = j_full[:, J_HEAD, 1] - j_full[:, J_PELVIS, 1]
            pelvis_h = j_full[:, J_PELVIS, 1] - floor_y
            yaw_f, _ = compute_pelvis_heading(j_full)
            yr_f = np.gradient(lowpass_butterworth(yaw_f, fps, 2.5), 1.0 / fps)
            guard = int(round(2.5 * fps))
            abs_yr = np.abs(yr_f).copy()
            abs_yr[:guard] = 0.0
            abs_yr[-guard:] = 0.0
            pk = int(np.argmax(abs_yr))
            if np.rad2deg(abs_yr[pk]) < 70.0:
                continue
            half = int(round(2.2 * fps))
            s0, s1 = pk - half, pk + half
            if s0 < 0 or s1 > len(p_ds):
                continue
            span = float(np.rad2deg(np.max(yaw_f[s0:s1]) - np.min(yaw_f[s0:s1])))
            if span >= 120.0 and float(np.percentile(torso_h[s0:s1], 5)) >= 0.35 and float(np.percentile(pelvis_h[s0:s1], 5)) >= 0.65:
                tasks.append((len(tasks), "E-LC", f"ELC_{sid}", wid, p_ds[s0:s1], t_ds[s0:s1], fps, False))
                used_elc_subj.add(sid)
                elc_by_med[med_key] += 1
                break
        if elc_by_med["OFF"] >= 10 and elc_by_med["ON"] >= 10:
            break
    del elc
    gc.collect()
    return tasks


def _make_figure(summary: dict, strip_frames: dict, out_png: Path) -> None:
    fig = plt.figure(figsize=(13.2, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.15, 1.05], wspace=0.28)

    # Panel A: 3-frame rendered SMPL turning strip with natural MediaPipe detections
    ax0 = fig.add_subplot(gs[0])
    if strip_frames:
        ordered = [strip_frames[k] for k in sorted(strip_frames.keys())[:3]]
        # Crop side margins to keep subject prominent
        cropped = [im[35:485, 85:427] for im in ordered]
        strip = np.hstack(cropped)
        ax0.imshow(strip)
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.set_title("A. Rendered SMPL Turn -> MediaPipe Heavy\n(Uniform Clothing, Natural Self-Occlusion)", fontsize=9.2, fontweight="bold")

    # Panel B: Turning MoS_ML MAE across Causal Trackers (2-Cam vs 1-Cam)
    ax1 = fig.add_subplot(gs[1])
    m_keys = ["Raw-Causal", "CV-Kalman", "Maha-Gated-CV", "Turn-IMM"]
    m_lbls = ["Raw\nCausal", "World\nCV-KF", "Maha\nGated-CV", "Turn-IMM\n(Frozen)"]
    y_2c = [summary["2cam_triangulated"]["deterministic"][m]["mos_mae_all_cm"] for m in m_keys]
    y_1c = [summary["1cam_mono"]["deterministic"][m]["mos_mae_all_cm"] for m in m_keys]
    x = np.arange(len(m_keys))
    w = 0.36
    b1 = ax1.bar(x - w / 2, y_2c, w, label="2-Cam Triangulated (OpenCap)", color="#2ca02c", alpha=0.88)
    b2 = ax1.bar(x + w / 2, y_1c, w, label="1-Cam Monocular (PnP)", color="#1f77b4", alpha=0.82)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_lbls, fontsize=8.2)
    ax1.set_ylabel(r"Turning Outer-Lateral $\mathrm{MoS}_{\mathrm{ML}}$ MAE (cm)", fontsize=8.8)
    ax1.set_title("B. Post-Freeze Video Accuracy (N=40 Subjects)", fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, max(y_2c + y_1c) * 1.22)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.6)

    # Panel C: Conformal Abstention (Silent Flip Suppression Raw -> Safe + Coverage)
    ax2 = fig.add_subplot(gs[2])
    mods = ["2cam_triangulated", "1cam_mono"]
    mod_lbls = ["2-Cam\nTriangulated", "1-Cam\nMonocular"]
    raw_f = [summary[k]["loso_conformal_turn_imm"]["raw_flip_pct"] for k in mods]
    safe_f = [summary[k]["loso_conformal_turn_imm"]["safe_flip_pct"] for k in mods]
    covs = [summary[k]["loso_conformal_turn_imm"]["subj_picp90_mean"] for k in mods]
    flags = [summary[k]["loso_conformal_turn_imm"]["flag_rate_pct"] for k in mods]
    x2 = np.arange(2)
    b_r = ax2.bar(x2 - 0.18, raw_f, 0.34, label="Raw Unflagged Flip%", color="#d62728", alpha=0.85)
    b_s = ax2.bar(x2 + 0.18, safe_f, 0.34, label="Post-Abstention Safe Flip%", color="#2ca02c", alpha=0.88)
    for bar in list(b_r) + list(b_s):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for idx_m in range(2):
        ax2.text(
            x2[idx_m],
            max(raw_f[idx_m], safe_f[idx_m]) * 1.18 + 0.6,
            f"LOSO Cov: {covs[idx_m]:.1f}%\nFlagged: {flags[idx_m]:.1f}%",
            ha="center",
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#cccccc"),
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mod_lbls, fontsize=8.4)
    ax2.set_ylabel("Silent Boundary Sign-Flip Rate (%)", fontsize=8.8)
    ax2.set_title("C. LOSO Conformal Abstention (Frozen IMM)", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, max(raw_f + [4.0]) * 1.55)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.6)

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    print("Loading SMPL neutral mesh & selecting 40 untouched blind subjects (20 KUL + 20 E-LC)...", flush=True)
    mesh = load_smpl_mesh(SMPL_PKL_PATH)
    tasks = _select_untouched_bouts(mesh)
    n_kul = sum(1 for t in tasks if t[1] == "KUL-DT-T")
    n_elc = sum(1 for t in tasks if t[1] == "E-LC")
    print(f"Selected {len(tasks)} untouched turns ({n_kul} KUL-DT-T @ 33.3 Hz, {n_elc} E-LC @ 30.0 Hz).", flush=True)

    n_workers = min(6, os.cpu_count() or 4)
    print(f"Rendering SMPL videos + running MediaPipe PoseLandmarker Heavy across {n_workers} workers...", flush=True)
    recs = []
    strip_frames = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        for i, r in enumerate(pool.map(_process_bout_worker, tasks, chunksize=1), start=1):
            if r["strip_frames"]:
                strip_frames = r["strip_frames"]
            r_clean = {k: v for k, v in r.items() if k != "strip_frames"}
            recs.append(r_clean)
            if i % 5 == 0 or i == len(tasks):
                print(f"  Completed {i}/{len(tasks)} turns ({time.time() - t0:.1f}s)", flush=True)

    summary = {
        "protocol": {
            "tracker_frozen_commit": "27eb262",
            "pose_estimator": "Google MediaPipe PoseLandmarker Heavy (float16, VIDEO mode)",
            "renderer": "Pure-NumPy SMPL LBS mesh, 512x512 Lambertian shading, uniform charcoal trousers (zero L/R color cue)",
            "synthetic_corruption": False,
            "pilot_excluded_kul_subjects": sorted(PILOT_EXCLUDED_KUL),
            "n_total_subjects": len(recs),
            "n_kul_subjects": n_kul,
            "n_elc_subjects": n_elc,
            "sigma_meas_1cam_m": SIGMA_1CAM,
            "sigma_meas_2cam_m": SIGMA_2CAM,
            "mc_samples": MC_SAMPLES,
        },
        "2cam_triangulated": _summarize_modality(recs, "2cam_triangulated"),
        "1cam_mono": _summarize_modality(recs, "1cam_mono"),
    }

    for mod_title, mkey in (
        ("MODALITY B — 2-CAMERA OPENCAP-STYLE TRIANGULATED MEDIAPIPE (N=40 UNTOUCHED SUBJECTS)", "2cam_triangulated"),
        ("MODALITY A — 1-CAMERA MONOCULAR MEDIAPIPE 3D + PnP LIFT (N=40 UNTOUCHED SUBJECTS)", "1cam_mono"),
    ):
        md = summary[mkey]
        print("\n" + "=" * 116)
        print(mod_title)
        print(f"Frames={md['n_frames_total']} | Det={md['detection_rate_pct']:.1f}% | NatSwaps={md['natural_swap_frames']} ({md['natural_swap_pct']:.2f}%) | LowVis={md['natural_lowvis_frames']} ({md['natural_lowvis_pct']:.2f}%)")
        print("=" * 116)
        print(f"{'Method':<15} | {'FeetMM':>7} | {'Vel':>7} | {'AllMoS':>7} | {'P95':>7} | {'Peak1.5':>7} | {'NatFail':>7} | {'Subj ρ':>6} | {'Cat>15':>6} | {'Gated':>6}")
        print("-" * 116)
        for m, v in md["deterministic"].items():
            nf_s = f"{v['mos_mae_natural_fail_cm']:5.2f}cm" if v["mos_mae_natural_fail_cm"] is not None else "    n/a"
            print(
                f"{m:<15} | {v['feet_mpjpe_mm']:5.1f}mm | {v['vel_rmse_cm_s']:5.1f}cm | "
                f"{v['mos_mae_all_cm']:5.2f}cm | {v['mos_p95_all_cm']:5.2f}cm | {v['mos_mae_peak_cm']:5.2f}cm | "
                f"{nf_s:>7} | {v['bout_p5_spearman_rho']:6.3f} | {v['catastrophic_bouts_gt15cm']:4d}/40 | {v['gated_pct']:5.2f}%"
            )
        p = md["loso_conformal_turn_imm"]
        print("-" * 116)
        bss_s = f"{p['brier_skill_score']:.3f}" if p["brier_skill_score"] is not None else "n/a"
        print(
            f"Frozen Turn-IMM LOSO Conformal (M=500): SubjCov90={p['subj_picp90_mean']:.1f}%±{p['subj_picp90_std']:.1f}% "
            f"(Pooled {p['picp90_pooled']:.1f}%/{p['picp95_pooled']:.1f}%) | MPIW90={p['mpiw90_cm']:.1f}cm | CRPS={p['crps_cm']:.2f}cm | "
            f"NegBase={p['neg_base_rate_pct']:.2f}% | BSS={bss_s} | ECE={p['ece']:.4f} | "
            f"Flip {p['raw_flip_pct']:.2f}% -> {p['safe_flip_pct']:.2f}% (Flag {p['flag_rate_pct']:.1f}%, AUROC={p['flip_auroc']:.3f})"
        )

    Path("outputs").mkdir(exist_ok=True)
    out_json = Path("outputs/rendered_pose_benchmark.json")
    out_png = Path("outputs/rendered_pose_benchmark.png")
    out_json.write_text(json.dumps(_sanitize_json(summary), indent=2, allow_nan=False))
    _make_figure(summary, strip_frames, out_png)
    print(f"\nSaved JSON   -> {out_json}")
    print(f"Saved Figure -> {out_png}")
    print(f"Total Runtime -> {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
