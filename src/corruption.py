# Controlled Occlusion, Realistic Multi-Joint Pose Noise & Non-Causal Baseline Utilities
# Decoupled from matplotlib so multiprocessing workers import cleanly without font-cache overhead.
# Note: For academic research/informational purposes only; not a medical device.

import numpy as np
import scipy.interpolate as interp
from src.kinematics import (
    J_PELVIS,
    J_L_HIP,
    J_R_HIP,
    J_L_KNEE,
    J_R_KNEE,
    J_L_ANKLE,
    J_R_ANKLE,
    J_L_FOOT,
    J_R_FOOT,
    lowpass_butterworth,
)

LEFT_LEG_JOINTS = [J_L_KNEE, J_L_ANKLE, J_L_FOOT]
RIGHT_LEG_JOINTS = [J_R_KNEE, J_R_ANKLE, J_R_FOOT]
ALL_LEG_JOINTS = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
CONTRALATERAL_MAP = {
    J_L_KNEE: J_R_KNEE, J_R_KNEE: J_L_KNEE,
    J_L_ANKLE: J_R_ANKLE, J_R_ANKLE: J_L_ANKLE,
    J_L_FOOT: J_R_FOOT, J_R_FOOT: J_L_FOOT,
}


def inject_limb_swap_and_lag(
    joints_ref: np.ndarray,
    mask_frames: np.ndarray,
    occ_joints: list[int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate realistic monocular crossover occlusion with temporally coherent AR(1) confidence:
      1) Initial ~25% of window: brief confidence dip (<0.35) as the legs first cross.
      2) Remaining ~75% of window: detector latches onto the visible contralateral leg
         with deceptive high confidence (~0.55-0.75), defeating naive confidence thresholding.
    """
    corrupted = joints_ref.copy()
    conf = np.ones((len(joints_ref), 22), dtype=np.float64)
    t_entry = int(mask_frames[0])
    n_occ = len(mask_frames)

    for j_occ in occ_joints:
        j_near = CONTRALATERAL_MAP[j_occ]
        c_state = 0.25
        pos_jitter = np.zeros(3, dtype=np.float64)

        for idx, t in enumerate(mask_frames):
            frac = (idx + 1) / max(n_occ, 1)
            alpha = min(1.0, frac / 0.45)
            pos_jitter = 0.85 * pos_jitter + rng.normal(0.0, 0.008, 3)

            corrupted[t, j_occ] = (
                (1.0 - 0.70 * alpha) * joints_ref[t_entry, j_occ]
                + (0.70 * alpha) * joints_ref[t, j_near]
                + pos_jitter
            )

            c_target = 0.22 if frac < 0.25 else 0.65
            c_state = 0.85 * c_state + 0.15 * c_target + rng.normal(0.0, 0.02)
            conf[t, j_occ] = float(np.clip(c_state, 0.05, 0.90))

    return corrupted, conf


def inject_overconfident_limb_swap(
    joints_ref: np.ndarray,
    mask_frames: np.ndarray,
    occ_joints: list[int],
    rng: np.random.Generator,
    conf_val: float = 0.95,
    hard_swap: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adversarial overconfident limb-swap: identical limb-swap trajectory (smooth AR(1) lag
    or hard instantaneous contralateral copy), while keypoint confidence stays flat high
    (default 0.95) across the entire occlusion window with zero confidence dip.
    """
    if hard_swap:
        corrupted = joints_ref.copy()
        for j_occ in occ_joints:
            j_near = CONTRALATERAL_MAP[j_occ]
            corrupted[mask_frames, j_occ] = (
                joints_ref[mask_frames, j_near]
                + rng.normal(0.0, 0.008, (len(mask_frames), 3))
            )
    else:
        corrupted, _ = inject_limb_swap_and_lag(joints_ref, mask_frames, occ_joints, rng)

    conf = np.ones((len(joints_ref), 22), dtype=np.float64)
    c_val = float(conf_val)
    for j_occ in occ_joints:
        conf[mask_frames, j_occ] = c_val
    return corrupted, conf


def inject_pelvis_yaw_ar1_jitter(
    joints: np.ndarray,
    std_deg: float = 10.0,
    phi: float = 0.92,
    rng: np.random.Generator | None = None,
    whole_body: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject stationary AR(1) rotational yaw noise into observed hip markers (or whole body
    around pelvis) in the horizontal XZ plane using the exact rot_y_from_yaw convention.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    out = joints.copy()
    T = len(out)
    std_rad = float(np.deg2rad(std_deg))
    innov_std = std_rad * float(np.sqrt(max(1.0 - phi ** 2, 1e-8)))
    dyaw = np.zeros(T, dtype=np.float64)
    if std_rad > 0.0:
        dyaw[0] = rng.normal(0.0, std_rad)
        for t in range(1, T):
            dyaw[t] = phi * dyaw[t - 1] + rng.normal(0.0, innov_std)

    c = np.cos(dyaw)
    s = np.sin(dyaw)
    p = out[:, J_PELVIS, :][:, [0, 2]]
    joints_rot = list(range(1, 22)) if whole_body else [J_L_HIP, J_R_HIP]
    for jh in joints_rot:
        rel = out[:, jh, :][:, [0, 2]] - p
        out[:, jh, 0] = p[:, 0] + c * rel[:, 0] + s * rel[:, 1]
        out[:, jh, 2] = p[:, 1] - s * rel[:, 0] + c * rel[:, 1]
    return out, dyaw


def add_ar1_pose_noise(
    joints: np.ndarray,
    std_m: float,
    phi: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add temporally correlated AR(1) 3D monocular pose-estimator jitter across all 22 joints."""
    if std_m <= 0.0:
        return joints.copy()
    innov_std = std_m * float(np.sqrt(max(1.0 - phi ** 2, 1e-8)))
    eps = np.zeros_like(joints, dtype=np.float64)
    eps[0] = rng.normal(0.0, std_m, joints.shape[1:])
    for t in range(1, len(joints)):
        eps[t] = phi * eps[t - 1] + rng.normal(0.0, innov_std, joints.shape[1:])
    return joints + eps


def inject_camera_raycast_occlusion(
    joints_ref: np.ndarray,
    fps: float,
    rng: np.random.Generator,
    sep_thresh_m: float = 0.11,
    min_bout_s: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """
    Fixed monocular corridor camera placed 4 m ahead of the subject's initial walking direction.
    Computes exact camera-plane horizontal overlap and depth ordering between left and right
    lower-limb chains at every frame; whenever the far-side leg passes within `sep_thresh_m`
    horizontally behind the near-side leg for >= `min_bout_s`, injects AR(1) limb-swap.
    """
    T = len(joints_ref)
    p0 = joints_ref[0, J_PELVIS, [0, 2]]
    p_init = joints_ref[min(int(0.5 * fps), T - 1), J_PELVIS, [0, 2]] - p0
    p_norm = float(np.linalg.norm(p_init))
    v_cam_dir = (p_init / p_norm) if p_norm >= 0.05 else np.array([0.0, 1.0], dtype=np.float64)
    cam_xz = p0 + 4.0 * v_cam_dir

    rel_p = joints_ref[:, J_PELVIS, :][:, [0, 2]] - cam_xz[None, :]
    d_hat = rel_p / np.maximum(np.linalg.norm(rel_p, axis=-1, keepdims=True), 1e-6)
    u_hat = np.stack([-d_hat[:, 1], d_hat[:, 0]], axis=-1)

    l_xz = 0.5 * (joints_ref[:, J_L_KNEE, :][:, [0, 2]] + joints_ref[:, J_L_ANKLE, :][:, [0, 2]]) - cam_xz[None, :]
    r_xz = 0.5 * (joints_ref[:, J_R_KNEE, :][:, [0, 2]] + joints_ref[:, J_R_ANKLE, :][:, [0, 2]]) - cam_xz[None, :]
    l_u = np.sum(l_xz * u_hat, axis=-1)
    r_u = np.sum(r_xz * u_hat, axis=-1)
    l_d = np.sum(l_xz * d_hat, axis=-1)
    r_d = np.sum(r_xz * d_hat, axis=-1)

    overlap = np.abs(l_u - r_u) < sep_thresh_m
    l_is_far = overlap & (l_d > r_d)
    r_is_far = overlap & (r_d > l_d)

    buf = int(0.40 * fps)
    min_len = max(int(min_bout_s * fps), 4)
    corrupted = joints_ref.copy()
    conf = np.ones((T, 22), dtype=np.float64)
    occ_frame_mask = np.zeros(T, dtype=bool)
    l_cnt, r_cnt = 0, 0

    for far_mask, leg_j in ((l_is_far, LEFT_LEG_JOINTS), (r_is_far, RIGHT_LEG_JOINTS)):
        fm = far_mask.copy()
        fm[:buf] = False
        fm[-buf:] = False
        padded = np.r_[False, fm, False]
        starts = np.where(padded[1:] & ~padded[:-1])[0]
        ends = np.where(~padded[1:] & padded[:-1])[0]
        for s_i, e_i in zip(starts, ends):
            if (e_i - s_i) >= min_len:
                frames = np.arange(s_i, e_i)
                occ_frame_mask[frames] = True
                if leg_j is LEFT_LEG_JOINTS:
                    l_cnt += len(frames)
                else:
                    r_cnt += len(frames)
                c_tmp, cf_tmp = inject_limb_swap_and_lag(joints_ref, frames, leg_j, rng)
                for j in leg_j:
                    corrupted[frames, j] = c_tmp[frames, j]
                    conf[frames, j] = cf_tmp[frames, j]

    dom_joints = LEFT_LEG_JOINTS if l_cnt >= r_cnt else RIGHT_LEG_JOINTS
    return corrupted, conf, occ_frame_mask, dom_joints


def reconstruct_spline(
    joints_obs: np.ndarray,
    valid_mask: np.ndarray,
    occ_joints: list[int],
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Offline non-causal Cubic Spline over frames marked valid (conf >= 0.35)."""
    rec = joints_obs.copy()
    dt = 1.0 / fps
    t_all = np.arange(len(rec), dtype=np.float64) * dt
    vel = np.gradient(lowpass_butterworth(rec, fps, 6.0), dt, axis=0)

    for j in occ_joints:
        v_idx = valid_mask[:, j].copy()
        v_idx[0] = True
        v_idx[-1] = True
        for d in range(3):
            cs = interp.CubicSpline(t_all[v_idx], rec[v_idx, j, d])
            rec[:, j, d] = cs(t_all)
            vel[:, j, d] = cs(t_all, 1)
    return rec, vel
