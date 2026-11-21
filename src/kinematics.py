# Updated biomechanics & kinematics engine (v2.1 — Reviewer-Hardened)
# Note: This is for informational purposes only. For medical advice or diagnosis,
# consult a professional. AI responses may include mistakes.

import pickle
import warnings
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial import ConvexHull

warnings.filterwarnings("ignore")

# SMPL 22-joint indices used in CARE-PD
J_PELVIS = 0
J_L_HIP, J_R_HIP = 1, 2
J_SPINE1, J_L_KNEE, J_R_KNEE = 3, 4, 5
J_SPINE2, J_L_ANKLE, J_R_ANKLE = 6, 7, 8
J_SPINE3, J_L_FOOT, J_R_FOOT = 9, 10, 11
J_NECK, J_L_COLLAR, J_R_COLLAR, J_HEAD = 12, 13, 14, 15
J_L_SHOULDER, J_R_SHOULDER = 16, 17
J_L_ELBOW, J_R_ELBOW = 18, 19
J_L_WRIST, J_R_WRIST = 20, 21

# True de Leva (1996) anatomical segment CoM table:
# (proximal_joint, distal_joint, proximal_to_distal_com_ratio, mass_fraction)
# Note: Combined Forearm + Hand CoM ratio is ~0.682 along the elbow->wrist vector
# since SMPL-22 terminates at the wrist and hand mass extends distally past it.
DE_LEVA_SEGMENTS = [
    (J_HEAD, J_NECK, 0.500, 0.0694),          # Head & Neck
    (J_PELVIS, J_NECK, 0.540, 0.4346),        # Trunk (Pelvis -> C7/Neck)
    (J_L_SHOULDER, J_L_ELBOW, 0.577, 0.0271), # Left Upper Arm
    (J_R_SHOULDER, J_R_ELBOW, 0.577, 0.0271), # Right Upper Arm
    (J_L_ELBOW, J_L_WRIST, 0.682, 0.0223),    # Left Forearm + Hand
    (J_R_ELBOW, J_R_WRIST, 0.682, 0.0223),    # Right Forearm + Hand
    (J_L_HIP, J_L_KNEE, 0.410, 0.1416),       # Left Thigh
    (J_R_HIP, J_R_KNEE, 0.410, 0.1416),       # Right Thigh
    (J_L_KNEE, J_L_ANKLE, 0.446, 0.0433),     # Left Shank
    (J_R_KNEE, J_R_ANKLE, 0.446, 0.0433),     # Right Shank
    (J_L_ANKLE, J_L_FOOT, 0.442, 0.0137),     # Left Foot
    (J_R_ANKLE, J_R_FOOT, 0.442, 0.0137),     # Right Foot
]


def build_de_leva_joint_weights() -> np.ndarray:
    """Linearly map exact de Leva segment CoMs onto the 22 SMPL joint positions/velocities."""
    w = np.zeros(22, dtype=np.float64)
    for j_prox, j_dist, ratio, mass in DE_LEVA_SEGMENTS:
        w[j_prox] += mass * (1.0 - ratio)
        w[j_dist] += mass * ratio
    return w / w.sum()


DE_LEVA_JOINT_WEIGHTS = build_de_leva_joint_weights()


class _DummyChumpy:
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state


class _SafeSMPLUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if "chumpy" in module:
            return _DummyChumpy
        return super().find_class(module, name)


def load_smpl_skeleton(smpl_pkl_path: str):
    """Load neutral rest-pose joints (24, 3) and kinematic parent indices."""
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

    v_template = _to_np(smpl["v_template"])
    j_reg = _to_np(smpl["J_regressor"])
    j_rest = j_reg @ v_template
    parents = _to_np(smpl["kintree_table"])[0].astype(int)
    parents[0] = -1
    return j_rest, parents


def rodrigues_batch(rvecs: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues formula: axis-angle (..., 3) -> rotation matrices (..., 3, 3)."""
    angles = np.linalg.norm(rvecs, axis=-1, keepdims=True)
    safe_angles = np.where(angles < 1e-8, 1.0, angles)
    axes = np.where(angles < 1e-8, 0.0, rvecs / safe_angles)

    ax_x, ax_y, ax_z = axes[..., 0], axes[..., 1], axes[..., 2]
    zeros = np.zeros_like(ax_x)
    k_mat = np.stack([
        zeros, -ax_z, ax_y,
        ax_z, zeros, -ax_x,
        -ax_y, ax_x, zeros
    ], axis=-1).reshape(rvecs.shape[:-1] + (3, 3))

    eye = np.broadcast_to(np.eye(3), k_mat.shape)
    sin_a = np.sin(angles)[..., None]
    cos_a = np.cos(angles)[..., None]
    return eye + sin_a * k_mat + (1.0 - cos_a) * np.matmul(k_mat, k_mat)


def smpl_forward_kinematics(
    pose: np.ndarray,
    trans: np.ndarray,
    j_rest: np.ndarray,
    parents: np.ndarray,
) -> np.ndarray:
    """Convert SMPL pose (T, 72) and translation (T, 3) into 22 3D joint positions (T, 22, 3)."""
    n_frames = pose.shape[0]
    pose_aa = pose.reshape(n_frames, 24, 3)
    rot_mats = rodrigues_batch(pose_aa)

    j_pos = np.zeros((n_frames, 24, 3), dtype=np.float64)
    g_rot = np.zeros((n_frames, 24, 3, 3), dtype=np.float64)

    for j in range(24):
        p = int(parents[j])
        if p < 0:
            g_rot[:, j] = rot_mats[:, j]
            j_pos[:, j] = j_rest[j] + trans
        else:
            g_rot[:, j] = np.matmul(g_rot[:, p], rot_mats[:, j])
            offset = j_rest[j] - j_rest[p]
            j_pos[:, j] = j_pos[:, p] + np.einsum("tij,j->ti", g_rot[:, p], offset)

    return j_pos[:, :22, :]


def lowpass_butterworth(signal: np.ndarray, fps: float, cutoff_hz: float = 6.0) -> np.ndarray:
    """Zero-lag 4th-order Butterworth low-pass filter."""
    if len(signal) < 18 or fps <= 2.0 * cutoff_hz:
        return signal.copy()
    nyq = 0.5 * fps
    b, a = butter(2, cutoff_hz / nyq, btype="low")
    return filtfilt(b, a, signal, axis=0)


def compute_pelvis_heading(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unwrapped pelvis yaw angle (rad) and unit forward vector in horizontal (x, z) plane."""
    hip_vec_x = joints[:, J_L_HIP, 0] - joints[:, J_R_HIP, 0]
    hip_vec_z = joints[:, J_L_HIP, 2] - joints[:, J_R_HIP, 2]

    fwd_x = -hip_vec_z
    fwd_z = hip_vec_x
    norm = np.maximum(np.hypot(fwd_x, fwd_z), 1e-8)
    unit_fwd_xz = np.stack([fwd_x / norm, fwd_z / norm], axis=-1)
    yaw = np.unwrap(np.arctan2(unit_fwd_xz[:, 0], unit_fwd_xz[:, 1]))
    return yaw, unit_fwd_xz


def estimate_foot_contact_probs(
    joints: np.ndarray,
    fps: float,
    joints_vel: np.ndarray | None = None,
    floor_y: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Smooth stance-contact probabilities p_L, p_R in [0, 1] using physical toe-plane floor_y.
    Uses direct estimator velocities when provided so causal filters remain 100% leak-free.
    """
    dt = 1.0 / fps
    if floor_y is None:
        min_toe_y = np.minimum(joints[:, J_L_FOOT, 1], joints[:, J_R_FOOT, 1])
        floor_y = float(np.percentile(min_toe_y, 5))

    l_clear = joints[:, J_L_FOOT, 1] - floor_y
    r_clear = joints[:, J_R_FOOT, 1] - floor_y

    if joints_vel is not None:
        l_spd = np.linalg.norm(joints_vel[:, J_L_ANKLE, :][:, [0, 2]], axis=-1)
        r_spd = np.linalg.norm(joints_vel[:, J_R_ANKLE, :][:, [0, 2]], axis=-1)
    else:
        l_xz = joints[:, J_L_ANKLE, :][:, [0, 2]]
        r_xz = joints[:, J_R_ANKLE, :][:, [0, 2]]
        l_spd = np.linalg.norm(np.gradient(lowpass_butterworth(l_xz, fps, 8.0), dt, axis=0), axis=-1)
        r_spd = np.linalg.norm(np.gradient(lowpass_butterworth(r_xz, fps, 8.0), dt, axis=0), axis=-1)

    p_l = (1.0 / (1.0 + np.exp((l_clear - 0.035) / 0.012))) * (1.0 / (1.0 + np.exp((l_spd - 0.38) / 0.10)))
    p_r = (1.0 / (1.0 + np.exp((r_clear - 0.035) / 0.012))) * (1.0 / (1.0 + np.exp((r_spd - 0.38) / 0.10)))
    return np.clip(p_l, 1e-3, 1.0 - 1e-3), np.clip(p_r, 1e-3, 1.0 - 1e-3), floor_y


def build_foot_polygon_xz(
    ankle_xz: np.ndarray,
    toe_xz: np.ndarray,
    foot_half_width: float = 0.045,
) -> np.ndarray:
    """Anatomical 4-corner 2D foot rectangle in (x, z) meters, guarded against degenerate overlap."""
    vec = toe_xz - ankle_xz
    raw_len = float(np.linalg.norm(vec))
    if raw_len > 1e-4:
        u = vec / raw_len
        eff_toe = toe_xz
    else:
        # Fallback orientation prevents degenerate zero-area hulls (QhullError) under severe corruption
        u = np.array([0.0, 1.0], dtype=np.float64)
        eff_toe = ankle_xz + 0.08 * u

    perp = np.array([-u[1], u[0]], dtype=np.float64)
    heel = ankle_xz - 0.035 * u
    tip = eff_toe + 0.030 * u
    return np.array([
        heel - foot_half_width * perp,
        heel + foot_half_width * perp,
        tip + foot_half_width * perp,
        tip - foot_half_width * perp,
    ], dtype=np.float64)


def signed_distance_to_convex_polygon(points_xz: np.ndarray, poly_pts: np.ndarray) -> np.ndarray:
    """Vectorized exact signed Euclidean distance from (N, 2) points to CCW convex polygon."""
    pts_2d = np.atleast_2d(points_xz)
    hull = ConvexHull(poly_pts)
    verts = poly_pts[hull.vertices]
    m_edges = len(verts)

    min_dist_sq = np.full(len(pts_2d), np.inf, dtype=np.float64)
    inside = np.ones(len(pts_2d), dtype=bool)

    for i in range(m_edges):
        a = verts[i]
        b = verts[(i + 1) % m_edges]
        edge = b - a
        edge_len_sq = max(float(np.dot(edge, edge)), 1e-12)
        edge_len = np.sqrt(edge_len_sq)
        inward_n = np.array([-edge[1], edge[0]], dtype=np.float64) / edge_len

        rel = pts_2d - a[None, :]
        inside &= (rel @ inward_n) >= 0.0

        t_proj = np.clip((rel @ edge) / edge_len_sq, 0.0, 1.0)
        closest = a[None, :] + t_proj[:, None] * edge[None, :]
        dist_sq = np.sum((pts_2d - closest) ** 2, axis=-1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    dist = np.sqrt(min_dist_sq)
    return np.where(inside, dist, -dist)


def compute_biomechanics(
    joints: np.ndarray,
    fps: float = 100.0,
    joints_vel: np.ndarray | None = None,
    floor_y_ref: float | None = None,
    smooth_com_cutoff: float | None = 6.0,
) -> dict:
    """
    Master biomechanics pipeline using true de Leva segment CoMs, optional causal state-estimator
    velocities, and soft-contact support mixture.
    """
    dt = 1.0 / fps

    com_raw = np.einsum("j,tjk->tk", DE_LEVA_JOINT_WEIGHTS, joints)
    if joints_vel is not None:
        com = com_raw
        com_vel = np.einsum("j,tjk->tk", DE_LEVA_JOINT_WEIGHTS, joints_vel)
    else:
        com = lowpass_butterworth(com_raw, fps, smooth_com_cutoff) if smooth_com_cutoff else com_raw
        com_vel = np.gradient(com, dt, axis=0)

    p_l, p_r, floor_y = estimate_foot_contact_probs(
        joints, fps, joints_vel=joints_vel, floor_y=floor_y_ref
    )
    l_pend = float(np.clip(np.mean(com[:, 1] - floor_y), 0.70, 1.15))
    omega0 = float(np.sqrt(9.81 / l_pend))

    com_xz = com[:, [0, 2]]
    com_vel_xz = com_vel[:, [0, 2]]
    xcom_xz = com_xz + com_vel_xz / omega0

    yaw, heading_xz = compute_pelvis_heading(joints)
    yaw_smooth = lowpass_butterworth(yaw, fps, 2.5)
    yaw_rate = np.gradient(yaw_smooth, dt)

    # Smooth probabilistic support mixture (eliminates hard 0.45 step-cutoff spikes)
    w_lr = p_l * p_r
    w_l = p_l * (1.0 - p_r)
    w_r = (1.0 - p_l) * p_r
    w_sum = np.maximum(w_lr + w_l + w_r, 1e-8)
    w_lr, w_l, w_r = w_lr / w_sum, w_l / w_sum, w_r / w_sum

    n_frames = len(joints)
    mos_soft = np.zeros(n_frames, dtype=np.float64)
    mos_ap = np.zeros(n_frames, dtype=np.float64)
    mos_ml = np.zeros(n_frames, dtype=np.float64)

    for t in range(n_frames):
        l_ank = joints[t, J_L_ANKLE, [0, 2]]
        l_toe = joints[t, J_L_FOOT, [0, 2]]
        r_ank = joints[t, J_R_ANKLE, [0, 2]]
        r_toe = joints[t, J_R_FOOT, [0, 2]]

        poly_l = build_foot_polygon_xz(l_ank, l_toe)
        poly_r = build_foot_polygon_xz(r_ank, r_toe)
        poly_lr = np.vstack([poly_l, poly_r])

        pt = xcom_xz[t : t + 1]
        d_lr = float(signed_distance_to_convex_polygon(pt, poly_lr)[0])
        d_l = float(signed_distance_to_convex_polygon(pt, poly_l)[0])
        d_r = float(signed_distance_to_convex_polygon(pt, poly_r)[0])

        mos_soft[t] = w_lr[t] * d_lr + w_l[t] * d_l + w_r[t] * d_r

        fwd = heading_xz[t]
        lat = np.array([fwd[1], -fwd[0]], dtype=np.float64)
        bos_center = w_lr[t] * 0.5 * (l_ank + r_ank) + w_l[t] * l_ank + w_r[t] * r_ank
        rel_xcom = xcom_xz[t] - bos_center
        mos_ap[t] = float(np.dot(rel_xcom, fwd))
        mos_ml[t] = float(np.dot(rel_xcom, lat))

    return {
        "com": com,
        "com_vel": com_vel,
        "xcom_xz": xcom_xz,
        "mos": mos_soft,
        "mos_ap_rel": mos_ap,
        "mos_ml_rel": mos_ml,
        "p_left": p_l,
        "p_right": p_r,
        "mode_weights": np.stack([w_lr, w_l, w_r], axis=-1),
        "yaw": yaw,
        "yaw_smooth": yaw_smooth,
        "yaw_rate": yaw_rate,
        "omega0": omega0,
        "l_pend": l_pend,
        "floor_y": floor_y,
    }
