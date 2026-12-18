"""
MERCon v2 50D Coupled Ornstein-Uhlenbeck Extended Kalman Filter (OU-EKF),
Batched 256-Hypothesis (4 Label States x 64 Leg Outlier Subsets) Swap/Outlier HMM,
Sequential Scalar Bone-Length EKF Update, Exact Page Onset Rollback,
Online Innovation-Matched R Adaptation, GPB1 Fixed-Lag & Full RTS Smoothers,
and Matched World-Frame EKF Ablation.

State layout (50D, Pelvis-Local Coupled EKF):
    0:3    p          pelvis (mid-hip) world position
    3:6    p_dot      pelvis world velocity
    6      psi        pelvis yaw (rad)
    7      omega      pelvis yaw rate (rad/s)
    8:11   u_UB       pelvis-local upper-body centroid position
    11:14  u_UB_dot   pelvis-local upper-body centroid velocity
    14:20  u_0, ud_0  L knee local pos, vel
    20:26  u_1, ud_1  R knee local pos, vel
    26:32  u_2, ud_2  L ankle local pos, vel
    32:38  u_3, ud_3  R ankle local pos, vel
    38:44  u_4, ud_4  L foot D local pos, vel
    44:50  u_5, ud_5  R foot D local pos, vel

Measurement layout (27D, world coordinates):
    0:3    z_hip_L
    3:6    z_hip_R
    6:9    z_UB
    9:12   z_knee_L   (leg 0)
    12:15  z_knee_R   (leg 1)
    15:18  z_ankle_L  (leg 2)
    18:21  z_ankle_R  (leg 3)
    21:24  z_foot_L   (leg 4)
    24:27  z_foot_R   (leg 5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .kinematics import (
    C_ANKLE_L,
    C_ANKLE_R,
    C_FOOT_L,
    C_FOOT_R,
    C_HIP_L,
    C_HIP_R,
    C_KNEE_L,
    C_KNEE_R,
    DEFAULT_DE_LEVA_MALE,
    DeLevaModel,
    ddrot_y,
    drot_y,
    pelvis_basis,
    rot_y,
    yaw_from_hips,
)

STATE_DIM = 50
MEAS_DIM = 27
N_LEGS = 6

IDX_P = slice(0, 3)
IDX_P_VEL = slice(3, 6)
IDX_PSI = 6
IDX_OMEGA = 7
IDX_UB = slice(8, 11)
IDX_UB_VEL = slice(11, 14)

LEG_POS_SLICES = tuple(slice(14 + 6 * k, 17 + 6 * k) for k in range(N_LEGS))
LEG_VEL_SLICES = tuple(slice(17 + 6 * k, 20 + 6 * k) for k in range(N_LEGS))
MEAS_LEG_SLICES = tuple(slice(9 + 3 * k, 12 + 3 * k) for k in range(N_LEGS))

# Bone-length constraint topology (applied sequentially in order: knee, ankle, foot; L then R)
# Each entry: (child_leg_idx, parent_leg_idx_or_None_for_hip, hip_sign_if_None)
BONE_EDGES: Tuple[Tuple[int, Optional[int], float], ...] = (
    (0, None, +1.0),  # L thigh:  hip_L [+b,0,0] -> knee_L (0)
    (2, 0, 0.0),      # L shank:  knee_L (0) -> ankle_L (2)
    (4, 2, 0.0),      # L foot:   ankle_L (2) -> foot_L (4)
    (1, None, -1.0),  # R thigh:  hip_R [-b,0,0] -> knee_R (1)
    (3, 1, 0.0),      # R shank:  knee_R (1) -> ankle_R (3)
    (5, 3, 0.0),      # R foot:   ankle_R (3) -> foot_R (5)
)

# 4 discrete label states: 0=(0,0) normal, 1=(0,1) legs swapped, 2=(1,0) hips swapped, 3=(1,1) both
LABEL_STATES = ((0, 0), (0, 1), (1, 0), (1, 1))


def _build_perm_indices() -> np.ndarray:
    """Return (4, 27) index array permuting measurements for each (h, s) hypothesis."""
    perms = np.tile(np.arange(MEAS_DIM, dtype=np.int64), (4, 1))
    # h = 1 swaps hip_L (0:3) <-> hip_R (3:6)
    for idx, (h, s) in enumerate(LABEL_STATES):
        if h == 1:
            perms[idx, 0:3] = [3, 4, 5]
            perms[idx, 3:6] = [0, 1, 2]
        if s == 1:
            perms[idx, 9:12] = [12, 13, 14]
            perms[idx, 12:15] = [9, 10, 11]
            perms[idx, 15:18] = [18, 19, 20]
            perms[idx, 18:21] = [15, 16, 17]
            perms[idx, 21:24] = [24, 25, 26]
            perms[idx, 24:27] = [21, 22, 23]
    return perms


def _build_outlier_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact 64 outlier-subset masks and padded covariance masks for 6 leg joints."""
    n_sub = 1 << N_LEGS  # 64
    out_masks = np.zeros((n_sub, N_LEGS), dtype=np.bool_)
    for m in range(n_sub):
        for k in range(N_LEGS):
            if (m >> k) & 1:
                out_masks[m, k] = True
    out_counts = np.sum(out_masks, axis=1).astype(np.int64)
    inlier_dims = (9 + 3 * (N_LEGS - out_counts)).astype(np.int64)

    row_inlier = np.ones((n_sub, MEAS_DIM), dtype=np.bool_)
    for k in range(N_LEGS):
        row_inlier[:, 9 + 3 * k : 12 + 3 * k] = ~out_masks[:, k : k + 1]

    mask_mat = (row_inlier[:, :, None] & row_inlier[:, None, :]).astype(np.float64)
    diag_pad = np.zeros((n_sub, MEAS_DIM, MEAS_DIM), dtype=np.float64)
    idx_diag = np.arange(MEAS_DIM)
    diag_pad[:, idx_diag, idx_diag] = (~row_inlier).astype(np.float64)
    return out_masks, out_counts, inlier_dims, row_inlier, mask_mat, diag_pad


_PERM_INDICES = _build_perm_indices()
(
    _OUT_MASKS,
    _OUT_COUNTS,
    _INLIER_DIMS,
    _ROW_INLIER,
    _MASK_MAT,
    _DIAG_PAD,
) = _build_outlier_tables()
_BIT_POWERS = (1 << np.arange(N_LEGS, dtype=np.int64))
_I50 = np.eye(STATE_DIM, dtype=np.float64)
_I3 = np.eye(3, dtype=np.float64)
_LOG_2PI = float(np.log(2.0 * np.pi))


# =============================================================================
# 1. Exact Ornstein-Uhlenbeck Discretization (Numerically Stable for All tau)
# =============================================================================
def ou_block_1d(dt: float, tau: float, sigma_v: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact discrete-time (F, Q) for 1D position-velocity Ornstein-Uhlenbeck SDE:
        dp = v dt,   dv = -(1/tau) v dt + sigma_v * sqrt(2/tau) dW_t

    Uses exact closed form for x = dt/tau >= 1e-4 and 5th-order Taylor expansion
    for x < 1e-4 so the CWNA limit (tau -> inf with q = 2*sigma_v^2/tau fixed)
    is accurate to machine precision (~1e-15).
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    if sigma_v < 0.0:
        raise ValueError(f"sigma_v must be non-negative, got {sigma_v}")

    x = dt / tau
    a = float(np.exp(-x))
    q_c = 2.0 * (sigma_v * sigma_v) / tau

    if x >= 1e-4:
        one_minus_a = float(-np.expm1(-x))
        one_minus_a2 = float(-np.expm1(-2.0 * x))
        f12 = tau * one_minus_a
        sv2 = sigma_v * sigma_v
        q11 = sv2 * (tau * tau) * (2.0 * x - 3.0 + 4.0 * a - a * a)
        q12 = sv2 * tau * (one_minus_a * one_minus_a)
        q22 = sv2 * one_minus_a2
    else:
        # Exact Taylor series avoiding cancellation when dt / tau << 1
        f12 = dt * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0))))
        q11 = q_c * (dt ** 3) * (
            1.0 / 3.0
            - 0.25 * x
            + (7.0 / 60.0) * (x ** 2)
            - (1.0 / 24.0) * (x ** 3)
            + (31.0 / 2520.0) * (x ** 4)
        )
        one_m_a_div_x = 1.0 - 0.5 * x + (1.0 / 6.0) * (x ** 2) - (1.0 / 24.0) * (x ** 3)
        q12 = 0.5 * q_c * (dt ** 2) * (one_m_a_div_x ** 2)
        q22 = q_c * dt * (1.0 - x + (2.0 / 3.0) * (x ** 2) - (1.0 / 3.0) * (x ** 3) + (2.0 / 15.0) * (x ** 4))

    F = np.array([[1.0, f12], [0.0, a]], dtype=np.float64)
    Q = np.array([[max(q11, 0.0), q12], [q12, max(q22, 0.0)]], dtype=np.float64)
    return F, Q


def build_ou_50d(
    dt: float,
    tau_p: float,
    sigma_vp: float,
    tau_omega: float,
    sigma_omega: float,
    tau_ub: float,
    sigma_vub: float,
    tau_limb: float,
    sigma_vlimb: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble exact block-diagonal 50x50 (F, Q) matrices for the coupled OU state."""
    F = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
    Q = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)

    def _place_3d(pos_sl: slice, vel_sl: slice, f2: np.ndarray, q2: np.ndarray) -> None:
        p0, v0 = pos_sl.start, vel_sl.start
        for d in range(3):
            F[p0 + d, p0 + d] = f2[0, 0]
            F[p0 + d, v0 + d] = f2[0, 1]
            F[v0 + d, p0 + d] = f2[1, 0]
            F[v0 + d, v0 + d] = f2[1, 1]
            Q[p0 + d, p0 + d] = q2[0, 0]
            Q[p0 + d, v0 + d] = q2[0, 1]
            Q[v0 + d, p0 + d] = q2[1, 0]
            Q[v0 + d, v0 + d] = q2[1, 1]

    fp, qp = ou_block_1d(dt, tau_p, sigma_vp)
    _place_3d(IDX_P, IDX_P_VEL, fp, qp)

    fw, qw = ou_block_1d(dt, tau_omega, sigma_omega)
    F[IDX_PSI : IDX_OMEGA + 1, IDX_PSI : IDX_OMEGA + 1] = fw
    Q[IDX_PSI : IDX_OMEGA + 1, IDX_PSI : IDX_OMEGA + 1] = qw

    fub, qub = ou_block_1d(dt, tau_ub, sigma_vub)
    _place_3d(IDX_UB, IDX_UB_VEL, fub, qub)

    fl, ql = ou_block_1d(dt, tau_limb, sigma_vlimb)
    for k in range(N_LEGS):
        _place_3d(LEG_POS_SLICES[k], LEG_VEL_SLICES[k], fl, ql)

    return F, Q


def psd_congruence_cap(P: np.ndarray, max_var: float) -> np.ndarray:
    """
    PSD-preserving variance cap via congruence transform P <- D P D
    where D_ii = min(1, sqrt(max_var / P_ii)). Preserves correlation structure.
    """
    P_sym = 0.5 * (P + P.T)
    diag = np.diag(P_sym)
    if np.all(diag <= max_var):
        return P_sym
    scale = np.where(diag > max_var, np.sqrt(max_var / np.maximum(diag, 1e-18)), 1.0)
    P_cap = (P_sym * scale[:, None]) * scale[None, :]
    return 0.5 * (P_cap + P_cap.T)


# =============================================================================
# 2. Exact Measurement Model, Analytical Jacobians & Velocity Outputs
# =============================================================================
def measurement_h_pelvis_local(x: np.ndarray, b_hip: float) -> np.ndarray:
    """Exact 27D nonlinear measurement function h(x) for the pelvis-local 50D state."""
    p = x[IDX_P]
    R = rot_y(float(x[IDX_PSI]))
    z = np.empty(MEAS_DIM, dtype=np.float64)
    # Hips: [+b, 0, 0] and [-b, 0, 0] -> R[:, 0] * (+b / -b)
    hip_off = b_hip * R[:, 0]
    z[0:3] = p + hip_off
    z[3:6] = p - hip_off
    z[6:9] = p + R @ x[IDX_UB]
    for k in range(N_LEGS):
        z[9 + 3 * k : 12 + 3 * k] = p + R @ x[LEG_POS_SLICES[k]]
    return z


def measurement_jacobian_pelvis_local(x: np.ndarray, b_hip: float) -> np.ndarray:
    """Exact 27x50 analytical Jacobian H = dh/dx for the pelvis-local 50D state."""
    psi = float(x[IDX_PSI])
    R = rot_y(psi)
    dR = drot_y(psi)
    H = np.zeros((MEAS_DIM, STATE_DIM), dtype=np.float64)

    # Hip L & R
    dhip_off = b_hip * dR[:, 0]
    H[0:3, IDX_P] = _I3
    H[0:3, IDX_PSI] = dhip_off
    H[3:6, IDX_P] = _I3
    H[3:6, IDX_PSI] = -dhip_off

    # Upper-body centroid
    H[6:9, IDX_P] = _I3
    H[6:9, IDX_PSI] = dR @ x[IDX_UB]
    H[6:9, IDX_UB] = R

    # 6 lower-limb joints
    for k in range(N_LEGS):
        ms = MEAS_LEG_SLICES[k]
        ps = LEG_POS_SLICES[k]
        H[ms, IDX_P] = _I3
        H[ms, IDX_PSI] = dR @ x[ps]
        H[ms, ps] = R

    return H


def world_velocity_pelvis_local(x: np.ndarray, b_hip: float) -> np.ndarray:
    """
    Exact 27D world velocity output v_world(x) via rigid-body transport theorem:
        v_k = p_dot + R(psi) u_dot_k + omega * R'(psi) u_k
    Layout matches measurement_h_pelvis_local (hips, UB, 6 legs).
    """
    p_dot = x[IDX_P_VEL]
    psi = float(x[IDX_PSI])
    omega = float(x[IDX_OMEGA])
    R = rot_y(psi)
    dR = drot_y(psi)
    v = np.empty(MEAS_DIM, dtype=np.float64)

    dhip_off = omega * b_hip * dR[:, 0]
    v[0:3] = p_dot + dhip_off
    v[3:6] = p_dot - dhip_off
    v[6:9] = p_dot + R @ x[IDX_UB_VEL] + omega * (dR @ x[IDX_UB])
    for k in range(N_LEGS):
        v[9 + 3 * k : 12 + 3 * k] = (
            p_dot
            + R @ x[LEG_VEL_SLICES[k]]
            + omega * (dR @ x[LEG_POS_SLICES[k]])
        )
    return v


def world_velocity_jacobian_pelvis_local(x: np.ndarray, b_hip: float) -> np.ndarray:
    """
    Exact 27x50 analytical Jacobian dv_world/dx (including d/dpsi = R' u_dot + omega R'' u).
    """
    psi = float(x[IDX_PSI])
    omega = float(x[IDX_OMEGA])
    R = rot_y(psi)
    dR = drot_y(psi)
    ddR = ddrot_y(psi)
    J = np.zeros((MEAS_DIM, STATE_DIM), dtype=np.float64)

    # Hips (u_dot = 0, u = [+/-b, 0, 0])
    J[0:3, IDX_P_VEL] = _I3
    J[0:3, IDX_PSI] = omega * b_hip * ddR[:, 0]
    J[0:3, IDX_OMEGA] = b_hip * dR[:, 0]
    J[3:6, IDX_P_VEL] = _I3
    J[3:6, IDX_PSI] = -omega * b_hip * ddR[:, 0]
    J[3:6, IDX_OMEGA] = -b_hip * dR[:, 0]

    # Upper body
    u_ub = x[IDX_UB]
    ud_ub = x[IDX_UB_VEL]
    J[6:9, IDX_P_VEL] = _I3
    J[6:9, IDX_PSI] = dR @ ud_ub + omega * (ddR @ u_ub)
    J[6:9, IDX_OMEGA] = dR @ u_ub
    J[6:9, IDX_UB] = omega * dR
    J[6:9, IDX_UB_VEL] = R

    # 6 leg joints
    for k in range(N_LEGS):
        ms = MEAS_LEG_SLICES[k]
        ps = LEG_POS_SLICES[k]
        vs = LEG_VEL_SLICES[k]
        u_k = x[ps]
        ud_k = x[vs]
        J[ms, IDX_P_VEL] = _I3
        J[ms, IDX_PSI] = dR @ ud_k + omega * (ddR @ u_k)
        J[ms, IDX_OMEGA] = dR @ u_k
        J[ms, ps] = omega * dR
        J[ms, vs] = R

    return J


def bone_length_and_jacobian_pelvis_local(
    x: np.ndarray,
    edge_idx: int,
    b_hip: float,
) -> Tuple[float, np.ndarray]:
    """
    Scalar bone length c(x) = ||u_child - u_parent|| and exact 1x50 Jacobian J = dc/dx
    in pelvis-local coordinates. Parent of knee is fixed hip [+/-b, 0, 0].
    """
    child_k, parent_k, hip_sign = BONE_EDGES[edge_idx]
    u_child = x[LEG_POS_SLICES[child_k]]
    if parent_k is None:
        u_parent = np.array([hip_sign * b_hip, 0.0, 0.0], dtype=np.float64)
    else:
        u_parent = x[LEG_POS_SLICES[parent_k]]

    d = u_child - u_parent
    c = float(np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]))
    J = np.zeros(STATE_DIM, dtype=np.float64)
    if c > 1e-3:
        unit = d / c
        J[LEG_POS_SLICES[child_k]] = unit
        if parent_k is not None:
            J[LEG_POS_SLICES[parent_k]] = -unit
    return c, J


def measurement_h_world(x: np.ndarray, b_hip: float) -> np.ndarray:
    """27D measurement function for the matched World-Frame 50D EKF ablation."""
    p = x[IDX_P]
    R = rot_y(float(x[IDX_PSI]))
    z = np.empty(MEAS_DIM, dtype=np.float64)
    hip_off = b_hip * R[:, 0]
    z[0:3] = p + hip_off
    z[3:6] = p - hip_off
    z[6:9] = x[IDX_UB]
    for k in range(N_LEGS):
        z[9 + 3 * k : 12 + 3 * k] = x[LEG_POS_SLICES[k]]
    return z


def measurement_jacobian_world(x: np.ndarray, b_hip: float) -> np.ndarray:
    """27x50 analytical Jacobian for the matched World-Frame 50D EKF ablation."""
    dR = drot_y(float(x[IDX_PSI]))
    H = np.zeros((MEAS_DIM, STATE_DIM), dtype=np.float64)
    dhip_off = b_hip * dR[:, 0]
    H[0:3, IDX_P] = _I3
    H[0:3, IDX_PSI] = dhip_off
    H[3:6, IDX_P] = _I3
    H[3:6, IDX_PSI] = -dhip_off
    H[6:9, IDX_UB] = _I3
    for k in range(N_LEGS):
        H[MEAS_LEG_SLICES[k], LEG_POS_SLICES[k]] = _I3
    return H


def bone_length_and_jacobian_world(
    x: np.ndarray,
    edge_idx: int,
    b_hip: float,
) -> Tuple[float, np.ndarray]:
    """Scalar bone length and exact 1x50 Jacobian in World coordinates."""
    child_k, parent_k, hip_sign = BONE_EDGES[edge_idx]
    p_child = x[LEG_POS_SLICES[child_k]]
    psi = float(x[IDX_PSI])
    if parent_k is None:
        R = rot_y(psi)
        p_parent = x[IDX_P] + hip_sign * b_hip * R[:, 0]
    else:
        p_parent = x[LEG_POS_SLICES[parent_k]]

    d = p_child - p_parent
    c = float(np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]))
    J = np.zeros(STATE_DIM, dtype=np.float64)
    if c > 1e-3:
        unit = d / c
        J[LEG_POS_SLICES[child_k]] = unit
        if parent_k is not None:
            J[LEG_POS_SLICES[parent_k]] = -unit
        else:
            dR = drot_y(psi)
            J[IDX_P] = -unit
            J[IDX_PSI] = -float(unit @ (hip_sign * b_hip * dR[:, 0]))
    return c, J


# =============================================================================
# 3. Tracker Configuration & Ring Buffer Record
# =============================================================================
@dataclass
class CoupledEKFConfig:
    """All physical parameters for the v2 50D Coupled OU-EKF & Swap/Outlier HMM."""

    fps: float = 30.0
    frame_mode: str = "pelvis_local"  # "pelvis_local" or "world" (ablation)

    # Fixed physiological OU time constants (seconds)
    tau_p: float = 0.60
    tau_omega: float = 0.50
    tau_ub: float = 0.35
    tau_limb: float = 0.25

    # OU stationary velocity stds (physiological defaults; fit via MLE on dev-A)
    sigma_vp: float = 0.50        # m/s
    sigma_omega: float = 1.00     # rad/s
    sigma_vub: float = 0.25       # m/s
    sigma_vlimb: float = 0.60     # m/s

    # Measurement noise (m^2) & adaptive R settings
    r_init: float = 0.005 ** 2
    r_min: float = 0.001 ** 2
    r_max: float = 0.15 ** 2
    tau_r: float = 2.0            # online R EMA time constant (s)
    adapt_r: bool = True
    hip_tilt_std: float = 0.008   # ~b * sin(5 deg) = 8 mm unmodeled pelvic list/tilt

    # 4-state swap HMM + uniform clutter outlier parameters (fit on dev-A)
    use_hmm_outliers: bool = True
    T_normal_leg: float = 20.0    # mean time before leg swap (s)
    T_normal_body: float = 60.0   # mean time before whole-body mirror (s)
    T_normal_hip: float = 120.0   # mean time before hip-only flip (s)
    T_swap: float = 0.50          # mean swap duration (s)
    p_cross_non_normal: float = 1e-4
    eps_outlier: float = 0.01     # per-leg-joint clutter probability
    r_out: float = 0.75           # uniform clutter sphere radius (m)

    # Sequential scalar bone-length constraint
    use_bone_constraint: bool = True
    sigma_bone: float = 0.015     # bone model std (m), fit on dev-A

    # Exact Page onset rollback
    use_rollback: bool = True
    rollback_window: int = 10     # L <= 10 frames

    # Optional PSD congruence cap (normally never triggered due to OU boundedness)
    max_var_cap: float = 100.0


@dataclass
class FrameRecord:
    """Single-frame record stored in the history/ring buffer (separate from emitted log!)."""

    frame_idx: int
    x_post: np.ndarray
    P_post: np.ndarray
    z_t: np.ndarray
    g_c_9: np.ndarray        # variance multipliers for [hip_L, hip_R, UB_factor, leg0..5]
    r_hat_used: float
    log_lik_4: np.ndarray    # marginal log-likelihood per (h, s)
    O_star_4: np.ndarray     # (4, 6) bool MAP outlier set per (h, s)
    pi_post: np.ndarray      # (4,)
    map_hs: int


# =============================================================================
# 4. Helper: Build 27D Measurement & Variance Multipliers from 14 Common Landmarks
# =============================================================================
def pack_measurement_from_common14(
    common14_t: np.ndarray,
    g_c_14_t: Optional[np.ndarray] = None,
    de_leva: DeLevaModel = DEFAULT_DE_LEVA_MALE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pack (14, 3) canonical landmarks into (z_27, g_c_9) where g_c_9 holds the
    variance multipliers for [hip_L, hip_R, UB_factor, leg0..5].
    """
    j = np.asarray(common14_t, dtype=np.float64)
    z = np.empty(MEAS_DIM, dtype=np.float64)
    z[0:3] = j[C_HIP_L]
    z[3:6] = j[C_HIP_R]
    z[6:9] = de_leva.compute_z_ub(j)
    z[9:12] = j[C_KNEE_L]
    z[12:15] = j[C_KNEE_R]
    z[15:18] = j[C_ANKLE_L]
    z[18:21] = j[C_ANKLE_R]
    z[21:24] = j[C_FOOT_L]
    z[24:27] = j[C_FOOT_R]

    if g_c_14_t is None:
        g14 = np.ones(14, dtype=np.float64)
    else:
        g14 = np.asarray(g_c_14_t, dtype=np.float64)

    g9 = np.empty(9, dtype=np.float64)
    g9[0] = g14[C_HIP_L]
    g9[1] = g14[C_HIP_R]
    g9[2] = float(de_leva.compute_ub_variance_factor(g14))
    g9[3] = g14[C_KNEE_L]
    g9[4] = g14[C_KNEE_R]
    g9[5] = g14[C_ANKLE_L]
    g9[6] = g14[C_ANKLE_R]
    g9[7] = g14[C_FOOT_L]
    g9[8] = g14[C_FOOT_R]
    return z, g9


def initialize_subject_geometry(
    common14_seq: np.ndarray,
    conf14_seq: Optional[np.ndarray],
    fps: float,
    trust_labels: bool = False,
    de_leva: DeLevaModel = DEFAULT_DE_LEVA_MALE,
) -> Dict[str, object]:
    """
    Initialize half-hip width b, frozen bone lengths L_ref (6,), initial yaw psi_0,
    and startup hip-swap flag h0 using the first >= 0.5 s of visible motion
    (hip midpoint speed > 0.3 m/s when available).
    """
    T = len(common14_seq)
    c14 = np.ones((T, 14), dtype=np.float64) if conf14_seq is None else np.asarray(conf14_seq, dtype=np.float64)
    hip_L = common14_seq[:, C_HIP_L, :]
    hip_R = common14_seq[:, C_HIP_R, :]
    mid = 0.5 * (hip_L + hip_R)

    # Hip midpoint velocity for startup forward-direction disambiguation
    dt = 1.0 / fps
    vel_mid = np.zeros_like(mid)
    if T > 1:
        vel_mid[1:] = (mid[1:] - mid[:-1]) / dt
        vel_mid[0] = vel_mid[1]
    spd_mid = np.linalg.norm(vel_mid[:, [0, 2]], axis=-1)

    hips_vis = (c14[:, C_HIP_L] >= 0.5) & (c14[:, C_HIP_R] >= 0.5)
    min_frames = max(int(round(0.5 * fps)), 5)
    moving_vis = hips_vis & (spd_mid > 0.30)

    if int(np.sum(moving_vis)) >= min_frames:
        idx_init = np.flatnonzero(moving_vis)[:min_frames]
    elif int(np.sum(hips_vis)) >= min_frames:
        idx_init = np.flatnonzero(hips_vis)[:min_frames]
    else:
        idx_init = np.arange(min(T, min_frames))

    # Label-free 3D hip half-width b
    b_hip = float(0.5 * np.median(np.linalg.norm(hip_L[idx_init] - hip_R[idx_init], axis=-1)))
    b_hip = max(b_hip, 0.05)

    # Initial yaw & startup hip-swap check
    psi_0 = float(yaw_from_hips(hip_L[0], hip_R[0]))
    h0 = 0
    if not trust_labels and len(idx_init) >= 2:
        v_bar = np.mean(vel_mid[idx_init], axis=0)
        if np.linalg.norm(v_bar[[0, 2]]) > 0.25:
            _, _, e_fwd = pelvis_basis(float(yaw_from_hips(np.mean(hip_L[idx_init], axis=0), np.mean(hip_R[idx_init], axis=0))))
            if float(e_fwd[0] * v_bar[0] + e_fwd[2] * v_bar[2]) < 0.0:
                psi_0 = float(np.arctan2(np.sin(psi_0 + np.pi), np.cos(psi_0 + np.pi)))
                h0 = 1

    # Frozen median bone lengths L_ref (6,) over clean init frames
    leg_c_idx = [C_KNEE_L, C_KNEE_R, C_ANKLE_L, C_ANKLE_R, C_FOOT_L, C_FOOT_R]
    L_ref = np.empty(6, dtype=np.float64)
    for e_i, (child_k, parent_k, hip_sign) in enumerate(BONE_EDGES):
        c_idx = leg_c_idx[child_k]
        p_idx = (C_HIP_L if hip_sign > 0 else C_HIP_R) if parent_k is None else leg_c_idx[parent_k]
        clean_e = (c14[:, c_idx] >= 0.5) & (c14[:, p_idx] >= 0.5)
        use_idx = np.flatnonzero(clean_e)[: max(min_frames, 15)]
        if len(use_idx) == 0:
            use_idx = idx_init
        dists = np.linalg.norm(common14_seq[use_idx, c_idx] - common14_seq[use_idx, p_idx], axis=-1)
        L_ref[e_i] = float(np.median(dists))

    # Build initial 50D state at frame 0 (using h0-corrected hip labels if flipped)
    z0, _ = pack_measurement_from_common14(common14_seq[0], None, de_leva=de_leva)
    if h0 == 1:
        z0 = z0[_PERM_INDICES[2]]
    p0 = 0.5 * (z0[0:3] + z0[3:6])
    R0_T = rot_y(psi_0).T
    x0 = np.zeros(STATE_DIM, dtype=np.float64)
    x0[IDX_P] = p0
    x0[IDX_PSI] = psi_0
    x0[IDX_UB] = R0_T @ (z0[6:9] - p0)
    for k in range(N_LEGS):
        x0[LEG_POS_SLICES[k]] = R0_T @ (z0[MEAS_LEG_SLICES[k]] - p0)

    return {
        "b_hip": b_hip,
        "L_ref": L_ref,
        "psi_0": psi_0,
        "h0": h0,
        "x0_pelvis_local": x0,
    }


# =============================================================================
# 5. Main 50D Coupled OU-EKF Tracker
# =============================================================================
class CoupledOUEKFTracker:
    """
    Strictly causal 50D coupled OU-EKF (or matched World-Frame EKF) with:
      - Exact batched 256-hypothesis (4 label states x 64 leg outlier subsets) HMM
      - Sequential scalar bone-length EKF update
      - Exact frame-indexed Page onset rollback (separate emitted vs. buffered logs!)
      - Online innovation-matched scalar R adaptation (Q fixed for identifiability)
    """

    def __init__(
        self,
        cfg: CoupledEKFConfig,
        b_hip: float,
        L_ref: Optional[np.ndarray] = None,
    ) -> None:
        assert cfg.r_min < cfg.r_max, f"r_min ({cfg.r_min}) must be < r_max ({cfg.r_max})"
        self.cfg = cfg
        self.dt = 1.0 / float(cfg.fps)
        self.b_hip = float(b_hip)
        self.L_ref = None if L_ref is None else np.asarray(L_ref, dtype=np.float64).copy()
        self.is_world = cfg.frame_mode == "world"
        if cfg.frame_mode not in ("pelvis_local", "world"):
            raise ValueError(f"Unknown frame_mode: {cfg.frame_mode}")

        # Exact linear OU (F, Q)
        self.F, self.Q = build_ou_50d(
            self.dt,
            cfg.tau_p, cfg.sigma_vp,
            cfg.tau_omega, cfg.sigma_omega,
            cfg.tau_ub, cfg.sigma_vub,
            cfg.tau_limb, cfg.sigma_vlimb,
        )

        # 4x4 label-HMM transition matrix T_hmm[i, j] = P(s_t = j | s_{t-1} = i)
        self.T_hmm = self._build_hmm_transition()

        # Precompute outlier clutter prior log-constants for the 64 leg subsets
        eps = float(np.clip(cfg.eps_outlier, 1e-12, 1.0 - 1e-12))
        kappa = 1.0 / ((4.0 / 3.0) * np.pi * (cfg.r_out ** 3))
        self.prior_log_64 = (
            _OUT_COUNTS * float(np.log(eps * kappa))
            + (N_LEGS - _OUT_COUNTS) * float(np.log(1.0 - eps))
            - 0.5 * _INLIER_DIMS * _LOG_2PI
        )

        # Online R EMA decay
        self.lam_r = float(-np.expm1(-self.dt / cfg.tau_r)) if cfg.tau_r > 0 else 0.0
        self.hip_tilt_var = float(cfg.hip_tilt_std ** 2)

        # Dynamic state (initialized via reset)
        self.x: np.ndarray = np.zeros(STATE_DIM, dtype=np.float64)
        self.P: np.ndarray = np.eye(STATE_DIM, dtype=np.float64) * 1e-2
        self.pi: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.map_hs: int = 0
        self.r_hat: float = float(np.clip(cfg.r_init, cfg.r_min, cfg.r_max))
        self.frame_idx: int = -1

        # Separate logs: emitted causal outputs are NEVER retroactively modified!
        self.buffer: List[FrameRecord] = []
        self.emitted_x: List[np.ndarray] = []
        self.emitted_P: List[np.ndarray] = []
        self.emitted_pi: List[np.ndarray] = []
        self.emitted_r_hat: List[float] = []
        self.emitted_nis: List[float] = []
        self.emitted_beta: List[np.ndarray] = []
        self.rollback_events: List[Tuple[int, int, int, int]] = []  # (detect_t, onset_t0, old_hs, new_hs)

    def _build_hmm_transition(self) -> np.ndarray:
        dt = self.dt
        a_leg = float(-np.expm1(-dt / self.cfg.T_normal_leg))
        a_hip = float(-np.expm1(-dt / self.cfg.T_normal_hip))
        a_body = float(-np.expm1(-dt / self.cfg.T_normal_body))
        beta = float(-np.expm1(-dt / self.cfg.T_swap))
        c = float(self.cfg.p_cross_non_normal)

        T = np.zeros((4, 4), dtype=np.float64)
        # Row 0: (0,0) -> (0,0), (0,1), (1,0), (1,1)
        a_sum = a_leg + a_hip + a_body
        T[0, 0] = max(1.0 - a_sum, 1e-6)
        T[0, 1] = a_leg
        T[0, 2] = a_hip
        T[0, 3] = a_body
        T[0] /= np.sum(T[0])

        # Rows 1, 2, 3: non-normal states
        for i in (1, 2, 3):
            T[i, 0] = beta
            for j in (1, 2, 3):
                if j != i:
                    T[i, j] = c
            T[i, i] = max(1.0 - beta - 2.0 * c, 1e-6)
            T[i] /= np.sum(T[i])
        return T

    def reset(
        self,
        x0: np.ndarray,
        P0: np.ndarray,
        pi0: Optional[np.ndarray] = None,
        r_init: Optional[float] = None,
    ) -> None:
        """Initialize filter prior before frame 0."""
        self.x = np.asarray(x0, dtype=np.float64).copy()
        self.P = 0.5 * (np.asarray(P0, dtype=np.float64) + np.asarray(P0, dtype=np.float64).T)
        if pi0 is None:
            self.pi = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            p = np.asarray(pi0, dtype=np.float64).copy()
            self.pi = p / np.sum(p)
        self.map_hs = int(np.argmax(self.pi))
        r0 = self.cfg.r_init if r_init is None else float(r_init)
        self.r_hat = float(np.clip(r0, self.cfg.r_min, self.cfg.r_max))
        self.frame_idx = -1
        self.buffer = []
        self.emitted_x = []
        self.emitted_P = []
        self.emitted_pi = []
        self.emitted_r_hat = []
        self.emitted_nis = []
        self.emitted_beta = []
        self.rollback_events = []

    def _h_and_H(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.is_world:
            return measurement_h_world(x, self.b_hip), measurement_jacobian_world(x, self.b_hip)
        return measurement_h_pelvis_local(x, self.b_hip), measurement_jacobian_pelvis_local(x, self.b_hip)

    def _build_R_diag(self, r_hat: float, g_c_9: np.ndarray) -> np.ndarray:
        """Build 27-element diagonal of R_t from scalar r_hat and 9 joint variance factors."""
        r_diag = np.empty(MEAS_DIM, dtype=np.float64)
        r_diag[0:3] = r_hat * g_c_9[0] + self.hip_tilt_var
        r_diag[3:6] = r_hat * g_c_9[1] + self.hip_tilt_var
        r_diag[6:9] = r_hat * g_c_9[2]
        for k in range(N_LEGS):
            r_diag[9 + 3 * k : 12 + 3 * k] = r_hat * g_c_9[3 + k]
        return r_diag

    def _apply_bone_constraints(self, x: np.ndarray, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Step 6: Sequential scalar Joseph-form bone-length EKF update."""
        if (not self.cfg.use_bone_constraint) or (self.L_ref is None):
            return x, P
        sig2 = float(self.cfg.sigma_bone ** 2)
        x_cur = x.copy()
        P_cur = P.copy()
        bone_fn = bone_length_and_jacobian_world if self.is_world else bone_length_and_jacobian_pelvis_local
        for e_i in range(6):
            c_val, J = bone_fn(x_cur, e_i, self.b_hip)
            if c_val <= 1e-3:
                continue
            PJ = P_cur @ J
            JPJ = float(J @ PJ)
            s = JPJ + sig2
            K = PJ / s
            x_cur = x_cur + K * (float(self.L_ref[e_i]) - c_val)
            # Exact algebraically equivalent Joseph update:
            # (I - KJ) P (I - KJ)^T + sig2 K K^T = P - K(JP) - (PJ^T)K^T + (JPJ^T + sig2) K K^T
            P_cur = P_cur - np.outer(K, PJ) - np.outer(PJ, K) + s * np.outer(K, K)
            P_cur = 0.5 * (P_cur + P_cur.T)
        return x_cur, P_cur

    def _joseph_update_subset(
        self,
        x_pred: np.ndarray,
        P_pred: np.ndarray,
        H: np.ndarray,
        S: np.ndarray,
        r_diag: np.ndarray,
        e_vec: np.ndarray,
        row_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact Joseph-form EKF update on the inlier rows of a single (h, s) hypothesis."""
        idx = np.flatnonzero(row_mask)
        H_I = H[idx, :]
        S_I = S[np.ix_(idx, idx)]
        r_I = r_diag[idx]
        e_I = e_vec[idx]

        HP = H_I @ P_pred  # (d_I, 50)
        K_I = np.linalg.solve(S_I, HP).T  # (50, d_I)
        x_new = x_pred + K_I @ e_I
        I_KH = _I50 - K_I @ H_I
        P_new = I_KH @ P_pred @ I_KH.T + (K_I * r_I[None, :]) @ K_I.T
        P_new = 0.5 * (P_new + P_new.T)
        return x_new, P_new

    def _refilter_single_frame_fixed(
        self,
        x_prev: np.ndarray,
        P_prev: np.ndarray,
        z_t: np.ndarray,
        g_c_9: np.ndarray,
        r_hat_used: float,
        fixed_hs: int,
        O_star_6: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Re-filter one frame with fixed label hypothesis, stored r_hat, and stored O*."""
        x_pred = self.F @ x_prev
        P_pred = self.F @ P_prev @ self.F.T + self.Q
        P_pred = 0.5 * (P_pred + P_pred.T)

        z_hat, H = self._h_and_H(x_pred)
        r_diag = self._build_R_diag(r_hat_used, g_c_9)
        S = H @ P_pred @ H.T
        S[np.arange(MEAS_DIM), np.arange(MEAS_DIM)] += r_diag
        S = 0.5 * (S + S.T)

        z_perm = z_t[_PERM_INDICES[fixed_hs]]
        e_vec = z_perm - z_hat
        mask_idx = int(np.sum(O_star_6.astype(np.int64) * _BIT_POWERS))
        x_upd, P_upd = self._joseph_update_subset(
            x_pred, P_pred, H, S, r_diag, e_vec, _ROW_INLIER[mask_idx]
        )
        x_upd, P_upd = self._apply_bone_constraints(x_upd, P_upd)
        if self.cfg.max_var_cap < np.inf:
            P_upd = psd_congruence_cap(P_upd, self.cfg.max_var_cap)
        return x_upd, P_upd

    def step(
        self,
        z_t: np.ndarray,
        g_c_9: Optional[np.ndarray] = None,
        fixed_hs: Optional[int] = None,
        predict_first: bool = True,
    ) -> Dict[str, object]:
        """
        Process one strictly causal frame t.

        Args:
            z_t: (27,) world measurement vector [hip_L, hip_R, UB, 6 legs].
            g_c_9: (9,) per-joint variance factors [hip_L, hip_R, UB_factor, leg0..5].
                   Defaults to all ones (isotropic unit factors).
            fixed_hs: Optional oracle label state (0..3) bypassing HMM (for T7 oracle test).
            predict_first: True for normal frames t >= 1 (or if prior is at t-1); set False
                           only if reset() placed prior directly at frame t=0.
        """
        self.frame_idx += 1
        t = self.frame_idx
        z_t = np.asarray(z_t, dtype=np.float64)
        g9 = np.ones(9, dtype=np.float64) if g_c_9 is None else np.asarray(g_c_9, dtype=np.float64)
        r_hat_used = self.r_hat

        # ------------------------------------------------------------------
        # Step 1: Predict
        # ------------------------------------------------------------------
        if predict_first:
            x_pred = self.F @ self.x
            P_pred = self.F @ self.P @ self.F.T + self.Q
            P_pred = 0.5 * (P_pred + P_pred.T)
        else:
            x_pred = self.x.copy()
            P_pred = self.P.copy()

        z_hat, H = self._h_and_H(x_pred)
        r_diag = self._build_R_diag(r_hat_used, g9)
        HP = H @ P_pred
        S = HP @ H.T
        S[np.arange(MEAS_DIM), np.arange(MEAS_DIM)] += r_diag
        S = 0.5 * (S + S.T)

        # 4 label-permuted residuals E_4: shape (4, 27)
        E_4 = z_t[_PERM_INDICES] - z_hat[None, :]

        # ------------------------------------------------------------------
        # Step 2 & 3: Joint 256-Hypothesis Evaluation + HMM Forward Step
        # ------------------------------------------------------------------
        if (not self.cfg.use_hmm_outliers) or (fixed_hs is not None):
            hs_use = 0 if fixed_hs is None else int(fixed_hs)
            pi_post = np.zeros(4, dtype=np.float64)
            pi_post[hs_use] = 1.0
            beta_4x6 = np.zeros((4, N_LEGS), dtype=np.float64)
            O_star_4 = np.zeros((4, N_LEGS), dtype=np.bool_)
            log_lik_4 = np.zeros(4, dtype=np.float64)

            L_full = np.linalg.cholesky(S)
            y_full = np.linalg.solve(L_full, E_4[hs_use])
            nis_val = float(y_full @ y_full)
            logdet_half = float(np.sum(np.log(np.diag(L_full))))
            log_lik_4[hs_use] = -0.5 * MEAS_DIM * _LOG_2PI - logdet_half - 0.5 * nis_val

            x_post, P_post = self._joseph_update_subset(
                x_pred, P_pred, H, S, r_diag, E_4[hs_use], _ROW_INLIER[0]
            )
            cur_map_hs = hs_use
        else:
            # Batched Cholesky over ONLY the 64 unique outlier-masked covariances!
            S_batch = S[None, :, :] * _MASK_MAT + _DIAG_PAD  # (64, 27, 27)
            L_batch = np.linalg.cholesky(S_batch)            # (64, 27, 27)
            logdet_half_64 = np.sum(
                np.log(np.diagonal(L_batch, axis1=1, axis2=2)), axis=1
            )  # (64,)

            # Solve all 4 label permutations against all 64 Cholesky factors in one call
            E_batch = E_4.T[None, :, :] * _ROW_INLIER[:, :, None]  # (64, 27, 4)
            Y_batch = np.linalg.solve(L_batch, E_batch)            # (64, 27, 4)
            quad_64x4 = np.sum(Y_batch * Y_batch, axis=1)          # (64, 4)

            log_lik_64x4 = (
                self.prior_log_64[:, None]
                - logdet_half_64[:, None]
                - 0.5 * quad_64x4
            )  # (64, 4)

            # Exact marginal log-likelihood per (h, s): log sum_O l_{hs, O}
            max_per_hs = np.max(log_lik_64x4, axis=0)              # (4,)
            exp_shifted = np.exp(log_lik_64x4 - max_per_hs[None, :])
            sum_exp_hs = np.sum(exp_shifted, axis=0)
            log_lik_4 = max_per_hs + np.log(sum_exp_hs)            # (4,)

            # Exact conditional outlier weights beta_{j | hs} (pi_pred cancels!)
            w_cond_64x4 = exp_shifted / sum_exp_hs[None, :]        # (64, 4)
            beta_4x6 = (w_cond_64x4.T @ _OUT_MASKS.astype(np.float64))  # (4, 6)
            O_star_4 = beta_4x6 > 0.5

            # HMM forward step
            pi_pred = self.T_hmm.T @ self.pi
            pi_pred = np.maximum(pi_pred, 1e-300)
            log_post_hs = np.log(pi_pred) + log_lik_4
            log_post_hs -= np.max(log_post_hs)
            pi_post = np.exp(log_post_hs)
            pi_post /= np.sum(pi_post)

            cur_map_hs = int(np.argmax(pi_post))
            nis_val = float(quad_64x4[0, cur_map_hs])

            # --------------------------------------------------------------
            # Step 4 & 5: Per-Hypothesis Joseph Update + Moment-Matching Collapse
            # --------------------------------------------------------------
            active = np.flatnonzero(pi_post > 1e-3)
            if len(active) == 0:
                active = np.array([cur_map_hs], dtype=np.int64)
            w_act = pi_post[active]
            w_act = w_act / np.sum(w_act)

            xs_act = []
            Ps_act = []
            for hs in active:
                mask_idx = int(np.sum(O_star_4[hs].astype(np.int64) * _BIT_POWERS))
                x_hs, P_hs = self._joseph_update_subset(
                    x_pred, P_pred, H, S, r_diag, E_4[hs], _ROW_INLIER[mask_idx]
                )
                xs_act.append(x_hs)
                Ps_act.append(P_hs)

            if len(active) == 1:
                x_post = xs_act[0]
                P_post = Ps_act[0]
            else:
                x_post = np.zeros(STATE_DIM, dtype=np.float64)
                for wi, xi in zip(w_act, xs_act):
                    x_post += wi * xi
                P_post = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
                for wi, xi, Pi in zip(w_act, xs_act, Ps_act):
                    dx = xi - x_post
                    P_post += wi * (Pi + np.outer(dx, dx))
                P_post = 0.5 * (P_post + P_post.T)

        # ------------------------------------------------------------------
        # Step 6: Sequential Scalar Bone-Length EKF Update
        # ------------------------------------------------------------------
        x_post, P_post = self._apply_bone_constraints(x_post, P_post)
        if self.cfg.max_var_cap < np.inf:
            P_post = psd_congruence_cap(P_post, self.cfg.max_var_cap)

        # Append current frame record to buffer (will be overwritten if rollback fires)
        rec = FrameRecord(
            frame_idx=t,
            x_post=x_post.copy(),
            P_post=P_post.copy(),
            z_t=z_t.copy(),
            g_c_9=g9.copy(),
            r_hat_used=r_hat_used,
            log_lik_4=log_lik_4.copy(),
            O_star_4=O_star_4.copy(),
            pi_post=pi_post.copy(),
            map_hs=cur_map_hs,
        )
        self.buffer.append(rec)

        # ------------------------------------------------------------------
        # Step 7: Exact Page Onset Rollback on MAP (h, s) Transition
        # ------------------------------------------------------------------
        prev_hs = self.map_hs
        if (
            self.cfg.use_rollback
            and self.cfg.use_hmm_outliers
            and (fixed_hs is None)
            and (cur_map_hs != prev_hs)
            and (len(self.buffer) >= 2)
        ):
            L = min(int(self.cfg.rollback_window), len(self.buffer) - 1)
            # Candidate onset positions u_idx in [len(buf)-L, len(buf)-1]
            # Anchor at u_idx - 1 is guaranteed to exist!
            start_pos = len(self.buffer) - L
            diffs = np.array(
                [
                    float(self.buffer[u].log_lik_4[cur_map_hs] - self.buffer[u].log_lik_4[prev_hs])
                    for u in range(start_pos, len(self.buffer))
                ],
                dtype=np.float64,
            )
            # Suffix sums: suffix[k] = sum_{j=k}^{L-1} diffs[j]
            suffix = np.cumsum(diffs[::-1])[::-1]
            best_k = int(np.argmax(suffix))
            onset_pos = start_pos + best_k
            onset_frame = self.buffer[onset_pos].frame_idx

            # Restore x+, P+ at t_0 - 1 and re-filter t_0..t with fixed cur_map_hs & stored r_hat, O*
            x_rb = self.buffer[onset_pos - 1].x_post.copy()
            P_rb = self.buffer[onset_pos - 1].P_post.copy()
            for u in range(onset_pos, len(self.buffer)):
                bu = self.buffer[u]
                x_rb, P_rb = self._refilter_single_frame_fixed(
                    x_rb, P_rb, bu.z_t, bu.g_c_9, bu.r_hat_used, cur_map_hs, bu.O_star_4[cur_map_hs]
                )
                bu.x_post = x_rb.copy()
                bu.P_post = P_rb.copy()
                bu.map_hs = cur_map_hs

            x_post = x_rb.copy()
            P_post = P_rb.copy()
            self.rollback_events.append((t, onset_frame, prev_hs, cur_map_hs))

        # ------------------------------------------------------------------
        # Step 8: Online Innovation-Matched R Adaptation (Pre-Update Innovations)
        # ------------------------------------------------------------------
        if self.cfg.adapt_r and (float(pi_post[cur_map_hs]) > 0.90):
            e_map = E_4[cur_map_hs]
            # Trace of H_j P^- H_j^T for each 3D joint block = sum of 3 diag entries of HP @ H.T
            hph_diag = np.einsum("ij,ij->i", HP, H)  # (27,)
            nu_terms: List[float] = []

            # Hips (subtract 3 * hip_tilt_var)
            for h_i in (0, 1):
                sl = slice(3 * h_i, 3 * h_i + 3)
                g_val = float(g9[h_i])
                if g_val > 1e-8:
                    e2 = float(e_map[sl] @ e_map[sl])
                    tr_hph = float(np.sum(hph_diag[sl]))
                    nu_terms.append((e2 - tr_hph - 3.0 * self.hip_tilt_var) / (3.0 * g_val))

            # Upper-body centroid
            g_ub = float(g9[2])
            if g_ub > 1e-8:
                e2 = float(e_map[6:9] @ e_map[6:9])
                tr_hph = float(np.sum(hph_diag[6:9]))
                nu_terms.append((e2 - tr_hph) / (3.0 * g_ub))

            # Clean leg joints (beta_{k | map} < 0.1)
            for k in range(N_LEGS):
                if float(beta_4x6[cur_map_hs, k]) < 0.10:
                    g_val = float(g9[3 + k])
                    if g_val > 1e-8:
                        sl = MEAS_LEG_SLICES[k]
                        e2 = float(e_map[sl] @ e_map[sl])
                        tr_hph = float(np.sum(hph_diag[sl]))
                        nu_terms.append((e2 - tr_hph) / (3.0 * g_val))

            if len(nu_terms) > 0:
                nu_t = float(np.mean(nu_terms))
                r_next = (1.0 - self.lam_r) * self.r_hat + self.lam_r * nu_t
                self.r_hat = float(np.clip(r_next, self.cfg.r_min, self.cfg.r_max))

        # ------------------------------------------------------------------
        # Step 9: Update Live Filter State & Log Emitted Causal Outputs Separately
        # ------------------------------------------------------------------
        self.x = x_post.copy()
        self.P = P_post.copy()
        self.pi = pi_post.copy()
        self.map_hs = cur_map_hs

        self.emitted_x.append(x_post.copy())
        self.emitted_P.append(P_post.copy())
        self.emitted_pi.append(pi_post.copy())
        self.emitted_r_hat.append(self.r_hat)
        self.emitted_nis.append(nis_val)
        self.emitted_beta.append(beta_4x6[cur_map_hs].copy())

        return {
            "frame_idx": t,
            "x_post": x_post,
            "P_post": P_post,
            "pi_post": pi_post,
            "map_hs": cur_map_hs,
            "beta_map": beta_4x6[cur_map_hs],
            "r_hat": self.r_hat,
            "nis": nis_val,
        }

    def fixed_lag_estimate(self, lag_frames: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Strictly causal fixed-lag smoother output (x^s_{t-L|t}, P^s_{t-L|t}) using
        ONLY buffered posteriors up to current frame t.
        """
        n = len(self.buffer)
        if n == 0:
            raise RuntimeError("No frames processed yet.")
        L = min(int(lag_frames), n - 1)
        xs = self.buffer[-1].x_post.copy()
        Ps = self.buffer[-1].P_post.copy()
        F = self.F
        Q = self.Q
        for idx in range(n - 2, n - 2 - L, -1):
            x_f = self.buffer[idx].x_post
            P_f = self.buffer[idx].P_post
            FP = F @ P_f
            x_pred = F @ x_f
            P_pred = FP @ F.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)
            C = np.linalg.solve(P_pred, FP).T
            xs = x_f + C @ (xs - x_pred)
            Ps = P_f + C @ (Ps - P_pred) @ C.T
            Ps = 0.5 * (Ps + Ps.T)
        return xs, Ps

    def run_rts_smoother(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full offline GPB1 RTS backward smoother over all buffered final posteriors.
        Recomputes linear predictions from stored (x+_t, P+_t) so rollback consistency is exact.
        Returns (xs_all (T, 50), Ps_all (T, 50, 50)).
        """
        T = len(self.buffer)
        if T == 0:
            raise RuntimeError("No frames processed yet.")
        xs_all = np.empty((T, STATE_DIM), dtype=np.float64)
        Ps_all = np.empty((T, STATE_DIM, STATE_DIM), dtype=np.float64)
        xs_all[-1] = self.buffer[-1].x_post
        Ps_all[-1] = self.buffer[-1].P_post

        F = self.F
        Q = self.Q
        for t in range(T - 2, -1, -1):
            x_f = self.buffer[t].x_post
            P_f = self.buffer[t].P_post
            FP = F @ P_f
            x_pred = F @ x_f
            P_pred = FP @ F.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)
            C = np.linalg.solve(P_pred, FP).T
            xs_all[t] = x_f + C @ (xs_all[t + 1] - x_pred)
            Ps_t = P_f + C @ (Ps_all[t + 1] - P_pred) @ C.T
            Ps_all[t] = 0.5 * (Ps_t + Ps_t.T)
        return xs_all, Ps_all
