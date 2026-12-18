"""
v2 Common 14-Landmark Biomechanical Model (7 Symmetric L/R Pairs),
Re-Derived de Leva (1996) Linear CoM, Direction-Only Stature-Scaled Foot Box,
Label-Free Primary v2 MoS_ML, Non-Renormalizing Soft-Hof Check, and
Offline Progression-Axis Sensitivity Reference.

Coordinate Convention (Right-Handed, +Y Up):
    e_lat(psi) = [ cos(psi), 0, -sin(psi) ]   (points LEFT)
    e_y        = [ 0,        1,  0        ]   (points UP)
    e_fwd(psi) = [ sin(psi), 0,  cos(psi) ]   (points FORWARD)
    Check: e_lat x e_y = e_fwd. Positive omega = left turn (forward -> +x at psi=0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt


# =============================================================================
# 1. Canonical 14-Landmark Layout (7 Symmetric L/R Pairs)
# =============================================================================
C_HIP_L = 0
C_HIP_R = 1
C_KNEE_L = 2
C_KNEE_R = 3
C_ANKLE_L = 4
C_ANKLE_R = 5
C_FOOT_L = 6
C_FOOT_R = 7
C_SH_L = 8
C_SH_R = 9
C_ELB_L = 10
C_ELB_R = 11
C_WR_L = 12
C_WR_R = 13
N_COMMON = 14

COMMON_NAMES = (
    "hip_L", "hip_R",
    "knee_L", "knee_R",
    "ankle_L", "ankle_R",
    "foot_L", "foot_R",
    "sh_L", "sh_R",
    "elb_L", "elb_R",
    "wr_L", "wr_R",
)

# Source-to-canonical index maps (purely symmetric pairs; nose/ears/spine/heels excluded)
MEDIAPIPE33_TO_COMMON = np.array(
    [23, 24, 25, 26, 27, 28, 31, 32, 11, 12, 13, 14, 15, 16], dtype=np.int64
)
SMPL22_TO_COMMON = np.array(
    [1, 2, 4, 5, 7, 8, 10, 11, 16, 17, 18, 19, 20, 21], dtype=np.int64
)
# NOTE: Verify against actual Human3.6M skeleton metadata before running H3.6M!
H36M32_TO_COMMON_VIDEOPOSE3D = np.array(
    [6, 1, 7, 2, 8, 3, 9, 4, 17, 25, 18, 26, 19, 27], dtype=np.int64
)

# Permutation that swaps all L/R pairs in canonical 14-landmark layout
COMMON_LR_SWAP_PERM = np.array(
    [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12], dtype=np.int64
)


def map_landmarks_to_common(joints: np.ndarray, source: str) -> np.ndarray:
    """Map (..., J, 3) landmarks from 'mediapipe33', 'smpl22', or 'h36m32' to (..., 14, 3)."""
    if source == "mediapipe33":
        idx = MEDIAPIPE33_TO_COMMON
    elif source == "smpl22":
        idx = SMPL22_TO_COMMON
    elif source == "h36m32":
        idx = H36M32_TO_COMMON_VIDEOPOSE3D
    else:
        raise ValueError(f"Unknown landmark source: {source}")
    return np.asarray(joints, dtype=np.float64)[..., idx, :]


# =============================================================================
# 2. Right-Handed Rotation & Basis Utilities
# =============================================================================
def rot_y(psi: float) -> np.ndarray:
    """3x3 right-handed rotation matrix about +Y: columns are [e_lat, e_y, e_fwd]."""
    c = float(np.cos(psi))
    s = float(np.sin(psi))
    return np.array(
        [[c, 0.0, s],
         [0.0, 1.0, 0.0],
         [-s, 0.0, c]],
        dtype=np.float64,
    )


def drot_y(psi: float) -> np.ndarray:
    """First derivative dR_y(psi)/dpsi."""
    c = float(np.cos(psi))
    s = float(np.sin(psi))
    return np.array(
        [[-s, 0.0, c],
         [0.0, 0.0, 0.0],
         [-c, 0.0, -s]],
        dtype=np.float64,
    )


def ddrot_y(psi: float) -> np.ndarray:
    """Second derivative d^2 R_y(psi)/dpsi^2."""
    c = float(np.cos(psi))
    s = float(np.sin(psi))
    return np.array(
        [[-c, 0.0, -s],
         [0.0, 0.0, 0.0],
         [s, 0.0, -c]],
        dtype=np.float64,
    )


def rot_y_batch(psi: np.ndarray) -> np.ndarray:
    """Vectorized (..., 3, 3) rotation matrices for array psi."""
    psi = np.asarray(psi, dtype=np.float64)
    c = np.cos(psi)
    s = np.sin(psi)
    R = np.zeros(psi.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c
    R[..., 0, 2] = s
    R[..., 1, 1] = 1.0
    R[..., 2, 0] = -s
    R[..., 2, 2] = c
    return R


def drot_y_batch(psi: np.ndarray) -> np.ndarray:
    """Vectorized (..., 3, 3) first derivatives dR_y/dpsi."""
    psi = np.asarray(psi, dtype=np.float64)
    c = np.cos(psi)
    s = np.sin(psi)
    dR = np.zeros(psi.shape + (3, 3), dtype=np.float64)
    dR[..., 0, 0] = -s
    dR[..., 0, 2] = c
    dR[..., 2, 0] = -c
    dR[..., 2, 2] = -s
    return dR


def pelvis_basis(psi: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (e_lat, e_y, e_fwd) right-handed unit basis vectors in 3D."""
    c = float(np.cos(psi))
    s = float(np.sin(psi))
    e_lat = np.array([c, 0.0, -s], dtype=np.float64)
    e_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_fwd = np.array([s, 0.0, c], dtype=np.float64)
    return e_lat, e_y, e_fwd


def yaw_from_hips(hip_L: np.ndarray, hip_R: np.ndarray) -> np.ndarray:
    """Compute pelvis yaw psi = atan2(-Delta_z, Delta_x) from Delta = hip_L - hip_R."""
    delta = np.asarray(hip_L, dtype=np.float64) - np.asarray(hip_R, dtype=np.float64)
    return np.arctan2(-delta[..., 2], delta[..., 0])


# =============================================================================
# 3. Re-Derived de Leva (1996) Segment Tables & Linear CoM Weights
# =============================================================================
# Source: de Leva (1996), J. Biomech. 29(9):1223-1230, Table 4 (mean segment
# mass percentages, proximal-to-distal CoM ratios, and segment lengths in cm).
DE_LEVA_RAW: Dict[str, Dict[str, float]] = {
    "male": {
        "m_trunk": 0.4346,
        "lam_trunk": 1.0 - 0.4486,      # mid-hip -> C7/mid-shoulder (Table 4: 0.4486 from C7)
        "m_head_neck": 0.0694,
        "m_upper_arm": 0.0271,
        "lam_upper_arm": 0.5772,
        "m_forearm": 0.0162,
        "lam_forearm": 0.4574,
        "L_forearm_cm": 26.89,
        "m_hand": 0.0061,
        "lam_hand": 0.7900,             # wrist -> 3rd metacarpale (Table 4)
        "L_hand_cm": 8.62,
        "m_thigh": 0.1416,
        "lam_thigh": 0.4095,
        "m_shank": 0.0433,
        "lam_shank": 0.4459,
        "m_foot": 0.0137,
    },
    "female": {
        "m_trunk": 0.4257,
        "lam_trunk": 1.0 - 0.4964,      # Table 4: 0.4964 from C7
        "m_head_neck": 0.0668,
        "m_upper_arm": 0.0255,
        "lam_upper_arm": 0.5754,
        "m_forearm": 0.0138,
        "lam_forearm": 0.4559,
        "L_forearm_cm": 26.43,
        "m_hand": 0.0056,
        "lam_hand": 0.7474,
        "L_hand_cm": 7.80,
        "m_thigh": 0.1478,
        "lam_thigh": 0.3612,
        "m_shank": 0.0481,
        "lam_shank": 0.4416,
        "m_foot": 0.0129,
    },
}


@dataclass(frozen=True)
class DeLevaModel:
    """Exact reduced linear CoM weights derived programmatically from de Leva (1996)."""

    sex: str
    kappa_head: float
    lam_forearm_hand: float
    w_pelvis: float
    w_ub: float
    w_knee_side: float
    w_ankle_side: float
    # Normalized weights inside z_UB (each side sums to 0.5000 -> swap-invariant)
    w_ub_sh_side: float
    w_ub_elb_side: float
    w_ub_wr_side: float

    @property
    def ub_weights_6(self) -> np.ndarray:
        """Weights for [sh_L, sh_R, elb_L, elb_R, wr_L, wr_R], summing to 1.0."""
        return np.array(
            [
                self.w_ub_sh_side, self.w_ub_sh_side,
                self.w_ub_elb_side, self.w_ub_elb_side,
                self.w_ub_wr_side, self.w_ub_wr_side,
            ],
            dtype=np.float64,
        )

    @property
    def com_weights_common14(self) -> np.ndarray:
        """Direct linear weights over all 14 canonical landmarks, summing to 1.0."""
        w = np.zeros(N_COMMON, dtype=np.float64)
        w[C_HIP_L] = 0.5 * self.w_pelvis
        w[C_HIP_R] = 0.5 * self.w_pelvis
        w[C_KNEE_L] = self.w_knee_side
        w[C_KNEE_R] = self.w_knee_side
        w[C_ANKLE_L] = self.w_ankle_side
        w[C_ANKLE_R] = self.w_ankle_side
        w[C_FOOT_L] = 0.0
        w[C_FOOT_R] = 0.0
        w[C_SH_L] = self.w_ub * self.w_ub_sh_side
        w[C_SH_R] = self.w_ub * self.w_ub_sh_side
        w[C_ELB_L] = self.w_ub * self.w_ub_elb_side
        w[C_ELB_R] = self.w_ub * self.w_ub_elb_side
        w[C_WR_L] = self.w_ub * self.w_ub_wr_side
        w[C_WR_R] = self.w_ub * self.w_ub_wr_side
        return w

    def compute_z_ub(self, common14: np.ndarray) -> np.ndarray:
        """
        Compute L/R-swap bit-identical upper-body centroid z_UB from (..., 14, 3).
        Pairing (L + R) before multiplying guarantees exact IEEE-754 commutativity.
        """
        j = np.asarray(common14, dtype=np.float64)
        return (
            self.w_ub_sh_side * (j[..., C_SH_L, :] + j[..., C_SH_R, :])
            + self.w_ub_elb_side * (j[..., C_ELB_L, :] + j[..., C_ELB_R, :])
            + self.w_ub_wr_side * (j[..., C_WR_L, :] + j[..., C_WR_R, :])
        )

    def compute_ub_variance_factor(self, g_c_common14: np.ndarray) -> np.ndarray:
        """Return sum_{j in UB} w_tilde_j^2 * g(c_j) for R_UB = r_hat * factor."""
        g = np.asarray(g_c_common14, dtype=np.float64)
        return (
            (self.w_ub_sh_side ** 2) * (g[..., C_SH_L] + g[..., C_SH_R])
            + (self.w_ub_elb_side ** 2) * (g[..., C_ELB_L] + g[..., C_ELB_R])
            + (self.w_ub_wr_side ** 2) * (g[..., C_WR_L] + g[..., C_WR_R])
        )

    def compute_com_from_reduced(
        self,
        pelvis: np.ndarray,
        ub: np.ndarray,
        knee_L: np.ndarray,
        knee_R: np.ndarray,
        ankle_L: np.ndarray,
        ankle_R: np.ndarray,
    ) -> np.ndarray:
        """
        Exact linear CoM from reduced state (pelvis, z_UB, knees, ankles).
        Uses symmetric (L + R) additions so output is bit-identical under L/R swap.
        """
        return (
            self.w_pelvis * pelvis
            + self.w_ub * ub
            + self.w_knee_side * (knee_L + knee_R)
            + self.w_ankle_side * (ankle_L + ankle_R)
        )

    def compute_com_from_common14(self, common14: np.ndarray) -> np.ndarray:
        """Exact linear CoM directly from (..., 14, 3) canonical landmarks."""
        j = np.asarray(common14, dtype=np.float64)
        p = 0.5 * (j[..., C_HIP_L, :] + j[..., C_HIP_R, :])
        ub = self.compute_z_ub(j)
        return self.compute_com_from_reduced(
            p, ub, j[..., C_KNEE_L, :], j[..., C_KNEE_R, :],
            j[..., C_ANKLE_L, :], j[..., C_ANKLE_R, :],
        )


def build_de_leva_model(sex: str = "male", kappa_head: float = 0.30) -> DeLevaModel:
    """
    Derive exact linear CoM weights programmatically from de Leva (1996) Table 4.
    Total body mass is normalized to 1.000000000000000 (handles 99.99% female table rounding).
    """
    if sex not in DE_LEVA_RAW:
        raise ValueError(f"sex must be 'male' or 'female', got {sex!r}")
    t = DE_LEVA_RAW[sex]

    # Exact mass normalization (1.0000 for male, 0.9999 -> 1.0000 for female)
    m_total = (
        t["m_trunk"]
        + t["m_head_neck"]
        + 2.0 * (
            t["m_upper_arm"]
            + t["m_forearm"]
            + t["m_hand"]
            + t["m_thigh"]
            + t["m_shank"]
            + t["m_foot"]
        )
    )
    m_tr = t["m_trunk"] / m_total
    m_hn = t["m_head_neck"] / m_total
    m_ua = t["m_upper_arm"] / m_total
    m_fa = t["m_forearm"] / m_total
    m_ha = t["m_hand"] / m_total
    m_fh = m_fa + m_ha
    m_th = t["m_thigh"] / m_total
    m_shk = t["m_shank"] / m_total
    m_ft = t["m_foot"] / m_total

    # Combined forearm+hand ratio along elbow -> wrist
    lam_fh = (
        m_fa * t["lam_forearm"]
        + m_ha * (1.0 + t["lam_hand"] * (t["L_hand_cm"] / t["L_forearm_cm"]))
    ) / m_fh

    # Pelvis mid-hip weight (trunk base + both thigh tops - kappa * head)
    w_p = (
        m_tr * (1.0 - t["lam_trunk"])
        - kappa_head * m_hn
        + 2.0 * m_th * (1.0 - t["lam_thigh"])
    )

    # Upper-body per-side weights
    w_sh_1 = 0.5 * (m_tr * t["lam_trunk"] + (1.0 + kappa_head) * m_hn) + m_ua * (
        1.0 - t["lam_upper_arm"]
    )
    w_elb_1 = m_ua * t["lam_upper_arm"] + m_fh * (1.0 - lam_fh)
    w_wr_1 = m_fh * lam_fh
    w_ub = 2.0 * (w_sh_1 + w_elb_1 + w_wr_1)

    # Lower-limb per-side weights (foot folded into ankle)
    w_knee_1 = m_th * t["lam_thigh"] + m_shk * (1.0 - t["lam_shank"])
    w_ankle_1 = m_shk * t["lam_shank"] + m_ft

    return DeLevaModel(
        sex=sex,
        kappa_head=float(kappa_head),
        lam_forearm_hand=float(lam_fh),
        w_pelvis=float(w_p),
        w_ub=float(w_ub),
        w_knee_side=float(w_knee_1),
        w_ankle_side=float(w_ankle_1),
        w_ub_sh_side=float(w_sh_1 / w_ub),
        w_ub_elb_side=float(w_elb_1 / w_ub),
        w_ub_wr_side=float(w_wr_1 / w_ub),
    )


DEFAULT_DE_LEVA_MALE = build_de_leva_model("male", kappa_head=0.30)
DEFAULT_DE_LEVA_FEMALE = build_de_leva_model("female", kappa_head=0.30)


# =============================================================================
# 4. Direction-Only Stature-Scaled Foot Box & Label-Free Primary v2 MoS_ML
# =============================================================================
@dataclass(frozen=True)
class FootBoxParams:
    """
    Stature-normalized foot box dimensions (a = heel-back, d = toe-front, w = breadth).
    Fallbacks from Winter (2009): length 0.152 H (25%/75% split), breadth 0.055 H.
    Fit on dev-A MoVi/AMASS SMPL meshes and freeze before testing.
    """

    alpha_a: float = 0.038
    alpha_d: float = 0.114
    alpha_w: float = 0.055
    min_dir_norm: float = 0.03  # 3 cm horizontal projection degeneracy guard


def foot_direction_xz(
    ankle_xz: np.ndarray,
    distal_xz: np.ndarray,
    fallback_u: np.ndarray,
    min_norm: float = 0.03,
) -> np.ndarray:
    """
    Compute unit horizontal foot direction u_hat = (D - A)_xz / ||(D - A)_xz||.
    If ||(D - A)_xz|| < min_norm, return fallback_u (assumed unit length).
    Works for both single (2,) vectors and batched (..., 2) arrays.
    """
    diff = np.asarray(distal_xz, dtype=np.float64) - np.asarray(ankle_xz, dtype=np.float64)
    nrm = np.linalg.norm(diff, axis=-1, keepdims=True)
    valid = nrm >= min_norm
    safe_nrm = np.where(valid, nrm, 1.0)
    u = diff / safe_nrm
    fb = np.broadcast_to(np.asarray(fallback_u, dtype=np.float64), u.shape)
    return np.where(valid, u, fb)


def foot_corners_xz(
    ankle_xz: np.ndarray,
    u_hat: np.ndarray,
    stature_m: float,
    box: FootBoxParams = FootBoxParams(),
) -> np.ndarray:
    """
    Build 4 horizontal (x, z) foot corners from ankle position and unit direction u_hat:
        corners = A_xz + {-a, +d} * u_hat +/- (w/2) * n_hat,  n_hat = [u_z, -u_x]
    Returns array of shape (..., 4, 2).
    """
    a = box.alpha_a * stature_m
    d = box.alpha_d * stature_m
    hw = 0.5 * box.alpha_w * stature_m

    A = np.asarray(ankle_xz, dtype=np.float64)
    u = np.asarray(u_hat, dtype=np.float64)
    n = np.stack([u[..., 1], -u[..., 0]], axis=-1)

    c0 = A - a * u - hw * n
    c1 = A - a * u + hw * n
    c2 = A + d * u - hw * n
    c3 = A + d * u + hw * n
    return np.stack([c0, c1, c2, c3], axis=-2)


def compute_mos_ml_v2_frame(
    com_pos: np.ndarray,
    com_vel: np.ndarray,
    psi: np.ndarray,
    ankle_L: np.ndarray,
    foot_L: np.ndarray,
    ankle_R: np.ndarray,
    foot_R: np.ndarray,
    stature_m: float,
    l_pend: np.ndarray,
    fallback_u_L: Optional[np.ndarray] = None,
    fallback_u_R: Optional[np.ndarray] = None,
    box: FootBoxParams = FootBoxParams(),
    lat_axis_xz: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Primary v2 label-free, contact-free outer-lateral Hof MoS_ML:
        x = XCoM_xz . e_lat
        B+ = max_k (c_k . e_lat),  B- = min_k (c_k . e_lat)   over all 8 foot corners
        MoS_ML = min(B+ - x, x - B-)

    Works for both single-frame (3,) arrays and batched (..., 3) arrays (e.g. M=500 MC).
    Bit-identical under L <-> R relabeling.

    Returns (mos_ml, u_L, u_R) where u_L, u_R are the resolved unit horizontal directions.
    """
    com_p = np.asarray(com_pos, dtype=np.float64)
    com_v = np.asarray(com_vel, dtype=np.float64)
    psi_arr = np.asarray(psi, dtype=np.float64)
    lp = np.clip(np.asarray(l_pend, dtype=np.float64), 0.70, 1.15)
    omega0 = np.sqrt(9.81 / lp)

    xcom_xz = com_p[..., [0, 2]] + com_v[..., [0, 2]] / omega0[..., None]

    e_fwd_xz = np.stack([np.sin(psi_arr), np.cos(psi_arr)], axis=-1)
    if lat_axis_xz is None:
        e_lat_xz = np.stack([np.cos(psi_arr), -np.sin(psi_arr)], axis=-1)
    else:
        e_lat_xz = np.asarray(lat_axis_xz, dtype=np.float64)

    fb_L = e_fwd_xz if fallback_u_L is None else np.asarray(fallback_u_L, dtype=np.float64)
    fb_R = e_fwd_xz if fallback_u_R is None else np.asarray(fallback_u_R, dtype=np.float64)

    aL_xz = np.asarray(ankle_L, dtype=np.float64)[..., [0, 2]]
    dL_xz = np.asarray(foot_L, dtype=np.float64)[..., [0, 2]]
    aR_xz = np.asarray(ankle_R, dtype=np.float64)[..., [0, 2]]
    dR_xz = np.asarray(foot_R, dtype=np.float64)[..., [0, 2]]

    u_L = foot_direction_xz(aL_xz, dL_xz, fb_L, min_norm=box.min_dir_norm)
    u_R = foot_direction_xz(aR_xz, dR_xz, fb_R, min_norm=box.min_dir_norm)

    corners_L = foot_corners_xz(aL_xz, u_L, stature_m, box)  # (..., 4, 2)
    corners_R = foot_corners_xz(aR_xz, u_R, stature_m, box)  # (..., 4, 2)

    proj_L = np.sum(corners_L * e_lat_xz[..., None, :], axis=-1)  # (..., 4)
    proj_R = np.sum(corners_R * e_lat_xz[..., None, :], axis=-1)  # (..., 4)

    # Commutative L/R reductions -> bit-identical under L <-> R swap
    b_plus = np.maximum(np.max(proj_L, axis=-1), np.max(proj_R, axis=-1))
    b_minus = np.minimum(np.min(proj_L, axis=-1), np.min(proj_R, axis=-1))

    x_lat = np.sum(xcom_xz * e_lat_xz, axis=-1)
    mos = np.minimum(b_plus - x_lat, x_lat - b_minus)
    return mos, u_L, u_R


def compute_causal_floor_and_pendulum(
    foot_L_y: np.ndarray,
    foot_R_y: np.ndarray,
    com_y: np.ndarray,
    fps: float,
    window_sec: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal rolling 5th-percentile floor height and running mean pendulum length.
    Uses min(foot_L_y, foot_R_y) per frame -> invariant to L/R swap.
    """
    T = len(com_y)
    win = max(int(round(window_sec * fps)), 30)
    low_y = np.minimum(np.asarray(foot_L_y, dtype=np.float64), np.asarray(foot_R_y, dtype=np.float64))
    y_floor = np.empty(T, dtype=np.float64)
    l_pend = np.empty(T, dtype=np.float64)
    running_sum = 0.0
    for t in range(T):
        s0 = max(0, t - win + 1)
        yf = float(np.percentile(low_y[s0 : t + 1], 5.0))
        y_floor[t] = yf
        running_sum += float(com_y[t]) - yf
        l_pend[t] = float(np.clip(running_sum / (t + 1), 0.70, 1.15))
    return y_floor, l_pend


def compute_mos_ml_v2_sequence(
    com_pos: np.ndarray,
    com_vel: np.ndarray,
    psi: np.ndarray,
    ankle_L: np.ndarray,
    foot_L: np.ndarray,
    ankle_R: np.ndarray,
    foot_R: np.ndarray,
    stature_m: float,
    fps: float,
    box: FootBoxParams = FootBoxParams(),
    lat_axis_xz: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute full causal sequence of primary v2 MoS_ML with causal foot-direction hold.
    """
    T = len(psi)
    y_floor, l_pend = compute_causal_floor_and_pendulum(
        foot_L[:, 1], foot_R[:, 1], com_pos[:, 1], fps=fps
    )
    mos = np.empty(T, dtype=np.float64)
    u_L_seq = np.empty((T, 2), dtype=np.float64)
    u_R_seq = np.empty((T, 2), dtype=np.float64)

    fb_L = np.array([np.sin(psi[0]), np.cos(psi[0])], dtype=np.float64)
    fb_R = fb_L.copy()
    for t in range(T):
        lat_t = None if lat_axis_xz is None else lat_axis_xz[t]
        m_t, uL_t, uR_t = compute_mos_ml_v2_frame(
            com_pos[t], com_vel[t], psi[t],
            ankle_L[t], foot_L[t], ankle_R[t], foot_R[t],
            stature_m=stature_m, l_pend=l_pend[t],
            fallback_u_L=fb_L, fallback_u_R=fb_R,
            box=box, lat_axis_xz=lat_t,
        )
        mos[t] = float(m_t)
        u_L_seq[t] = uL_t
        u_R_seq[t] = uR_t
        fb_L = uL_t
        fb_R = uR_t

    return {
        "mos_ml": mos,
        "y_floor": y_floor,
        "l_pend": l_pend,
        "u_L": u_L_seq,
        "u_R": u_R_seq,
    }


# =============================================================================
# 5. Secondary Non-Renormalizing Soft-Hof Construct Check
# =============================================================================
def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def compute_soft_hof_secondary_mos(
    com_pos: np.ndarray,
    com_vel: np.ndarray,
    psi: np.ndarray,
    ankle_L: np.ndarray,
    foot_L: np.ndarray,
    ankle_L_vel: np.ndarray,
    ankle_R: np.ndarray,
    foot_R: np.ndarray,
    ankle_R_vel: np.ndarray,
    y_floor: np.ndarray,
    l_pend: np.ndarray,
    stature_m: float,
    box: FootBoxParams = FootBoxParams(),
    temp_s: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Secondary non-renormalizing soft-Hof MoS_ML for ground-truth construct validation:
        sigma_P = sigmoid((logit(p_L) - logit(p_R)) / s)
        w_L  = sigma_P * (1 - p_R)
        w_R  = (1 - sigma_P) * (1 - p_L)
        w_LR = sigma_P * p_R + (1 - sigma_P) * p_L     (sum == 1.0 identically)
        MoS_Hof = w_L*(l_max - x) + w_R*(x - r_min) + w_LR*min(B+ - x, x - B-)
    """
    com_p = np.asarray(com_pos, dtype=np.float64)
    com_v = np.asarray(com_vel, dtype=np.float64)
    psi_arr = np.asarray(psi, dtype=np.float64)
    lp = np.clip(np.asarray(l_pend, dtype=np.float64), 0.70, 1.15)
    omega0 = np.sqrt(9.81 / lp)
    xcom_xz = com_p[..., [0, 2]] + com_v[..., [0, 2]] / omega0[..., None]

    e_fwd_xz = np.stack([np.sin(psi_arr), np.cos(psi_arr)], axis=-1)
    e_lat_xz = np.stack([np.cos(psi_arr), -np.sin(psi_arr)], axis=-1)

    u_L = foot_direction_xz(ankle_L[..., [0, 2]], foot_L[..., [0, 2]], e_fwd_xz, box.min_dir_norm)
    u_R = foot_direction_xz(ankle_R[..., [0, 2]], foot_R[..., [0, 2]], e_fwd_xz, box.min_dir_norm)
    cL = foot_corners_xz(ankle_L[..., [0, 2]], u_L, stature_m, box)
    cR = foot_corners_xz(ankle_R[..., [0, 2]], u_R, stature_m, box)
    pL_proj = np.sum(cL * e_lat_xz[..., None, :], axis=-1)
    pR_proj = np.sum(cR * e_lat_xz[..., None, :], axis=-1)

    l_max = np.max(pL_proj, axis=-1)
    r_min = np.min(pR_proj, axis=-1)
    b_plus = np.maximum(l_max, np.max(pR_proj, axis=-1))
    b_minus = np.minimum(np.min(pL_proj, axis=-1), r_min)
    x_lat = np.sum(xcom_xz * e_lat_xz, axis=-1)

    # Contact probabilities from vertical clearance & horizontal ankle speed
    l_clear = foot_L[..., 1] - y_floor
    r_clear = foot_R[..., 1] - y_floor
    l_spd = np.linalg.norm(ankle_L_vel[..., [0, 2]], axis=-1)
    r_spd = np.linalg.norm(ankle_R_vel[..., [0, 2]], axis=-1)

    p_L = np.clip(_sigmoid(-(l_clear - 0.035) / 0.012) * _sigmoid(-(l_spd - 0.38) / 0.10), 1e-4, 1.0 - 1e-4)
    p_R = np.clip(_sigmoid(-(r_clear - 0.035) / 0.012) * _sigmoid(-(r_spd - 0.38) / 0.10), 1e-4, 1.0 - 1e-4)

    sigma_p = _sigmoid((_logit(p_L) - _logit(p_R)) / temp_s)
    w_L = sigma_p * (1.0 - p_R)
    w_R = (1.0 - sigma_p) * (1.0 - p_L)
    w_LR = sigma_p * p_R + (1.0 - sigma_p) * p_L

    mos_double = np.minimum(b_plus - x_lat, x_lat - b_minus)
    mos_hof = w_L * (l_max - x_lat) + w_R * (x_lat - r_min) + w_LR * mos_double
    return {
        "mos_hof": mos_hof,
        "w_L": w_L,
        "w_R": w_R,
        "w_LR": w_LR,
        "p_L": p_L,
        "p_R": p_R,
    }


# =============================================================================
# 6. Offline Ground-Truth Butter Filter (Cutoff-Corrected) & Progression Axis
# =============================================================================
def zero_phase_butter_effective(
    x: np.ndarray,
    fps: float,
    effective_cutoff_hz: float = 6.0,
    single_pass_order: int = 2,
) -> np.ndarray:
    """
    Zero-phase Butterworth low-pass correcting for double-pass cutoff shrinkage
    in the bilinear prewarped frequency domain:
        Omega_eff = tan(pi * f_eff / fps)
        Omega_design = Omega_eff / (2^(1/2) - 1)^(1 / (2*N))
        f_design = (fps / pi) * arctan(Omega_design)
    Hits exact effective -3 dB cutoff at both 30 Hz and 100 Hz.
    """
    c_factor = (2.0 ** 0.5 - 1.0) ** (1.0 / (2.0 * single_pass_order))
    f_eff = min(effective_cutoff_hz, 0.48 * fps)
    omega_eff = float(np.tan(np.pi * f_eff / fps))
    omega_design = omega_eff / c_factor
    f_design = min(float((fps / np.pi) * np.arctan(omega_design)), 0.49 * fps)
    b, a = butter(single_pass_order, f_design / (0.5 * fps), btype="low")
    padlen = min(3 * max(len(a), len(b)), x.shape[0] - 1)
    if x.shape[0] <= 4:
        return x.copy()
    return filtfilt(b, a, x, axis=0, padlen=padlen)


def compute_progression_lateral_axis(
    com_vel_xz: np.ndarray,
    psi: np.ndarray,
    fps: float,
    v0: float = 0.20,
    lowpass_hz: float = 0.50,
) -> Tuple[np.ndarray, float]:
    """
    Offline progression-axis lateral unit vector for sensitivity analysis:
        v_bar = zero-phase 0.5 Hz low-pass of horizontal CoM velocity
        a = v_bar + v0 * e_fwd(psi)
        e_fwd_prog = a / ||a||
        e_lat_prog = [e_fwd_z, -e_fwd_x]   (matches e_lat(psi) = [cos psi, -sin psi] when v_bar=0!)
    Returns (e_lat_prog_xz (T, 2), min_norm_a).
    """
    v_bar = zero_phase_butter_effective(
        np.asarray(com_vel_xz, dtype=np.float64), fps=fps, effective_cutoff_hz=lowpass_hz
    )
    psi_arr = np.asarray(psi, dtype=np.float64)
    f_pel = np.stack([np.sin(psi_arr), np.cos(psi_arr)], axis=-1)
    a = v_bar + v0 * f_pel
    norms = np.linalg.norm(a, axis=-1)
    min_norm = float(np.min(norms))
    safe_norms = np.maximum(norms, 1e-8)
    e_fwd_prog = a / safe_norms[:, None]
    # Check: when e_fwd_prog = [sin psi, cos psi], [e_fwd_z, -e_fwd_x] = [cos psi, -sin psi] = e_lat!
    e_lat_prog = np.stack([e_fwd_prog[:, 1], -e_fwd_prog[:, 0]], axis=-1)
    return e_lat_prog, min_norm
