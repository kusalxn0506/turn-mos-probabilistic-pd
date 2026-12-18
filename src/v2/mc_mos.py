"""
Joint-State M=500 Monte Carlo Propagation for v2 Coupled 50D OU-EKF & Label-Free MoS_ML.

Samples the full 50x50 joint posterior N(x_hat, P_hat) via a single Cholesky draw per frame
(retaining exact pelvis-limb cross-covariance Cov(p, psi; u_k)) and seeds the RNG strictly
per frame via np.random.SeedSequence([run_id, frame_idx]) for bit-exact causality (T8).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .kinematics import (
    DEFAULT_DE_LEVA_MALE,
    DeLevaModel,
    FootBoxParams,
    compute_mos_ml_v2_frame,
    drot_y,
    rot_y,
)
from .ou_ekf import (
    IDX_OMEGA,
    IDX_P,
    IDX_P_VEL,
    IDX_PSI,
    IDX_UB,
    IDX_UB_VEL,
    LEG_POS_SLICES,
    LEG_VEL_SLICES,
    STATE_DIM,
)

# Gather index arrays to slice [UB, leg0..5] positions (7, 3) and velocities (7, 3) in one step
_POS7_IDX = np.array(
    [
        [8, 9, 10],
        [14, 15, 16],
        [20, 21, 22],
        [26, 27, 28],
        [32, 33, 34],
        [38, 39, 40],
        [44, 45, 46],
    ],
    dtype=np.int64,
)
_VEL7_IDX = np.array(
    [
        [11, 12, 13],
        [17, 18, 19],
        [23, 24, 25],
        [29, 30, 31],
        [35, 36, 37],
        [41, 42, 43],
        [47, 48, 49],
    ],
    dtype=np.int64,
)


def _cholesky_psd(P: np.ndarray) -> np.ndarray:
    """Fast Cholesky factor of symmetric PSD matrix with tiny diagonal jitter fallback."""
    P_sym = 0.5 * (P + P.T)
    try:
        return np.linalg.cholesky(P_sym)
    except np.linalg.LinAlgError:
        eps = 1e-12 * max(float(np.trace(P_sym)) / P_sym.shape[0], 1.0)
        for _ in range(6):
            try:
                return np.linalg.cholesky(P_sym + eps * np.eye(P_sym.shape[0]))
            except np.linalg.LinAlgError:
                eps *= 10.0
        eigvals, eigvecs = np.linalg.eigh(P_sym)
        eigvals = np.maximum(eigvals, 0.0)
        return eigvecs * np.sqrt(eigvals)[None, :]


def extract_world_kinematics_from_state(
    x: np.ndarray,
    frame_mode: str = "pelvis_local",
    de_leva: DeLevaModel = DEFAULT_DE_LEVA_MALE,
) -> Dict[str, np.ndarray]:
    """
    Deterministic world positions, velocities, and CoM from a single 50D state vector x.
    """
    p = x[IDX_P]
    p_dot = x[IDX_P_VEL]
    psi = float(x[IDX_PSI])
    omega = float(x[IDX_OMEGA])

    if frame_mode == "pelvis_local":
        R = rot_y(psi)
        dR = drot_y(psi)
        ub_p = p + R @ x[IDX_UB]
        ub_v = p_dot + R @ x[IDX_UB_VEL] + omega * (dR @ x[IDX_UB])
        leg_p = [p + R @ x[LEG_POS_SLICES[k]] for k in range(6)]
        leg_v = [
            p_dot + R @ x[LEG_VEL_SLICES[k]] + omega * (dR @ x[LEG_POS_SLICES[k]])
            for k in range(6)
        ]
    elif frame_mode == "world":
        ub_p = x[IDX_UB]
        ub_v = x[IDX_UB_VEL]
        leg_p = [x[LEG_POS_SLICES[k]] for k in range(6)]
        leg_v = [x[LEG_VEL_SLICES[k]] for k in range(6)]
    else:
        raise ValueError(f"Unknown frame_mode: {frame_mode}")

    com_pos = de_leva.compute_com_from_reduced(p, ub_p, leg_p[0], leg_p[1], leg_p[2], leg_p[3])
    com_vel = de_leva.compute_com_from_reduced(p_dot, ub_v, leg_v[0], leg_v[1], leg_v[2], leg_v[3])

    return {
        "pelvis_pos": p,
        "pelvis_vel": p_dot,
        "psi": psi,
        "omega": omega,
        "com_pos": com_pos,
        "com_vel": com_vel,
        "ub_pos": ub_p,
        "ub_vel": ub_v,
        "knee_L": leg_p[0],
        "knee_R": leg_p[1],
        "ankle_L": leg_p[2],
        "ankle_R": leg_p[3],
        "foot_L": leg_p[4],
        "foot_R": leg_p[5],
        "ankle_L_vel": leg_v[2],
        "ankle_R_vel": leg_v[3],
    }


def evaluate_mos_point_and_mc_frame(
    x_hat: np.ndarray,
    P_hat: np.ndarray,
    stature_m: float,
    l_pend: float,
    run_id: int,
    frame_idx: int,
    n_samples: int = 500,
    frame_mode: str = "pelvis_local",
    de_leva: DeLevaModel = DEFAULT_DE_LEVA_MALE,
    box: FootBoxParams = FootBoxParams(),
    fallback_u_L: Optional[np.ndarray] = None,
    fallback_u_R: Optional[np.ndarray] = None,
    return_samples: bool = False,
) -> Dict[str, object]:
    """
    Compute deterministic point MoS_ML y_hat = MoS(x_hat) AND M=500 joint-state
    Monte Carlo distribution from the full 50x50 posterior N(x_hat, P_hat).

    Per-frame SeedSequence([run_id, frame_idx]) guarantees strict bit-identical
    causality (T8) regardless of future frames or rollback events.
    """
    # 1. Deterministic point estimate MoS(x_hat) + mean foot directions for MC fallback
    det = extract_world_kinematics_from_state(x_hat, frame_mode=frame_mode, de_leva=de_leva)
    y_det, u_L_mean, u_R_mean = compute_mos_ml_v2_frame(
        det["com_pos"],
        det["com_vel"],
        det["psi"],
        det["ankle_L"],
        det["foot_L"],
        det["ankle_R"],
        det["foot_R"],
        stature_m=stature_m,
        l_pend=l_pend,
        fallback_u_L=fallback_u_L,
        fallback_u_R=fallback_u_R,
        box=box,
    )

    # 2. Single joint 50D Cholesky draw (M, 50)
    rng = np.random.default_rng(np.random.SeedSequence([int(run_id), int(frame_idx)]))
    L_chol = _cholesky_psd(P_hat)
    Z = rng.standard_normal((n_samples, STATE_DIM))
    X = x_hat[None, :] + Z @ L_chol.T  # (M, 50)

    p_m = X[:, 0:3]           # (M, 3)
    p_dot_m = X[:, 3:6]       # (M, 3)
    psi_m = X[:, 6]           # (M,)
    omega_m = X[:, 7]         # (M,)

    u_pos = X[:, _POS7_IDX]   # (M, 7, 3): [UB, knee_L, knee_R, ankle_L, ankle_R, foot_L, foot_R]
    u_vel = X[:, _VEL7_IDX]   # (M, 7, 3)

    if frame_mode == "pelvis_local":
        c = np.cos(psi_m)[:, None]  # (M, 1)
        s = np.sin(psi_m)[:, None]  # (M, 1)
        w = omega_m[:, None]        # (M, 1)

        ux, uy, uz = u_pos[:, :, 0], u_pos[:, :, 1], u_pos[:, :, 2]
        vx, vy, vz = u_vel[:, :, 0], u_vel[:, :, 1], u_vel[:, :, 2]

        # Exact fast R_y(psi) @ u and R'_y(psi) @ u
        Ru_x = c * ux + s * uz
        Ru_z = -s * ux + c * uz
        dRu_x = -s * ux + c * uz
        dRu_z = -c * ux - s * uz

        Rv_x = c * vx + s * vz
        Rv_z = -s * vx + c * vz

        g_pos = np.empty_like(u_pos)
        g_pos[:, :, 0] = p_m[:, 0:1] + Ru_x
        g_pos[:, :, 1] = p_m[:, 1:2] + uy
        g_pos[:, :, 2] = p_m[:, 2:3] + Ru_z

        g_vel = np.empty_like(u_vel)
        g_vel[:, :, 0] = p_dot_m[:, 0:1] + Rv_x + w * dRu_x
        g_vel[:, :, 1] = p_dot_m[:, 1:2] + vy
        g_vel[:, :, 2] = p_dot_m[:, 2:3] + Rv_z + w * dRu_z
    else:
        g_pos = u_pos
        g_vel = u_vel

    com_pos_m = de_leva.compute_com_from_reduced(
        p_m, g_pos[:, 0], g_pos[:, 1], g_pos[:, 2], g_pos[:, 3], g_pos[:, 4]
    )
    com_vel_m = de_leva.compute_com_from_reduced(
        p_dot_m, g_vel[:, 0], g_vel[:, 1], g_vel[:, 2], g_vel[:, 3], g_vel[:, 4]
    )

    # 3. Vectorized label-free MoS_ML over all M samples (fallback = posterior mean's u_hat)
    mos_m, _, _ = compute_mos_ml_v2_frame(
        com_pos_m,
        com_vel_m,
        psi_m,
        g_pos[:, 3],   # ankle_L
        g_pos[:, 5],   # foot_L
        g_pos[:, 4],   # ankle_R
        g_pos[:, 6],   # foot_R
        stature_m=stature_m,
        l_pend=np.full(n_samples, l_pend, dtype=np.float64),
        fallback_u_L=u_L_mean[None, :],
        fallback_u_R=u_R_mean[None, :],
        box=box,
    )

    q05, q50, q95 = np.percentile(mos_m, [5.0, 50.0, 95.0])
    mos_std = float(np.std(mos_m, ddof=1))
    p_neg = float(np.mean(mos_m < 0.0))

    out: Dict[str, object] = {
        "mos_point": float(y_det),
        "mos_median": float(q50),
        "mos_mean": float(np.mean(mos_m)),
        "mos_std": mos_std,
        "mos_q05": float(q05),
        "mos_q95": float(q95),
        "p_neg": p_neg,
        "u_L_mean": u_L_mean,
        "u_R_mean": u_R_mean,
    }
    if return_samples:
        out["samples"] = mos_m
    return out
