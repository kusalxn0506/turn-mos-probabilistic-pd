# Milestone 1/2 (v2.1 — 100% Strictly Causal Hardened Streaming Turn-Aware IMM Engine)
# Architecture:
#   - True frame-by-frame online tracker `TurnIMMOnlineTracker.step(joints_t, conf_t)`
#   - ZERO non-causal operations (no filtfilt, no future finite-diff, no whole-clip peeking)
#   - Stage 1: Global Pelvis 2-Mode IMM (Straight/Pause CV + Nonlinear Coordinated-Turn EKF)
#   - Upper Body & Hips (15 joints): Vectorized causal pelvis-local CV-Kalman + transport velocity
#   - Stage 2: Lower-Limb Articulated 2-Mode IMM (Stance/Hold + Active Swing) with Three-Tier
#     Anti-Swap Gate, online causal bone-length tracking, and exact rigid-body transport velocity
#   - Online stance-gated causal floor_y[t] and pendulum length l_pend[t]
# Note: For academic research/informational purposes only; not a medical device.

import bisect
import numpy as np
from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    J_PELVIS,
    J_L_HIP,
    J_R_HIP,
    J_L_KNEE,
    J_R_KNEE,
    J_L_ANKLE,
    J_R_ANKLE,
    J_L_FOOT,
    J_R_FOOT,
    J_L_SHOULDER,
    J_R_SHOULDER,
)

# Lower-limb kinematic chains (processed parent -> child)
LEFT_CHAIN = [(J_L_HIP, J_L_KNEE), (J_L_KNEE, J_L_ANKLE), (J_L_ANKLE, J_L_FOOT)]
RIGHT_CHAIN = [(J_R_HIP, J_R_KNEE), (J_R_KNEE, J_R_ANKLE), (J_R_ANKLE, J_R_FOOT)]
LEFT_LEG_JOINTS = (J_L_KNEE, J_L_ANKLE, J_L_FOOT)
RIGHT_LEG_JOINTS = (J_R_KNEE, J_R_ANKLE, J_R_FOOT)
LEG_JOINTS = [J_L_KNEE, J_R_KNEE, J_L_ANKLE, J_R_ANKLE, J_L_FOOT, J_R_FOOT]
UPPER_JOINTS = [j for j in range(22) if j not in ([J_PELVIS] + LEG_JOINTS)]
CONTRALATERAL_PAIR = {
    J_L_KNEE: J_R_KNEE, J_R_KNEE: J_L_KNEE,
    J_L_ANKLE: J_R_ANKLE, J_R_ANKLE: J_L_ANKLE,
    J_L_FOOT: J_R_FOOT, J_R_FOOT: J_L_FOOT,
}


# =====================================================================
# 1. ROTATION & NUMERICAL HELPERS (Consistent with src/kinematics.py)
# =====================================================================
def rot_y_from_yaw(yaw: float) -> np.ndarray:
    """
    Proper 3x3 rotation matrix mapping pelvis-local [lat, y, fwd] -> global [x, y, z].
    Column 0 (lat) points Right-Hip -> Left-Hip (+lat = Left side, -lat = Right side).
    Column 2 (fwd) points forward [sin(yaw), 0, cos(yaw)].
    """
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    return np.array([
        [c,  0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float64)


def drot_y_dyaw(yaw: float) -> np.ndarray:
    """Analytical derivative dR_y(yaw)/dyaw for exact rigid-body transport velocity."""
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    return np.array([
        [-s, 0.0,  c],
        [0.0, 0.0, 0.0],
        [-c, 0.0, -s],
    ], dtype=np.float64)


def _inv_det_3x3_sym(S: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form inverse and determinant of a 3x3 symmetric positive-definite matrix."""
    s00 = float(S[0, 0]) + 1e-9
    s01 = 0.5 * (float(S[0, 1]) + float(S[1, 0]))
    s02 = 0.5 * (float(S[0, 2]) + float(S[2, 0]))
    s11 = float(S[1, 1]) + 1e-9
    s12 = 0.5 * (float(S[1, 2]) + float(S[2, 1]))
    s22 = float(S[2, 2]) + 1e-9

    c00 = s11 * s22 - s12 * s12
    c01 = s02 * s12 - s01 * s22
    c02 = s01 * s12 - s02 * s11
    det = s00 * c00 + s01 * c01 + s02 * c02
    if det <= 1e-24:
        S_reg = _sym_pd(S, eps=1e-6)
        return np.linalg.inv(S_reg), float(max(np.linalg.det(S_reg), 1e-24))

    c11 = s00 * s22 - s02 * s02
    c12 = s01 * s02 - s00 * s12
    c22 = s00 * s11 - s01 * s01
    inv_det = 1.0 / det
    S_inv = np.array([
        [c00 * inv_det, c01 * inv_det, c02 * inv_det],
        [c01 * inv_det, c11 * inv_det, c12 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ], dtype=np.float64)
    return S_inv, det


_LOG_2PI_3 = 3.0 * float(np.log(2.0 * np.pi))


def _log_mvn_3d_and_inv(innov: np.ndarray, S: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Simultaneous 3D Gaussian log-likelihood, S^-1, and Mahalanobis d^2 without LAPACK overhead."""
    S_inv, det = _inv_det_3x3_sym(S)
    i0, i1, i2 = float(innov[0]), float(innov[1]), float(innov[2])
    maha = (
        i0 * (S_inv[0, 0] * i0 + S_inv[0, 1] * i1 + S_inv[0, 2] * i2)
        + i1 * (S_inv[1, 0] * i0 + S_inv[1, 1] * i1 + S_inv[1, 2] * i2)
        + i2 * (S_inv[2, 0] * i0 + S_inv[2, 1] * i1 + S_inv[2, 2] * i2)
    )
    ll = -0.5 * (_LOG_2PI_3 + float(np.log(det)) + maha)
    return ll, S_inv, maha


def _sym_pd(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Enforce symmetry and strict positive-definiteness on covariance matrices."""
    out = 0.5 * (mat + mat.T)
    out.flat[:: out.shape[0] + 1] += eps
    return out


def _log_mvn_pdf(innov: np.ndarray, cov_s: np.ndarray) -> float:
    """Numerically stable log Gaussian likelihood N(innov; 0, cov_s)."""
    if len(innov) == 3:
        return _log_mvn_3d_and_inv(innov, cov_s)[0]
    d = len(innov)
    s_reg = _sym_pd(cov_s, eps=1e-9)
    sign, logdet = np.linalg.slogdet(s_reg)
    if sign <= 0:
        return -1e6
    maha = float(innov @ np.linalg.solve(s_reg, innov))
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + maha)


def _make_markov_pi(dt: float, tau_stay_1: float = 1.0, tau_stay_2: float = 0.8) -> np.ndarray:
    """Sampling-rate invariant 2x2 Markov transition matrix from mean mode sojourn times (s)."""
    p12 = float(np.clip(1.0 - np.exp(-dt / max(tau_stay_1, 1e-3)), 1e-4, 0.25))
    p21 = float(np.clip(1.0 - np.exp(-dt / max(tau_stay_2, 1e-3)), 1e-4, 0.25))
    return np.array([
        [1.0 - p12, p12],
        [p21, 1.0 - p21],
    ], dtype=np.float64)


def _ct_predict_and_jacobian(x: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Nonlinear Coordinated-Turn transition for pelvis state [x, z, vx, vz, psi, omega]^T
    with exact analytical 6x6 Jacobian F_ct(x).
    """
    px, pz, vx, vz, psi, w = x
    theta = w * dt

    if abs(w) >= 1e-4:
        s = np.sin(theta)
        c = np.cos(theta)
        a = s / w
        b = (1.0 - c) / w
        da_dw = (w * dt * c - s) / (w * w)
        db_dw = (w * dt * s - (1.0 - c)) / (w * w)
    else:
        s = theta
        c = 1.0 - 0.5 * theta * theta
        a = dt
        b = 0.5 * w * dt * dt
        da_dw = -(1.0 / 3.0) * w * (dt ** 3)
        db_dw = 0.5 * dt * dt

    x_next = np.array([
        px + a * vx + b * vz,
        pz - b * vx + a * vz,
        c * vx + s * vz,
        -s * vx + c * vz,
        psi + theta,
        w,
    ], dtype=np.float64)

    F = np.eye(6, dtype=np.float64)
    F[0, 2], F[0, 3], F[0, 5] = a, b, da_dw * vx + db_dw * vz
    F[1, 2], F[1, 3], F[1, 5] = -b, a, -db_dw * vx + da_dw * vz
    F[2, 2], F[2, 3], F[2, 5] = c, s, (-dt * s) * vx + (dt * c) * vz
    F[3, 2], F[3, 3], F[3, 5] = -s, c, (-dt * c) * vx + (-dt * s) * vz
    F[4, 5] = dt
    return x_next, F


def _cv_transition_3d(dt: float) -> np.ndarray:
    """Undamped 6x6 Constant-Velocity transition for zero phase lag on visible frames."""
    F = np.eye(6, dtype=np.float64)
    for d in range(3):
        F[d, d + 3] = dt
    return F


def _dwna_q_3d(dt: float, sigma_acc: float) -> np.ndarray:
    """6x6 Discrete White-Noise Acceleration Q(dt) for 3D state [u_x, u_y, u_z, v_x, v_y, v_z]."""
    q = np.zeros((6, 6), dtype=np.float64)
    q11 = (sigma_acc ** 2) * (dt ** 4) / 4.0
    q12 = (sigma_acc ** 2) * (dt ** 3) / 2.0
    q22 = (sigma_acc ** 2) * (dt ** 2)
    for d in range(3):
        q[d, d] = q11
        q[d, d + 3] = q12
        q[d + 3, d] = q12
        q[d + 3, d + 3] = q22
    return q


def _build_pelvis_q(dt: float, sigma_lin: float, sigma_ang: float) -> np.ndarray:
    q = np.zeros((6, 6), dtype=np.float64)
    q_pos = (sigma_lin ** 2) * np.array([
        [(dt ** 4) / 4.0, (dt ** 3) / 2.0],
        [(dt ** 3) / 2.0, dt ** 2],
    ])
    q_ang = (sigma_ang ** 2) * np.array([
        [(dt ** 4) / 4.0, (dt ** 3) / 2.0],
        [(dt ** 3) / 2.0, dt ** 2],
    ])
    for pos_i, vel_i in [(0, 2), (1, 3)]:
        q[pos_i, pos_i], q[pos_i, vel_i] = q_pos[0, 0], q_pos[0, 1]
        q[vel_i, pos_i], q[vel_i, vel_i] = q_pos[1, 0], q_pos[1, 1]
    q[4, 4], q[4, 5] = q_ang[0, 0], q_ang[0, 1]
    q[5, 4], q[5, 5] = q_ang[1, 0], q_ang[1, 1]
    return q


def _raw_pelvis_yaw_frame(joints_t: np.ndarray) -> float:
    """Single-frame raw pelvis yaw angle in (-pi, pi] from hip axis."""
    hip_x = float(joints_t[J_L_HIP, 0] - joints_t[J_R_HIP, 0])
    hip_z = float(joints_t[J_L_HIP, 2] - joints_t[J_R_HIP, 2])
    return float(np.arctan2(-hip_z, hip_x))


def _raw_shoulder_yaw_frame(joints_t: np.ndarray) -> float:
    """Single-frame raw shoulder yaw angle in (-pi, pi] from acromial/shoulder axis."""
    sh_x = float(joints_t[J_L_SHOULDER, 0] - joints_t[J_R_SHOULDER, 0])
    sh_z = float(joints_t[J_L_SHOULDER, 2] - joints_t[J_R_SHOULDER, 2])
    return float(np.arctan2(-sh_z, sh_x))


# =====================================================================
# 2. TRUE FRAME-BY-FRAME ONLINE CAUSAL TURN-IMM TRACKER
# =====================================================================
class TurnIMMOnlineTracker:
    """
    Strictly causal frame-by-frame 2-Mode Turn-Aware IMM tracker across all 22 SMPL joints.
    Guarantees bit-exact causality: outputs at frame t depend strictly on frames 0..t.
    """

    def __init__(
        self,
        fps: float = 100.0,
        sigma_meas: float = 0.0035,
        conf_thresh: float = 0.35,
        gamma_conf: float = 4.0,
        maha_gate_chi2: float = 13.82,
        bone_tol_rel: float = 0.22,
        contra_min_dist: float = 0.095,
        sigma_lin_pelvis: float = 2.5,
        sigma_acc_upper: float = 3.0,
        ramp_amp: float = 2.5,
        # Ablation toggles (all True / standard in full Turn-IMM)
        use_turn_pelvis: bool = True,
        use_tier2: bool = True,
        use_maha: bool = True,
        use_reacq_ramp: bool = True,
        use_bone_arc: bool = True,
        single_mode_limb: bool = False,
    ) -> None:
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.sigma_meas = float(sigma_meas)
        self.conf_thresh = float(conf_thresh)
        self.gamma_conf = float(gamma_conf)
        self.maha_gate_chi2 = float(maha_gate_chi2)
        self.bone_tol_rel = float(bone_tol_rel)
        self.contra_min_dist = float(contra_min_dist)
        self.ramp_amp = float(ramp_amp) if use_reacq_ramp else 0.0

        self.use_turn_pelvis = bool(use_turn_pelvis)
        self.use_tier2 = bool(use_tier2)
        self.use_maha = bool(use_maha)
        self.use_reacq_ramp = bool(use_reacq_ramp)
        self.use_bone_arc = bool(use_bone_arc)
        self.single_mode_limb = bool(single_mode_limb)

        dt = self.dt
        self.I6 = np.eye(6, dtype=np.float64)
        self.I3 = np.eye(3, dtype=np.float64)
        self.I2 = np.eye(2, dtype=np.float64)

        # --- Stage 1: Global Pelvis IMM constants ---
        self.sigma_p = max(0.0025, 0.8 * self.sigma_meas)
        self.sigma_yaw = max(0.020, np.sqrt(2.0) * self.sigma_meas / 0.18)

        tau_w = 0.12
        e_w = float(np.exp(-dt / tau_w))
        self.F_pelvis_cv = np.eye(6, dtype=np.float64)
        self.F_pelvis_cv[0, 2] = dt
        self.F_pelvis_cv[1, 3] = dt
        if self.use_turn_pelvis:
            self.F_pelvis_cv[4, 5] = tau_w * (1.0 - e_w)
            self.F_pelvis_cv[5, 5] = e_w
            self.Q_pelvis = [
                _build_pelvis_q(dt, sigma_lin=sigma_lin_pelvis, sigma_ang=0.25),
                _build_pelvis_q(dt, sigma_lin=sigma_lin_pelvis, sigma_ang=3.50),
            ]
        else:
            self.F_pelvis_cv[4, 5] = dt
            self.Q_pelvis = [_build_pelvis_q(dt, sigma_lin=sigma_lin_pelvis, sigma_ang=1.50)]

        self.H_pelvis = np.zeros((3, 6), dtype=np.float64)
        self.H_pelvis[0, 0] = self.H_pelvis[1, 1] = self.H_pelvis[2, 4] = 1.0
        self.R_pelvis = np.diag([self.sigma_p ** 2, self.sigma_p ** 2, self.sigma_yaw ** 2])
        self.Pi_pelvis = _make_markov_pi(dt, tau_stay_1=1.2, tau_stay_2=0.9)

        self.Fy = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        self.Qy = (2.0 ** 2) * np.array([
            [(dt ** 4) / 4.0, (dt ** 3) / 2.0],
            [(dt ** 3) / 2.0, dt ** 2],
        ])
        self.Ry = self.sigma_p ** 2

        # --- Upper-Body & Hip (15 joints) vectorized pelvis-local CV Kalman constants ---
        self.qu11 = (sigma_acc_upper ** 2) * (dt ** 4) / 4.0
        self.qu12 = (sigma_acc_upper ** 2) * (dt ** 3) / 2.0
        self.qu22 = (sigma_acc_upper ** 2) * (dt ** 2)
        self.ru = self.sigma_meas ** 2

        # --- Stage 2: Lower-Limb IMM constants ---
        self.F_limb = _cv_transition_3d(dt)
        if self.single_mode_limb:
            self.Q_limb = [_dwna_q_3d(dt, 7.0), _dwna_q_3d(dt, 7.0)]
            d_single = float(np.exp(-dt / 0.24))
            self.D_coast = [np.diag([1.0, 1.0, 1.0, d_single, d_single, d_single])] * 2
        else:
            self.Q_limb = [_dwna_q_3d(dt, 3.0), _dwna_q_3d(dt, 11.0)]
            self.D_coast = [
                np.diag([1.0, 1.0, 1.0, float(np.exp(-dt / tau)), float(np.exp(-dt / tau)), float(np.exp(-dt / tau))])
                for tau in (0.14, 0.35)
            ]
        self.H_limb = np.zeros((3, 6), dtype=np.float64)
        self.H_limb[0, 0] = self.H_limb[1, 1] = self.H_limb[2, 2] = 1.0
        self.Pi_limb = _make_markov_pi(dt, tau_stay_1=0.40, tau_stay_2=0.40)
        self.reacq_len = max(int(0.06 * self.fps), 3)

        # Hardened v2.1 multi-segment yaw fusion & confidence-free CUSUM constants
        self.yaw_deadband = 0.028
        self.leg_nis_th = 24.0 + 4.0 * max(0.0, min((dt - 0.012) / 0.022, 1.0))
        self.lat_drift_min = 0.012
        self.jump_floor = max(0.045, 1.8 * dt, 3.5 * self.sigma_meas)
        self.reacq_unlock_min = max(int(round(0.045 * self.fps)), 3)
        self.r_yaw_base = self.sigma_yaw ** 2

        # Ordered list of (parent, child, contra, side_sign) for lower limbs
        self._limb_specs = [
            (jp, jc, CONTRALATERAL_PAIR[jc], side_sign)
            for chain, side_sign in ((LEFT_CHAIN, 1.0), (RIGHT_CHAIN, -1.0))
            for jp, jc in chain
        ]

        # Dynamic state (initialized cleanly on frame t = 0)
        self.initialized = False
        self.step_count = 0
        self.prev_raw_yaw = 0.0
        self.unwrapped_yaw = 0.0
        self.prev_hip_yaw_1 = 0.0
        self.prev_hip_yaw_2 = 0.0
        self.v_d2_hip = 0.0
        self.prev_raw_sh = 0.0
        self.unwrapped_sh = 0.0
        self.prev_sh_yaw_1 = 0.0
        self.prev_sh_yaw_2 = 0.0
        self.v_d2_sh = 0.0
        self.torsion_offset = 0.0
        self.leg_dcon_hist = [0.25, 0.25, 0.25, 0.25]

        # Causal online floor_y (bounded sorted list of stance foot heights) & l_pend accumulator
        self._stance_heights_sorted: list[float] = []
        self._stance_ring: list[float] = []
        self._stance_cap = max(int(round(3.0 * self.fps)), 30)
        self._com_h_sum = 0.0

    def _init_first_frame(self, joints_t: np.ndarray, conf_t: np.ndarray) -> dict:
        self.initialized = True
        self.step_count = 1

        raw_yaw = _raw_pelvis_yaw_frame(joints_t)
        self.prev_raw_yaw = raw_yaw
        self.unwrapped_yaw = raw_yaw
        self.prev_hip_yaw_1 = raw_yaw
        self.prev_hip_yaw_2 = raw_yaw
        self.v_d2_hip = 0.0

        raw_sh = _raw_shoulder_yaw_frame(joints_t)
        self.prev_raw_sh = raw_sh
        d0 = ((raw_sh - raw_yaw + np.pi) % (2.0 * np.pi)) - np.pi
        self.unwrapped_sh = raw_yaw + d0
        self.prev_sh_yaw_1 = self.unwrapped_sh
        self.prev_sh_yaw_2 = self.unwrapped_sh
        self.v_d2_sh = 0.0
        self.torsion_offset = float(np.clip(d0, -0.35, 0.35))

        p0 = joints_t[J_PELVIS]
        x0_p = np.array([p0[0], p0[2], 0.0, 0.0, raw_yaw, 0.0], dtype=np.float64)
        P0_p = np.diag([
            self.sigma_p ** 2, self.sigma_p ** 2,
            0.5 ** 2, 0.5 ** 2,
            self.sigma_yaw ** 2, 1.0 ** 2,
        ])
        if self.use_turn_pelvis:
            self.xp_m = [x0_p.copy(), x0_p.copy()]
            self.Pp_m = [P0_p.copy(), P0_p.copy()]
            self.mu_p = np.array([0.85, 0.15], dtype=np.float64)
        else:
            self.xp_m = [x0_p.copy()]
            self.Pp_m = [P0_p.copy()]
            self.mu_p = np.array([1.0], dtype=np.float64)

        self.xy = np.array([p0[1], 0.0], dtype=np.float64)
        self.Py = np.diag([self.Ry, 0.3 ** 2])

        Rt = rot_y_from_yaw(raw_yaw)
        u_obs = (joints_t - p0[None, :]) @ Rt

        # Upper-body & hip state (15, 3)
        self.up_pos = u_obs[UPPER_JOINTS].copy()
        self.up_vel = np.zeros_like(self.up_pos)
        self.up_p11 = np.full_like(self.up_pos, self.ru)
        self.up_p12 = np.zeros_like(self.up_pos)
        self.up_p22 = np.full_like(self.up_pos, 0.25)

        # Initial 3-joint contralateral inter-leg separation (scalar sqrt)
        ld0 = 0.0
        for jl in LEFT_LEG_JOINTS:
            dc0 = u_obs[jl] - u_obs[CONTRALATERAL_PAIR[jl]]
            ld0 += float(np.sqrt(dc0[0] * dc0[0] + dc0[1] * dc0[1] + dc0[2] * dc0[2]))
        ld0 /= 3.0
        self.leg_dcon_hist = [ld0, ld0, ld0, ld0]

        # Lower-limb state dict per joint
        self.limb_state = {}
        for jp, jc, _, _ in self._limb_specs:
            xj0 = np.concatenate([u_obs[jc], np.zeros(3)]).astype(np.float64)
            Pj0 = np.diag([self.sigma_meas ** 2] * 3 + [0.5 ** 2] * 3)
            dp0 = u_obs[jc] - u_obs[jp]
            bl0 = float(np.sqrt(dp0[0] * dp0[0] + dp0[1] * dp0[1] + dp0[2] * dp0[2]))
            mu0 = np.array([0.5, 0.5], dtype=np.float64)
            self.limb_state[jc] = {
                "x_m": [xj0.copy(), xj0.copy()],
                "P_m": [Pj0.copy(), Pj0.copy()],
                "mu": mu0,
                "bone_len": max(bl0, 0.05),
                "bone_n": 1,
                "occ_streak": 0,
                "reacq_step": 999,
                "reacq_streak": 0,
                "prev_reacq_obs": u_obs[jc].copy(),
                "reacq_ld0": ld0,
                "reacq_lat0": 0.10,
                "maha_hist": [0.0, 0.0],
                "innov_hist": [np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)],
                "state_hist": [
                    ([xj0.copy(), xj0.copy()], [Pj0.copy(), Pj0.copy()], mu0.copy())
                    for _ in range(4)
                ],
            }

        rec_pos = joints_t.copy()
        rec_vel = np.zeros((22, 3), dtype=np.float64)
        local_means = np.zeros((22, 6), dtype=np.float64)
        local_means[:, :3] = u_obs
        local_covs = np.zeros((22, 6, 6), dtype=np.float64)
        for j in range(22):
            local_covs[j] = np.diag([self.sigma_meas ** 2] * 3 + [0.25] * 3)

        fy0 = float(min(rec_pos[J_L_FOOT, 1], rec_pos[J_R_FOOT, 1]))
        self._push_stance_height(fy0)
        com_y0 = float(DE_LEVA_JOINT_WEIGHTS @ rec_pos[:, 1])
        self._com_h_sum = com_y0 - fy0
        lp0 = float(np.clip(self._com_h_sum, 0.70, 1.15))

        return {
            "rec_pos": rec_pos,
            "rec_vel": rec_vel,
            "pelvis_state": x0_p,
            "pelvis_cov": P0_p,
            "pelvis_y_cov": self.Py.copy(),
            "pelvis_pos": p0.copy(),
            "pelvis_vel": np.zeros(3, dtype=np.float64),
            "yaw": raw_yaw,
            "yaw_rate": 0.0,
            "turn_prob": float(self.mu_p[1]) if self.use_turn_pelvis else 0.0,
            "local_means": local_means,
            "local_covs": local_covs,
            "gated": np.zeros(22, dtype=bool),
            "maha_sq": np.zeros(22, dtype=np.float64),
            "floor_y": fy0,
            "l_pend": lp0,
        }

    def _push_stance_height(self, h: float) -> None:
        bisect.insort(self._stance_heights_sorted, h)
        self._stance_ring.append(h)
        if len(self._stance_ring) > self._stance_cap:
            old = self._stance_ring.pop(0)
            idx = bisect.bisect_left(self._stance_heights_sorted, old)
            if idx < len(self._stance_heights_sorted):
                self._stance_heights_sorted.pop(idx)

    def _current_floor_y(self, fallback_y: float) -> float:
        n = len(self._stance_heights_sorted)
        if n == 0:
            return fallback_y
        if n < 5:
            return self._stance_heights_sorted[0]
        return self._stance_heights_sorted[int(0.05 * (n - 1))]

    def step(self, joints_t: np.ndarray, conf_t: np.ndarray) -> dict:
        """Process a single incoming frame (22, 3) + conf (22,) strictly causally."""
        if not self.initialized:
            return self._init_first_frame(joints_t, conf_t)

        self.step_count += 1
        dt = self.dt

        # 1. Causal yaw unwrapping + Zero-lag multi-segment hip+shoulder yaw fusion
        raw_hip = _raw_pelvis_yaw_frame(joints_t)
        dy_hip = ((raw_hip - self.prev_raw_yaw + np.pi) % (2.0 * np.pi)) - np.pi
        y_hip = self.unwrapped_yaw + dy_hip
        self.unwrapped_yaw = y_hip
        self.prev_raw_yaw = raw_hip

        raw_sh = _raw_shoulder_yaw_frame(joints_t)
        dy_sh = ((raw_sh - self.prev_raw_sh + np.pi) % (2.0 * np.pi)) - np.pi
        y_sh = self.unwrapped_sh + dy_sh
        self.unwrapped_sh = y_sh
        self.prev_raw_sh = raw_sh

        alpha_v = float(1.0 - np.exp(-dt / 0.15))
        if self.step_count >= 3:
            d2_hip = y_hip - 2.0 * self.prev_hip_yaw_1 + self.prev_hip_yaw_2
            d2_sh = y_sh - 2.0 * self.prev_sh_yaw_1 + self.prev_sh_yaw_2
            self.v_d2_hip = (1.0 - alpha_v) * self.v_d2_hip + alpha_v * (d2_hip * d2_hip)
            self.v_d2_sh = (1.0 - alpha_v) * self.v_d2_sh + alpha_v * (d2_sh * d2_sh)
        self.prev_hip_yaw_2 = self.prev_hip_yaw_1
        self.prev_hip_yaw_1 = y_hip
        self.prev_sh_yaw_2 = self.prev_sh_yaw_1
        self.prev_sh_yaw_1 = y_sh

        alpha_tor = float(1.0 - np.exp(-dt / 2.0))
        raw_tor = y_sh - y_hip
        if raw_tor < -0.35:
            raw_tor = -0.35
        elif raw_tor > 0.35:
            raw_tor = 0.35
        self.torsion_offset = (1.0 - alpha_tor) * self.torsion_offset + alpha_tor * raw_tor
        y_sh_aligned = y_sh - self.torsion_offset

        kin_floor = (4.0 * dt * dt) ** 2
        v_hip_ex = max(self.v_d2_hip - kin_floor, 0.0)
        v_sh_ex = max(self.v_d2_sh - kin_floor, 0.0)
        deadband_sq = self.yaw_deadband ** 2
        if v_hip_ex < deadband_sq:
            yaw_obs_t = y_hip
            r_yaw_eff = self.r_yaw_base
            yaw_noise_excess = 0.0
        else:
            r_hip_w = max(0.025 ** 2, 12.0 * v_hip_ex)
            r_sh_w = max(0.075 ** 2, 12.0 * v_sh_ex)
            w_hip = (1.0 / r_hip_w) / ((1.0 / r_hip_w) + (1.0 / r_sh_w))
            yaw_obs_t = w_hip * y_hip + (1.0 - w_hip) * y_sh_aligned
            r_meas_est = (w_hip ** 2) * (3.0 * v_hip_ex) + ((1.0 - w_hip) ** 2) * (0.06 ** 2 + 3.0 * v_sh_ex)
            r_yaw_eff = float(np.clip(r_meas_est, self.r_yaw_base, 0.11 ** 2))
            yaw_noise_excess = min(5.0 * v_sh_ex, 0.18 ** 2) if v_sh_ex > deadband_sq else 0.0
        self.R_pelvis[2, 2] = r_yaw_eff

        # 2. Stage 1: Global Pelvis Update
        z_p = np.array([joints_t[J_PELVIS, 0], joints_t[J_PELVIS, 2], yaw_obs_t], dtype=np.float64)
        if self.use_turn_pelvis:
            c_bar = np.maximum(self.mu_p @ self.Pi_pelvis, 1e-8)
            mu_mix = (self.mu_p[:, None] * self.Pi_pelvis) / c_bar[None, :]
            x_mix, P_mix = [], []
            for j in range(2):
                m0j, m1j = float(mu_mix[0, j]), float(mu_mix[1, j])
                xj = m0j * self.xp_m[0] + m1j * self.xp_m[1]
                dx0 = self.xp_m[0] - xj
                dx1 = self.xp_m[1] - xj
                Pj = m0j * (self.Pp_m[0] + dx0[:, None] * dx0[None, :]) + m1j * (self.Pp_m[1] + dx1[:, None] * dx1[None, :])
                x_mix.append(xj)
                P_mix.append(_sym_pd(Pj))

            log_liks = np.zeros(2, dtype=np.float64)
            x_post, P_post = [], []
            for j in range(2):
                if j == 0:
                    x_pred = self.F_pelvis_cv @ x_mix[j]
                    F_j = self.F_pelvis_cv
                else:
                    x_pred, F_j = _ct_predict_and_jacobian(x_mix[j], dt)
                P_pred = F_j @ P_mix[j] @ F_j.T + self.Q_pelvis[j]
                innov = z_p - np.array([x_pred[0], x_pred[1], x_pred[4]])
                PHt = P_pred[:, (0, 1, 4)]
                S_j = PHt[(0, 1, 4), :] + self.R_pelvis
                ll_j, S_inv, _ = _log_mvn_3d_and_inv(innov, S_j)
                log_liks[j] = ll_j
                K_j = PHt @ S_inv
                x_post.append(x_pred + K_j @ innov)
                I_KH = self.I6 - K_j @ self.H_pelvis
                P_post.append(_sym_pd(I_KH @ P_pred @ I_KH.T + K_j @ self.R_pelvis @ K_j.T))

            log_post = np.log(c_bar) + log_liks
            log_post -= np.max(log_post)
            mu_new = np.exp(log_post)
            mu_new /= np.sum(mu_new)
            self.mu_p = np.clip(mu_new, 1e-3, 1.0 - 1e-3)
            self.mu_p /= np.sum(self.mu_p)
            self.xp_m, self.Pp_m = x_post, P_post

            m0, m1 = float(self.mu_p[0]), float(self.mu_p[1])
            x_p_comb = m0 * self.xp_m[0] + m1 * self.xp_m[1]
            dx0 = self.xp_m[0] - x_p_comb
            dx1 = self.xp_m[1] - x_p_comb
            P_p_comb = _sym_pd(m0 * (self.Pp_m[0] + dx0[:, None] * dx0[None, :]) + m1 * (self.Pp_m[1] + dx1[:, None] * dx1[None, :]))
            turn_prob_t = m1
        else:
            x_pred = self.F_pelvis_cv @ self.xp_m[0]
            P_pred = self.F_pelvis_cv @ self.Pp_m[0] @ self.F_pelvis_cv.T + self.Q_pelvis[0]
            innov = z_p - np.array([x_pred[0], x_pred[1], x_pred[4]])
            PHt = P_pred[:, (0, 1, 4)]
            S_j = PHt[(0, 1, 4), :] + self.R_pelvis
            S_inv, _ = _inv_det_3x3_sym(S_j)
            K_j = PHt @ S_inv
            x_p_comb = x_pred + K_j @ innov
            I_KH = self.I6 - K_j @ self.H_pelvis
            P_p_comb = _sym_pd(I_KH @ P_pred @ I_KH.T + K_j @ self.R_pelvis @ K_j.T)
            self.xp_m[0], self.Pp_m[0] = x_p_comb, P_p_comb
            turn_prob_t = 0.0

        # Vertical pelvis y update
        self.xy = self.Fy @ self.xy
        self.Py = self.Fy @ self.Py @ self.Fy.T + self.Qy
        ky = self.Py[:, 0] / (self.Py[0, 0] + self.Ry)
        self.xy = self.xy + ky * (joints_t[J_PELVIS, 1] - self.xy[0])
        self.Py = _sym_pd(self.Py - ky[:, None] * self.Py[0:1, :])

        p_pos_t = np.array([x_p_comb[0], self.xy[0], x_p_comb[1]], dtype=np.float64)
        p_vel_t = np.array([x_p_comb[2], self.xy[1], x_p_comb[3]], dtype=np.float64)
        psi_t = float(x_p_comb[4])
        omega_t = float(x_p_comb[5])

        Rt = rot_y_from_yaw(psi_t)
        dRt = drot_y_dyaw(psi_t)
        u_obs = (joints_t - p_pos_t[None, :]) @ Rt

        rec_pos = np.zeros((22, 3), dtype=np.float64)
        rec_vel = np.zeros((22, 3), dtype=np.float64)
        local_means = np.zeros((22, 6), dtype=np.float64)
        local_covs = np.zeros((22, 6, 6), dtype=np.float64)
        gated = np.zeros(22, dtype=bool)
        maha_sq = np.zeros(22, dtype=np.float64)

        rec_pos[J_PELVIS] = p_pos_t
        rec_vel[J_PELVIS] = p_vel_t

        # 3. Vectorized causal CV-Kalman for all 15 upper-body & hip joints in pelvis-local frame
        self.up_pos = self.up_pos + dt * self.up_vel
        p11_new = self.up_p11 + 2.0 * dt * self.up_p12 + (dt ** 2) * self.up_p22 + self.qu11
        p12_new = self.up_p12 + dt * self.up_p22 + self.qu12
        p22_new = self.up_p22 + self.qu22

        innov_u = u_obs[UPPER_JOINTS] - self.up_pos
        s_u = p11_new + self.ru
        k1 = p11_new / s_u
        k2 = p12_new / s_u
        self.up_pos = self.up_pos + k1 * innov_u
        self.up_vel = self.up_vel + k2 * innov_u
        self.up_p11 = (1.0 - k1) * p11_new
        self.up_p12 = (1.0 - k1) * p12_new
        self.up_p22 = np.maximum(p22_new - k2 * p12_new, 1e-9)

        local_means[UPPER_JOINTS, :3] = self.up_pos
        local_means[UPPER_JOINTS, 3:] = self.up_vel
        rec_pos[UPPER_JOINTS] = p_pos_t[None, :] + self.up_pos @ Rt.T
        rec_vel[UPPER_JOINTS] = (
            p_vel_t[None, :]
            + self.up_vel @ Rt.T
            + omega_t * (self.up_pos @ dRt.T)
        )
        for d in range(3):
            local_covs[UPPER_JOINTS, d, d] = self.up_p11[:, d]
            local_covs[UPPER_JOINTS, d, d + 3] = self.up_p12[:, d]
            local_covs[UPPER_JOINTS, d + 3, d] = self.up_p12[:, d]
            local_covs[UPPER_JOINTS, d + 3, d + 3] = self.up_p22[:, d]

        # 4. Stage 2 Pre-Pass: IMM mixing, prediction, and exact innovation stats across all 6 leg joints
        pred_cache = {}
        for jp, jc, j_contra, side_sign in self._limb_specs:
            st = self.limb_state[jc]
            c_t = float(conf_t[jc])
            if c_t < 0.0:
                c_t = 0.0
            elif c_t > 1.0:
                c_t = 1.0

            c_bar = np.maximum(st["mu"] @ self.Pi_limb, 1e-8)
            mu_mix = (st["mu"][:, None] * self.Pi_limb) / c_bar[None, :]
            x0_s, x1_s = st["x_m"][0], st["x_m"][1]
            P0_s, P1_s = st["P_m"][0], st["P_m"][1]

            x_pred_m = []
            P_pred_m = []
            for j in range(2):
                m0j, m1j = float(mu_mix[0, j]), float(mu_mix[1, j])
                xj = m0j * x0_s + m1j * x1_s
                dx0 = x0_s - xj
                dx1 = x1_s - xj
                Pj = m0j * (P0_s + dx0[:, None] * dx0[None, :]) + m1j * (P1_s + dx1[:, None] * dx1[None, :])
                x_pred_m.append(self.F_limb @ xj)
                P_pred_m.append(self.F_limb @ Pj @ self.F_limb.T + self.Q_limb[j])

            cb0, cb1 = float(c_bar[0]), float(c_bar[1])
            x_pred_comb = cb0 * x_pred_m[0] + cb1 * x_pred_m[1]
            dx0_p = x_pred_m[0][:3] - x_pred_comb[:3]
            dx1_p = x_pred_m[1][:3] - x_pred_comb[:3]
            P_pred_pos = (
                cb0 * (P_pred_m[0][:3, :3] + dx0_p[:, None] * dx0_p[None, :])
                + cb1 * (P_pred_m[1][:3, :3] + dx1_p[:, None] * dx1_p[None, :])
            )
            r_dyn = (self.sigma_meas ** 2) * float(np.exp(self.gamma_conf * (1.0 - c_t)))
            S_gate = P_pred_pos + r_dyn * self.I3
            if yaw_noise_excess > 0.0:
                ux, uz = float(x_pred_comb[0]), float(x_pred_comb[2])
                S_gate[0, 0] += (uz * uz) * yaw_noise_excess
                S_gate[2, 2] += (ux * ux) * yaw_noise_excess
                S_gate[0, 2] -= (ux * uz) * yaw_noise_excess
                S_gate[2, 0] -= (ux * uz) * yaw_noise_excess

            innov_g = u_obs[jc] - x_pred_comb[:3]
            _, _, d_maha = _log_mvn_3d_and_inv(innov_g, S_gate)
            d_self = float(np.sqrt(innov_g[0] * innov_g[0] + innov_g[1] * innov_g[1] + innov_g[2] * innov_g[2]))
            nis3 = d_maha + st["maha_hist"][0] + st["maha_hist"][1]
            v3 = innov_g + st["innov_hist"][0] + st["innov_hist"][1]
            lat_drift3 = float(-side_sign * v3[0])
            pred_cache[jc] = (
                c_bar, x_pred_m, P_pred_m, x_pred_comb, P_pred_pos,
                r_dyn, d_maha, d_self, innov_g, c_t, nis3, lat_drift3,
            )

        # Whole-leg 3-joint kinematic coherence metrics (coasting-aware asymmetric gate)
        leg_dcon_obs = 0.0
        for jl in LEFT_LEG_JOINTS:
            dl = u_obs[jl] - u_obs[CONTRALATERAL_PAIR[jl]]
            leg_dcon_obs += float(np.sqrt(dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2]))
        leg_dcon_obs /= 3.0
        leg_dcon_shrink = self.leg_dcon_hist[0] - leg_dcon_obs
        self.leg_dcon_hist = self.leg_dcon_hist[1:] + [leg_dcon_obs]

        leg_occ_any = {
            "L": any(self.limb_state[j]["occ_streak"] > 0 for j in LEFT_LEG_JOINTS),
            "R": any(self.limb_state[j]["occ_streak"] > 0 for j in RIGHT_LEG_JOINTS),
        }
        leg_stats = {}
        for side_id, leg_j, sgn in (("L", LEFT_LEG_JOINTS, 1.0), ("R", RIGHT_LEG_JOINTS, -1.0)):
            l_nis3 = float(sum(pred_cache[j][10] for j in leg_j) / 3.0)
            l_maha = float(sum(pred_cache[j][6] for j in leg_j) / 3.0)
            l_dself = float(sum(pred_cache[j][7] for j in leg_j) / 3.0)
            l_lat3 = float(sum(pred_cache[j][11] for j in leg_j) / 3.0)
            l_dcp = 0.0
            for j in leg_j:
                dc = u_obs[j] - pred_cache[CONTRALATERAL_PAIR[j]][3][:3]
                l_dcp += float(np.sqrt(dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]))
            l_dcp /= 3.0
            l_sl = float(sum(sgn * float(u_obs[j, 0]) for j in leg_j) / 3.0)
            l_low_c = any(pred_cache[j][9] < 0.85 for j in leg_j)
            l_knee_maha = float(pred_cache[leg_j[0]][6])
            leg_stats[side_id] = (l_nis3, l_maha, l_dself, l_lat3, l_dcp, l_sl, l_low_c, l_knee_maha)

        lat_floor = max(self.lat_drift_min, 2.0 * self.sigma_meas)
        leg_swap_trigger = {"L": False, "R": False}
        leg_collapse_trigger = {"L": False, "R": False}
        for s_self, s_con in (("L", "R"), ("R", "L")):
            ln_s, lm_s, lds_s, llat_s, ldcp_s, lsl_s, llow_s, lkm_s = leg_stats[s_self]
            ln_c, lm_c, lds_c, _, _, lsl_c, _, _ = leg_stats[s_con]
            if not leg_occ_any[s_con]:
                is_leg_worse_kin = (lds_s > lds_c + 0.015) or (lm_s > lm_c + 4.0) or (ldcp_s < lds_s)
                is_leg_anom = (lds_s > 0.020) or (lm_s > 6.0) or (ldcp_s < lds_s)
                if self.use_tier2 and (leg_dcon_obs < 0.140):
                    if leg_occ_any[s_self] or llow_s:
                        # Already coasting or low-confidence: prevent re-locking onto contralateral leg
                        if is_leg_worse_kin or (lsl_s < lsl_c - 0.05):
                            leg_collapse_trigger[s_self] = True
                    elif is_leg_worse_kin and is_leg_anom:
                        # Clean tracked high-confidence leg: require genuine kinematic innovation anomaly
                        leg_collapse_trigger[s_self] = True
                if (
                    self.use_maha
                    and (ln_s > self.leg_nis_th)
                    and (lm_s > 6.0)
                    and (llat_s > lat_floor)
                    and (leg_dcon_shrink > 0.006)
                    and (lm_s > lm_c + 2.5)
                    and (lds_s > lds_c + 0.004)
                    and ((leg_dcon_obs < 0.28) or (lkm_s > 2.5))
                    and (yaw_noise_excess == 0.0)
                ):
                    leg_swap_trigger[s_self] = True
            else:
                if self.use_tier2 and (leg_dcon_obs < 0.140) and (lds_s > lds_c + 0.025) and (lsl_s < -0.02):
                    leg_collapse_trigger[s_self] = True

        # 4b. Stage 2 Update Pass (parent -> child) with Confidence-Free 3-Tier Anti-Swap Gate
        for jp, jc, j_contra, side_sign in self._limb_specs:
            st = self.limb_state[jc]
            st_con = self.limb_state[j_contra]
            s_self = "L" if side_sign > 0.0 else "R"
            s_con = "R" if side_sign > 0.0 else "L"
            c_bar, x_pred_m, P_pred_m, x_pred_comb, P_pred_pos, r_dyn, d_maha_sq, d_self, innov_g, c_t, nis3, lat_drift3 = pred_cache[jc]
            _, _, _, x_con_pred, _, _, d_maha_con, d_self_con, _, c_con, _, _ = pred_cache[j_contra]

            u_par = local_means[jp, :3]
            z_t = u_obs[jc]
            u_con_obs = u_obs[j_contra]
            u_con_pred = x_con_pred[:3]
            maha_sq[jc] = d_maha_sq

            tier1_fail = c_t < self.conf_thresh

            d_par = z_t - u_par
            obs_bone = float(np.sqrt(d_par[0] * d_par[0] + d_par[1] * d_par[1] + d_par[2] * d_par[2]))
            bone_len_ref = st["bone_len"]
            bone_rel_err = abs(obs_bone - bone_len_ref) / max(bone_len_ref, 0.05)

            dc_p = z_t - u_con_pred
            d_con_pred = float(np.sqrt(dc_p[0] * dc_p[0] + dc_p[1] * dc_p[1] + dc_p[2] * dc_p[2]))
            dc_o = z_t - u_con_obs
            d_con_obs = float(np.sqrt(dc_o[0] * dc_o[0] + dc_o[1] * dc_o[1] + dc_o[2] * dc_o[2]))
            side_lat = side_sign * float(z_t[0])
            side_lat_con = (-side_sign) * float(u_con_obs[0])

            if self.use_tier2:
                con_j_occ = (st_con["occ_streak"] > 0) or (c_con < 0.85)
                is_not_clean_self = (d_self > 0.025) or (d_maha_sq > 9.0) or (c_t < 0.85)
                is_worse_kin = (d_self > d_self_con + 0.020) or (d_maha_sq > d_maha_con + 4.0) or (d_con_pred < d_self)
                bone_fail = bone_rel_err > self.bone_tol_rel
                contra_pred_fail = (d_con_pred < self.contra_min_dist) and (d_con_pred < d_self)
                swap_evidence = (c_t < 0.85) or ((not con_j_occ) and ((st["occ_streak"] > 0) or (is_not_clean_self and is_worse_kin)))
                contra_obs_fail = (d_con_obs < self.contra_min_dist) and swap_evidence
                medial_near_contra = (c_t < 0.85) or (d_con_obs < 0.13) or (d_con_pred < 0.13) or (side_lat < -0.065)
                medial_fail = (side_lat < -0.015) and swap_evidence and medial_near_contra
                tier2_fail = bone_fail or contra_pred_fail or contra_obs_fail or medial_fail or leg_collapse_trigger[s_self]
            else:
                tier2_fail = False

            st["maha_hist"] = [st["maha_hist"][1], min(d_maha_sq, 30.0)]
            st["innov_hist"] = [st["innov_hist"][1], innov_g.copy()]

            if self.use_maha:
                parent_ok = not gated[jp]
                if (
                    st["occ_streak"] > 0
                    and parent_ok
                    and (c_t >= 0.85)
                    and (not tier1_fail)
                    and (not tier2_fail)
                    and (not leg_swap_trigger[s_self])
                    and (leg_dcon_obs > 0.140)
                    and (d_con_obs > self.contra_min_dist)
                    and (d_con_pred > self.contra_min_dist)
                    and (bone_rel_err < self.bone_tol_rel)
                    and (side_lat > -0.015)
                ):
                    dj = z_t - st["prev_reacq_obs"]
                    step_jump = float(np.sqrt(dj[0] * dj[0] + dj[1] * dj[1] + dj[2] * dj[2]))
                    if st["reacq_streak"] == 0 or step_jump >= (0.08 + 3.0 * self.sigma_meas):
                        st["reacq_streak"] = 1
                        st["reacq_ld0"] = leg_dcon_obs
                        st["reacq_lat0"] = side_lat
                    else:
                        if (leg_dcon_obs >= st["reacq_ld0"] - 0.012) and (side_lat >= st["reacq_lat0"] - 0.012):
                            st["reacq_streak"] += 1
                        else:
                            st["reacq_streak"] = 0
                    st["prev_reacq_obs"] = z_t.copy()
                else:
                    st["reacq_streak"] = 0

                reacq_unlock = (
                    (st["occ_streak"] > 0)
                    and (st["reacq_streak"] >= self.reacq_unlock_min)
                    and (c_t >= 0.85)
                    and (not tier2_fail)
                    and parent_ok
                )
                jump_fail = (d_maha_sq > 30.0) and (d_self > self.jump_floor)
                if st["occ_streak"] > 0 or gated[jp] or c_t < 0.85:
                    maha_fail = (d_maha_sq > self.maha_gate_chi2) and (not reacq_unlock)
                    smooth_entry = False
                else:
                    maha_fail = jump_fail or leg_swap_trigger[s_self]
                    smooth_entry = leg_swap_trigger[s_self] and (not jump_fail)
            else:
                maha_fail = False
                jump_fail = False
                smooth_entry = False

            if tier1_fail or tier2_fail or maha_fail:
                # Strictly causal 3-frame pre-drift anchor rollback on smooth ramp-in detection (not instant jumps)
                if self.use_maha and st["occ_streak"] == 0 and (not jump_fail) and (smooth_entry or (c_t >= 0.85 and leg_collapse_trigger[s_self])):
                    anc_xm, anc_Pm, anc_mu = st["state_hist"][0]
                    rb_xm = [xm.copy() for xm in anc_xm]
                    rb_Pm = [Pm.copy() for Pm in anc_Pm]
                    for _ in range(3):
                        for j in range(2):
                            rb_xm[j] = self.D_coast[j] @ (self.F_limb @ rb_xm[j])
                            rb_Pm[j] = self.D_coast[j] @ (self.F_limb @ rb_Pm[j] @ self.F_limb.T + self.Q_limb[j]) @ self.D_coast[j].T
                    x_pred_m = rb_xm
                    P_pred_m = rb_Pm
                    c_bar = anc_mu

                st["occ_streak"] += 1
                gated[jc] = True
                mu = np.clip(c_bar, 1e-3, 1.0 - 1e-3)
                mu /= np.sum(mu)
                st["mu"] = mu

                for j in range(2):
                    xp = self.D_coast[j] @ x_pred_m[j]
                    Pp = self.D_coast[j] @ P_pred_m[j] @ self.D_coast[j].T
                    if self.use_bone_arc:
                        rel = xp[:3] - u_par
                        dist_p = float(np.sqrt(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]))
                        if dist_p > 1e-4:
                            u_dir = rel / dist_p
                            target_dist = 0.15 * dist_p + 0.85 * bone_len_ref
                            xp[:3] = u_par + u_dir * target_dist
                            v_rad = float(xp[3] * u_dir[0] + xp[4] * u_dir[1] + xp[5] * u_dir[2])
                            xp[3:] -= 0.75 * v_rad * u_dir
                    st["x_m"][j] = xp
                    np.clip(Pp, -1.0, 1.0, out=Pp)
                    st["P_m"][j] = _sym_pd(Pp)
            else:
                if c_t >= 0.85 and float(conf_t[jp]) >= 0.85 and bone_rel_err < 0.15 and (not gated[jp]):
                    st["bone_n"] += 1
                    alpha_b = max(1.0 / st["bone_n"], 0.02)
                    st["bone_len"] = (1.0 - alpha_b) * bone_len_ref + alpha_b * obs_bone

                if st["occ_streak"] > 0:
                    st["reacq_step"] = 0
                    st["occ_streak"] = 0
                    st["reacq_streak"] = 0
                    st["maha_hist"] = [0.0, 0.0]
                    st["innov_hist"] = [np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)]

                if self.ramp_amp > 0.0 and st["reacq_step"] < self.reacq_len:
                    ramp_mult = 1.0 + self.ramp_amp * float(np.exp(-0.75 * st["reacq_step"]))
                    st["reacq_step"] += 1
                else:
                    ramp_mult = 1.0

                r_eff = r_dyn * ramp_mult
                R_t = r_eff * self.I3
                log_liks = np.zeros(2, dtype=np.float64)
                for j in range(2):
                    Pp_j = P_pred_m[j]
                    innov_j = z_t - x_pred_m[j][:3]
                    S_j = Pp_j[:3, :3] + R_t
                    ll_j, S_inv, _ = _log_mvn_3d_and_inv(innov_j, S_j)
                    log_liks[j] = ll_j
                    K_j = Pp_j[:, :3] @ S_inv
                    st["x_m"][j] = x_pred_m[j] + K_j @ innov_j
                    I_KH = self.I6 - K_j @ self.H_limb
                    st["P_m"][j] = _sym_pd(I_KH @ Pp_j @ I_KH.T + (K_j * r_eff) @ K_j.T)

                log_post = np.log(c_bar) + log_liks
                log_post -= np.max(log_post)
                mu_new = np.exp(log_post)
                mu_new /= np.sum(mu_new)
                mu = np.clip(mu_new, 1e-3, 1.0 - 1e-3)
                mu /= np.sum(mu)
                st["mu"] = mu
                st["state_hist"] = st["state_hist"][1:] + [
                    ([xm.copy() for xm in st["x_m"]], [Pm.copy() for Pm in st["P_m"]], mu.copy())
                ]

            # Moment-matched combination
            m0, m1 = float(st["mu"][0]), float(st["mu"][1])
            x_comb = m0 * st["x_m"][0] + m1 * st["x_m"][1]
            dx0 = st["x_m"][0] - x_comb
            dx1 = st["x_m"][1] - x_comb
            P_comb = _sym_pd(m0 * (st["P_m"][0] + dx0[:, None] * dx0[None, :]) + m1 * (st["P_m"][1] + dx1[:, None] * dx1[None, :]))
            local_means[jc] = x_comb
            local_covs[jc] = P_comb

            u_pos = x_comb[:3]
            u_vel = x_comb[3:]
            rec_pos[jc] = p_pos_t + Rt @ u_pos
            rec_vel[jc] = p_vel_t + Rt @ u_vel + omega_t * (dRt @ u_pos)

        # 5. Strictly causal 5th-percentile floor height & pendulum length update
        if (not gated[J_L_FOOT]) and (not gated[J_R_FOOT]):
            self._push_stance_height(float(min(rec_pos[J_L_FOOT, 1], rec_pos[J_R_FOOT, 1])))
        elif not gated[J_L_FOOT]:
            self._push_stance_height(float(rec_pos[J_L_FOOT, 1]))
        elif not gated[J_R_FOOT]:
            self._push_stance_height(float(rec_pos[J_R_FOOT, 1]))

        fy_t = self._current_floor_y(float(min(rec_pos[J_L_FOOT, 1], rec_pos[J_R_FOOT, 1])))
        com_y_t = float(DE_LEVA_JOINT_WEIGHTS @ rec_pos[:, 1])
        self._com_h_sum += (com_y_t - fy_t)
        lp_t = float(np.clip(self._com_h_sum / self.step_count, 0.70, 1.15))

        return {
            "rec_pos": rec_pos,
            "rec_vel": rec_vel,
            "pelvis_state": x_p_comb,
            "pelvis_cov": P_p_comb,
            "pelvis_y_cov": self.Py.copy(),
            "pelvis_pos": p_pos_t,
            "pelvis_vel": p_vel_t,
            "yaw": psi_t,
            "yaw_rate": omega_t,
            "turn_prob": turn_prob_t,
            "local_means": local_means,
            "local_covs": local_covs,
            "gated": gated,
            "maha_sq": maha_sq,
            "floor_y": fy_t,
            "l_pend": lp_t,
        }


# =====================================================================
# 3. SEQUENCE WRAPPER (Calls TurnIMMOnlineTracker Strictly Frame-by-Frame)
# =====================================================================
def reconstruct_turn_aware_imm(
    joints_obs: np.ndarray,
    conf_matrix: np.ndarray,
    fps: float = 100.0,
    sigma_meas: float = 0.0035,
    conf_thresh: float = 0.35,
    **tracker_kwargs,
) -> dict:
    """
    Runs the 100% strictly causal TurnIMMOnlineTracker frame-by-frame across a 22-joint sequence.
    All ablation flags (use_turn_pelvis, use_tier2, use_maha, use_reacq_ramp, use_bone_arc,
    single_mode_limb, ramp_amp, etc.) can be passed cleanly via tracker_kwargs.
    """
    T = len(joints_obs)
    tracker = TurnIMMOnlineTracker(
        fps=fps,
        sigma_meas=sigma_meas,
        conf_thresh=conf_thresh,
        **tracker_kwargs,
    )

    rec_pos = np.zeros((T, 22, 3), dtype=np.float64)
    rec_vel = np.zeros((T, 22, 3), dtype=np.float64)
    p_state = np.zeros((T, 6), dtype=np.float64)
    p_cov = np.zeros((T, 6, 6), dtype=np.float64)
    p_y_cov = np.zeros((T, 2, 2), dtype=np.float64)
    p_pos = np.zeros((T, 3), dtype=np.float64)
    p_vel = np.zeros((T, 3), dtype=np.float64)
    yaw_out = np.zeros(T, dtype=np.float64)
    yaw_rate_out = np.zeros(T, dtype=np.float64)
    turn_prob = np.zeros(T, dtype=np.float64)
    local_means = np.zeros((T, 22, 6), dtype=np.float64)
    local_covs = np.zeros((T, 22, 6, 6), dtype=np.float64)
    gated_mask = np.zeros((T, 22), dtype=bool)
    maha_scores = np.zeros((T, 22), dtype=np.float64)
    floor_y_causal = np.zeros(T, dtype=np.float64)
    l_pend_causal = np.zeros(T, dtype=np.float64)

    for t in range(T):
        ft = tracker.step(joints_obs[t], conf_matrix[t])
        rec_pos[t] = ft["rec_pos"]
        rec_vel[t] = ft["rec_vel"]
        p_state[t] = ft["pelvis_state"]
        p_cov[t] = ft["pelvis_cov"]
        p_y_cov[t] = ft["pelvis_y_cov"]
        p_pos[t] = ft["pelvis_pos"]
        p_vel[t] = ft["pelvis_vel"]
        yaw_out[t] = ft["yaw"]
        yaw_rate_out[t] = ft["yaw_rate"]
        turn_prob[t] = ft["turn_prob"]
        local_means[t] = ft["local_means"]
        local_covs[t] = ft["local_covs"]
        gated_mask[t] = ft["gated"]
        maha_scores[t] = ft["maha_sq"]
        floor_y_causal[t] = ft["floor_y"]
        l_pend_causal[t] = ft["l_pend"]

    heading_xz = np.stack([np.sin(yaw_out), np.cos(yaw_out)], axis=-1)
    return {
        "rec_pos": rec_pos,
        "rec_vel": rec_vel,
        "pelvis": {
            "state_xz_yaw": p_state,
            "cov_xz_yaw": p_cov,
            "y_cov": p_y_cov,
            "pos_3d": p_pos,
            "vel_3d": p_vel,
            "yaw": yaw_out,
            "yaw_rate": yaw_rate_out,
            "heading_xz": heading_xz,
            "turn_prob": turn_prob,
        },
        "local_means": local_means,
        "local_covs": local_covs,
        "gated_mask": gated_mask,
        "maha_scores": maha_scores,
        "floor_y_causal": floor_y_causal,
        "l_pend_causal": l_pend_causal,
    }


# =====================================================================
# 4. STRICTLY CAUSAL WORLD-FRAME CV-KALMAN BASELINES (Ungated & Gated)
# =====================================================================
def reconstruct_world_cv_kalman_causal(
    joints_obs: np.ndarray,
    conf_matrix: np.ndarray,
    fps: float = 100.0,
    sigma_acc: float = 3.5,
    sigma_meas: float = 0.0035,
    conf_thresh: float = 0.35,
    use_tier2_gate: bool = False,
    coast_tau: float | None = None,
    maha_gate_chi2: float = 13.82,
) -> dict:
    """
    100% strictly causal World-Frame CV-Kalman across all 22 SMPL joints (zero filtfilt,
    zero future peeking). Supports two fair baselines:
      - use_tier2_gate=False, coast_tau=None: Standard Causal World-Frame CV-Kalman
      - use_tier2_gate=True,  coast_tau=0.14: Strong Gated + Damped World-Frame CV-Kalman
        with 3D Mahalanobis innovation gating (chi2=13.82), bone-length & contralateral
        gating, sustained re-acquisition unlock/ramp, and exponential coast damping
        (isolates the contribution of the pelvis-centered rotating frame + Turn-IMM!).
    """
    T = len(joints_obs)
    dt = 1.0 / fps
    q11 = (sigma_acc ** 2) * (dt ** 4) / 4.0
    q12 = (sigma_acc ** 2) * (dt ** 3) / 2.0
    q22 = (sigma_acc ** 2) * (dt ** 2)
    r_base = sigma_meas ** 2
    if use_tier2_gate and coast_tau is None:
        coast_tau = 0.14
    decay = float(np.exp(-dt / coast_tau)) if coast_tau is not None else 1.0
    jump_floor = max(0.045, 1.8 * dt, 3.5 * sigma_meas)
    reacq_unlock_min = max(int(round(0.045 * fps)), 2)
    div_reset_min = max(int(round(0.25 * fps)), 6)
    reacq_len = max(int(0.06 * fps), 3)
    stance_cap = max(int(round(3.0 * fps)), 30)

    parent_map = {jp_c[1]: jp_c[0] for jp_c in (LEFT_CHAIN + RIGHT_CHAIN)}
    leg_order = [J_L_KNEE, J_R_KNEE, J_L_ANKLE, J_R_ANKLE, J_L_FOOT, J_R_FOOT]
    non_leg = [j for j in range(22) if j not in leg_order]

    rec_pos = np.zeros((T, 22, 3), dtype=np.float64)
    rec_vel = np.zeros((T, 22, 3), dtype=np.float64)

    # Non-leg joints (16 joints): vectorized strictly causal 3D world CV Kalman
    pos = joints_obs[0].copy()
    vel = np.zeros((22, 3), dtype=np.float64)
    p11 = np.full((22, 3), r_base, dtype=np.float64)
    p12 = np.zeros((22, 3), dtype=np.float64)
    p22 = np.full((22, 3), 0.25, dtype=np.float64)

    rec_pos[0] = pos
    bone_len = {
        jc: max(float(np.linalg.norm(joints_obs[0, jc] - joints_obs[0, parent_map[jc]])), 0.05)
        for jc in leg_order
    }
    bone_n = {jc: 1 for jc in leg_order}
    occ_streak = {jc: 0 for jc in leg_order}
    reacq_streak = {jc: 0 for jc in leg_order}
    div_streak = {jc: 0 for jc in leg_order}
    reacq_step = {jc: 999 for jc in leg_order}
    prev_reacq_obs = {jc: joints_obs[0, jc].copy() for jc in leg_order}
    prev_div_obs = {jc: joints_obs[0, jc].copy() for jc in leg_order}

    stance_sorted: list[float] = []
    stance_ring: list[float] = []
    fy0 = float(min(pos[J_L_FOOT, 1], pos[J_R_FOOT, 1]))
    bisect.insort(stance_sorted, fy0)
    stance_ring.append(fy0)
    com_h_sum = float(DE_LEVA_JOINT_WEIGHTS @ pos[:, 1]) - fy0
    floor_y_causal = np.zeros(T, dtype=np.float64)
    l_pend_causal = np.zeros(T, dtype=np.float64)
    floor_y_causal[0] = fy0
    l_pend_causal[0] = float(np.clip(com_h_sum, 0.70, 1.15))

    for t in range(1, T):
        # Predict all 22 joints
        pos = pos + dt * vel
        n11 = p11 + 2.0 * dt * p12 + (dt ** 2) * p22 + q11
        n12 = p12 + dt * p22 + q12
        n22 = p22 + q22

        # Always update the 16 non-leg joints
        inn = joints_obs[t, non_leg] - pos[non_leg]
        s = n11[non_leg] + r_base
        k1 = n11[non_leg] / s
        k2 = n12[non_leg] / s
        pos[non_leg] += k1 * inn
        vel[non_leg] += k2 * inn
        p11[non_leg] = (1.0 - k1) * n11[non_leg]
        p12[non_leg] = (1.0 - k1) * n12[non_leg]
        p22[non_leg] = np.maximum(n22[non_leg] - k2 * n12[non_leg], 1e-9)

        # Update or coast the 6 leg joints (parent -> child order)
        gated_foot = {J_L_FOOT: False, J_R_FOOT: False}
        gated_leg = {jc: False for jc in leg_order}
        for jc in leg_order:
            jp = parent_map[jc]
            c_t = float(conf_matrix[t, jc])
            c_clip = min(max(c_t, 0.0), 1.0)
            z_t = joints_obs[t, jc]
            tier1_fail = c_t < conf_thresh
            # Check anatomical bone length against observed parent when available (prevents drifted-parent lockout)
            par_ref = joints_obs[t, jp] if float(conf_matrix[t, jp]) >= conf_thresh else pos[jp]
            obs_b = float(np.linalg.norm(z_t - par_ref))
            berr = abs(obs_b - bone_len[jc]) / max(bone_len[jc], 0.05)

            inn_j = z_t - pos[jc]
            r_dyn = r_base * float(np.exp(4.0 * (1.0 - c_clip))) if use_tier2_gate else r_base

            track_reset = False
            reset_vel = None
            reset_bone = False
            if use_tier2_gate:
                s_gate = n11[jc] + r_dyn
                d_maha_sq = float(np.sum((inn_j * inn_j) / s_gate))
                d_self = float(np.linalg.norm(inn_j))
                j_con = CONTRALATERAL_PAIR[jc]
                cdist_obs = float(np.linalg.norm(z_t - joints_obs[t, j_con]))
                cdist_pred = float(np.linalg.norm(z_t - pos[j_con]))
                tier2_fail = (
                    (berr > 0.22)
                    or (cdist_pred < 0.095 and cdist_pred < d_self)
                    or (cdist_obs < 0.095 and (c_t < 0.85 or occ_streak[jc] > 0 or d_maha_sq > 9.0))
                )
                # Fast re-acquisition unlock on high-confidence anatomically valid frames (~45 ms)
                step_reacq = float(np.linalg.norm(z_t - prev_reacq_obs[jc]))
                if (
                    occ_streak[jc] > 0
                    and (c_t >= 0.85)
                    and (not tier1_fail)
                    and (not tier2_fail)
                    and (cdist_obs > 0.095)
                    and (cdist_pred > 0.095)
                    and (berr < 0.22)
                ):
                    if reacq_streak[jc] == 0 or step_reacq >= (0.08 + 3.0 * sigma_meas):
                        reacq_streak[jc] = 1
                    else:
                        reacq_streak[jc] += 1
                        reset_vel = np.clip((z_t - prev_reacq_obs[jc]) / dt, -2.5, 2.5)
                    prev_reacq_obs[jc] = z_t.copy()
                else:
                    reacq_streak[jc] = 0

                # Standard divergence track-reset timeout: prevents permanent lockout under noisy detectors
                # or frame-0 bone bias when >=0.25 s of steady, non-swapped detections (c >= 0.50) persist.
                step_div = float(np.linalg.norm(z_t - prev_div_obs[jc]))
                if occ_streak[jc] > 0 and (c_t >= max(conf_thresh, 0.50)) and (cdist_obs >= 0.11):
                    if div_streak[jc] == 0 or step_div >= (0.10 + 4.0 * sigma_meas):
                        div_streak[jc] = 1
                    else:
                        div_streak[jc] += 1
                        if reset_vel is None:
                            reset_vel = np.clip((z_t - prev_div_obs[jc]) / dt, -2.5, 2.5)
                    prev_div_obs[jc] = z_t.copy()
                else:
                    div_streak[jc] = 0

                reacq_unlock = (
                    (occ_streak[jc] > 0)
                    and (reacq_streak[jc] >= reacq_unlock_min)
                    and (c_t >= 0.85)
                    and (not tier2_fail)
                )
                div_unlock = (occ_streak[jc] > 0) and (div_streak[jc] >= div_reset_min)

                jump_fail = (d_maha_sq > 30.0) and (d_self > jump_floor)
                if occ_streak[jc] > 0 or c_t < 0.85:
                    maha_fail = (d_maha_sq > maha_gate_chi2) and (not reacq_unlock) and (not div_unlock)
                else:
                    maha_fail = jump_fail
                if div_unlock:
                    is_gated = False
                    track_reset = True
                    reset_bone = True
                else:
                    is_gated = tier1_fail or tier2_fail or maha_fail
                    track_reset = reacq_unlock and (d_maha_sq > maha_gate_chi2)
            else:
                is_gated = tier1_fail

            if is_gated:
                gated_leg[jc] = True
                occ_streak[jc] += 1
                if jc in gated_foot:
                    gated_foot[jc] = True
                vel[jc] *= decay
                p11[jc] = np.minimum(n11[jc], 1.0)
                p12[jc] = np.clip(n12[jc] * decay, -1.0, 1.0)
                p22[jc] = np.minimum(n22[jc] * (decay ** 2), 1.0)
            else:
                if occ_streak[jc] > 0:
                    reacq_step[jc] = 0
                    occ_streak[jc] = 0
                    reacq_streak[jc] = 0
                    div_streak[jc] = 0
                if reset_bone and obs_b >= 0.05:
                    bone_len[jc] = 0.5 * bone_len[jc] + 0.5 * obs_b
                elif c_t >= 0.85 and float(conf_matrix[t, jp]) >= 0.85 and berr < 0.15:
                    bone_n[jc] += 1
                    ab = max(1.0 / bone_n[jc], 0.02)
                    bone_len[jc] = (1.0 - ab) * bone_len[jc] + ab * obs_b
                if track_reset:
                    # Standard Kalman track reset onto valid re-acquired observation
                    pos[jc] = z_t.copy()
                    vel[jc] = reset_vel if reset_vel is not None else (vel[jc] * 0.25)
                    p11[jc] = r_dyn
                    p12[jc] = 0.0
                    p22[jc] = 0.25
                else:
                    if use_tier2_gate and reacq_step[jc] < reacq_len:
                        r_eff = r_dyn * (1.0 + 2.5 * float(np.exp(-0.75 * reacq_step[jc])))
                        reacq_step[jc] += 1
                    else:
                        r_eff = r_dyn
                    s_j = n11[jc] + r_eff
                    k1_j = n11[jc] / s_j
                    k2_j = n12[jc] / s_j
                    pos[jc] += k1_j * inn_j
                    vel[jc] += k2_j * inn_j
                    p11[jc] = (1.0 - k1_j) * n11[jc]
                    p12[jc] = (1.0 - k1_j) * n12[jc]
                    p22[jc] = np.maximum(n22[jc] - k2_j * n12[jc], 1e-9)

        rec_pos[t] = pos
        rec_vel[t] = vel

        # Causal 5th-percentile floor_y & l_pend (matches kinematics.py physical definition)
        if (not gated_foot[J_L_FOOT]) and (not gated_foot[J_R_FOOT]):
            h_f = float(min(pos[J_L_FOOT, 1], pos[J_R_FOOT, 1]))
        elif not gated_foot[J_L_FOOT]:
            h_f = float(pos[J_L_FOOT, 1])
        elif not gated_foot[J_R_FOOT]:
            h_f = float(pos[J_R_FOOT, 1])
        else:
            h_f = None

        if h_f is not None:
            bisect.insort(stance_sorted, h_f)
            stance_ring.append(h_f)
            if len(stance_ring) > stance_cap:
                old = stance_ring.pop(0)
                idx_o = bisect.bisect_left(stance_sorted, old)
                if idx_o < len(stance_sorted):
                    stance_sorted.pop(idx_o)

        n_st = len(stance_sorted)
        fy_t = stance_sorted[int(0.05 * (n_st - 1))] if n_st >= 5 else stance_sorted[0]
        floor_y_causal[t] = fy_t
        com_h_sum += float(DE_LEVA_JOINT_WEIGHTS @ pos[:, 1]) - fy_t
        l_pend_causal[t] = float(np.clip(com_h_sum / (t + 1), 0.70, 1.15))

    return {
        "rec_pos": rec_pos,
        "rec_vel": rec_vel,
        "floor_y_causal": floor_y_causal,
        "l_pend_causal": l_pend_causal,
    }
