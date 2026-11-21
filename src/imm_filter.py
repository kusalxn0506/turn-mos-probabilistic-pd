# Milestone 1: 2-Mode Turn-Aware Interacting Multiple Model (IMM) Filter
# Global Pelvis Coordinated-Turn EKF-IMM + Pelvis-Local Articulated Limb IMM
# with Three-Tier Mahalanobis/Anatomical Gating & Re-Acquisition Blending.
# Note: For research/informational purposes only; not a medical device.

import numpy as np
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
    compute_pelvis_heading,
    lowpass_butterworth,
)

# Lower-limb kinematic chains (processed parent -> child)
LEFT_CHAIN = [(J_L_HIP, J_L_KNEE), (J_L_KNEE, J_L_ANKLE), (J_L_ANKLE, J_L_FOOT)]
RIGHT_CHAIN = [(J_R_HIP, J_R_KNEE), (J_R_KNEE, J_R_ANKLE), (J_R_ANKLE, J_R_FOOT)]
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
    Matches kinematics.py convention: fwd = [sin(yaw), 0, cos(yaw)], lat = [cos(yaw), 0, -sin(yaw)].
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


def _sym_pd(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Enforce symmetry and strict positive-definiteness on covariance matrices."""
    out = 0.5 * (mat + mat.T)
    out.flat[:: out.shape[0] + 1] += eps
    return out


def _log_mvn_pdf(innov: np.ndarray, cov_s: np.ndarray) -> float:
    """Numerically stable log Gaussian likelihood N(innov; 0, cov_s)."""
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


# =====================================================================
# 2. GLOBAL PELVIS 2-MODE IMM (Mode 1: CV | Mode 2: Coordinated Turn EKF)
# =====================================================================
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


def run_pelvis_turn_imm(
    pelvis_xyz: np.ndarray,
    yaw_obs: np.ndarray,
    fps: float = 100.0,
) -> dict:
    """
    2-Mode IMM for global pelvis trajectory:
      - Mode 1 (Straight / Pause CV): low yaw-rate process noise
      - Mode 2 (Coordinated Turn EKF): rotational velocity coupling + higher yaw-rate agility
    Vertical axis (y, vy) tracked with a parallel 1D DWNA Kalman filter.
    """
    T = len(pelvis_xyz)
    dt = 1.0 / fps

    # Linear Mode 1 transition matrix
    F_cv = np.eye(6, dtype=np.float64)
    F_cv[0, 2] = dt
    F_cv[1, 3] = dt
    F_cv[4, 5] = dt

    # Process noise Q(dt) for Mode 1 (low angular agility) and Mode 2 (high angular agility)
    def _build_pelvis_q(sigma_lin: float, sigma_ang: float) -> np.ndarray:
        q = np.zeros((6, 6), dtype=np.float64)
        q_pos = (sigma_lin ** 2) * np.array([[(dt ** 4) / 4.0, (dt ** 3) / 2.0],
                                             [(dt ** 3) / 2.0, dt ** 2]])
        q_ang = (sigma_ang ** 2) * np.array([[(dt ** 4) / 4.0, (dt ** 3) / 2.0],
                                             [(dt ** 3) / 2.0, dt ** 2]])
        for pos_i, vel_i in [(0, 2), (1, 3)]:
            q[pos_i, pos_i], q[pos_i, vel_i] = q_pos[0, 0], q_pos[0, 1]
            q[vel_i, pos_i], q[vel_i, vel_i] = q_pos[1, 0], q_pos[1, 1]
        q[4, 4], q[4, 5] = q_ang[0, 0], q_ang[0, 1]
        q[5, 4], q[5, 5] = q_ang[1, 0], q_ang[1, 1]
        return q

    Q_modes = [
        _build_pelvis_q(sigma_lin=1.2, sigma_ang=0.25),  # Mode 1: Straight / Freeze
        _build_pelvis_q(sigma_lin=2.2, sigma_ang=4.50),  # Mode 2: Active Pivot / Turn
    ]

    # Observation matrix H observes [x, z, psi]
    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    H[2, 4] = 1.0
    R_obs = np.diag([0.005 ** 2, 0.005 ** 2, 0.015 ** 2])
    Pi = _make_markov_pi(dt, tau_stay_1=1.2, tau_stay_2=0.9)

    # Initialize both modes from t=0,1
    vx0 = (pelvis_xyz[1, 0] - pelvis_xyz[0, 0]) / dt
    vz0 = (pelvis_xyz[1, 2] - pelvis_xyz[0, 2]) / dt
    w0 = (yaw_obs[1] - yaw_obs[0]) / dt
    x0 = np.array([pelvis_xyz[0, 0], pelvis_xyz[0, 2], vx0, vz0, yaw_obs[0], w0], dtype=np.float64)
    P0 = np.diag([0.005 ** 2, 0.005 ** 2, 0.15 ** 2, 0.15 ** 2, 0.02 ** 2, 0.30 ** 2])

    x_m = [x0.copy(), x0.copy()]
    P_m = [P0.copy(), P0.copy()]
    mu = np.array([0.75, 0.25], dtype=np.float64)

    # Parallel 1D vertical (y, vy) Kalman filter
    Fy = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    Qy = (1.5 ** 2) * np.array([[(dt ** 4) / 4.0, (dt ** 3) / 2.0], [(dt ** 3) / 2.0, dt ** 2]])
    Ry = 0.005 ** 2
    xy = np.array([pelvis_xyz[0, 1], (pelvis_xyz[1, 1] - pelvis_xyz[0, 1]) / dt], dtype=np.float64)
    Py = np.diag([Ry, 0.10 ** 2])

    # Output buffers
    state_out = np.zeros((T, 6), dtype=np.float64)
    cov_out = np.zeros((T, 6, 6), dtype=np.float64)
    turn_prob = np.zeros(T, dtype=np.float64)
    pos_3d = np.zeros((T, 3), dtype=np.float64)
    vel_3d = np.zeros((T, 3), dtype=np.float64)
    y_cov_out = np.zeros((T, 2, 2), dtype=np.float64)

    state_out[0] = x0
    cov_out[0] = P0
    turn_prob[0] = mu[1]
    pos_3d[0] = pelvis_xyz[0]
    vel_3d[0] = [vx0, xy[1], vz0]
    y_cov_out[0] = Py

    I6 = np.eye(6, dtype=np.float64)

    for t in range(1, T):
        # 1. IMM Interaction (Mixing)
        c_bar = mu @ Pi  # Prior mode probabilities (2,)
        c_bar = np.maximum(c_bar, 1e-8)
        mu_mix = (mu[:, None] * Pi) / c_bar[None, :]  # mu_mix[i, j] = P(m_{t-1}=i | m_t=j)

        x_mix = []
        P_mix = []
        for j in range(2):
            xj = mu_mix[0, j] * x_m[0] + mu_mix[1, j] * x_m[1]
            Pj = np.zeros((6, 6), dtype=np.float64)
            for i in range(2):
                dx = x_m[i] - xj
                Pj += mu_mix[i, j] * (P_m[i] + np.outer(dx, dx))
            x_mix.append(xj)
            P_mix.append(_sym_pd(Pj))

        # 2. Mode-Conditioned Prediction & Measurement Update
        z_t = np.array([pelvis_xyz[t, 0], pelvis_xyz[t, 2], yaw_obs[t]], dtype=np.float64)
        log_liks = np.zeros(2, dtype=np.float64)
        x_post = []
        P_post = []

        for j in range(2):
            if j == 0:
                x_pred = F_cv @ x_mix[j]
                F_j = F_cv
            else:
                x_pred, F_j = _ct_predict_and_jacobian(x_mix[j], dt)

            P_pred = _sym_pd(F_j @ P_mix[j] @ F_j.T + Q_modes[j])
            innov = z_t - H @ x_pred
            S_j = _sym_pd(H @ P_pred @ H.T + R_obs)
            log_liks[j] = _log_mvn_pdf(innov, S_j)

            K_j = P_pred @ H.T @ np.linalg.inv(S_j)
            x_upd = x_pred + K_j @ innov
            I_KH = I6 - K_j @ H
            P_upd = _sym_pd(I_KH @ P_pred @ I_KH.T + K_j @ R_obs @ K_j.T)
            x_post.append(x_upd)
            P_post.append(P_upd)

        # 3. Mode Probability Update (log-sum-exp for zero underflow)
        log_post = np.log(c_bar) + log_liks
        log_post -= np.max(log_post)
        mu_new = np.exp(log_post)
        mu_new /= np.sum(mu_new)
        mu = np.clip(mu_new, 1e-3, 1.0 - 1e-3)
        mu /= np.sum(mu)

        x_m, P_m = x_post, P_post

        # 4. Moment-Matched Combination (includes spread-of-means uncertainty inflation!)
        x_comb = mu[0] * x_m[0] + mu[1] * x_m[1]
        P_comb = np.zeros((6, 6), dtype=np.float64)
        for i in range(2):
            dx = x_m[i] - x_comb
            P_comb += mu[i] * (P_m[i] + np.outer(dx, dx))
        P_comb = _sym_pd(P_comb)

        # Vertical y update
        xy = Fy @ xy
        Py = Fy @ Py @ Fy.T + Qy
        sy = Py[0, 0] + Ry
        ky = Py[:, 0] / sy
        xy = xy + ky * (pelvis_xyz[t, 1] - xy[0])
        Py = _sym_pd((np.eye(2) - np.outer(ky, np.array([1.0, 0.0]))) @ Py)

        state_out[t] = x_comb
        cov_out[t] = P_comb
        turn_prob[t] = mu[1]
        pos_3d[t] = [x_comb[0], xy[0], x_comb[1]]
        vel_3d[t] = [x_comb[2], xy[1], x_comb[3]]
        y_cov_out[t] = Py

    return {
        "state_xz_yaw": state_out,
        "cov_xz_yaw": cov_out,
        "y_cov": y_cov_out,
        "pos_3d": pos_3d,
        "vel_3d": vel_3d,
        "yaw": state_out[:, 4],
        "yaw_rate": state_out[:, 5],
        "turn_prob": turn_prob,
    }


# =====================================================================
# 3. PELVIS-LOCAL ARTICULATED 2-MODE IMM + THREE-TIER ANTI-SWAP GATE
# =====================================================================
def _damped_vel_transition(dt: float, tau_decay: float) -> np.ndarray:
    """
    6x6 block transition for 3D state [u_x, u_y, u_z, v_x, v_y, v_z]^T
    with exact exponential biomechanical velocity damping (dv/dt = -v / tau).
    """
    beta = 1.0 / max(tau_decay, 1e-3)
    e = float(np.exp(-beta * dt))
    a = (1.0 - e) / beta
    F = np.eye(6, dtype=np.float64)
    for d in range(3):
        F[d, d + 3] = a
        F[d + 3, d + 3] = e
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


def _run_local_joint_imm(
    u_obs: np.ndarray,
    conf: np.ndarray,
    u_parent: np.ndarray,
    u_contra_obs: np.ndarray,
    bone_len_ref: float,
    fps: float,
    sigma_meas: float = 0.008,
    gamma_conf: float = 4.0,
    conf_thresh: float = 0.35,
    maha_gate_chi2: float = 11.34,
    bone_tol_rel: float = 0.22,
    contra_min_dist: float = 0.075,
) -> dict:
    """
    Single-joint 2-Mode IMM in pelvis-local 3D coordinates [u_lat, u_y, u_fwd, v_lat, v_y, v_fwd]:
      - Mode 1 (Stance / Hold): fast damping (tau=0.12s), low agility (sigma_a=1.5 m/s^2)
      - Mode 2 (Active Swing):  moderate damping (tau=0.30s), high agility (sigma_a=5.0 m/s^2)
    Applies Three-Tier Gate (Confidence + Bone-Length/Contralateral + Mahalanobis),
    anatomical arc projection during occlusion, and smooth exponential re-acquisition ramp.
    """
    T = len(u_obs)
    dt = 1.0 / fps

    F_modes = [
        _damped_vel_transition(dt, tau_decay=0.12),
        _damped_vel_transition(dt, tau_decay=0.30),
    ]
    Q_modes = [
        _dwna_q_3d(dt, sigma_acc=1.5),
        _dwna_q_3d(dt, sigma_acc=5.0),
    ]
    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0
    I6 = np.eye(6, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    Pi = _make_markov_pi(dt, tau_stay_1=0.45, tau_stay_2=0.45)

    # Initial state from t=0,1
    v0 = (u_obs[1] - u_obs[0]) / dt
    x0 = np.concatenate([u_obs[0], v0]).astype(np.float64)
    P0 = np.diag([sigma_meas ** 2] * 3 + [0.20 ** 2] * 3)

    x_m = [x0.copy(), x0.copy()]
    P_m = [P0.copy(), P0.copy()]
    mu = np.array([0.5, 0.5], dtype=np.float64)

    mean_out = np.zeros((T, 6), dtype=np.float64)
    cov_out = np.zeros((T, 6, 6), dtype=np.float64)
    gated_out = np.zeros(T, dtype=bool)
    maha_out = np.zeros(T, dtype=np.float64)

    mean_out[0] = x0
    cov_out[0] = P0

    occ_streak = 0
    reacq_step = 999
    reacq_len = max(int(0.12 * fps), 4)
    consistent_valid_streak = 0
    prev_anat_obs = u_obs[0].copy()

    for t in range(1, T):
        # 1. IMM Mixing
        c_bar = np.maximum(mu @ Pi, 1e-8)
        mu_mix = (mu[:, None] * Pi) / c_bar[None, :]

        x_mix = []
        P_mix = []
        for j in range(2):
            xj = mu_mix[0, j] * x_m[0] + mu_mix[1, j] * x_m[1]
            Pj = np.zeros((6, 6), dtype=np.float64)
            for i in range(2):
                dx = x_m[i] - xj
                Pj += mu_mix[i, j] * (P_m[i] + np.outer(dx, dx))
            x_mix.append(xj)
            P_mix.append(_sym_pd(Pj))

        # 2. Mode-Conditioned Prediction
        x_pred_m = []
        P_pred_m = []
        for j in range(2):
            xp = F_modes[j] @ x_mix[j]
            Pp = _sym_pd(F_modes[j] @ P_mix[j] @ F_modes[j].T + Q_modes[j])
            x_pred_m.append(xp)
            P_pred_m.append(Pp)

        # Mixed prediction for gating check
        x_pred_comb = c_bar[0] * x_pred_m[0] + c_bar[1] * x_pred_m[1]
        P_pred_comb = np.zeros((6, 6), dtype=np.float64)
        for j in range(2):
            dx = x_pred_m[j] - x_pred_comb
            P_pred_comb += c_bar[j] * (P_pred_m[j] + np.outer(dx, dx))
        P_pred_comb = _sym_pd(P_pred_comb)

        # 3. Three-Tier Anti-Swap Gate
        z_t = u_obs[t]
        c_t = float(np.clip(conf[t], 0.0, 1.0))

        # Tier 1: Confidence Threshold
        tier1_fail = c_t < conf_thresh

        # Tier 2: Anatomical Bone-Length & Contralateral Exclusion Check
        obs_bone = float(np.linalg.norm(z_t - u_parent[t]))
        bone_rel_err = abs(obs_bone - bone_len_ref) / max(bone_len_ref, 0.05)
        contra_dist = float(np.linalg.norm(z_t - u_contra_obs[t]))
        tier2_fail = (bone_rel_err > bone_tol_rel) or (contra_dist < contra_min_dist and c_t < 0.85)

        # Track consecutive anatomically valid & temporally smooth frames (prevents permanent lock-loss)
        if not tier1_fail and not tier2_fail:
            step_jump = float(np.linalg.norm(z_t - prev_anat_obs))
            if step_jump < 0.08:
                consistent_valid_streak += 1
            else:
                consistent_valid_streak = 1
            prev_anat_obs = z_t.copy()
        else:
            consistent_valid_streak = 0

        # Tier 3: Mahalanobis Innovation Gate
        r_dyn = (sigma_meas ** 2) * float(np.exp(gamma_conf * (1.0 - c_t)))
        S_gate = _sym_pd(P_pred_comb[:3, :3] + r_dyn * I3)
        innov_gate = z_t - x_pred_comb[:3]
        d_maha_sq = float(innov_gate @ np.linalg.solve(S_gate, innov_gate))
        maha_out[t] = d_maha_sq

        # Reject if Tier 1 or Tier 2 fails, OR if Mahalanobis fails without consistent re-acq confirmation
        reacq_unlock = (consistent_valid_streak >= 4) and (not tier1_fail) and (not tier2_fail)
        is_gated = tier1_fail or tier2_fail or ((d_maha_sq > maha_gate_chi2) and not reacq_unlock)

        if is_gated:
            # --- PREDICT-ONLY COASTING + ANATOMICAL ARC PROJECTION ---
            occ_streak += 1
            gated_out[t] = True

            # Let mode probabilities drift gently via Markov prior Pi during occlusion
            mu = np.clip(c_bar, 1e-3, 1.0 - 1e-3)
            mu /= np.sum(mu)

            for j in range(2):
                xp = x_pred_m[j].copy()
                # Softly project local position onto anatomical bone sphere around parent joint
                rel = xp[:3] - u_parent[t]
                dist_p = float(np.linalg.norm(rel))
                if dist_p > 1e-4:
                    u_dir = rel / dist_p
                    # Pull 85% of radial bone-length error back onto exact anatomical radius
                    target_dist = 0.15 * dist_p + 0.85 * bone_len_ref
                    xp[:3] = u_parent[t] + u_dir * target_dist
                    # Damp outward radial velocity component along the rigid bone
                    v_rad = float(np.dot(xp[3:], u_dir))
                    xp[3:] -= 0.75 * v_rad * u_dir

                x_m[j] = xp
                # Keep full predicted covariance P_pred_m[j] (bounded softly to prevent numerical overflow)
                Pp = P_pred_m[j].copy()
                np.clip(Pp, -1.0, 1.0, out=Pp)
                P_m[j] = _sym_pd(Pp)
        else:
            # --- VISIBLE & VALID MEASUREMENT UPDATE ---
            if occ_streak > 0:
                reacq_step = 0
                occ_streak = 0

            # Smooth exponential re-acquisition ramp eliminates post-occlusion velocity cliff!
            if reacq_step < reacq_len:
                ramp_mult = 1.0 + 12.0 * float(np.exp(-0.35 * reacq_step))
                reacq_step += 1
            else:
                ramp_mult = 1.0

            R_t = (r_dyn * ramp_mult) * I3
            log_liks = np.zeros(2, dtype=np.float64)

            for j in range(2):
                innov_j = z_t - H @ x_pred_m[j]
                S_j = _sym_pd(H @ P_pred_m[j] @ H.T + R_t)
                log_liks[j] = _log_mvn_pdf(innov_j, S_j)

                K_j = P_pred_m[j] @ H.T @ np.linalg.inv(S_j)
                x_m[j] = x_pred_m[j] + K_j @ innov_j
                I_KH = I6 - K_j @ H
                P_m[j] = _sym_pd(I_KH @ P_pred_m[j] @ I_KH.T + K_j @ R_t @ K_j.T)

            log_post = np.log(c_bar) + log_liks
            log_post -= np.max(log_post)
            mu_new = np.exp(log_post)
            mu_new /= np.sum(mu_new)
            mu = np.clip(mu_new, 1e-3, 1.0 - 1e-3)
            mu /= np.sum(mu)

        # 4. Moment-Matched Combination
        x_comb = mu[0] * x_m[0] + mu[1] * x_m[1]
        P_comb = np.zeros((6, 6), dtype=np.float64)
        for j in range(2):
            dx = x_m[j] - x_comb
            P_comb += mu[j] * (P_m[j] + np.outer(dx, dx))

        mean_out[t] = x_comb
        cov_out[t] = _sym_pd(P_comb)

    return {
        "local_mean": mean_out,
        "local_cov": cov_out,
        "gated": gated_out,
        "maha_sq": maha_out,
    }


# =====================================================================
# 4. FULL-BODY TURN-AWARE IMM ORCHESTRATOR
# =====================================================================
def reconstruct_turn_aware_imm(
    joints_obs: np.ndarray,
    conf_matrix: np.ndarray,
    fps: float = 100.0,
    sigma_meas: float = 0.008,
    conf_thresh: float = 0.35,
) -> dict:
    """
    Runs the full decoupled 2-Mode Turn-Aware IMM across a 22-joint SMPL sequence:
      1) Global Pelvis 2-Mode IMM (CV vs. Coordinated Turn EKF) -> pelvis pose, velocity, yaw, yaw_rate, turn_prob
      2) Pelvis-Local 2-Mode Articulated IMM on all 6 lower-limb joints (Knee, Ankle, Foot L/R)
         with Three-Tier Anti-Swap Gating, Bone-Length Arc Coasting, and Re-Acquisition Blending
      3) Exact Rigid-Body Transport Theorem reconstruction back to Global 3D positions & velocities,
         plus full local & pelvis posterior covariances for downstream Monte Carlo MoS propagation.
    """
    T = len(joints_obs)
    dt = 1.0 / fps

    # Step 1: Global Pelvis 2-Mode IMM
    yaw_obs, _ = compute_pelvis_heading(joints_obs)
    pelvis_res = run_pelvis_turn_imm(joints_obs[:, J_PELVIS, :], yaw_obs, fps=fps)

    p_pos = pelvis_res["pos_3d"]    # (T, 3)
    p_vel = pelvis_res["vel_3d"]    # (T, 3)
    psi = pelvis_res["yaw"]         # (T,)
    omega = pelvis_res["yaw_rate"]  # (T,)

    # Transform all observed joints into pelvis-local frame
    R_all = np.zeros((T, 3, 3), dtype=np.float64)
    dR_all = np.zeros((T, 3, 3), dtype=np.float64)
    u_obs_all = np.zeros((T, 22, 3), dtype=np.float64)
    for t in range(T):
        Rt = rot_y_from_yaw(psi[t])
        R_all[t] = Rt
        dR_all[t] = drot_y_dyaw(psi[t])
        u_obs_all[t] = (joints_obs[t] - p_pos[t][None, :]) @ Rt  # (R^T @ rel)^T = rel @ R

    # Baseline clean velocities for unoccluded upper-body / hip joints
    rec_pos = joints_obs.copy()
    rec_vel = np.gradient(lowpass_butterworth(joints_obs, fps, 6.0), dt, axis=0)

    # Local state & covariance storage for all 22 joints (used by Milestone 2 Monte Carlo MoS)
    local_means = np.zeros((T, 22, 6), dtype=np.float64)
    local_covs = np.zeros((T, 22, 6, 6), dtype=np.float64)
    local_means[:, :, :3] = u_obs_all
    local_v_all = np.gradient(lowpass_butterworth(u_obs_all, fps, 6.0), dt, axis=0)
    local_means[:, :, 3:] = local_v_all
    for j in range(22):
        local_covs[:, j] = np.diag([sigma_meas ** 2] * 3 + [0.05 ** 2] * 3)

    gated_mask = np.zeros((T, 22), dtype=bool)
    maha_scores = np.zeros((T, 22), dtype=np.float64)

    # Calibrate subject bone lengths from high-confidence frames (clean initialization)
    def _calibrate_bone_len(j_p: int, j_c: int) -> float:
        good = (conf_matrix[:, j_p] >= 0.85) & (conf_matrix[:, j_c] >= 0.85)
        if np.sum(good) < 5:
            good = np.ones(T, dtype=bool)
        dists = np.linalg.norm(joints_obs[good, j_c] - joints_obs[good, j_p], axis=-1)
        return float(np.median(dists))

    # Step 2: Run Pelvis-Local Articulated IMM along both leg chains (parent -> child)
    for chain in (LEFT_CHAIN, RIGHT_CHAIN):
        for j_parent, j_child in chain:
            bone_len = _calibrate_bone_len(j_parent, j_child)
            j_contra = CONTRALATERAL_PAIR[j_child]

            # Use filtered parent local trajectory if already filtered, else observed hip
            u_parent_traj = local_means[:, j_parent, :3]
            u_contra_traj = u_obs_all[:, j_contra, :]

            res_j = _run_local_joint_imm(
                u_obs=u_obs_all[:, j_child, :],
                conf=conf_matrix[:, j_child],
                u_parent=u_parent_traj,
                u_contra_obs=u_contra_traj,
                bone_len_ref=bone_len,
                fps=fps,
                sigma_meas=sigma_meas,
                conf_thresh=conf_thresh,
            )

            local_means[:, j_child, :] = res_j["local_mean"]
            local_covs[:, j_child, :, :] = res_j["local_cov"]
            gated_mask[:, j_child] = res_j["gated"]
            maha_scores[:, j_child] = res_j["maha_sq"]

            # Step 3: Exact Global Position & Transport-Theorem Velocity Reconstruction
            u_pos = res_j["local_mean"][:, :3]
            u_vel = res_j["local_mean"][:, 3:]
            # Global pos: p_pelvis + R(psi) @ u
            rec_pos[:, j_child, :] = p_pos + np.einsum("tij,tj->ti", R_all, u_pos)
            # Global vel: v_pelvis + R(psi) @ u_dot + omega * (dR/dpsi @ u)
            rot_vel = omega[:, None] * np.einsum("tij,tj->ti", dR_all, u_pos)
            rec_vel[:, j_child, :] = p_vel + np.einsum("tij,tj->ti", R_all, u_vel) + rot_vel

    return {
        "rec_pos": rec_pos,
        "rec_vel": rec_vel,
        "pelvis": pelvis_res,
        "local_means": local_means,
        "local_covs": local_covs,
        "gated_mask": gated_mask,
        "maha_scores": maha_scores,
    }
