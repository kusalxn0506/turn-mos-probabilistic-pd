# Milestone 2: Vectorized Monte Carlo Soft-BoS Stability Propagation Engine
# Propagates decoupled 2-Mode Turn-IMM pelvis & lower-limb posteriors (M=500 particles)
# through sample-level logistic foot contact and rotating pelvis-frame MoS_ML.
# Note: For academic research/informational purposes only; not a medical device.

import numpy as np
from src.kinematics import (
    DE_LEVA_JOINT_WEIGHTS,
    J_L_KNEE,
    J_R_KNEE,
    J_L_ANKLE,
    J_R_ANKLE,
    J_L_FOOT,
    J_R_FOOT,
)
from src.imm_filter import rot_y_from_yaw, drot_y_dyaw

LEG_JOINTS = [J_L_KNEE, J_R_KNEE, J_L_ANKLE, J_R_ANKLE, J_L_FOOT, J_R_FOOT]
REST_JOINTS = [j for j in range(22) if j not in LEG_JOINTS]


# =====================================================================
# 1. VECTORIZED SAMPLING & FOOT-GEOMETRY PRIMITIVES
# =====================================================================
def _sample_mvn(mean: np.ndarray, cov: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Fast, crash-proof multivariate normal sampling via Cholesky with eigendecomposition fallback."""
    c_sym = 0.5 * (cov + cov.T)
    d = len(mean)
    try:
        L = np.linalg.cholesky(c_sym + 1e-10 * np.eye(d))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(c_sym)
        eigvals = np.maximum(eigvals, 1e-10)
        L = eigvecs * np.sqrt(eigvals)[None, :]
    z = rng.standard_normal((n_samples, d))
    return mean[None, :] + z @ L.T


def _neg_sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-safe 1 / (1 + exp(x)) matching src/kinematics.py contact logic."""
    return 1.0 / (1.0 + np.exp(np.clip(x, -40.0, 40.0)))


def _build_foot_polygons_batch(
    ank_xz: np.ndarray,
    toe_xz: np.ndarray,
    foot_half_width: float = 0.045,
) -> np.ndarray:
    """Vectorized 4-corner anatomical foot rectangles (M, 4, 2) guarded against degenerate overlap."""
    vec = toe_xz - ank_xz
    raw_len = np.linalg.norm(vec, axis=-1, keepdims=True)
    valid = raw_len > 1e-4

    safe_len = np.where(valid, raw_len, 1.0)
    fallback_u = np.array([[0.0, 1.0]], dtype=np.float64)
    u = np.where(valid, vec / safe_len, fallback_u)
    eff_toe = np.where(valid, toe_xz, ank_xz + 0.08 * u)

    perp = np.stack([-u[:, 1], u[:, 0]], axis=-1)
    heel = ank_xz - 0.035 * u
    tip = eff_toe + 0.030 * u
    return np.stack([
        heel - foot_half_width * perp,
        heel + foot_half_width * perp,
        tip + foot_half_width * perp,
        tip - foot_half_width * perp,
    ], axis=1)


# =====================================================================
# 2. MONTE CARLO SOFT-BoS PROPAGATION ENGINE
# =====================================================================
def propagate_mc_mos(
    imm_out: dict,
    floor_y: float,
    l_pend: float,
    n_samples: int = 500,
    sigma_meas: float = 0.0035,
    seed: int = 42,
) -> dict:
    """
    Propagate decoupled 2-Mode Turn-IMM posterior states & covariances into full empirical
    Medio-Lateral Margin of Stability (MoS_ML) distributions via M=500 particles per frame.
    """
    rng = np.random.default_rng(seed)

    rec_pos = imm_out["rec_pos"]
    rec_vel = imm_out["rec_vel"]
    pelvis = imm_out["pelvis"]
    p_state = pelvis["state_xz_yaw"]    # (T, 6): [px, pz, vx, vz, psi, omega]
    p_cov = pelvis["cov_xz_yaw"]        # (T, 6, 6)
    p_y_cov = pelvis["y_cov"]           # (T, 2, 2)
    p_pos_mean = pelvis["pos_3d"]       # (T, 3)
    p_vel_mean = pelvis["vel_3d"]       # (T, 3)
    local_means = imm_out["local_means"]  # (T, 22, 6)
    local_covs = imm_out["local_covs"]    # (T, 22, 6, 6)

    T = len(rec_pos)
    omega0 = float(np.sqrt(9.81 / np.clip(l_pend, 0.70, 1.15)))

    w = DE_LEVA_JOINT_WEIGHTS
    w_rest_vec = w[REST_JOINTS]
    w_rest_sum = float(np.sum(w_rest_vec))
    rest_norm = float(np.sqrt(np.sum(w_rest_vec ** 2)))
    sigma_rest_pos = sigma_meas * rest_norm
    sigma_rest_vel = 0.025 * rest_norm

    # Output buffers
    mos_ml_samples = np.zeros((T, n_samples), dtype=np.float64)
    mos_ml_mean = np.zeros(T, dtype=np.float64)
    mos_ml_median = np.zeros(T, dtype=np.float64)
    mos_ml_std = np.zeros(T, dtype=np.float64)
    q025 = np.zeros(T, dtype=np.float64)
    q05 = np.zeros(T, dtype=np.float64)
    q95 = np.zeros(T, dtype=np.float64)
    q975 = np.zeros(T, dtype=np.float64)
    p_unstable = np.zeros(T, dtype=np.float64)
    decision_uncert = np.zeros(T, dtype=np.float64)

    for t in range(T):
        # 1. Sample Global Pelvis State (horizontal 6D + vertical 2D)
        x_p = _sample_mvn(p_state[t], p_cov[t], n_samples, rng)
        y_mean_t = np.array([p_pos_mean[t, 1], p_vel_mean[t, 1]], dtype=np.float64)
        y_p = _sample_mvn(y_mean_t, p_y_cov[t], n_samples, rng)

        p_pos_m = np.stack([x_p[:, 0], y_p[:, 0], x_p[:, 1]], axis=-1)  # (M, 3)
        p_vel_m = np.stack([x_p[:, 2], y_p[:, 1], x_p[:, 3]], axis=-1)  # (M, 3)
        psi_m = x_p[:, 4]
        omega_m = x_p[:, 5]

        # Batched rotation matrices R_y(psi_m) and derivatives dR_y/dpsi
        c = np.cos(psi_m)
        s = np.sin(psi_m)
        R_m = np.zeros((n_samples, 3, 3), dtype=np.float64)
        R_m[:, 0, 0] = c
        R_m[:, 0, 2] = s
        R_m[:, 1, 1] = 1.0
        R_m[:, 2, 0] = -s
        R_m[:, 2, 2] = c

        dR_m = np.zeros((n_samples, 3, 3), dtype=np.float64)
        dR_m[:, 0, 0] = -s
        dR_m[:, 0, 2] = c
        dR_m[:, 2, 0] = -c
        dR_m[:, 2, 2] = -s

        # 2. Zero-Bias Upper-Body CoM Perturbation (anchored to deterministic Turn-IMM mean)
        R_t = rot_y_from_yaw(float(p_state[t, 4]))
        dR_t = drot_y_dyaw(float(p_state[t, 4]))
        omega_t = float(p_state[t, 5])

        com_rest_pos_det = w_rest_vec @ rec_pos[t, REST_JOINTS]
        com_rest_vel_det = w_rest_vec @ rec_vel[t, REST_JOINTS]
        u_rest = w_rest_vec @ local_means[t, REST_JOINTS, :3]
        u_vel_rest = w_rest_vec @ local_means[t, REST_JOINTS, 3:]

        d_pos_rest = (
            w_rest_sum * (p_pos_m - p_pos_mean[t][None, :])
            + np.einsum("mij,j->mi", R_m - R_t[None, :, :], u_rest)
        )
        d_vel_rest = (
            w_rest_sum * (p_vel_m - p_vel_mean[t][None, :])
            + np.einsum("mij,j->mi", R_m - R_t[None, :, :], u_vel_rest)
            + omega_m[:, None] * np.einsum("mij,j->mi", dR_m, u_rest)
            - omega_t * (dR_t @ u_rest)[None, :]
        )

        com_pos_m = (
            com_rest_pos_det[None, :]
            + d_pos_rest
            + rng.normal(0.0, sigma_rest_pos, (n_samples, 3))
        )
        com_vel_m = (
            com_rest_vel_det[None, :]
            + d_vel_rest
            + rng.normal(0.0, sigma_rest_vel, (n_samples, 3))
        )

        # 3. Sample All 6 Lower-Limb Joints & Transform via Exact Rigid-Body Transport Theorem
        leg_pos = {}
        leg_vel = {}
        for j in LEG_JOINTS:
            u_j = _sample_mvn(local_means[t, j], local_covs[t, j], n_samples, rng)
            u_pos_j = u_j[:, :3]
            u_vel_j = u_j[:, 3:]

            g_pos_j = p_pos_m + np.einsum("mij,mj->mi", R_m, u_pos_j)
            g_vel_j = (
                p_vel_m
                + np.einsum("mij,mj->mi", R_m, u_vel_j)
                + omega_m[:, None] * np.einsum("mij,mj->mi", dR_m, u_pos_j)
            )
            leg_pos[j] = g_pos_j
            leg_vel[j] = g_vel_j

            com_pos_m += w[j] * g_pos_j
            com_vel_m += w[j] * g_vel_j

        # 4. Sample-Level XCoM in Horizontal Plane (x, z)
        xcom_xz_m = com_pos_m[:, [0, 2]] + com_vel_m[:, [0, 2]] / omega0

        # 5. Sample-Level Logistic Foot-Contact Probabilities & Support Mixture Weights
        l_clear_m = leg_pos[J_L_FOOT][:, 1] - floor_y
        r_clear_m = leg_pos[J_R_FOOT][:, 1] - floor_y
        l_spd_m = np.linalg.norm(leg_vel[J_L_ANKLE][:, [0, 2]], axis=-1)
        r_spd_m = np.linalg.norm(leg_vel[J_R_ANKLE][:, [0, 2]], axis=-1)

        p_l_m = np.clip(
            _neg_sigmoid((l_clear_m - 0.035) / 0.012) * _neg_sigmoid((l_spd_m - 0.38) / 0.10),
            1e-3,
            1.0 - 1e-3,
        )
        p_r_m = np.clip(
            _neg_sigmoid((r_clear_m - 0.035) / 0.012) * _neg_sigmoid((r_spd_m - 0.38) / 0.10),
            1e-3,
            1.0 - 1e-3,
        )

        w_lr_m = p_l_m * p_r_m
        w_l_m = p_l_m * (1.0 - p_r_m)
        w_r_m = (1.0 - p_l_m) * p_r_m
        w_sum_m = np.maximum(w_lr_m + w_l_m + w_r_m, 1e-8)
        w_lr_m /= w_sum_m
        w_l_m /= w_sum_m
        w_r_m /= w_sum_m

        # 6. Exact Sample-Level Medio-Lateral MoS in Sampled Pelvis Frame
        poly_l_m = _build_foot_polygons_batch(
            leg_pos[J_L_ANKLE][:, [0, 2]], leg_pos[J_L_FOOT][:, [0, 2]]
        )
        poly_r_m = _build_foot_polygons_batch(
            leg_pos[J_R_ANKLE][:, [0, 2]], leg_pos[J_R_FOOT][:, [0, 2]]
        )

        lat_m = np.stack([c, -s], axis=-1)  # Exact left-pointing lateral unit axis per sample
        x_lat_m = np.sum(xcom_xz_m * lat_m, axis=-1)

        proj_l = np.einsum("mki,mi->mk", poly_l_m, lat_m)
        proj_r = np.einsum("mki,mi->mk", poly_r_m, lat_m)
        proj_lr = np.concatenate([proj_l, proj_r], axis=1)

        ml_l = np.minimum(proj_l.max(axis=1) - x_lat_m, x_lat_m - proj_l.min(axis=1))
        ml_r = np.minimum(proj_r.max(axis=1) - x_lat_m, x_lat_m - proj_r.min(axis=1))
        ml_lr = np.minimum(proj_lr.max(axis=1) - x_lat_m, x_lat_m - proj_lr.min(axis=1))

        mos_m = w_lr_m * ml_lr + w_l_m * ml_l + w_r_m * ml_r
        mos_ml_samples[t] = mos_m

        # Summary statistics & quantiles
        qs = np.quantile(mos_m, [0.025, 0.05, 0.50, 0.95, 0.975])
        q025[t], q05[t], mos_ml_median[t], q95[t], q975[t] = qs
        mos_ml_mean[t] = float(np.mean(mos_m))
        mos_ml_std[t] = float(np.std(mos_m))

        p_u = float(np.mean(mos_m < 0.0))
        p_unstable[t] = p_u
        # Decision ambiguity peaks at 1.0 when distribution straddles MoS_ML = 0 (p_u = 0.5)
        decision_uncert[t] = 1.0 - abs(2.0 * p_u - 1.0)

    return {
        "samples": mos_ml_samples,
        "mean": mos_ml_mean,
        "median": mos_ml_median,
        "std": mos_ml_std,
        "q025": q025,
        "q05": q05,
        "q95": q95,
        "q975": q975,
        "p_unstable": p_unstable,
        "decision_uncert": decision_uncert,
    }


# =====================================================================
# 3. EXACT PROBABILISTIC METRICS (CRPS, AUROC, BRIER, COVERAGE)
# =====================================================================
def compute_empirical_crps(samples: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """
    Exact O(M log M) empirical Continuous Ranked Probability Score (CRPS) per frame.
    samples: (N, M), y_true: (N,) -> returns (N,) in same units as y_true (meters).
    """
    M = samples.shape[1]
    s_sorted = np.sort(samples, axis=1)
    term1 = np.mean(np.abs(s_sorted - y_true[:, None]), axis=1)
    coeff = (2.0 * np.arange(1, M + 1, dtype=np.float64) - M - 1.0) / (M * M)
    term2 = s_sorted @ coeff
    return np.maximum(term1 - term2, 0.0)


def compute_roc_auc(y_binary: np.ndarray, scores: np.ndarray) -> float:
    """Pure-NumPy exact ROC-AUC via average-rank Mann-Whitney U statistic (handles ties)."""
    y = np.asarray(y_binary, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s)
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)

    # Assign average rank to tied score values
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[y]))
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def causal_disturbed_mask(gated_mask: np.ndarray, tail_frames: int = 20) -> np.ndarray:
    """
    100% causal indicator flagging any frame where >=1 lower-limb joint is currently gated
    OR within `tail_frames` of a recent gate event (zero oracle occlusion label leakage).
    """
    any_gated = np.any(gated_mask[:, LEG_JOINTS], axis=1)
    T = len(any_gated)
    disturbed = np.zeros(T, dtype=bool)
    countdown = 0
    for t in range(T):
        if any_gated[t]:
            countdown = tail_frames
            disturbed[t] = True
        elif countdown > 0:
            disturbed[t] = True
            countdown -= 1
    return disturbed
