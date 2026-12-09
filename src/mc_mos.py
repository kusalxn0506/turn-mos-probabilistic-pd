# Milestone 2 (v2.0 — Classical Hof Outer-Lateral Monte Carlo Soft-BoS Engine & Streaming Frame API)
# Propagates strictly causal Turn-IMM posteriors (M=500 particles) through sample-level
# logistic foot contact and yaw-invariant Classical Hof (2005/2008) Outer-Lateral MoS_ML.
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

_W_ALL = DE_LEVA_JOINT_WEIGHTS
_W_REST_VEC = _W_ALL[REST_JOINTS]
_W_REST_SUM = float(np.sum(_W_REST_VEC))
_W_REST_SQ = _W_REST_VEC ** 2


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
# 2. SINGLE-FRAME STREAMING MONTE CARLO STEP (100% Causal Online API)
# =====================================================================
def propagate_mc_mos_frame(
    frame_out: dict,
    n_samples: int = 500,
    rng: np.random.Generator | None = None,
    floor_y: float | None = None,
    l_pend: float | None = None,
    mode: str = "outer_lateral",
) -> dict:
    """
    Propagate a single frame output from `TurnIMMOnlineTracker.step()` into M particles of MoS_ML.
    Defaults to strictly causal `frame_out['floor_y']` and `frame_out['l_pend']`.
    """
    if rng is None:
        rng = np.random.default_rng()

    fy = float(frame_out["floor_y"] if floor_y is None else floor_y)
    lp = float(np.clip(frame_out["l_pend"] if l_pend is None else l_pend, 0.70, 1.15))
    omega0 = float(np.sqrt(9.81 / lp))

    rec_pos_t = frame_out["rec_pos"]
    rec_vel_t = frame_out["rec_vel"]
    p_state_t = frame_out["pelvis_state"]
    p_cov_t = frame_out["pelvis_cov"]
    p_y_cov_t = frame_out["pelvis_y_cov"]
    p_pos_mean_t = frame_out["pelvis_pos"]
    p_vel_mean_t = frame_out["pelvis_vel"]
    local_means_t = frame_out["local_means"]
    local_covs_t = frame_out["local_covs"]

    # 1. Sample Global Pelvis State (horizontal 6D + vertical 2D)
    x_p = _sample_mvn(p_state_t, p_cov_t, n_samples, rng)
    y_mean_t = np.array([p_pos_mean_t[1], p_vel_mean_t[1]], dtype=np.float64)
    y_p = _sample_mvn(y_mean_t, p_y_cov_t, n_samples, rng)

    p_pos_m = np.stack([x_p[:, 0], y_p[:, 0], x_p[:, 1]], axis=-1)
    p_vel_m = np.stack([x_p[:, 2], y_p[:, 1], x_p[:, 3]], axis=-1)
    psi_m = x_p[:, 4]
    omega_m = x_p[:, 5]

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

    # 2. Zero-Bias Upper-Body CoM Perturbation using actual causal posterior variances
    R_t = rot_y_from_yaw(float(p_state_t[4]))
    dR_t = drot_y_dyaw(float(p_state_t[4]))
    omega_t = float(p_state_t[5])

    com_rest_pos_det = _W_REST_VEC @ rec_pos_t[REST_JOINTS]
    com_rest_vel_det = _W_REST_VEC @ rec_vel_t[REST_JOINTS]
    u_rest = _W_REST_VEC @ local_means_t[REST_JOINTS, :3]
    u_vel_rest = _W_REST_VEC @ local_means_t[REST_JOINTS, 3:]

    # Exact aggregated diagonal pos & vel std of REST_JOINTS from causal local_covs
    rest_var_pos = np.einsum("j,jd->d", _W_REST_SQ, np.diagonal(local_covs_t[REST_JOINTS, :3, :3], axis1=1, axis2=2))
    rest_var_vel = np.einsum("j,jd->d", _W_REST_SQ, np.diagonal(local_covs_t[REST_JOINTS, 3:, 3:], axis1=1, axis2=2))
    sig_rest_pos = np.sqrt(np.maximum(rest_var_pos, 1e-10))
    sig_rest_vel = np.sqrt(np.maximum(rest_var_vel, 1e-10))

    d_pos_rest = (
        _W_REST_SUM * (p_pos_m - p_pos_mean_t[None, :])
        + np.einsum("mij,j->mi", R_m - R_t[None, :, :], u_rest)
    )
    d_vel_rest = (
        _W_REST_SUM * (p_vel_m - p_vel_mean_t[None, :])
        + np.einsum("mij,j->mi", R_m - R_t[None, :, :], u_vel_rest)
        + omega_m[:, None] * np.einsum("mij,j->mi", dR_m, u_rest)
        - omega_t * (dR_t @ u_rest)[None, :]
    )

    com_pos_m = com_rest_pos_det[None, :] + d_pos_rest + rng.normal(0.0, 1.0, (n_samples, 3)) * sig_rest_pos[None, :]
    com_vel_m = com_rest_vel_det[None, :] + d_vel_rest + rng.normal(0.0, 1.0, (n_samples, 3)) * sig_rest_vel[None, :]

    # 3. Sample All 6 Lower-Limb Joints & Transform via Exact Rigid-Body Transport Theorem
    leg_pos = {}
    leg_vel = {}
    for j in LEG_JOINTS:
        u_j = _sample_mvn(local_means_t[j], local_covs_t[j], n_samples, rng)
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

        com_pos_m += _W_ALL[j] * g_pos_j
        com_vel_m += _W_ALL[j] * g_vel_j

    # 4. Sample-Level XCoM in Horizontal Plane (x, z)
    xcom_xz_m = com_pos_m[:, [0, 2]] + com_vel_m[:, [0, 2]] / omega0

    # 5. Sample-Level Logistic Foot-Contact Probabilities & Support Mixture Weights
    l_clear_m = leg_pos[J_L_FOOT][:, 1] - fy
    r_clear_m = leg_pos[J_R_FOOT][:, 1] - fy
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

    # 6. Sample-Level Hof Medio-Lateral MoS in Sampled Pelvis Frame
    poly_l_m = _build_foot_polygons_batch(leg_pos[J_L_ANKLE][:, [0, 2]], leg_pos[J_L_FOOT][:, [0, 2]])
    poly_r_m = _build_foot_polygons_batch(leg_pos[J_R_ANKLE][:, [0, 2]], leg_pos[J_R_FOOT][:, [0, 2]])

    lat_m = np.stack([c, -s], axis=-1)  # Exact left-pointing lateral unit axis per sample
    x_lat_m = np.sum(xcom_xz_m * lat_m, axis=-1)

    proj_l = np.einsum("mki,mi->mk", poly_l_m, lat_m)
    proj_r = np.einsum("mki,mi->mk", poly_r_m, lat_m)
    l_max = proj_l.max(axis=1)
    l_min = proj_l.min(axis=1)
    r_max = proj_r.max(axis=1)
    r_min = proj_r.min(axis=1)
    lr_max = np.maximum(l_max, r_max)
    lr_min = np.minimum(l_min, r_min)

    ml_lr = np.minimum(lr_max - x_lat_m, x_lat_m - lr_min)
    if mode == "outer_lateral":
        ml_l = l_max - x_lat_m
        ml_r = x_lat_m - r_min
    elif mode == "two_sided":
        ml_l = np.minimum(l_max - x_lat_m, x_lat_m - l_min)
        ml_r = np.minimum(r_max - x_lat_m, x_lat_m - r_min)
    else:
        raise ValueError(f"Unknown MoS_ML mode: {mode}")

    mos_m = w_lr_m * ml_lr + w_l_m * ml_l + w_r_m * ml_r
    qs = np.quantile(mos_m, [0.025, 0.05, 0.50, 0.95, 0.975])
    p_u = float(np.mean(mos_m < 0.0))

    return {
        "samples": mos_m,
        "mean": float(np.mean(mos_m)),
        "median": float(qs[2]),
        "std": float(np.std(mos_m)),
        "q025": float(qs[0]),
        "q05": float(qs[1]),
        "q95": float(qs[3]),
        "q975": float(qs[4]),
        "p_unstable": p_u,
        "decision_uncert": 1.0 - abs(2.0 * p_u - 1.0),
    }


# =====================================================================
# 3. SEQUENCE MONTE CARLO ENGINE
# =====================================================================
def propagate_mc_mos(
    imm_out: dict,
    floor_y: float | np.ndarray | None = None,
    l_pend: float | np.ndarray | None = None,
    n_samples: int = 500,
    sigma_meas: float = 0.0035,
    seed: int = 42,
    mode: str = "outer_lateral",
) -> dict:
    """
    Propagate decoupled 2-Mode Turn-IMM posterior states & covariances into full empirical
    Medio-Lateral Margin of Stability (MoS_ML) distributions via M particles per frame.
    Defaults to strictly causal `imm_out["floor_y_causal"]` and `imm_out["l_pend_causal"]`.
    """
    rng = np.random.default_rng(seed)

    rec_pos = imm_out["rec_pos"]
    rec_vel = imm_out["rec_vel"]
    pelvis = imm_out["pelvis"]
    p_state = pelvis["state_xz_yaw"]
    p_cov = pelvis["cov_xz_yaw"]
    p_y_cov = pelvis["y_cov"]
    p_pos_mean = pelvis["pos_3d"]
    p_vel_mean = pelvis["vel_3d"]
    local_means = imm_out["local_means"]
    local_covs = imm_out["local_covs"]

    T = len(rec_pos)
    fy_arr = imm_out["floor_y_causal"] if floor_y is None else floor_y
    lp_arr = imm_out["l_pend_causal"] if l_pend is None else l_pend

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
        fy_t = float(fy_arr[t]) if np.ndim(fy_arr) == 1 else float(fy_arr)
        lp_t = float(lp_arr[t]) if np.ndim(lp_arr) == 1 else float(lp_arr)
        fr_out = {
            "rec_pos": rec_pos[t],
            "rec_vel": rec_vel[t],
            "pelvis_state": p_state[t],
            "pelvis_cov": p_cov[t],
            "pelvis_y_cov": p_y_cov[t],
            "pelvis_pos": p_pos_mean[t],
            "pelvis_vel": p_vel_mean[t],
            "local_means": local_means[t],
            "local_covs": local_covs[t],
            "floor_y": fy_t,
            "l_pend": lp_t,
        }
        r = propagate_mc_mos_frame(fr_out, n_samples=n_samples, rng=rng, mode=mode)
        mos_ml_samples[t] = r["samples"]
        mos_ml_mean[t] = r["mean"]
        mos_ml_median[t] = r["median"]
        mos_ml_std[t] = r["std"]
        q025[t] = r["q025"]
        q05[t] = r["q05"]
        q95[t] = r["q95"]
        q975[t] = r["q975"]
        p_unstable[t] = r["p_unstable"]
        decision_uncert[t] = r["decision_uncert"]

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
# 4. EXACT PROBABILISTIC METRICS (CRPS, AUROC, CONFORMAL HELPERS)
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


def compute_pr_auc(y_binary: np.ndarray, scores: np.ndarray) -> float:
    """
    Pure-NumPy exact Area Under the Precision-Recall Curve (Average Precision, AP),
    handling tied score thresholds identically to scikit-learn's average_precision_score:
        AP = sum_k (R_k - R_{k-1}) * P_k
    evaluated at every distinct score threshold in descending order.
    """
    y = np.asarray(y_binary, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y))
    if n_pos == 0 or len(y) == 0:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order].astype(np.float64)

    distinct = np.where(np.diff(s_sorted) != 0.0)[0]
    thresh_idx = np.r_[distinct, len(s_sorted) - 1]

    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / float(n_pos)

    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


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
