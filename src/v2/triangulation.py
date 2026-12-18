"""
Visibility-Weighted 2-Camera Triangulation (Cross-View Pairing + Normalized Weighted DLT
+ 2 Gauss-Newton Refinements) and Pure-NumPy Isotonic g(c) Calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .kinematics import N_COMMON


def _project_point(P: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, float]:
    """Project 3D point X through 3x4 camera matrix P -> (2D pixel, homogeneous depth w)."""
    Xh = np.array([X[0], X[1], X[2], 1.0], dtype=np.float64)
    q = P @ Xh
    w = float(q[2])
    if abs(w) < 1e-9:
        w = 1e-9 if w >= 0 else -1e-9
    return q[:2] / w, w


def triangulate_point_weighted_dlt_gn(
    P_list: np.ndarray,
    pts_2d: np.ndarray,
    vis_weights: np.ndarray,
    n_gn_iters: int = 2,
) -> Tuple[np.ndarray, float]:
    """
    Triangulate one 3D point from C >= 2 calibrated cameras via:
      1. Row-normalized visibility-weighted DLT (rows multiplied by sqrt(v_i))
      2. 2 Gauss-Newton iterations minimizing sum_i v_i * ||pi(P_i X) - x_i||^2

    Args:
        P_list: (C, 3, 4) projection matrices
        pts_2d: (C, 2) pixel coordinates (u, v)
        vis_weights: (C,) scalar visibility scores in [0, 1] (NOT MediaPipe presence)
    Returns:
        (X_3d (3,), reprojection_rms_px)
    """
    C = P_list.shape[0]
    w_vis = np.maximum(np.asarray(vis_weights, dtype=np.float64), 1e-4)
    A = np.empty((2 * C, 4), dtype=np.float64)
    for i in range(C):
        u, v = float(pts_2d[i, 0]), float(pts_2d[i, 1])
        Pi = P_list[i]
        r0 = u * Pi[2] - Pi[0]
        r1 = v * Pi[2] - Pi[1]
        n0 = float(np.linalg.norm(r0))
        n1 = float(np.linalg.norm(r1))
        sw = float(np.sqrt(w_vis[i]))
        A[2 * i] = (r0 / max(n0, 1e-12)) * sw
        A[2 * i + 1] = (r1 / max(n1, 1e-12)) * sw

    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Xh = Vt[-1]
    if abs(float(Xh[3])) < 1e-12:
        X = Xh[:3].copy()
    else:
        X = Xh[:3] / float(Xh[3])

    # 2 Gauss-Newton refinements on sum_i v_i ||pi(P_i X) - x_i||^2
    for _ in range(n_gn_iters):
        H_gn = np.zeros((3, 3), dtype=np.float64)
        g_gn = np.zeros(3, dtype=np.float64)
        for i in range(C):
            Pi = P_list[i]
            pred, denom = _project_point(Pi, X)
            err = pred - pts_2d[i]  # (2,)
            # d(pi(PX))/dX = (P[:2,:3] - pred[:,None] * P[2:3,:3]) / denom
            J_i = (Pi[:2, :3] - pred[:, None] * Pi[2:3, :3]) / denom  # (2, 3)
            wi = float(w_vis[i])
            H_gn += wi * (J_i.T @ J_i)
            g_gn += wi * (J_i.T @ err)
        H_gn += 1e-9 * np.eye(3)
        try:
            dx = np.linalg.solve(H_gn, -g_gn)
            X = X + dx
        except np.linalg.LinAlgError:
            break

    # Compute visibility-weighted reprojection RMS (diagnostic)
    sq_sum = 0.0
    w_sum = 0.0
    for i in range(C):
        pred, _ = _project_point(P_list[i], X)
        err = pred - pts_2d[i]
        wi = float(w_vis[i])
        sq_sum += wi * float(err[0] * err[0] + err[1] * err[1])
        w_sum += wi
    rms_px = float(np.sqrt(sq_sum / max(w_sum, 1e-12)))
    return X, rms_px


def triangulate_common14_two_view(
    P1: np.ndarray,
    P2: np.ndarray,
    pts1_14: np.ndarray,
    vis1_14: np.ndarray,
    pts2_14: np.ndarray,
    vis2_14: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Triangulate all 7 symmetric L/R pairs (14 canonical landmarks) from 2 calibrated views:
      1. Fix cross-view label mismatches per L/R pair by comparing (L1-L2, R1-R2) vs (L1-R2, R1-L2)
         and choosing lower total visibility-weighted reprojection error.
      2. Compute scalar confidence c_j = min(v_{1,j}, v_{2,j}).

    Returns (X_14 (14, 3), conf_14 (14,), reproj_rms_14 (14,)).
    """
    P_pair = np.stack([np.asarray(P1, dtype=np.float64), np.asarray(P2, dtype=np.float64)], axis=0)
    X_out = np.empty((N_COMMON, 3), dtype=np.float64)
    c_out = np.empty(N_COMMON, dtype=np.float64)
    rms_out = np.empty(N_COMMON, dtype=np.float64)

    for pair_idx in range(0, N_COMMON, 2):
        iL, iR = pair_idx, pair_idx + 1
        # Straight pairing: (L1, L2) and (R1, R2)
        p_LL = np.stack([pts1_14[iL], pts2_14[iL]], axis=0)
        v_LL = np.array([vis1_14[iL], vis2_14[iL]], dtype=np.float64)
        p_RR = np.stack([pts1_14[iR], pts2_14[iR]], axis=0)
        v_RR = np.array([vis1_14[iR], vis2_14[iR]], dtype=np.float64)
        XL_0, rL_0 = triangulate_point_weighted_dlt_gn(P_pair, p_LL, v_LL)
        XR_0, rR_0 = triangulate_point_weighted_dlt_gn(P_pair, p_RR, v_RR)
        cost_straight = (rL_0 ** 2) * float(np.sum(v_LL)) + (rR_0 ** 2) * float(np.sum(v_RR))

        # Crossed pairing: (L1, R2) and (R1, L2)
        p_LR = np.stack([pts1_14[iL], pts2_14[iR]], axis=0)
        v_LR = np.array([vis1_14[iL], vis2_14[iR]], dtype=np.float64)
        p_RL = np.stack([pts1_14[iR], pts2_14[iL]], axis=0)
        v_RL = np.array([vis1_14[iR], vis2_14[iL]], dtype=np.float64)
        XL_1, rL_1 = triangulate_point_weighted_dlt_gn(P_pair, p_LR, v_LR)
        XR_1, rR_1 = triangulate_point_weighted_dlt_gn(P_pair, p_RL, v_RL)
        cost_cross = (rL_1 ** 2) * float(np.sum(v_LR)) + (rR_1 ** 2) * float(np.sum(v_RL))

        if cost_cross < cost_straight:
            X_out[iL], X_out[iR] = XL_1, XR_1
            rms_out[iL], rms_out[iR] = rL_1, rR_1
            c_out[iL] = float(min(vis1_14[iL], vis2_14[iR]))
            c_out[iR] = float(min(vis1_14[iR], vis2_14[iL]))
        else:
            X_out[iL], X_out[iR] = XL_0, XR_0
            rms_out[iL], rms_out[iR] = rL_0, rR_0
            c_out[iL] = float(min(vis1_14[iL], vis2_14[iL]))
            c_out[iR] = float(min(vis1_14[iR], vis2_14[iR]))

    return X_out, c_out, rms_out


# =============================================================================
# Pure-NumPy Non-Increasing Isotonic g(c) Lookup (Fit Once on dev-A)
# =============================================================================
def _pava_non_increasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact Pool Adjacent Violators Algorithm (PAVA) for non-increasing isotonic regression."""
    blocks = [[float(y[i]), float(w[i]), 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            w_tot = blocks[i][1] + blocks[i + 1][1]
            v_avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w_tot
            cnt = blocks[i][2] + blocks[i + 1][2]
            blocks[i] = [v_avg, w_tot, cnt]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(len(y), dtype=np.float64)
    pos = 0
    for val, _, cnt in blocks:
        out[pos : pos + cnt] = val
        pos += cnt
    return out


@dataclass(frozen=True)
class VisibilityVarianceLookup:
    """Decile-binned non-increasing isotonic g(c) normalized so g(top decile) == 1.0."""

    bin_edges: np.ndarray   # (n_bins + 1,) monotonically increasing edges
    g_values: np.ndarray    # (n_bins,) non-increasing, g_values[-1] == 1.0

    def __call__(self, c: np.ndarray) -> np.ndarray:
        c_arr = np.asarray(c, dtype=np.float64)
        idx = np.searchsorted(self.bin_edges[1:-1], c_arr, side="right")
        idx = np.clip(idx, 0, len(self.g_values) - 1)
        return self.g_values[idx]


def fit_visibility_variance_lookup(
    conf_samples: np.ndarray,
    sq_err_3d: np.ndarray,
    n_bins: int = 10,
) -> VisibilityVarianceLookup:
    """
    Fit non-increasing decile g(c) table on unswapped dev-A frames:
        g(bin) = median(||z_j - g_j||^2 / 3) -> PAVA non-increasing -> normalize g(top) = 1.0.
    """
    c = np.asarray(conf_samples, dtype=np.float64).ravel()
    e2 = np.asarray(sq_err_3d, dtype=np.float64).ravel()
    qs = np.linspace(0.0, 100.0, n_bins + 1)
    edges = np.percentile(c, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf

    raw_g = np.empty(n_bins, dtype=np.float64)
    counts = np.empty(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = (c >= edges[b]) & (c < edges[b + 1]) if b < n_bins - 1 else (c >= edges[b])
        cnt = int(np.sum(mask))
        counts[b] = max(float(cnt), 1.0)
        raw_g[b] = float(np.median(e2[mask]) / 3.0) if cnt > 0 else float(np.median(e2) / 3.0)

    iso_g = _pava_non_increasing(raw_g, counts)
    top_val = max(float(iso_g[-1]), 1e-12)
    g_norm = np.maximum(iso_g / top_val, 1.0)
    return VisibilityVarianceLookup(bin_edges=edges, g_values=g_norm)
