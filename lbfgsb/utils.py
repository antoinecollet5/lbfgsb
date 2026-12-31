# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Provide optimization utilities."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np  # real numpy — LbfgsInvHessProduct.matvec always returns numpy
from scipy.optimize import LbfgsInvHessProduct

from lbfgsb.base import projgr
from lbfgsb.types import Array, NDArrayFloat


def _extract_hess_inv_diag_matvec(hess_inv: LbfgsInvHessProduct) -> NDArrayFloat:
    """Extract the diagonal via basis-vector products as a safe fallback."""
    n_params: int = hess_inv.shape[0]
    hess_inv_diag: NDArrayFloat = np.zeros(n_params)
    for i in range(n_params):
        v: NDArrayFloat = np.zeros(n_params)
        v[i] = 1.0
        hess_inv_diag[i] = hess_inv.matvec(v)[i]
    return hess_inv_diag


def _extract_hess_inv_diag_compact(
    sk: NDArrayFloat,
    yk: NDArrayFloat,
    rho: NDArrayFloat,
) -> Optional[NDArrayFloat]:
    """Compute the exact L-BFGS inverse Hessian diagonal in O(n * m^2) time."""
    # Compact representation with H_0 = I:
    #   H_k = (I - Y P)^T (I - Y P) + P^T D P,
    # where R = triu(S^T Y), D = diag(S^T Y), and R P = S^T (= sk).
    # Returns None if stored pairs are degenerate or non-finite so the
    # caller can fall back to basis-vector matvec calls.
    m, n_params = sk.shape
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sy = sk @ yk.T
        yy = yk @ yk.T
        diag_sy = np.diag(sy)
        if (
            not np.isfinite(sy).all()
            or not np.isfinite(yy).all()
            or not np.all(diag_sy > 0.0)
            or not np.allclose(rho * diag_sy, 1.0, rtol=1e-12, atol=0.0)
        ):
            return None

        # Back-substitution along contiguous rows avoids copying sk to F-order.
        P = np.empty((m, n_params), dtype=np.float64)
        for i in range(m - 1, -1, -1):
            row = sk[i] if i == m - 1 else sk[i] - sy[i, i + 1 :] @ P[i + 1 :]
            P[i] = row / diag_sy[i]
        if not np.isfinite(P).all():
            return None

        # Keep P^T D P separate from ||e_j - Y P[:, j]||_2^2 so stiff
        # curvature (||y_k||^2 >> s_k^T y_k) cannot swamp P^T D P.
        scaled_P = P * np.sqrt(diag_sy)[:, None]
        p_d_p = np.sum(scaled_P * scaled_P, axis=0)
        yy_P = yy @ P
        quad = P * yy_P
        cross = 2.0 * (P * yk)
        norm2 = 1.0 + np.sum(quad - cross, axis=0)
        abs_P = np.abs(P)
        mag = (
            1.0
            + np.sum(abs_P * (np.abs(yy) @ abs_P), axis=0)
            + np.sum(np.abs(cross), axis=0)
        )

        # Recompute ||e_j - Y P[:, j]||_2^2 directly on coordinates that
        # suffered cancellation in 1 + p_j^T (Y^T Y) p_j - 2 p_j^T y_j.
        cancelled = np.flatnonzero(norm2 <= 1e-4 * mag)
        for start in range(0, cancelled.size, 64):
            idx = cancelled[start : start + 64]
            R_blk = -(yk.T @ P[:, idx])
            R_blk[idx, np.arange(idx.size)] += 1.0
            norm2[idx] = np.einsum("ij,ij->j", R_blk, R_blk)

        hess_inv_diag: NDArrayFloat = norm2 + p_d_p
        if not np.isfinite(hess_inv_diag).all():
            return None
        return hess_inv_diag


def extract_hess_inv_diag(hess_inv: LbfgsInvHessProduct) -> NDArrayFloat:
    """Extract efficiently the diagonal of the L-BFGS approximate inverse Hessian.

    Uses the compact L-BFGS inverse Hessian representation (Byrd, Nocedal, and
    Schnabel, 1994) to compute the exact diagonal in ``O(n * m^2)`` time and
    ``O(n * m)`` memory without forming the dense ``n x n`` matrix, where ``n``
    is the number of variables and ``m`` is the number of stored correction
    pairs. Falls back to basis-vector ``matvec`` calls if the stored pairs are
    degenerate.

    ``LbfgsInvHessProduct`` is a scipy object whose ``sk`` / ``yk`` correction
    pairs are always plain NumPy arrays (they are stored as numpy inside the
    solver regardless of the active backend).  The result is therefore always
    a ``NDArrayFloat``.

    Parameters
    ----------
    hess_inv : LbfgsInvHessProduct
        Linear operator for the L-BFGS approximate inverse Hessian.

    Returns
    -------
    NDArrayFloat
        Diagonal of the L-BFGS approximated inverse Hessian.
    """
    n_params: int = hess_inv.shape[0]
    if n_params == 0:
        return np.empty(0, dtype=np.float64)
    if type(hess_inv) is not LbfgsInvHessProduct or hess_inv.dtype != np.float64:
        return _extract_hess_inv_diag_matvec(hess_inv)

    m: int = hess_inv.n_corrs
    if m == 0:
        return np.ones(n_params, dtype=np.float64)

    sk = hess_inv.sk
    yk = hess_inv.yk
    rho = np.asarray(hess_inv.rho)
    if (
        not isinstance(sk, np.ndarray)
        or not isinstance(yk, np.ndarray)
        or sk.dtype != np.float64
        or yk.dtype != np.float64
        or sk.shape != (m, n_params)
        or yk.shape != (m, n_params)
        or rho.shape != (m,)
        or not np.isfinite(rho).all()
        or not np.all(rho != 0.0)
    ):
        return _extract_hess_inv_diag_matvec(hess_inv)

    hess_inv_diag = _extract_hess_inv_diag_compact(sk, yk, rho)
    if hess_inv_diag is None:
        return _extract_hess_inv_diag_matvec(hess_inv)
    return hess_inv_diag


def get_grad_projection_inf_norm(
    x: Array, grad: Array, lbounds: Array, ubounds: Any
) -> float:
    """Return the infinity norm of the projected gradient.

    Computes ``‖x − P[x − g]‖∞`` where ``P`` is the projection onto
    ``[lbounds, ubounds]``.  This is the standard convergence criterion
    used by L-BFGS-B.

    Works with any backend (NumPy, CuPy, JAX, PyTorch), inferred from ``x``.

    Parameters
    ----------
    x : Array
        Current parameter vector.
    grad : Array
        Gradient at ``x``.
    lbounds : Array
        Lower bounds (same shape as ``x``).
    ubounds : Array
        Upper bounds (same shape as ``x``).

    Returns
    -------
    float
        ``max |x - clip(x - grad, lbounds, ubounds)|``.
    """
    return projgr(x, grad, lbounds, ubounds)
