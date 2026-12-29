# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Provide optimization utilities."""

from __future__ import annotations

from typing import Any

import numpy as np  # real numpy — LbfgsInvHessProduct.matvec always returns numpy
from scipy.optimize import LbfgsInvHessProduct

from lbfgsb.base import projgr
from lbfgsb.types import Array, NDArrayFloat


def extract_hess_inv_diag(hess_inv: LbfgsInvHessProduct) -> NDArrayFloat:
    """Extract efficiently the diagonal of the L-BFGS approximate inverse Hessian.

    Relies on the linear operator ``matvec`` operation — no dense matrix is
    formed, so it remains tractable for large-scale problems.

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
    hess_inv_diag: NDArrayFloat = np.zeros(n_params)
    for i in range(n_params):
        v: NDArrayFloat = np.zeros(n_params)
        v[i] = 1.0
        hess_inv_diag[i] = hess_inv.matvec(v)[i]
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
