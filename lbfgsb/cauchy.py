# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

r"""
Implement a function to compute the generalized Cauchy point (GCP) for the L-BFGS-B
algorithm, mainly for internal use.

The target of the GCP procedure is to find a step size t such that
x(t) = x0 - t * g is a local minimum of the quadratic function m(x),
where m(x) is a local approximation to the objective function.

First determine a sequence of break points t0=0, t1, t2, ..., tn.
On each interval [t[i-1], t[i]], x is changing linearly.
After passing a break point, one or more coordinates of x will be fixed at the bounds.
We search the first local minimum of m(x) by examining the intervals [t[i-1], t[i]]
sequentially.

Data-parallel version
^^^^^^^^^^^^^^^^^^^^^

The sequential examination of the breakpoints is not suitable for a GPU. Fei et al.
[2] noticed that the minimizer almost always lies in the first interval, or close to
its end, and replace the GCP by min(t1, t*), with t* the unconstrained minimizer of
the first interval. This only needs one reduction, and is available here with
``method="approx"``.

With ``method="exact"``, the default, the GCP is not approximated. If the minimizer
lies in the first interval, it is returned at the same cost as in [2]. Otherwise, the
breakpoints are sorted and the intervals are examined simultaneously, by blocks. This
is possible because the quantities updated by the sequential algorithm are prefix sums
over the sorted breakpoints. Let :math:`d^{(j)}` be the direction in the interval
:math:`j` starting at :math:`t_j`, :math:`F_j=\|d^{(j)}\|^2`,
:math:`p_j=W^T d^{(j)}` and :math:`c_j=W^T(x(t_j)-x)`, then:

.. math::

    p_{j+1} = p_j + g_j W_j, \quad c_{j+1} = c_j + (t_{j+1} - t_j) p_j, \quad
    F_{j+1} = F_j - g_j^2

    f'_j = -F_j + \theta t_j F_j - p_j^T M c_j, \quad
    f''_j = \theta F_j - p_j^T M p_j

and the GCP is in the first interval for which
:math:`-f'_j / f''_j < t_{j+1} - t_j`.

Functions
^^^^^^^^^

.. autosummary::
   :toctree: _autosummary

    get_cauchy_point

Reference:
[1] R. H. Byrd, P. Lu, and J. Nocedal (1995). A limited memory algorithm for bound
constrained optimization.
[2] Y. Fei, G. Rong, B. Wang and W. Wang (2014). Parallel L-BFGS-B algorithm on GPU.
Computers & Graphics, 40, pp. 1-9.
"""

import logging
from typing import Any, Iterator, Optional, Tuple

import numpy as np
from typing_extensions import Literal

from lbfgsb.backend import Backend, get_backend
from lbfgsb.bfgsmats import LBFGSB_MATRICES, bmv
from lbfgsb.types import Array, NDArrayFloat

CauchyMethod = Literal["exact", "approx"]

# Number of breakpoints examined at once: first block, and growth factor
_FIRST_BLOCK_SIZE = 1024
_BLOCK_GROWTH = 8
# Cache-friendly block parameters for the NumPy CPU fast path
_NUMPY_FIRST_BLOCK_SIZE = 128
_NUMPY_BLOCK_GROWTH = 4
_NUMPY_MAX_BLOCK_SIZE = 2048
_NUMPY_SORT_THRESHOLD = 256


def display_start_point(
    nseg: int,
    f_prime: float,
    f_second: float,
    delta_t: Optional[float],
    delta_t_min: float,
    iprint: int,
    logger: Optional[logging.Logger],
) -> None:
    """
    Display the start point status.

    Parameters
    ----------
    nseg : int
        Number of explored segment.
    f_prime : float
        First derivative.
    f_second : float
        Second derivative.
    delta_t : float
        See Algorithm CP: Computation of the generalized Cauchy point in [1].
    delta_t_min : float
        See Algorithm CP: Computation of the generalized Cauchy point in [1].
    iprint : int, optional
        Controls the frequency of output. ``iprint < 0`` means no output;
        ``iprint = 0``    print only one line at the last iteration;
        ``0 < iprint < 99`` print also f and ``|proj g|`` every iprint iterations;
        ``iprint >= 99``   print details of every iteration except n-vectors;
    logger: Optional[Logger], optional
        :class:`logging.Logger` instance. If None, nothing is displayed, no matter the
        value of `iprint`, by default None.

    """
    if iprint < 100:
        return
    if logger is None:
        return
    logger.info(f"Piece    , {nseg},  --f1, f2 at start point , {f_prime} , {f_second}")
    if delta_t is not None:
        logger.info(f"Distance to the next break point =  {delta_t}")
    logger.info(f"Distance to the stationary point =  {delta_t_min}")


def _start_kernel(
    nx: Backend,
    x: Array,
    grad: Array,
    lb: Array,
    ub: Array,
    Y: Array,
    S: Array,
    theta: float,
) -> Any:
    """Return the breakpoints, the initial direction, and what defines f' and f''."""
    safe_grad = nx.where(grad == 0.0, 1.0, grad)
    t = nx.where(
        grad < 0.0,
        (x - ub) / safe_grad,
        nx.where(grad > 0.0, (x - lb) / safe_grad, np.inf),
    )
    # Variables which are already at their bound do not move
    d = nx.where(t > 0.0, -grad, 0.0)
    t = nx.where(t > 0.0, t, np.inf)
    return (
        t,
        d,
        nx.pack(x, nx.dot(d, d), nx.min(t), nx.tdot(Y, d), theta * nx.tdot(S, d)),
    )


def _point_kernel(
    nx: Backend, x: Array, d: Array, lb: Array, ub: Array, t: Array, t_cp: float
) -> Any:
    """Return P(x - t_cp * grad). Variables past their breakpoint are at the bound."""
    x_cp = nx.where(t <= t_cp, nx.where(d > 0.0, ub, lb), nx.clip(x + t_cp * d, lb, ub))
    return nx.where(d == 0.0, x, x_cp)


def _block_kernel(
    nx: Backend,
    idx: Array,
    t: Array,
    grad: Array,
    Y: Array,
    S: Array,
    theta: float,
    M: Array,
    state: Array,
    f2_min: float,
) -> Any:
    """
    Examine simultaneously the intervals ending at the sorted breakpoints `idx`.

    `state` is made of F, t, p and c at the beginning of the block.
    """
    m2 = M.shape[0]
    t_end = nx.take(t, idx)
    # The block is padded with infinite breakpoints
    is_valid = nx.isfinite(t_end)
    g = nx.where(is_valid, nx.take(grad, idx), 0.0)
    W = nx.concatenate([nx.take(Y, idx), theta * nx.take(S, idx)], axis=1)
    gW = g[:, None] * W

    # Quantities after each breakpoint, and shifted: at the beginning of each interval
    F_next = state[0] - nx.cumsum(g * g)
    F = nx.concatenate([state[0:1], F_next[:-1]])
    p_next = state[2 : 2 + m2] + nx.cumsum(gW, axis=0)
    p = nx.concatenate([state[2 : 2 + m2][None, :], p_next[:-1]])
    t_start = nx.concatenate([state[1:2], t_end[:-1]])
    dt = nx.where(is_valid, t_end - t_start, 0.0)
    c_next = state[2 + m2 :] + nx.cumsum(dt[:, None] * p, axis=0)
    c = nx.concatenate([state[2 + m2 :][None, :], c_next[:-1]])

    pM = nx.dot(p, M)
    f_prime = (theta * t_start - 1.0) * F - nx.sum(pM * c, axis=1)
    f_second = theta * F - nx.sum(pM * p, axis=1)
    f_second = nx.where(f_second > f2_min, f_second, f2_min)
    dt_min = -f_prime / f_second

    is_gcp = is_valid & (dt > 0.0) & (dt_min < dt)
    j = nx.argmax(is_gcp)
    return nx.pack(
        t,
        nx.any(is_gcp),
        nx.take(t_start, j),
        nx.take(dt_min, j),
        nx.take(p, j),
        nx.take(c, j),
        F_next[-1],
        nx.max(nx.where(is_valid, t_end, state[1])),
        nx.all(is_valid),
        p_next[-1],
        c_next[-1],
    )


def _last_kernel(nx: Backend, d: Array, t: Array, Y: Array, S: Array, theta: float):
    """Return F and p for the unbounded interval, after all breakpoints."""
    d = nx.where(nx.isfinite(t), 0.0, d)
    return nx.pack(d, nx.dot(d, d), nx.tdot(Y, d), theta * nx.tdot(S, d))


def _point_numpy(
    x: NDArrayFloat,
    d: NDArrayFloat,
    lb: NDArrayFloat,
    ub: NDArrayFloat,
    t: NDArrayFloat,
    t_cp: float,
) -> NDArrayFloat:
    """Return P(x - t_cp * grad) on NumPy with minimal temporary allocations."""
    x_cp = x + t_cp * d
    np.clip(x_cp, lb, ub, out=x_cp)
    hit = t <= t_cp
    if hit.any():
        x_cp[hit] = np.where(d[hit] > 0.0, ub[hit], lb[hit])
    fixed = d == 0.0
    if fixed.any():
        x_cp[fixed] = x[fixed]
    return x_cp


def _cauchy_separable_numpy(
    x: NDArrayFloat,
    d: NDArrayFloat,
    lb: NDArrayFloat,
    ub: NDArrayFloat,
    t: NDArrayFloat,
    mats: LBFGSB_MATRICES,
    f2_min: float,
) -> Optional[Tuple[NDArrayFloat, NDArrayFloat]]:
    """Compute the exact O(n) GCP when M = 0 and curvature stays above f2_min."""
    t_star = 1.0 / mats.theta
    rem = (d != 0.0) & (t >= t_star)
    F_star = float(np.dot(d[rem], d[rem])) if rem.any() else 0.0
    if mats.theta * F_star <= f2_min:
        return None
    x_cp = _point_numpy(x, d, lb, ub, t, t_star)
    dx = x_cp - x
    m = mats.S.shape[1]
    c_out = np.empty(2 * m, dtype=np.float64)
    c_out[:m] = mats.Y.T @ dx
    c_out[m:] = mats.theta * (mats.S.T @ dx)
    return x_cp, c_out


def _iter_breakpoint_blocks_numpy(
    finite_idx: np.ndarray,
    finite_t: NDArrayFloat,
) -> Iterator[Tuple[np.ndarray, NDArrayFloat]]:
    """Yield sorted index and breakpoint blocks with growing sizes."""
    rem_idx = finite_idx
    rem_t = finite_t
    size = min(_FIRST_BLOCK_SIZE, _NUMPY_FIRST_BLOCK_SIZE)
    growth = min(_BLOCK_GROWTH, _NUMPY_BLOCK_GROWTH)

    while rem_idx.size > 0:
        rem_n = rem_idx.size
        if size >= rem_n // 2 or rem_n <= _NUMPY_SORT_THRESHOLD:
            ord_rem = np.argsort(rem_t)
            sorted_idx = rem_idx[ord_rem]
            sorted_t = rem_t[ord_rem]
            pos = 0
            while pos < rem_n:
                yield sorted_idx[pos : pos + size], sorted_t[pos : pos + size]
                pos += size
                size = min(size * growth, _NUMPY_MAX_BLOCK_SIZE)
            return

        part = np.argpartition(rem_t, size - 1)
        head = part[:size]
        head_t = rem_t[head]
        sub_ord = np.argsort(head_t)
        yield rem_idx[head[sub_ord]], head_t[sub_ord]
        tail = part[size:]
        rem_idx = rem_idx[tail]
        rem_t = rem_t[tail]
        size = min(size * growth, _NUMPY_MAX_BLOCK_SIZE)


def _cauchy_scan_blocks_numpy(
    grad: NDArrayFloat,
    t: NDArrayFloat,
    mats: LBFGSB_MATRICES,
    F: float,
    p: NDArrayFloat,
    c: NDArrayFloat,
    f2_min: float,
    iprint: int,
    logger: Optional[logging.Logger],
) -> Tuple[bool, float, NDArrayFloat]:
    """Scan finite breakpoints in growing sorted blocks for the GCP."""
    m = mats.S.shape[1]
    m2 = 2 * m
    t_cp = 0.0
    finite_idx = np.flatnonzero(np.isfinite(t))
    if finite_idx.size == 0:
        return False, t_cp, c

    M = mats.M if mats.use_factor else np.zeros((m2, m2))
    for blk_idx, blk_t in _iter_breakpoint_blocks_numpy(finite_idx, t[finite_idx]):
        k = blk_idx.size
        g = grad[blk_idx]
        gW = np.empty((k, m2), dtype=np.float64)
        np.multiply(mats.Y[blk_idx], g[:, None], out=gW[:, :m])
        np.multiply(mats.S[blk_idx], (mats.theta * g)[:, None], out=gW[:, m:])

        F_arr = np.empty(k + 1, dtype=np.float64)
        F_arr[0] = F
        np.cumsum(g * g, out=F_arr[1:])
        F_arr[1:] = F - F_arr[1:]
        F_start = F_arr[:-1]

        p_arr = np.empty((k + 1, m2), dtype=np.float64)
        p_arr[0] = p
        np.cumsum(gW, axis=0, out=p_arr[1:])
        p_arr[1:] += p
        p_start = p_arr[:-1]

        t_arr = np.empty(k + 1, dtype=np.float64)
        t_arr[0] = t_cp
        t_arr[1:] = blk_t
        t_start = t_arr[:-1]
        dt = blk_t - t_start

        c_arr = np.empty((k + 1, m2), dtype=np.float64)
        c_arr[0] = c
        np.cumsum(dt[:, None] * p_start, axis=0, out=c_arr[1:])
        c_arr[1:] += c
        c_start = c_arr[:-1]

        pM = p_start @ M
        f_prime = (mats.theta * t_start - 1.0) * F_start - np.sum(pM * c_start, axis=1)
        f_second_blk = mats.theta * F_start - np.sum(pM * p_start, axis=1)
        f_second_blk = np.where(f_second_blk > f2_min, f_second_blk, f2_min)
        dt_min_blk = -f_prime / f_second_blk

        is_gcp = (dt > 0.0) & (dt_min_blk < dt)
        if is_gcp.any():
            j = int(np.argmax(is_gcp))
            dt_min_val = max(float(dt_min_blk[j]), 0.0)
            if iprint >= 99 and logger is not None:
                logger.info("GCP found in this segment")
                logger.info(f"Distance to the stationary point =  {dt_min_val}")
            return (
                True,
                float(t_start[j]) + dt_min_val,
                c_start[j] + dt_min_val * p_start[j],
            )

        F = float(F_arr[-1])
        t_cp = float(blk_t[-1])
        p = p_arr[-1]
        c = c_arr[-1]

    return False, t_cp, c


def _cauchy_unbounded_numpy(
    d: NDArrayFloat,
    t: NDArrayFloat,
    mats: LBFGSB_MATRICES,
    t_cp: float,
    c: NDArrayFloat,
    f2_min: float,
) -> Tuple[float, NDArrayFloat]:
    """Advance along unbounded moving coordinates after all finite breakpoints."""
    unbounded = (~np.isfinite(t)) & (d != 0.0)
    if not unbounded.any():
        return t_cp, c
    d_u = np.where(unbounded, d, 0.0)
    F = float(np.dot(d_u, d_u))
    if F <= 0.0:
        return t_cp, c
    m = mats.S.shape[1]
    m2 = 2 * m
    p = np.empty(m2, dtype=np.float64)
    p[:m] = mats.Y.T @ d_u
    p[m:] = mats.theta * (mats.S.T @ d_u)
    Mp = mats.M @ p if mats.use_factor else np.zeros(m2)
    f_prime = (mats.theta * t_cp - 1.0) * F - float(Mp @ c)
    f_second = max(mats.theta * F - float(Mp @ p), f2_min)
    dt_min = max(-f_prime / f_second, 0.0)
    return t_cp + dt_min, c + dt_min * p


def _get_cauchy_point_numpy(
    x: NDArrayFloat,
    grad: NDArrayFloat,
    lb: NDArrayFloat,
    ub: NDArrayFloat,
    mats: LBFGSB_MATRICES,
    method: CauchyMethod,
    iprint: int = -1,
    logger: Optional[logging.Logger] = None,
) -> Tuple[NDArrayFloat, NDArrayFloat]:
    """Compute the GCP on NumPy CPU, skipping infinite breakpoints and full sorts."""
    x = np.asarray(x, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    m = mats.S.shape[1]
    m2 = 2 * m
    c = np.zeros(m2, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        neg = grad < 0.0
        pos = grad > 0.0
        nonzero = neg | pos
        t = np.where(neg, ub, lb)
        np.subtract(x, t, out=t)
        np.divide(t, grad, out=t, where=nonzero)
        t[~nonzero] = np.inf
        # Variables which are already at their bound do not move
        moving = t > 0.0
        d = np.where(moving, -grad, 0.0)
        t[~moving] = np.inf

        dd = float(np.dot(d, d))
        t_first = float(t.min())
        p = np.empty(m2, dtype=np.float64)
        p[:m] = mats.Y.T @ d
        p[m:] = mats.theta * (mats.S.T @ d)

        f_second: float = mats.theta * dd
        if dd == 0.0 or not np.isfinite(f_second) or not np.isfinite(p).all():
            return x.copy(), c

        # This is a trick of the original FORTRAN code that prevents very low f2
        f2_min = f_second * 1e-30
        if mats.use_factor:
            f_second -= float(p @ bmv(mats.invMfactors, p))
        f_second = max(f_second, f2_min)
        if not np.isfinite(f_second) or f_second <= 0.0:
            return x.copy(), c

        dt_min: float = dd / f_second
        display_start_point(1, -dd, f_second, t_first, dt_min, iprint, logger)
        if dt_min <= t_first or method == "approx":
            t_cp = min(dt_min, t_first)
            return _point_numpy(x, d, lb, ub, t, t_cp), t_cp * p

        # Exact O(n) fast path when M = 0 (B = theta * I): the model is separable
        # across coordinates, so whenever the remaining curvature at t* = 1 / theta
        # stays above f2_min, the minimizer is exactly t*.
        if not mats.use_factor and (iprint < 99 or logger is None):
            sep = _cauchy_separable_numpy(x, d, lb, ub, t, mats, f2_min)
            if sep is not None:
                return sep

        found, t_cp, c = _cauchy_scan_blocks_numpy(
            grad, t, mats, dd, p, c, f2_min, iprint, logger
        )
        if not found:
            t_cp, c = _cauchy_unbounded_numpy(d, t, mats, t_cp, c, f2_min)
        return _point_numpy(x, d, lb, ub, t, t_cp), c


def _get_cauchy_point(
    nx: Backend,
    x: Array,
    grad: Array,
    lb: Array,
    ub: Array,
    mats: LBFGSB_MATRICES,
    method: CauchyMethod,
    iprint: int = -1,
    logger: Optional[logging.Logger] = None,
) -> Tuple[Any, NDArrayFloat]:
    """Compute the GCP with data-parallel operations only."""
    m2 = 2 * mats.S.shape[1]
    # The state c = W'(xcp - x) = 0.
    c = np.zeros(m2)
    t, d, packed = nx.call(_start_kernel, x, grad, lb, ub, mats.Y, mats.S, mats.theta)
    dd, t_first, p = nx.unpack(packed, (), (), (m2,))

    def point(t_cp: float) -> Any:
        return nx.call(_point_kernel, x, d, lb, ub, t, t_cp)

    f_second: float = mats.theta * dd
    # Either all variables are at a bound or the quadratic model is unusable
    if dd == 0.0 or not np.isfinite(f_second) or not np.isfinite(p).all():
        return nx.copy(x), c

    # This is a trick of the original FORTRAN code that prevents very low values of f2
    f2_min = f_second * (1e-30 if nx.eps(x) < 1e-15 else nx.eps(x))
    if mats.use_factor:
        f_second -= float(p @ bmv(mats.invMfactors, p))
    f_second = max(f_second, f2_min)
    if not np.isfinite(f_second) or f_second <= 0.0:
        return nx.copy(x), c

    # dtm in the fortran code
    dt_min: float = dd / f_second
    display_start_point(1, -dd, f_second, t_first, dt_min, iprint, logger)
    if dt_min <= t_first or method == "approx":
        t_cp = min(dt_min, t_first)
        return point(t_cp), t_cp * p

    # The minimizer is not in the first interval
    M = nx.from_numpy(mats.M if mats.use_factor else np.zeros((m2, m2)), x)
    order = nx.argsort(t)
    n: int = x.shape[0]
    F, t_cp = dd, 0.0
    start, size = 0, _FIRST_BLOCK_SIZE
    is_full = 1.0  # whether all the breakpoints of the block are finite
    while start < n and is_full:
        packed = nx.call(
            _block_kernel,
            order[start : start + size],
            t,
            grad,
            mats.Y,
            mats.S,
            mats.theta,
            M,
            nx.from_numpy(np.concatenate([[F, t_cp], p, c]), x),
            f2_min,
        )
        is_found, t_start, dt_min, p_gcp, c_gcp, F, t_end, is_full, p, c_end = (
            nx.unpack(packed, (), (), (), (m2,), (m2,), (), (), (), (m2,), (m2,))
        )
        if is_found:
            dt_min = max(dt_min, 0.0)
            if iprint >= 99 and logger is not None:
                logger.info("GCP found in this segment")
                logger.info(f"Distance to the stationary point =  {dt_min}")
            return point(t_start + dt_min), c_gcp + dt_min * p_gcp
        t_cp, c = t_end, c_end
        start += size
        size *= _BLOCK_GROWTH

    # All breakpoints are passed: only the variables without bound still move
    F, p = nx.unpack(nx.call(_last_kernel, d, t, mats.Y, mats.S, mats.theta), (), (m2,))
    if F > 0.0:
        Mp = mats.M @ p if mats.use_factor else np.zeros(m2)
        f_prime = (mats.theta * t_cp - 1.0) * F - float(Mp @ c)
        f_second = max(mats.theta * F - float(Mp @ p), f2_min)
        dt_min = max(-f_prime / f_second, 0.0)
        t_cp += dt_min
        c = c + dt_min * p
    return point(t_cp), c


def get_cauchy_point(
    x: Array,
    grad: Array,
    lb: Array,
    ub: Array,
    mats: LBFGSB_MATRICES,
    iprint: int,
    logger: Optional[logging.Logger] = None,
    method: CauchyMethod = "exact",
) -> Tuple[Any, NDArrayFloat]:
    r"""
    Computes the generalized Cauchy point (GCP).

    This is the Generalized Cauchy point procedure in section 4 of [1].

    It is defined as the first local minimizer of the quadratic

    .. math::
        \[\langle grad,s\rangle + \frac{1}{2} \langle s,
        (\theta I + WMW^\intercal)s\rangle\]

    along the projected gradient direction .. math::`P_[l,u](x-\theta grad).`

    Parameters
    ----------
    x : Array
        Starting point for the GCP computation.
    grad : Array
        Gradient of fun with respect to x.
    lb : Array
        Lower bound vector.
    ub : Array
        Upper bound vector.
    mats: LBFGSB_MATRICES
        Wrapper for L-BFGS-B matrices.
    iprint : int, optional
        Controls the frequency of output. ``iprint < 0`` means no output;
        ``iprint = 0``    print only one line at the last iteration;
        ``0 < iprint < 99`` print also f and ``|proj g|`` every iprint iterations;
        ``iprint >= 99``   print details of every iteration except n-vectors;
    logger: Optional[Logger], optional
        :class:`logging.Logger` instance. If None, nothing is displayed, no matter the
        value of `iprint`, by default None.
    method : {"exact", "approx"}, optional
        Whether to compute the exact GCP, or the approximation of Fei et al. (2014),
        which stops at the first breakpoint. The default is "exact".
        .. versionadded:: 1.2

    Returns
    -------
    Tuple[Array, NDArrayFloat]
        The array of Cauchy points and c = W^T @ (xcp - x), always on the host.

    References
    ----------
    * R. H. Byrd, P. Lu and J. Nocedal. A Limited Memory Algorithm for Bound
      Constrained Optimization, (1995), SIAM Journal on Scientific and
      Statistical Computing, 16, 5, pp. 1190-1208.
    * C. Zhu, R. H. Byrd and J. Nocedal. L-BFGS-B: Algorithm 778: L-BFGS-B,
      FORTRAN routines for large scale bound constrained optimization (1997),
      ACM Transactions on Mathematical Software, 23, 4, pp. 550 - 560.
    * J.L. Morales and J. Nocedal. L-BFGS-B: Remark on Algorithm 778: L-BFGS-B,
      FORTRAN routines for large scale bound constrained optimization (2011),
      ACM Transactions on Mathematical Software, 38, 1.
    * Y. Fei, G. Rong, B. Wang and W. Wang. Parallel L-BFGS-B algorithm on GPU,
      (2014), Computers & Graphics, 40, pp. 1-9.
    """
    # Note: the variable names follow the FORTRAN original implementation
    nx = get_backend(x)

    if iprint >= 99 and logger is not None:
        logger.info("---------------- CAUCHY entered-------------------")

    if nx.is_numpy:
        x_cp, c = _get_cauchy_point_numpy(
            x, grad, lb, ub, mats, method, iprint=iprint, logger=logger
        )
    else:
        x_cp, c = _get_cauchy_point(nx, x, grad, lb, ub, mats, method, iprint, logger)

    if logger is not None:
        if iprint > 100:
            logger.info(f"Cauchy X =  {x_cp}")
        if iprint >= 99:
            logger.info("---------------- exit CAUCHY----------------------")

    return x_cp, c
