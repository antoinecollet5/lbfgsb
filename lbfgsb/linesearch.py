# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

r"""
Moré-Thuente line search for L-BFGS-B.

The vectors are only used in kernels (see :mod:`lbfgsb.backend`), and the scalar engine
(:mod:`lbfgsb.dcsrch`) operates purely on Python floats. The device of the arrays is
synchronized with the host once at the beginning of the search, and once per evaluation
of the objective function.

Functions
^^^^^^^^^

.. autosummary::
   :toctree: _autosummary

    max_allowed_steplength
    line_search
    get_trial_point
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional, Tuple

import numpy as np

from lbfgsb.backend import Backend, get_backend
from lbfgsb.dcsrch import DcsrchState, dcsrch
from lbfgsb.scalar_function import ScalarFunction
from lbfgsb.types import Array, NDArrayFloat


def _start_kernel(
    nx: Backend, x: Array, g: Array, d: Array, lb: Array, ub: Array
) -> Any:
    """Return everything that is needed to start the line search."""
    safe_d = nx.where(d == 0.0, 1.0, d)
    room = nx.where(
        d > 0.0, (ub - x) / safe_d, nx.where(d < 0.0, (lb - x) / safe_d, np.inf)
    )
    is_finite = nx.all(nx.isfinite(x) & nx.isfinite(g) & nx.isfinite(d))
    return nx.pack(
        x,
        is_finite,
        # negative values come from x being slightly out of the bounds
        nx.min(nx.where(room >= 0.0, room, np.inf)),
        nx.dot(g, d),
        nx.dot(d, d),
        nx.max(nx.abs(x)),
        nx.max(nx.abs(d)),
    )


def _trial_kernel(
    nx: Backend, x: Array, steplength: float, d: Array, lb: Array, ub: Array
) -> Any:
    """Return x + steplength * d."""
    return nx.clip(x + steplength * d, lb, ub)


def _slope_kernel(nx: Backend, g: Array, d: Array) -> Any:
    """Return whether the gradient is finite, and the directional derivative."""
    return nx.pack(g, nx.all(nx.isfinite(g)), nx.dot(g, d))


def _start_numpy(
    x: NDArrayFloat,
    g: NDArrayFloat,
    d: NDArrayFloat,
    lb: NDArrayFloat,
    ub: NDArrayFloat,
    need_room: bool = True,
) -> Tuple[bool, float, float, float, float, float]:
    """Return initial line-search quantities on NumPy without extra allocations."""
    x = np.asarray(x, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    max_x = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    max_d = float(np.max(np.abs(d))) if d.size > 0 else 0.0
    is_finite = (
        math.isfinite(max_x) and math.isfinite(max_d) and bool(np.isfinite(g).all())
    )
    if not is_finite:
        return False, np.inf, np.nan, np.nan, max_x, max_d
    if need_room and d.size > 0:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pos = d > 0.0
            neg = d < 0.0
            room_arr = np.where(pos, ub, lb)
            room_arr -= x
            np.divide(room_arr, d, out=room_arr, where=pos | neg)
            room_arr[~(pos | neg) | ~(room_arr >= 0.0)] = np.inf
            room = float(room_arr.min())
    else:
        room = np.inf
    return True, room, float(np.dot(g, d)), float(np.dot(d, d)), max_x, max_d


def get_trial_point(x: Array, steplength: float, d: Array, lb: Array, ub: Array) -> Any:
    """
    Return ``x + steplength * d``, projected onto the bounds.

    As the step length is limited by the distance to the bounds, the projection only
    removes rounding errors, so that the objective function is never evaluated outside
    the feasible domain.
    """
    nx = get_backend(x)
    if nx.is_numpy:
        out = x + steplength * d
        np.clip(out, lb, ub, out=out)
        return out
    return nx.call(_trial_kernel, x, steplength, d, lb, ub)


def max_allowed_steplength(
    x: Array,
    d: Array,
    lb: Array,
    ub: Array,
    max_steplength: float,
    n_iter: int,
) -> float:
    r"""
    Compute the largest admissible nonnegative step length.

    The returned step length ``alpha`` satisfies

    .. math::

        lb \leq x + \alpha d \leq ub

    and

    .. math::

        0 \leq \alpha \leq \mathrm{max\_steplength}.

    Parameters
    ----------
    x : Array
        Starting point.
    d : Array
        Search direction.
    lb : Array
        Lower bounds.
    ub : Array
        Upper bounds.
    max_steplength : float
        Maximum step length allowed by the caller.
    n_iter : int
        Current number of outer iterations. The step is limited to 1 at the first one.

    Returns
    -------
    float
        Maximum admissible step length.
    """
    if n_iter == 0:
        return 1.0
    nx = get_backend(x)
    if nx.is_numpy:
        is_finite, room, _, _, _, _ = _start_numpy(x, d, d, lb, ub, need_room=True)
        return _limit_steplength(is_finite, room, max_steplength, n_iter)
    is_finite, room = nx.unpack(nx.call(_start_kernel, x, d, d, lb, ub), (), ())
    return _limit_steplength(bool(is_finite), room, max_steplength, n_iter)


def _limit_steplength(
    is_finite: bool, room: float, max_steplength: float, n_iter: int
) -> float:
    """Combine the distance to the bounds with the limit given by the user."""
    if n_iter == 0:
        return 1.0
    if not is_finite or not math.isfinite(max_steplength) or max_steplength <= 0.0:
        return 0.0
    return min(max_steplength, room)


def line_search(
    x0: Array,
    f0: float,
    g0: Array,
    d: Array,
    lb: Array,
    ub: Array,
    above_iter: int,
    max_steplength_user: float,
    is_boxed: bool,
    sf: ScalarFunction,
    ftol: float = 1e-3,
    gtol: float = 0.9,
    xtol: float = 1e-1,
    max_iter: int = 30,
    iprint: int = 10,
    logger: Optional[logging.Logger] = None,
    isave: Any = None,
    dsave: Any = None,
) -> Optional[float]:
    r"""Find a step length satisfying the strong Wolfe conditions.

    Parameters
    ----------
    x0 : Array
        Starting point.
    f0 : float
        Objective value at ``x0``.
    g0 : Array
        Gradient at ``x0``.
    d : Array
        Search direction.
    lb, ub : Array
        Bound vectors.
    above_iter : int
        Current outer iteration number.
    max_steplength_user : float
        Caller-imposed step-length ceiling.
    is_boxed : bool
        Whether all variables have finite bounds on both sides.
    sf : ScalarFunction
        Memoized objective/gradient wrapper.
    ftol : float
        Sufficient-decrease (Armijo) parameter c₁.
    gtol : float
        Curvature (Wolfe) parameter c₂.
    xtol : float
        Relative step-interval width tolerance.
    max_iter : int
        Maximum line-search iterations.
    iprint : int
        Verbosity level.
    logger : logging.Logger, optional
        Logger for diagnostic output.
    isave, dsave : Any, optional
        Ignored. They were the workspaces of the Fortran implementation, and are only
        kept for compatibility.

    Returns
    -------
    float or None
        Accepted step length, or ``None`` if the line search fails.
    """
    if max_iter <= 0 or not math.isfinite(f0):
        return None

    nx = get_backend(x0)
    if nx.is_numpy:
        is_finite, room, dphi0, dd, max_x, max_d = _start_numpy(
            x0, g0, d, lb, ub, need_room=above_iter != 0
        )
    else:
        is_finite, room, dphi0, dd, max_x, max_d = nx.unpack(
            nx.call(_start_kernel, x0, g0, d, lb, ub), (), (), (), (), (), ()
        )
    if not is_finite:
        return None

    # --- Max admissible step ---
    max_steplength = _limit_steplength(True, room, max_steplength_user, above_iter)
    if max_steplength <= 0.0:
        return None

    # The search direction must be a descent direction
    if not math.isfinite(dphi0) or dphi0 >= 0.0:
        return None

    if above_iter == 0 and not is_boxed:
        if not math.isfinite(dd) or dd <= 0.0:
            return None
        stp = min(1.0 / math.sqrt(dd), max_steplength)
    else:
        stp = min(1.0, max_steplength)
    if not math.isfinite(stp) or stp <= 0.0:
        return None

    # --- Pure-Python Moré-Thuente engine (no array library inside) ---
    # The first call initializes the state and returns stp unchanged and "FG", then
    # each call receives f and g at stp, and returns a new stp or CONV/WARN
    state = DcsrchState()
    stp, _, _, task = dcsrch(
        stp, f0, dphi0, ftol, gtol, xtol, 0.0, max_steplength, state
    )
    if task != "FG":
        return None

    n_eval = 0
    f_best = f0
    best_stp: Optional[float] = None
    last_stp = stp
    while task == "FG" and n_eval < max_iter:
        if not math.isfinite(max_x + stp * max_d):
            return None
        f_new, g_new = sf.fun_and_grad(get_trial_point(x0, stp, d, lb, ub))
        n_eval += 1
        if not math.isfinite(f_new):
            return None
        if nx.is_numpy:
            is_finite = bool(np.isfinite(g_new).all())
            dphi_new = float(np.dot(g_new, d))
        else:
            is_finite, dphi_new = nx.unpack(nx.call(_slope_kernel, g_new, d), (), ())
        if not is_finite or not math.isfinite(dphi_new):
            return None

        last_stp = stp
        if f_new < f_best:
            f_best = f_new
            best_stp = stp

        stp, _, _, task = dcsrch(
            stp, f_new, dphi_new, ftol, gtol, xtol, 0.0, max_steplength, state
        )
        if task == "ERROR":
            return None

    # The converged step satisfies the curvature condition, which ensures that the
    # correction pair is accepted. Otherwise, return the best step so far.
    steplength = last_stp if task == "CONV" or best_stp is None else best_stp

    if iprint >= 99 and logger is not None:
        norm_step = steplength * math.sqrt(dd)
        logger.info(f"LINE SEARCH {n_eval} times; norm of step = {norm_step}")

    return steplength
