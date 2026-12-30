# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""
Base functions used by the L-BFGS-B routine.

Functions
^^^^^^^^^

.. autosummary::
   :toctree: _autosummary

    get_bounds
    is_any_inf
    clip2bounds
    count_var_at_bounds
    projgr
    display_start
    display_iter
    display_results

"""

import logging
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds

from lbfgsb.backend import Backend, get_backend, to_host
from lbfgsb.types import Array


def _count_violations_kernel(nx: Backend, x: Array, lb: Array, ub: Array) -> Any:
    """Return the number of values of x lower than lb and greater than ub."""
    return nx.pack(
        x, nx.sum(nx.astype_like(x < lb, x)), nx.sum(nx.astype_like(x > ub, x))
    )


def get_bounds(x0: Array, bounds: Any) -> Tuple[Any, Any]:
    """
    Return the lower and upper bounds arrays.

    Parameters
    ----------
    x0 : Array
        Vector of unknowns to optimize.
    bounds : Any
        Array like with shape (n, 2), n being the number of parameters to optimize, or
        an instance of :class:`scipy.optimize.Bounds`. None or nan means no bound.

    Returns
    -------
    Tuple[Array, Array]
        1-D arrays with lower and upper bounds respectively. They have the type and are
        on the device of `x0`.

    Raises
    ------
    ValueError
        If x0 is an empty vector or if the length of x0 does not match the length
        of the bounds.
    ValueError
        If there are some values in x0 that violate the bounds.

    """
    n: int = x0.shape[0]
    if n == 0:
        raise ValueError("x0 cannot be an empty vector!")
    nx = get_backend(x0)
    if bounds is None:
        inf = nx.zeros_like(x0) + np.inf
        return -inf, inf

    if isinstance(bounds, Bounds):
        _bounds = np.stack(
            [
                np.broadcast_to(np.asarray(b, float), (n,))
                for b in (bounds.lb, bounds.ub)
            ],
            axis=1,
        )
    else:
        # make sure than None are converted to nan
        _bounds = to_host(bounds)
    if np.shape(_bounds) != (n, 2):
        raise ValueError(
            f"Bounds have shape ({np.shape(_bounds)}), while shape "
            f"({n}, 2) is expected!"
        )

    # replace nan by inf. This makes a copy, the input is not modified
    lb = np.where(np.isnan(_bounds[:, 0]), -np.inf, _bounds[:, 0])
    ub = np.where(np.isnan(_bounds[:, 1]), np.inf, _bounds[:, 1])

    # check bounds
    if (lb > ub).any():
        raise ValueError("One of the lower bounds is greater than an upper bound.")

    lb, ub = nx.from_numpy(lb, x0), nx.from_numpy(ub, x0)
    n_lower, n_upper = nx.unpack(nx.call(_count_violations_kernel, x0, lb, ub), (), ())
    if n_lower or n_upper:
        raise ValueError(
            f"There are {int(n_lower)} values violating the lower bounds"
            f" and {int(n_upper)} values violating the upper bounds!"
        )

    # initial vector must lie within the bounds. Otherwise ScalarFunction and
    # approx_derivative will cause problems
    return lb, ub


def is_any_inf(arrs: Sequence[Any]) -> bool:
    """
    Return whether any of the values in the given arrays is inf.

    Parameters
    ----------
    arrs : Sequence[Array]
        Sequence of arrays.

    Returns
    -------
    bool

    """
    return any(bool(get_backend(a).any(abs(a) == np.inf)) for a in arrs)


def clip2bounds(x0: Array, lb: Array, ub: Array) -> Any:
    """
    Impose the bounds to x0.

    Parameters
    ----------
    x0 : Array
        Adjusted variables. May be a 1D vector of size :math:`N_{n}`,
        or a 2D array of shape (:math:`N_{n}`, :math:`N_{e}`)
        with :math:`N_{n}` the number of adjusted variables and
        :math:`N_{e}` the number of columns (members in the ensemble).
    lb : Array
        Lower bounds (1D vector).
    ub : Array
        Upper bounds (1D vector).

    Returns
    -------
    Array
        Bounded adjusted variables, as a new array of floats.
    """
    nx = get_backend(x0)
    x0 = nx.as_float_vector(x0)
    if len(x0.shape) > 1:
        lb, ub = lb[:, None], ub[:, None]
    return nx.clip(x0, lb, ub)


def count_var_at_bounds(x: Array, lb: Array, ub: Array) -> int:
    """
    Count the number of variables exactly at the bounds.

    Parameters
    ----------
    x : Array
        Adjusted variables as a 1D vector of size :math:`N_{n}`.
    lb : Array
        Lower bounds.
    ub : Array
        Upper bounds.

    Returns
    -------
    int
        Number of variables exactly at the bounds.
    """
    return int(get_backend(x).flatnonzero((x >= ub) | (x <= lb)).shape[0])


def display_start(
    epsmch,
    n: int,
    m: int,
    nvar_at_b: int,
    iprint: int,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Display information at solver start.

    Parameters
    ----------
    epsmch : _type_
        Machine precision.
    n : int
        Number of variables.
    m : int
        Number of updates.
    nvar_at_b : int
        Number of variables at bounds.
    iprint : int, optional
        Controls the frequency of output. ``iprint < 0`` means no output;
        ``iprint = 0``    print only one line at the last iteration;
        ``0 < iprint < 99`` print also f and ``|proj g|`` every iprint iterations;
        ``iprint >= 99``   print details of every iteration except n-vectors;
    logger: Optional[Logger], optional
        :class:`logging.Logger` instance. If None, nothing is displayed, no matter the
        value of `iprint`, by default None.

    """
    if iprint < 0 or logger is None:
        return
    logger.info("RUNNING THE L-BFGS-B CODE")
    logger.info("           * * *")
    logger.info(f"Machine precision = {epsmch}")
    logger.info(f"N = \t{n}\tM = \t{m}")
    logger.info(f"At X0, {nvar_at_b} variables are exactly at the bounds")


def _projgr_kernel(nx: Backend, x: Array, grad: Array, lb: Array, ub: Array) -> Any:
    """Return the infinity norm of the projected gradient."""
    return nx.max(nx.abs(nx.clip(x - grad, lb, ub) - x))


def projgr(x: Array, grad: Array, lb: Array, ub: Array) -> float:
    """
    Computes the infinity norm of the projected gradient.

    Parameters
    ----------
    x : Array
        Parameters vector with size n.
    g : Array
        Gradient of the cost function with respect to x.
    lb : Array
        Lower bounds vector with size n.
    ub : Array
        Upper bounds vector with size n.

    Returns
    -------
    float
        Infinity norm of the projected gradient
    """
    nx = get_backend(x)
    if nx.is_numpy:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            x_arr = np.asarray(x, dtype=np.float64)
            grad_arr = np.asarray(grad, dtype=np.float64)
            lb_arr = np.asarray(lb, dtype=np.float64)
            ub_arr = np.asarray(ub, dtype=np.float64)
            if (
                x_arr.ndim > 0
                and x_arr.shape == grad_arr.shape
                and (lb_arr.ndim == 0 or lb_arr.shape == x_arr.shape)
                and (ub_arr.ndim == 0 or ub_arr.shape == x_arr.shape)
            ):
                tmp = np.subtract(x_arr, grad_arr)
                np.clip(tmp, lb_arr, ub_arr, out=tmp)
                tmp -= x_arr
                np.abs(tmp, out=tmp)
                return float(tmp.max())
            return float(
                np.max(np.abs(np.clip(x_arr - grad_arr, lb_arr, ub_arr) - x_arr))
            )
    return float(nx.call(_projgr_kernel, x, grad, lb, ub))


def display_iter(
    niter: int,
    sbgnrm: float,
    f: float,
    iprint: int,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Display the objective function and the projected gradient for the iteration.

    Parameters
    ----------
    niter: int
        Current iteration number (0 to n).
    sbgnrm: float
        Infinity norm of the (-) projected gradient.
    iter: int
        Current iteration.
    iprint : int, optional
        Controls the frequency of output. ``iprint < 0`` means no output;
        ``iprint = 0``    print only one line at the last iteration;
        ``0 < iprint < 99`` print also f and ``|proj g|`` every iprint iterations;
        ``iprint >= 99``   print details of every iteration except n-vectors;
    logger: Optional[Logger], optional
        :class:`logging.Logger` instance. If None, nothing is displayed, no matter the
        value of `iprint`, by default None.

    """
    if iprint >= 1 and logger is not None:
        logger.info(f"At iterate {niter} , f= {f:.3e} , |proj g|= {sbgnrm:.3e}")


def display_results(
    n_iterations: int,
    max_iter,
    x: Array,
    grad: Array,
    lb: Array,
    ub: Array,
    f0: float,
    gtol: float,
    is_final_display: bool,
    iprint: int,
    logger: Optional[logging.Logger] = None,
) -> bool:
    r"""
    Display the optimization results on the fly.

    Parameters
    ----------
    n_iterations : int
        Current number of iterations.
    max_iter : _type_
        Maximum number of iterations allowed.
    x : Array
        Adjusted parameters vectors. Array of real elements of size (n,),
        where ``n`` is the number of independent variables.
    grad : Array
        Gradient of the cost function with respect to `x`.
    lb : Array
        Lower bound vector.
    ub : Array
        Upper bound vector.
    f0 : float
        Last objective function value.
    gtol : float
        Relative tolerance on gradient.
    is_final_display: bool
        Is it the final display, after convergence or stop.
    iprint : int, optional
        Controls the frequency of output. ``iprint < 0`` means no output;
        ``iprint = 0``    print only one line at the last iteration;
        ``0 < iprint < 99`` print also f and ``|proj g|`` every iprint iterations;
        ``iprint >= 99``   print details of every iteration except n-vectors;
    logger: Optional[Logger], optional
        :class:`logging.Logger` instance. If None, nothing is displayed, no matter the
        value of `iprint`, by default None.

    """
    if iprint is None or logger is None:
        return False
    if iprint < 0:
        return False
    if iprint == 0 and not is_final_display:
        return False
    elif iprint == 0:
        pass
    elif iprint < 99 and n_iterations % iprint != 0:
        return False
    nx = get_backend(x)
    logger.info(
        f"Iteration #{n_iterations:d} "
        f"(max: {max_iter:d}): "
        f"||x||={float(nx.max(nx.abs(x))):.3e}, "
        f"f(x)={f0:.3e}, "
        f"||jac(x)||={float(nx.max(nx.abs(grad))):.3e}, "
        f"cdt_arret={projgr(x, grad, lb, ub):.3e} "
        f"(eps={gtol:.3e})"
    )
    return True
