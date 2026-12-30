# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""
Subspace minimization procedure of the L-BFGS-B algorithm,
mainly for internal use.

The target of subspace minimization is to minimize the quadratic function m(x)
over the free variables, subject to the bound condition.
Free variables stand for coordinates that are not at the boundary in xcp,
the generalized Cauchy point.

In the classical implementation of L-BFGS-B [1], the minimization is done by first
ignoring the box constraints, followed by a line search.

Functions
^^^^^^^^^

.. autosummary::
   :toctree: _autosummary

    get_freev
    form_k
    form_k_from_wm
    form_k_from_za
    factorize_k
    minimize_over_free_variables
    subspace_minimization

Reference:
[1] R. H. Byrd, P. Lu, and J. Nocedal (1995). A limited memory algorithm for bound
constrained optimization.
[2] C. Voglis and I. E. Lagaris (2004). BOXCQP: An algorithm for bound constrained
convex quadratic problems.
"""

import logging
from typing import Any, Optional, Tuple

import numpy as np

from lbfgsb.backend import Backend, get_backend, to_host
from lbfgsb.bfgsmats import (
    LBFGSB_MATRICES,
    bmv,
    cholesky_lower,
    solve_triangular,
)
from lbfgsb.types import Array, NDArrayFloat, NDArrayInt


def get_freev(
    x_cp: Array,
    lb: Array,
    ub: Array,
    iter: int,
    free_vars_old: Optional[NDArrayInt] = None,
    iprint: int = -1,
    logger: Optional[logging.Logger] = None,
) -> Tuple[NDArrayInt, NDArrayInt]:
    """
    Get the indices of the free and of the active variables.

    Parameters
    ----------
    x_cp : Array
        Generalized cauchy point.
    lb : Array
        Lower bounds.
    ub : Array
        Upper bounds.
    iter : int
        Iteration number.
    free_vars_old : NDArrayInt
        Free variables at x_cp at the previous iteration.
    iprint : int, optional
        Controls the frequency of output. ``iprint < 0`` means no output;
        ``iprint = 0``    print only one line at the last iteration;
        ``0 < iprint < 99`` print also f and ``|proj g|`` every iprint iterations;
        ``iprint >= 99``   print details of every iteration except n-vectors;
    logger: Optional[Logger], optional
        :class:`logging.Logger` instance. If None, nothing is displayed, no matter the
        value of `iprint`, by default None.

    Returns
    -------
    Tuple[NDArrayInt, NDArrayInt]
        The indices of the free variables and of the active variables, on the host.
    """
    nx = get_backend(x_cp)
    # Array of free variable and active variable indices (from 0 to n-1)
    is_free = nx.to_numpy((x_cp != ub) & (x_cp != lb))
    free_vars: NDArrayInt = np.flatnonzero(is_free)
    active_vars: NDArrayInt = np.flatnonzero(~is_free)

    # Some display
    # 1) Indicate which variable is leaving the free variables and which is
    # entering the free variables -> Not for the first iteration
    if iprint > 100 and iter > 0 and free_vars_old is not None and logger is not None:
        # Variables leaving the free variables
        leaving_vars = active_vars[np.isin(active_vars, free_vars_old)]
        logger.info(f"Variables leaving the free variables set = {leaving_vars}")
        entering_vars = free_vars[~np.isin(free_vars, free_vars_old)]

        logger.info(f"Variables entering the free variables set = {entering_vars}")
        logger.info(
            f"N variables leaving = {leaving_vars.size} \t,"
            f" N variables entering = {entering_vars.size}"
        )
    # 2) Display the total of free variables at x_cp
    if iprint > 99 and logger is not None:
        logger.info(f"{free_vars.size} variables are free at GCP, iter = {iter + 1}")

    return free_vars, active_vars


def form_k(
    free_vars: NDArrayInt,
    active_vars: NDArrayInt,
    WTZ: NDArrayFloat,
    mats: LBFGSB_MATRICES,
    is_assert_correct: bool = True,
) -> NDArrayFloat:
    r"""
    Form the matrix K, and optionally check it. See :func:`form_k_from_za`.

    Parameters
    ----------
    free_vars : NDArrayInt
        Indices of the free variables.
    active_vars : NDArrayInt
        Indices of the active variables.
    WTZ : NDArrayFloat
        Rows of W for the free variables, transposed. Shape (2m, n_free).
    mats : LBFGSB_MATRICES
        L-BFGS matrices.
    is_assert_correct : bool
        Whether to compare K with :func:`form_k_from_wm`. The default is True.
    """
    # Construct K = M^{-1}(I - 1/theta M WT Z @ ZT @ W))
    K = form_k_from_za(
        free_vars, active_vars, mats.Y, mats.S, mats.D, mats.L, mats.theta
    )
    if is_assert_correct:
        check_k(K, WTZ, mats)
    return K


def check_k(K: NDArrayFloat, WTZ: NDArrayFloat, mats: LBFGSB_MATRICES) -> None:
    """Raise an AssertionError if K differs from its definition."""
    K_wm = form_k_from_wm(WTZ, mats.invMfactors, mats.theta)
    np.testing.assert_allclose(K, K_wm, atol=1e-8)


def form_k_from_za(
    free_vars: NDArrayInt,
    active_vars: NDArrayInt,
    Y: NDArrayFloat,
    S: NDArrayFloat,
    D: NDArrayFloat,
    L: NDArrayFloat,
    theta: float,
) -> NDArrayFloat:
    r"""
    Form the matrix K.

    The matrix K is defined by

    .. math::
        \mathbf{M}^{-1} \mathbf{K} = \left(\mathbf{I} - \dfrac{1}{\theta}
            \mathbf{MW}^{\mathrm{T}}
            \mathbf{ZZ}^{\mathrm{T}}\mathbf{W}\right)  =
            \begin{bmatrix} -\mathbf{D} - \dfrac{1}{\theta} \mathbf{Y}^{\mathrm{T}}
            \mathbf{ZZ}^{\mathrm{T}}\mathbf{Y} & \mathbf{L}_A^{\mathrm{T}}
            - \mathbf{R}_Z^{\mathrm{T}} \\ \mathbf{L}_A - \mathbf{R}_Z & \theta
            \mathbf{S}^{\mathrm{T}}\mathbf{AA}^{\mathrm{T}}\mathbf{S} \end{bmatrix}

    Parameters
    ----------
    free_vars : NDArrayInt
        Indices of the free variables.
    active_vars : NDArrayInt
        Indices of the active variables.
    Y, S : NDArrayFloat
        Correction matrices with shape (n, m).
    D, L : NDArrayFloat
        Diagonal and strictly lower triangular parts of S^T Y.
    theta : float
        L-BFGS float parameter.
    """
    Y_free = Y[free_vars, :]
    S_active = S[active_vars, :]
    return assemble_k(
        Y_free.T @ Y_free,
        S[free_vars, :].T @ Y_free,
        S_active.T @ S_active,
        D,
        L,
        theta,
    )


def assemble_k(
    YTZZTY: NDArrayFloat,
    STZZTY: NDArrayFloat,
    STAATS: NDArrayFloat,
    D: NDArrayFloat,
    L: NDArrayFloat,
    theta: float,
) -> NDArrayFloat:
    """Form the matrix K from the products restricted to free/active variables."""
    m = D.shape[0]
    K = np.empty((2 * m, 2 * m), dtype=np.float64)
    K[:m, :m] = -D - YTZZTY / theta
    K21 = L - STZZTY
    K[:m, m:] = K21.T
    K[m:, :m] = K21
    K[m:, m:] = theta * STAATS
    return K


def form_k_from_wm(
    WTZ: NDArrayFloat,
    invMfactors: Tuple[NDArrayFloat, NDArrayFloat],
    theta: float,
) -> NDArrayFloat:
    r"""
    Form the matrix K.

    The matrix K is defined as

    .. math::

        mathbf{K} = \mathbf{M}^{-1} \left(\mathbf{I} -
        \dfrac{1}{\theta} \mathbf{MW}^{\mathrm{T}}
        \mathbf{ZZ}^{\mathrm{T}}\mathbf{W}\right)

    Parameters
    ----------
    WTZ : NDArrayFloat
        Rows of W for the free variables, transposed. Shape (2m, n_free).
    invMfactors : Tuple[NDArrayFloat, NDArrayFloat]
        LU factorization of the inverse of the middle matrix M.
    theta : float
        L-BFGS float parameter (multiply the identity matrix).

    Returns
    -------
    NDArrayFloat
        Matrix K.
    """
    # Instead we build K directly as M^{-1}(I - 1/theta M WT Z @ ZT @ W))
    K = invMfactors[0] @ invMfactors[1]
    N = -1 / theta * bmv(invMfactors, WTZ @ WTZ.T)
    np.fill_diagonal(N, N.diagonal() + 1)
    return K @ N


def factorize_k(
    K: NDArrayFloat,
    is_assert_correct: bool = True,
) -> NDArrayFloat:
    """
    Return the L with LEL^T factorization of the indefinite matrix K.

    K = [-D -Y'ZZ'Y/theta     L_a'-R_z'  ]
        [L_a -R_z           theta*S'AA'S ]

    where

    E = [-I  0]
        [ 0  I]

    Parameters
    ----------
    K: NDArrayFloat
        Indefinite matrix to factorize.
    is_assert_correct : bool, optional
        Whether to test the correctness of the factorization, by default True

    Returns
    -------
    NDArrayFloat
        LK, the lower triangle of the matrix factorization K = LK @ E @ LK.T
    """
    # The factorization only makes sense if K is at least (2, 2).
    if K.size < 4:
        assert K.size == 1
        return np.sqrt(K)

    # Extract the subblocks of K with K12 = K21.T (K is symmetric)
    m = int(K.shape[0] / 2)
    K11 = -K[:m, :m]
    K12 = -K[:m, m:]
    K22 = K[m:, m:]

    # LK is a lower triangle of the matrix factorization LK @ E @ LK.T
    # Initiate the array
    LK = np.zeros((2 * m, 2 * m), dtype=np.float64)

    # Form L, the lower part of LL' = D+Y' ZZ'Y/theta
    L11 = cholesky_lower(K11)
    # Top-left
    LK[:m, :m] = L11

    # then form L^-1(-L_a'+R_z') in the (1,2) block.
    L12 = solve_triangular(L11, K12, lower=True)
    # Top-right
    LK[m:, :m] = L12.T

    # Form L22 from S'AA'S*theta + (L^-1(-L_a'+R_z'))'L^-1(-L_a'+R_z')
    # Bottom-right
    LK[m:, m:] = cholesky_lower(K22 + L12.T @ L12)

    # Test the factorization
    if is_assert_correct:
        E = np.identity(n=2 * m)
        E[:m, :m] *= -1
        np.testing.assert_allclose(LK @ E @ LK.T, K, atol=1e-8)
    return LK


def _free_kernel(nx: Backend, x_cp: Array, lb: Array, ub: Array) -> Any:
    """Return the mask of free variables, and if there are free/active variables."""
    is_free: Any = (x_cp != ub) & (x_cp != lb)
    return is_free, nx.pack(x_cp, nx.any(is_free), nx.any(~is_free))


def _reduced_gradient_kernel(
    nx: Backend,
    x: Array,
    xc: Array,
    grad: Array,
    is_free: Array,
    Y: Array,
    S: Array,
    theta: float,
    Mc_Y: Array,
    Mc_S: Array,
) -> Any:
    """Return the gradient of the quadratic model at xc, reduced to free variables."""
    r = grad + theta * (xc - x - nx.dot(S, Mc_S)) - nx.dot(Y, Mc_Y)
    r = nx.where(is_free, r, 0.0)
    return r, nx.pack(x, nx.tdot(Y, r), theta * nx.tdot(S, r))


def _masked_gram_kernel(nx: Backend, is_free: Array, Y: Array, S: Array) -> Any:
    """Return Y^T ZZ^T Y, S^T ZZ^T Y and S^T AA^T S."""
    mask = is_free[:, None]
    Y_free = nx.where(mask, Y, 0.0)
    S_active = nx.where(mask, 0.0, S)
    return nx.pack(Y, nx.tdot(Y, Y_free), nx.tdot(S, Y_free), nx.tdot(S, S_active))


def _newton_kernel(
    nx: Backend,
    xc: Array,
    r: Array,
    is_free: Array,
    Y: Array,
    S: Array,
    theta: float,
    v_Y: Array,
    v_S: Array,
    lb: Array,
    ub: Array,
    x: Array,
    grad: Array,
) -> Any:
    """Move xc along the subspace Newton direction, within the bounds."""
    # Careful, there is an error in the original paper (the negative sign is
    # missing) !
    Wv = nx.dot(Y, v_Y) / theta + nx.dot(S, v_S)
    d = -(r + nx.where(is_free, Wv, 0.0)) / theta
    # Projection of the unconstrained minimizer, as in Morales and Nocedal (2011)
    x_proj = nx.clip(xc + d, lb, ub)
    # If it does not give a descent direction for the objective function,
    # we can then backtrack towards the feasible region, if necessary, to obtain
    # alpha a positive scalar between 0 and 1 -> Eq (5.8)
    safe_d = nx.where(d == 0.0, 1.0, d)
    step = nx.where(
        d > 0.0, (ub - xc) / safe_d, nx.where(d < 0.0, (lb - xc) / safe_d, np.inf)
    )
    alpha = nx.min(step)
    alpha = nx.where(alpha < 1.0, alpha, nx.zeros_like(alpha) + 1.0)
    # Eq (5.2). The clip only removes rounding errors.
    x_back = nx.clip(xc + alpha * d, lb, ub)
    return nx.where(nx.dot(x_proj - x, grad) < 0.0, x_proj, x_back)


def _masked_grams(
    nx: Backend, is_free: Array, is_any_active: bool, mats: LBFGSB_MATRICES
) -> Tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat]:
    """Return Y^T ZZ^T Y, S^T ZZ^T Y and S^T AA^T S on the host."""
    m = mats.S.shape[1]
    if not is_any_active:
        # Already known
        return mats.YTY, mats.STY, np.zeros((m, m))
    if nx.is_numpy:
        n = is_free.shape[0]
        n_free = int(np.count_nonzero(is_free))
        if n_free == 0:
            return np.zeros((m, m)), np.zeros((m, m)), mats.STS
        # Compute all three masked products directly without Gram complement
        # subtraction so YTZZTY and STAATS stay PSD and STZZTY cannot cancel.
        # When one partition is small (< 25%), zeroing those rows in a C-order
        # copy avoids gathering the larger partition from Fortran-ordered S/Y.
        if (n - n_free) * 4 < n:
            active_idx = np.flatnonzero(~is_free)
            S_active = mats.S[active_idx]
            Y_free = mats.Y.copy()
            Y_free[active_idx, :] = 0.0
            return Y_free.T @ Y_free, mats.S.T @ Y_free, S_active.T @ S_active

        free_idx = np.flatnonzero(is_free)
        Y_free = mats.Y[free_idx]
        S_free = mats.S[free_idx]
        if n_free * 4 < n:
            S_active = mats.S.copy()
            S_active[free_idx, :] = 0.0
            return Y_free.T @ Y_free, S_free.T @ Y_free, S_active.T @ S_active
        active_idx = np.flatnonzero(~is_free)
        S_active = mats.S[active_idx]
        return Y_free.T @ Y_free, S_free.T @ Y_free, S_active.T @ S_active
    YTZZTY, STZZTY, STAATS = nx.unpack(
        nx.call(_masked_gram_kernel, is_free, mats.Y, mats.S), (m, m), (m, m), (m, m)
    )
    return YTZZTY, STZZTY, STAATS


def minimize_over_free_variables(
    x: Array,
    xc: Array,
    is_free: Array,
    is_any_free: bool,
    is_any_active: bool,
    c: NDArrayFloat,
    grad: Array,
    lb: Array,
    ub: Array,
    mats: LBFGSB_MATRICES,
    is_check_factorizations: bool = False,
) -> Any:
    """
    Compute an approximate solution of the subspace problem.

    The free variables are given as a mask and not as indices. No array with a shape
    depending on the number of free variables is required, except with NumPy.
    See :func:`subspace_minimization`, which has the same parameters.
    """
    # Direct primal method
    # d = (1/theta)r + (1/theta*2) Z'WK^(-1)W'Z r.
    if not is_any_free:
        return xc

    nx = get_backend(x)
    m = mats.S.shape[1]
    if nx.is_numpy:
        x = np.asarray(x, dtype=np.float64)
        xc = np.asarray(xc, dtype=np.float64)
        grad = np.asarray(grad, dtype=np.float64)
        lb = np.asarray(lb, dtype=np.float64)
        ub = np.asarray(ub, dtype=np.float64)
        if mats.use_factor:
            Mc = bmv(mats.invMfactors, c)
            r = xc - x
            r -= mats.S @ Mc[m:]
            r *= mats.theta
            r += grad
            r -= mats.Y @ Mc[:m]
            r[~is_free] = 0.0
            v = np.empty(2 * m, dtype=np.float64)
            v[:m] = mats.Y.T @ r
            v[m:] = mats.theta * (mats.S.T @ r)
            # Factorization of M^{-1}(I - 1/theta M WT Z @ ZT @ W))
            K = assemble_k(
                *_masked_grams(nx, is_free, is_any_active, mats),
                mats.D,
                mats.L,
                mats.theta,
            )
            if is_check_factorizations:
                check_k(K, to_host(mats.W)[is_free].T, mats)
            LK = factorize_k(K, is_assert_correct=is_check_factorizations)
            v = solve_triangular(LK, v, lower=True)
            v[:m] *= -1
            v = solve_triangular(LK.T, v, lower=False)
            Wv = mats.Y @ (v[:m] / mats.theta) + mats.S @ v[m:]
            Wv[~is_free] = 0.0
            Wv += r
            Wv *= -1.0 / mats.theta
            d = Wv
        else:
            r = xc - x
            r *= mats.theta
            r += grad
            r[~is_free] = 0.0
            d = -r / mats.theta

        # Projection of the unconstrained minimizer, as in Morales and Nocedal (2011).
        # On CPU, return early when x_proj is already a descent direction so the
        # backtracking division pass is skipped.
        x_proj = xc + d
        np.clip(x_proj, lb, ub, out=x_proj)
        if float(np.dot(x_proj - x, grad)) < 0.0:
            return x_proj

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pos = d > 0.0
            neg = d < 0.0
            step = np.where(pos, ub, lb)
            step -= xc
            np.divide(step, d, out=step, where=pos | neg)
            step[~(pos | neg)] = np.inf
            alpha = float(step.min())
            alpha = alpha if alpha < 1.0 else 1.0
        x_back = xc + alpha * d
        np.clip(x_back, lb, ub, out=x_back)
        return x_back

    # At iter 0, M is [[0.0]] and so is invMfactors
    Mc = bmv(mats.invMfactors, c) if mats.use_factor else np.zeros(2 * m)
    r, packed = nx.call(
        _reduced_gradient_kernel,
        x,
        xc,
        grad,
        is_free,
        mats.Y,
        mats.S,
        mats.theta,
        nx.from_numpy(Mc[:m], x),
        nx.from_numpy(Mc[m:], x),
    )

    if mats.use_factor:
        v: NDArrayFloat = nx.unpack(packed, (2 * m,))[0]
        # Factorization of M^{-1}(I - 1/theta M WT Z @ ZT @ W))
        K = assemble_k(
            *_masked_grams(nx, is_free, is_any_active, mats), mats.D, mats.L, mats.theta
        )
        if is_check_factorizations:
            check_k(K, to_host(mats.W)[nx.to_numpy(is_free)].T, mats)
        # LK is the lowest triangle of the cholesky factorization
        # of (I - 1/theta M WT Z @ ZT @ W)^{-1} M.
        LK = factorize_k(K, is_assert_correct=is_check_factorizations)
        v = solve_triangular(LK, v, lower=True)
        v[:m] *= -1
        v = solve_triangular(LK.T, v, lower=False)
    else:
        v = np.zeros(2 * m)

    return nx.call(
        _newton_kernel,
        xc,
        r,
        is_free,
        mats.Y,
        mats.S,
        mats.theta,
        nx.from_numpy(v[:m], x),
        nx.from_numpy(v[m:], x),
        lb,
        ub,
        x,
        grad,
    )


def subspace_minimization(
    x: Array,
    xc: Array,
    free_vars: NDArrayInt,
    active_vars: NDArrayInt,
    c: NDArrayFloat,
    grad: Array,
    lb: Array,
    ub: Array,
    mats: LBFGSB_MATRICES,
    is_check_factorizations: bool = False,
) -> Any:
    r"""
    Computes an approximate solution of the subspace problem.

    This is following section 5.1 in Byrd et al. (1995).

    .. math::

        \begin{aligned}
            \min& &\langle r, (x-xcp)\rangle + 1/2 \langle x-xcp, B (x-xcp)\rangle\\
            \text{s.t.}& &l<=x<=u\\
                       & & x_i=xcp_i \text{for all} i \in A(xcp)
        \end{aligned}

    along the subspace unconstrained Newton direction :math:`d = -(Z'BZ)^(-1) r`.

    Parameters
    ----------
    x : Array
        Starting point for the GCP computation
    xc : Array
        Cauchy point.
    free_vars : NDArrayInt
        Indices of the free variables, see :func:`get_freev`.
    active_vars : NDArrayInt
        Indices of the active variables, see :func:`get_freev`.
    c : NDArrayFloat
        W^T(xc-x), computed with the Cauchy point.
    grad : Array
        Gradient of f(x). grad must be a nonzero vector.
    lb : Array
        Lower bound vector.
    ub : Array
        Upper bound vector.
    mats: LBFGSB_MATRICES
        Wrapper for BFGS matrices.
    is_check_factorizations: bool
        Whether to check the different factorizations performed. The default is False.

    Returns
    -------
    Array
        xbar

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
    """
    nx = get_backend(x)
    mask = np.zeros(x.shape[0], dtype=np.float64)
    mask[free_vars] = 1.0
    is_free = nx.from_numpy(mask, x) != 0.0
    return minimize_over_free_variables(
        x,
        xc,
        is_free,
        len(free_vars) > 0,
        len(active_vars) > 0,
        c,
        grad,
        lb,
        ub,
        mats,
        is_check_factorizations,
    )


def get_free_mask(x_cp: Array, lb: Array, ub: Array) -> Tuple[Any, bool, bool]:
    """
    Return the mask of free variables, and whether there are free/active variables.

    Contrary to :func:`get_freev`, the variables stay on their device.
    """
    nx = get_backend(x_cp)
    if nx.is_numpy:
        is_free = (x_cp != ub) & (x_cp != lb)
        return is_free, bool(is_free.any()), not bool(is_free.all())
    is_free, packed = nx.call(_free_kernel, x_cp, lb, ub)
    is_any_free, is_any_active = nx.unpack(packed, (), ())
    return is_free, bool(is_any_free), bool(is_any_active)
