# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""
An *implicit* representation of the BFGS approximation to the Hessian matrix B

B = theta * I - W * M * W'
H = inv(B)

Classes
^^^^^^^

.. autosummary::
   :toctree: _autosummary

    LBFGSB_MATRICES

Functions
^^^^^^^^^

.. autosummary::
   :toctree: _autosummary

    bmv
    cholesky_lower
    solve_triangular
    form_invMfactors
    update_lbfgs_matrices
    update_X_and_G

Reference:
:cite:`nocedalUpdatingQuasiNewtonMatrices1980`
:cite:`byrdRepresentationsQuasiNewtonMatrices1994`
:cite:`byrdLimitedMemoryAlgorithm1995`
"""

import logging
from collections import deque
from typing import Any, Deque, Optional, Tuple

import numpy as np
from scipy.linalg import get_lapack_funcs

from lbfgsb.backend import Backend, get_backend
from lbfgsb.types import Array, NDArrayFloat

_potrf, _trtrs = get_lapack_funcs(("potrf", "trtrs"), dtype=np.float64)


class LBFGSB_MATRICES:
    """
    Represent the L-BFGS matrices.

    ``S`` and ``Y`` have the size of the problem and are stored on the device of the
    adjusted variables. The other matrices are small and are stored as NumPy arrays.

    Attributes
    ----------
    S : Array
        Parameter corrections, with shape (n, m).
    Y : Array
        Gradient corrections, with shape (n, m).
    STS : NDArrayFloat
        S^T @ S, with shape (m, m).
    STY : NDArrayFloat
        S^T @ Y, with shape (m, m).
    YTY : NDArrayFloat
        Y^T @ Y, with shape (m, m).
    invMfactors: Tuple[NDArrayFloat, NDArrayFloat]
        LU factors of the inverse of the middle matrix M, with shape (2m, 2m).
    theta : float
        L-BFGS float parameter (multiply the identity matrix).
    """

    __slots__ = ["S", "Y", "STS", "STY", "YTY", "invMfactors", "theta", "_W", "_M"]

    def __init__(self, n: int, like: Optional[Array] = None) -> None:
        """
        Initialize the instance.

        Parameters
        ----------
        n : int
            Number of adjusted variables.
        like : Optional[Array]
            Array whose library, data type and device are used to store `S` and `Y`.
            NumPy is used if it is None.
        """
        if n < 1:
            raise ValueError("n must be an integer > 0.")
        zeros: Any = np.zeros((n, 1), order="F")
        self.S: Any = (
            zeros if like is None else get_backend(like).from_numpy(zeros, like)
        )
        self.Y: Any = self.S
        self.STS: NDArrayFloat = np.zeros((1, 1))
        self.STY: NDArrayFloat = np.zeros((1, 1))
        self.YTY: NDArrayFloat = np.zeros((1, 1))
        self.invMfactors: Tuple[NDArrayFloat, NDArrayFloat] = (
            np.zeros((1, 1)),
            np.zeros((1, 1)),
        )
        self.theta: float = 1.0
        self._W: Any = None
        self._M: Optional[NDArrayFloat] = None

    @property
    def use_factor(self) -> bool:
        """If the factors are null then matrix factorization will fail."""
        return self.invMfactors[0].size != 1 or self.invMfactors[0][0, 0] != 0

    @property
    def D(self) -> NDArrayFloat:
        """Diagonal part of S^T @ Y, with shape (m, m)."""
        return np.diag(np.diag(self.STY))

    @property
    def L(self) -> NDArrayFloat:
        """Strictly lower triangular part of S^T @ Y, with shape (m, m)."""
        return np.tril(self.STY, -1)

    @property
    def W(self) -> Any:
        """Matrix [Y, theta * S], with shape (n, 2m). Formed on demand."""
        if self._W is None:
            nx = get_backend(self.S)
            self._W = nx.concatenate([self.Y, self.theta * self.S], axis=1)
        return self._W

    @property
    def M(self) -> NDArrayFloat:
        """Middle matrix, with shape (2m, 2m). Formed on demand."""
        if self._M is None:
            if not self.use_factor:
                self._M = np.zeros((2, 2))
            else:
                self._M = bmv(
                    self.invMfactors, np.identity(self.invMfactors[0].shape[0])
                )
        return self._M

    def reset_cache(self) -> None:
        """Forget the matrices which are formed on demand."""
        self._W = None
        self._M = None


def cholesky_lower(A: NDArrayFloat) -> NDArrayFloat:
    """
    Return the lower triangular Cholesky factor of a small matrix.

    LAPACK is called directly: for such sizes, the input validation performed by
    ``scipy.linalg.cholesky`` takes longer than the factorization.
    """
    L, info = _potrf(A, lower=1, clean=1)
    if info != 0 or not np.isfinite(L).all():
        raise np.linalg.LinAlgError("The matrix is not positive definite.")
    return L


def solve_triangular(
    A: NDArrayFloat, b: NDArrayFloat, lower: bool = True
) -> NDArrayFloat:
    """Solve A x = b with A a small triangular matrix."""
    x, info = _trtrs(A, b, lower=int(lower))
    if info != 0:
        raise np.linalg.LinAlgError("The triangular matrix is singular.")
    return x.reshape(np.shape(b))


def bmv(
    invMfactors: Tuple[NDArrayFloat, NDArrayFloat],
    v: NDArrayFloat,
) -> NDArrayFloat:
    """
    Return the product of the 2m x 2m middle matrix with a vector v.

    In the compact L-BFGS formula of B and a 2m vector `v`;
    it returns the product in `p`.

    Parameters
    ----------
    invMfactors : Tuple[NDArrayFloat, NDArrayFloat]
        LU factorization of the inverse of the middle matrix M.
    v : NDArrayFloat
        Vector with size 2m.

    Returns
    -------
    NDArrayFloat
        Product of the 2m x 2m middle matrix with a vector v.
    """
    # PART I: solve [  D^(1/2)      O ] [ p1 ] = [ v1 ]
    #               [ -L*D^(-1/2)   J ] [ p2 ]   [ v2 ].
    # PART II: solve [ -D^(1/2)   D^(-1/2)*L'  ] [ p1 ] = [ p1 ]
    #                [  0         J'           ] [ p2 ]   [ p2 ].
    return solve_triangular(
        invMfactors[1], solve_triangular(invMfactors[0], v, lower=True), lower=False
    )


def form_invMfactors(
    theta: float, STS: NDArrayFloat, L: NDArrayFloat, D: NDArrayFloat
) -> Tuple[NDArrayFloat, NDArrayFloat]:
    r"""
    Return upper triangle of the cholesky factorization of the inverse of M_k.

    This is defined in eq. (3.4) [1].

    Although Mk is not positive definite, but its inverse reads

    .. math::

        \mathbf{M}^{-1} = \begin{bmatrix} -\mathbf{D} & \mathbf{L}^{\mathrm{T}} \\
        \mathbf{L} & \theta \mathbf{S}^{\mathrm{T}}\mathbf{S} \end{bmatrix}


    as given in (3.4) of [1].

    Hence its inverse can be factorized almost `symmetrically` by using Cholesky
    factorizations of the submatrices.
    Now, the inverse of Mk, the middle matrix in B reads:

    [  D^(1/2)      O ] [ -D^(1/2)  D^(-1/2)*L' ]
    [ -L*D^(-1/2)   J ] [  0        J'          ]

    With J @ J' = T = theta*Ss + L*D^(-1)*L'; T being definite positive,
    J is obtained by Cholesky factorization of T.

    REF: see algo 3.2 in :cite:t:`byrdRepresentationsQuasiNewtonMatrices1994`.
    """
    sqrtD = np.sqrt(np.diag(D))
    # L @ D^(-1/2)
    L_sqrtInvD = L / sqrtD
    J = cholesky_lower(theta * STS + L_sqrtInvD @ L_sqrtInvD.T)

    m = D.shape[0]
    lower = np.zeros((2 * m, 2 * m))
    lower[:m, :m] = np.diag(sqrtD)
    lower[m:, :m] = -L_sqrtInvD
    lower[m:, m:] = J

    upper = np.zeros((2 * m, 2 * m))
    upper[:m, :m] = -np.diag(sqrtD)
    upper[:m, m:] = L_sqrtInvD.T
    upper[m:, m:] = J.T

    return lower, upper


def _curvature_kernel(nx: Backend, xk: Array, gk: Array, xo: Array, go: Array) -> Any:
    """Return s^T y and y^T y."""
    y = gk - go
    return nx.pack(xk, nx.dot(xk - xo, y), nx.dot(y, y))


def _append_pair_kernel(
    nx: Backend, S: Array, Y: Array, xk: Array, gk: Array, xo: Array, go: Array
) -> Any:
    """Append s and y to S and Y, and return their products with S and Y."""
    s = xk - xo
    y = gk - go
    S = nx.concatenate([S, s[:, None]], axis=1)
    Y = nx.concatenate([Y, y[:, None]], axis=1)
    return S, Y, nx.pack(xk, *(nx.tdot(A, v) for v in (s, y) for A in (S, Y)))


def _gram_kernel(nx: Backend, S: Array, Y: Array) -> Any:
    """Return S^T S, S^T Y and Y^T Y."""
    return nx.pack(S, nx.tdot(S, S), nx.tdot(S, Y), nx.tdot(Y, Y))


def update_lbfgs_matrices(
    xk: Array,
    gk: Array,
    X: Deque[Array],
    G: Deque[Array],
    maxcor: int,
    mats: LBFGSB_MATRICES,
    is_force_update: bool,
    eps: float = 2.2e-16,
    is_check_factorization: bool = False,
) -> LBFGSB_MATRICES:
    r"""
    Update lists S and Y, and form the L-BFGS Hessian approximation.

    Instead of storing sk and yk, we store the gradients and the parameters.

    2 conditions for update
    - The current step update is accepted
    - The all sequence of x and g has been modified (reg case)

    Parameters
    ----------
    xk : Array
        New x parameter.
    gk : Array
        New gradient parameter g.
    X : Deque[Array]
        List of successive parameters x.
    G : Deque[Array]
        List of successive gradients.
    maxcor : int
        The maximum number of variable metric corrections used to
        define the limited memory matrix. (The limited memory BFGS
        method does not store the full hessian but uses this many terms
        in an approximation to it.)
    is_force_update: bool
        Whether to perform an update even if the current step update is rejected.
        This is useful if the sequence of X and G has been modified during the
        optimization, as all the matrices are then recomputed.
    eps : float, optional
        Positive stability parameter for accepting current step for updating.
        By default 2.2e-16.
    is_check_factorization: bool
        Whether to check the cholesky factorization of M. The default is False.

    Returns
    -------
    LBFGSB_MATRICES
        Updated matrices.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the approximation is not positive definite because of rounding errors.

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
    is_current_update_accepted: bool = update_X_and_G(xk, gk, X, G, maxcor, eps)
    if not (is_force_update or is_current_update_accepted):
        return mats

    m = len(X) - 1
    if m == 0:
        # No correction pair is left
        return LBFGSB_MATRICES(xk.shape[0], like=xk)

    # yk and sk: These correction pairs contain information about the curvature of the
    # function and, in conjunction with the BFGS formula, define the limited-memory
    # iteration matrix Bk. The question is how to best represent these matrices
    # without explicitly forming them. In [6] it is proposed to use a compact
    # (or outer product) form to define the limited-memory matrix Bk in terms of
    # the n x m correction matrices
    nx = get_backend(xk)
    if nx.is_numpy:
        n = xk.shape[0]
        if is_force_update or not mats.use_factor:
            # Store S and Y column-major (Fortran order) so tall-skinny BLAS
            # matrix-vector products (S.T @ v, S @ v) operate on contiguous columns.
            S = np.empty((n, m), dtype=np.float64, order="F")
            Y = np.empty((n, m), dtype=np.float64, order="F")
            for i in range(m):
                S[:, i] = X[i + 1] - X[i]
                Y[:, i] = G[i + 1] - G[i]
            mats.S, mats.Y = S, Y
            if m == 1:
                s0, y0 = S[:, 0], Y[:, 0]
                mats.STS = np.array([[float(np.dot(s0, s0))]])
                mats.STY = np.array([[float(np.dot(s0, y0))]])
                mats.YTY = np.array([[float(np.dot(y0, y0))]])
            else:
                mats.STS = S.T @ S
                mats.STY = S.T @ Y
                mats.YTY = Y.T @ Y
        else:
            # The oldest pair is dropped if the memory is full
            k = mats.S.shape[1] + 1 - m
            S = np.empty((n, m), dtype=np.float64, order="F")
            Y = np.empty((n, m), dtype=np.float64, order="F")
            if m > 1:
                S[:, :-1] = mats.S[:, k:]
                Y[:, :-1] = mats.Y[:, k:]
            s = X[-1] - X[-2]
            y = G[-1] - G[-2]
            S[:, -1] = s
            Y[:, -1] = y
            mats.S, mats.Y = S, Y
            sTS = S.T @ s
            sTY = Y.T @ s
            yTS = S.T @ y
            yTY = Y.T @ y
            for name, row, col in (
                ("STS", sTS, sTS),
                ("STY", sTY, yTS),
                ("YTY", yTY, yTY),
            ):
                new = np.empty((m, m))
                new[:-1, :-1] = getattr(mats, name)[k:, k:]
                new[-1, :] = row
                new[:, -1] = col
                setattr(mats, name, new)
    elif is_force_update or not mats.use_factor:
        mats.S = nx.concatenate([(X[i + 1] - X[i])[:, None] for i in range(m)], axis=1)
        mats.Y = nx.concatenate([(G[i + 1] - G[i])[:, None] for i in range(m)], axis=1)
        mats.STS, mats.STY, mats.YTY = nx.unpack(
            nx.call(_gram_kernel, mats.S, mats.Y), (m, m), (m, m), (m, m)
        )
    else:
        # The oldest pair is dropped if the memory is full
        k = mats.S.shape[1] + 1 - m
        S, Y, packed = nx.call(
            _append_pair_kernel,
            mats.S[:, k:],
            mats.Y[:, k:],
            X[-1],
            G[-1],
            X[-2],
            G[-2],
        )
        mats.S, mats.Y = S, Y
        # Only the products with the new pair need to be computed
        sTS, sTY, yTS, yTY = nx.unpack(packed, (m,), (m,), (m,), (m,))
        for name, row, col in (
            ("STS", sTS, sTS),
            ("STY", sTY, yTS),
            ("YTY", yTY, yTY),
        ):
            new = np.empty((m, m))
            new[:-1, :-1] = getattr(mats, name)[k:, k:]
            new[-1, :] = row
            new[:, -1] = col
            setattr(mats, name, new)

    mats.theta = float(mats.YTY[-1, -1] / mats.STY[-1, -1])

    # To avoid forming the limited-memory iteration matrix Bk and allow fast
    # matrix vector products, we represent it as eq. (3.2) [1].
    # B = theta * I  - W @ M @ W.T, with W = [Yk, \theta Sk] and
    # M = np.linalg.inv(
    #     np.hstack([np.vstack([-D, L]), np.vstack([L.T, theta * STS])])
    # )
    # However, we factorize the inverse of M and obtain very fast matrix products.
    mats.invMfactors = form_invMfactors(mats.theta, mats.STS, mats.L, mats.D)
    mats.reset_cache()

    # Test the factorization on the fly.
    if is_check_factorization:
        np.testing.assert_allclose(
            mats.invMfactors[0] @ mats.invMfactors[1],
            np.block([[-mats.D, mats.L.T], [mats.L, mats.theta * mats.STS]]),
            atol=1e-12 * float(np.abs(mats.theta * mats.STS).max()),
        )

    return mats


def is_update_X_and_G(
    xk: Array,
    gk: Array,
    x_old: Array,
    g_old: Array,
    eps: float = 2.2e-16,
) -> bool:
    """
    Update the sequence of parameters X and gradients G with a strong wolfe condition.

    Parameters
    ----------
    xk : NDArrayFloat
        New adjusted values vector (at iteration k).
    gk : NDArrayFloat
        New gradient vector (at iteration k).
    x_old : NDArrayFloat
        Previous adjusted values vector (at iteration k-1).
    g_old : NDArrayFloat
        Previous gradient vector (at iteration k-1).
    maxcor : int
        Maximum number of corrections stored (m).
    eps : float, optional
        Positive stability parameter for accepting current step for updating.
        By default 2.2e-16.
    Returns
    -------
    bool
        Whether the current step as been accepted.
    """
    nx = get_backend(xk)
    if nx.is_numpy:
        y = gk - g_old
        sTy = float(np.dot(xk - x_old, y))
        yTy = float(np.dot(y, y))
    else:
        sTy, yTy = nx.unpack(nx.call(_curvature_kernel, xk, gk, x_old, g_old), (), ())

    # See eq. (3.9) in [1].
    # One can show that BFGS update (2.19) generates positive definite approximations
    # whenever the initial approximation B0 is positive definite and sT k yk > 0.
    # We discuss these issues further in Chapter 6. (See Numerical optimization in
    # Noecedal and Wright)
    return sTy > eps * yTy


def update_X_and_G(
    xk: Array,
    gk: Array,
    X: Deque[Array],
    G: Deque[Array],
    maxcor: int,
    eps: float = 2.2e-16,
) -> bool:
    """

    Parameters
    ----------
    xk : NDArrayFloat
        New adjusted values vector.
    gk : NDArrayFloat
        New gradient vector.
    X : Deque[NDArrayFloat]
        Sequence of past adjusted values vectors respecting the strong wolfe conditions.
    G : Deque[NDArrayFloat]
        Sequence of past gradient vectors respecting the strong wolfe conditions.
    maxcor : int
        Maximum number of corrections stored (m).
    eps : float, optional
        Positive stability parameter for accepting current step for updating.
        By default 2.2e-16.

    Returns
    -------
    bool
        True if the matrices have been updated, False otherwise.
    """
    if not is_update_X_and_G(xk, gk, X[-1], G[-1], eps):
        return False

    X.append(xk)
    G.append(gk)
    # maxcor is the number of corrections m (see S and Y shapes),
    # so we must keep one more gradient and parameter vectors.
    if len(X) > maxcor + 1:
        X.popleft()
        G.popleft()

    return True


def make_X_and_G_respect_strong_wolfe(
    X: Deque[Array],
    G: Deque[Array],
    eps: float = 2.2e-16,
    logger: Optional[logging.Logger] = None,
) -> Tuple[Deque[Array], Deque[Array]]:
    """

    Parameters
    ----------
    X : Deque[NDArrayFloat]
        Sequence of past adjusted values vectors respecting the strong wolfe conditions.
    G : Deque[NDArrayFloat]
        Sequence of past gradient vectors respecting the strong wolfe conditions.
    eps : float, optional
        Positive stability parameter for accepting current step for updating.
        By default 2.2e-16.
    logger: Optional[Logger], optional
        :class:`logging.Logger` instance. If None, nothing is displayed, no matter the
        value of `iprint`, by default None.

    Returns
    -------
    Tuple[Deque[NDArrayFloat], Deque[NDArrayFloat]]
        Updated X and G.
    """

    ncor: int = len(X) - 1
    _X, _G = deque([X[-1]]), deque([G[-1]])
    for i in range(ncor):
        k = ncor - i - 1  # start at 1
        if not is_update_X_and_G(X[k], G[k], _X[0], _G[0], eps):
            if logger is not None:
                logger.info(f"Dropping update #{-i - 2}")
        else:
            _X.appendleft(X[k])
            _G.appendleft(G[k])

    # This is for debug
    if len(_G) != len(G) and logger is not None:
        # if logger is not None:
        logger.info(f"len(newG) = {len(_G)}, len(oldG) = {len(G)}")
    return _X, _G
