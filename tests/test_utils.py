# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

import numpy as np
import scipy as sp
from lbfgsb import extract_hess_inv_diag, get_grad_projection_inf_norm
from numpy.testing import assert_allclose
from scipy.optimize import minimize


def test_1():
    def f(x):
        return x**4, 4 * x**3

    for gtol in [1e-8, 1e-12, 1e-20]:
        for maxcor in range(20, 35):
            result = minimize(
                fun=f,
                jac=True,
                method="L-BFGS-B",
                x0=20,
                options={"gtol": gtol, "maxcor": maxcor},
            )

            H1 = result.hess_inv(np.array([1])).reshape(1, 1)
            H2 = result.hess_inv.todense()

            assert_allclose(H1, H2)
            assert_allclose(extract_hess_inv_diag(result.hess_inv), np.diagonal(H1))


def test_2():
    H0 = [[3, 0], [1, 2]]

    def f(x):
        return np.dot(x, np.dot(sp.linalg.inv(H0), x))

    result1 = minimize(fun=f, method="L-BFGS-B", x0=[10, 20])
    result2 = minimize(fun=f, method="BFGS", x0=[10, 20])

    H1 = result1.hess_inv.todense()

    H2 = np.vstack(
        (result1.hess_inv(np.array([1, 0])), result1.hess_inv(np.array([0, 1])))
    )

    assert_allclose(
        result1.hess_inv(np.array([1, 0]).reshape(2, 1)).reshape(-1),
        result1.hess_inv(np.array([1, 0])),
    )
    assert_allclose(H1, H2)
    assert_allclose(H1, result2.hess_inv, rtol=1e-2, atol=0.03)
    assert_allclose(
        np.diagonal(H1), extract_hess_inv_diag(result1.hess_inv), rtol=1e-2, atol=0.03
    )


def test_get_grad_projection_inf_norm() -> None:
    x = np.array([1.0, 5.0, 6.0])
    grad = np.array([1.0, 5.0, 6.0])
    lbounds = np.array([2.0, 2.0, 2.0])
    ubounds = np.array([5.0, 5.0, 5.0])
    np.testing.assert_allclose(
        get_grad_projection_inf_norm(x, grad, lbounds, ubounds), 4.0
    )


def _reference_hess_inv_diag(hess_inv) -> np.ndarray:
    """Compute diagonal via basis-vector matvec calls as a test reference."""
    n = hess_inv.shape[0]
    out = np.zeros(n)
    for i in range(n):
        v = np.zeros(n)
        v[i] = 1.0
        out[i] = hess_inv.matvec(v)[i]
    return out


def test_extract_hess_inv_diag_parity_across_updates() -> None:
    """Compact diagonal matches matvec(e_i)[i] across empty, partial, full & wrapped."""
    from lbfgsb import minimize_lbfgsb
    from scipy.optimize import LbfgsInvHessProduct, rosen, rosen_der

    # Empty history (m = 0)
    empty_h = LbfgsInvHessProduct(np.empty((0, 7)), np.empty((0, 7)))
    assert_allclose(extract_hess_inv_diag(empty_h), np.ones(7), rtol=0.0, atol=0.0)

    # Empty dimension (n = 0)
    zero_dim_h = LbfgsInvHessProduct(np.empty((0, 0)), np.empty((0, 0)))
    np.testing.assert_equal(extract_hess_inv_diag(zero_dim_h).shape, (0,))

    # 0..2*maxcor updates (partial, full, and wrapped circular buffer)
    maxcor = 6
    x0 = np.full(25, -1.2)
    for maxiter in (0, 1, 3, maxcor, maxcor + 4, 2 * maxcor + 5):
        res = minimize_lbfgsb(
            x0=x0,
            fun=rosen,
            jac=rosen_der,
            maxcor=maxcor,
            maxiter=maxiter,
            ftol=0.0,
            gtol=0.0,
        )
        got = extract_hess_inv_diag(res.hess_inv)
        expected = _reference_hess_inv_diag(res.hess_inv)
        dense_diag = np.diagonal(res.hess_inv.todense())
        assert_allclose(got, expected, rtol=1e-13, atol=1e-13)
        assert_allclose(got, dense_diag, rtol=1e-12, atol=1e-12)

    # m > n case (more stored pairs than variables)
    res_small = minimize(
        fun=rosen,
        x0=np.array([-1.2, 1.0, -0.5]),
        jac=rosen_der,
        method="L-BFGS-B",
        options={"maxcor": 10, "maxiter": 20},
    )
    assert_allclose(
        extract_hess_inv_diag(res_small.hess_inv),
        _reference_hess_inv_diag(res_small.hess_inv),
        rtol=1e-13,
        atol=1e-13,
    )


def test_extract_hess_inv_diag_ill_conditioned_and_fallbacks() -> None:
    """Verify accuracy under ill-conditioning and safe fallbacks on degenerate input."""
    from scipy.optimize import LbfgsInvHessProduct
    from scipy.sparse.linalg import LinearOperator

    # Ill-conditioned quadratic (kappa = 1e8)
    n = 30
    a = np.logspace(0.0, 8.0, n)
    res = minimize(
        fun=lambda x: 0.5 * float(np.sum(a * x * x)),
        x0=np.ones(n),
        jac=lambda x: a * x,
        method="L-BFGS-B",
        options={"maxcor": 10, "maxiter": 25},
    )
    assert_allclose(
        extract_hess_inv_diag(res.hess_inv),
        _reference_hess_inv_diag(res.hess_inv),
        rtol=1e-12,
        atol=1e-12,
    )

    # Non-LbfgsInvHessProduct LinearOperator falls back cleanly to matvec loop
    diag_vals = np.array([2.0, 5.0, 9.0])

    class _DiagOp(LinearOperator):
        def _matvec(self, x: np.ndarray) -> np.ndarray:
            return diag_vals * x

    linop = _DiagOp(dtype=np.float64, shape=(3, 3))
    assert_allclose(extract_hess_inv_diag(linop), diag_vals)  # ty: ignore[invalid-argument-type]

    # Degenerate zero-curvature pair triggers fallback without raising
    with np.errstate(divide="ignore", invalid="ignore"):
        degen = LbfgsInvHessProduct(
            np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]])
        )
        got_degen = extract_hess_inv_diag(degen)
        exp_degen = _reference_hess_inv_diag(degen)
    np.testing.assert_array_equal(np.isnan(got_degen), np.isnan(exp_degen))

    # Non-finite result triggers fallback cleanly
    h_inf = LbfgsInvHessProduct(
        np.array([[1e200, 1.0], [1.0, 1e200]]),
        np.array([[1e200, 1.0], [1.0, 1e200]]),
    )
    with np.errstate(over="ignore", invalid="ignore"):
        got_inf = extract_hess_inv_diag(h_inf)
    np.testing.assert_equal(got_inf.shape, (2,))


def test_extract_hess_inv_diag_stiff_cancellation_and_float32() -> None:
    """Stiff coordinates avoid catastrophic cancellation and float32 matches matvec."""
    import warnings

    from scipy.optimize import LbfgsInvHessProduct

    # Stiff coordinates where ||y_k||^2 >> s_k^T y_k and ||e_j - Y P[:, j]||_2^2 ~ 0:
    # diagonal must remain strictly positive and match matvec to machine precision.
    for sk, yk in (
        (np.array([[3e-9, 0.0]]), np.array([[3.7e8, 0.0]])),
        (np.array([[1e-9, 0.0]]), np.array([[1e9, 0.0]])),
        (
            np.array([[3e-9, 0.0, 1e-5, 0.0], [1e-9, 2e-9, 0.0, 1.0]]),
            np.array([[3.7e8, 0.0, 1e5, 0.0], [1.2e9, 5e8, 0.0, 1.0]]),
        ),
    ):
        op = LbfgsInvHessProduct(sk, yk)
        got = extract_hess_inv_diag(op)
        expected = _reference_hess_inv_diag(op)
        np.testing.assert_array_less(0.0, got)
        assert_allclose(got, expected, rtol=1e-12, atol=0.0)

    # float32 sk/yk where LbfgsInvHessProduct computes rho in float32 (rho == [0.])
    op32 = LbfgsInvHessProduct(
        np.array([[1e20, 1e25]], dtype=np.float32),
        np.array([[1e20, 0.0]], dtype=np.float32),
    )
    assert_allclose(
        extract_hess_inv_diag(op32), _reference_hess_inv_diag(op32), rtol=0.0, atol=0.0
    )

    # Inconsistent / mutated rho or negative curvature falls back to matvec
    op_mut = LbfgsInvHessProduct(np.array([[1.0, 0.0]]), np.array([[2.0, 0.0]]))
    op_mut.rho = np.array([0.25])
    assert_allclose(
        extract_hess_inv_diag(op_mut),
        _reference_hess_inv_diag(op_mut),
        rtol=1e-14,
        atol=0.0,
    )

    op_neg = LbfgsInvHessProduct(np.array([[1.0, 0.0]]), np.array([[-2.0, 0.0]]))
    assert_allclose(
        extract_hess_inv_diag(op_neg),
        _reference_hess_inv_diag(op_neg),
        rtol=1e-14,
        atol=0.0,
    )

    # Transient overflow in yk @ yk.T (while matvec stays finite) falls back quietly
    op_big_y = LbfgsInvHessProduct(np.array([[1e-100, 0.0]]), np.array([[1e160, 0.0]]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got_big_y = extract_hess_inv_diag(op_big_y)
    np.testing.assert_equal(len(caught), 0)
    assert_allclose(got_big_y, _reference_hess_inv_diag(op_big_y), rtol=1e-14, atol=0.0)
