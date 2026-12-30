# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Tests of the subspace minimization."""

import numpy as np
import pytest
from lbfgsb.cauchy import get_cauchy_point
from lbfgsb.subspacemin import (
    form_k,
    get_free_mask,
    get_freev,
    subspace_minimization,
)

from .conftest import Library
from .test_cauchy import make_problem


@pytest.mark.parametrize("seed", (0, 1, 2, 3, 4, 8, 9))
def test_subspace_minimization(lib: Library, seed: int) -> None:
    """Compare with the solution of the dense linear system."""
    n = 30
    mats, x, grad, lb, ub = make_problem(n, seed, False)
    B = mats.theta * np.eye(n) - mats.W @ mats.M @ mats.W.T
    x_cp, c = get_cauchy_point(x, grad, lb, ub, mats, iprint=-1)

    # reference
    free, active = get_freev(x_cp, lb, ub, 0)
    assert free.size + active.size == n
    r = (grad + B @ (x_cp - x))[free]
    newton = x_cp.copy()
    newton[free] -= np.linalg.solve(B[np.ix_(free, free)], r)
    expected = np.clip(newton, lb, ub)
    if (expected - x) @ grad >= 0.0:
        d = newton - x_cp
        with np.errstate(divide="ignore", invalid="ignore"):
            steps = np.where(d > 0, (ub - x_cp) / d, (lb - x_cp) / d)
        expected = x_cp + min(1.0, np.nanmin(steps)) * d

    if mats.use_factor:
        form_k(free, active, mats.W[free].T, mats)  # with internal checks

    mats.S, mats.Y = lib.asarray(mats.S), lib.asarray(mats.Y)
    mats.reset_cache()
    x, x_cp, grad, lb, ub = (lib.asarray(a) for a in (x, x_cp, grad, lb, ub))
    is_free, is_any_free, is_any_active = get_free_mask(x_cp, lb, ub)
    np.testing.assert_array_equal(np.flatnonzero(lib.asnumpy(is_free)), free)
    assert (is_any_free, is_any_active) == (free.size > 0, active.size > 0)
    xbar = subspace_minimization(
        x, x_cp, free, active, c, grad, lb, ub, mats, is_check_factorizations=True
    )
    np.testing.assert_allclose(lib.asnumpy(xbar), expected, atol=1e-8)


def test_no_free_variable() -> None:
    x = np.zeros(4)
    mats, *_ = make_problem(4, 0, False)
    xbar = subspace_minimization(
        x, x, np.arange(0), np.arange(4), np.zeros(2), x + 1.0, x, x + 1.0, mats
    )
    np.testing.assert_array_equal(xbar, x)


@pytest.mark.parametrize("active_frac", (0.0, 0.05, 0.25, 0.5, 0.75, 0.95))
def test_masked_grams_parity(active_frac: float) -> None:
    """Direct masked Gram products match reference slicing across active fractions."""
    from lbfgsb.backend import get_numpy_backend
    from lbfgsb.subspacemin import _masked_grams

    n = 200
    mats, *_ = make_problem(n, seed=3, has_ties=False)
    rng = np.random.default_rng(42)
    is_free = np.ones(n, dtype=bool)
    n_active = int(n * active_frac)
    if n_active > 0:
        is_free[rng.choice(n, size=n_active, replace=False)] = False

    got = _masked_grams(get_numpy_backend(), is_free, n_active > 0, mats)
    Y_free = mats.Y[is_free]
    S_free = mats.S[is_free]
    S_active = mats.S[~is_free]
    expected = (Y_free.T @ Y_free, S_free.T @ Y_free, S_active.T @ S_active)
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-12, atol=1e-12)


def test_masked_grams_cancellation_guard() -> None:
    """Severe scale disparity between free and active coordinates stays accurate."""
    from lbfgsb.backend import get_numpy_backend
    from lbfgsb.bfgsmats import LBFGSB_MATRICES
    from lbfgsb.subspacemin import _masked_grams

    nx = get_numpy_backend()
    n, m = 100, 4
    rng = np.random.default_rng(7)

    # Case 1: few active vars (5%), but they carry 1e16x more energy than free vars.
    # Naive subtraction YTY - Y_act.T @ Y_act would suffer complete cancellation.
    mats = LBFGSB_MATRICES(n)
    S = np.asfortranarray(rng.standard_normal((n, m)))
    Y = np.asfortranarray(rng.standard_normal((n, m)))
    is_free = np.ones(n, dtype=bool)
    is_free[:5] = False
    S[:5] *= 1e8
    Y[:5] *= 1e8
    mats.S, mats.Y = S, Y
    mats.STS, mats.STY, mats.YTY = S.T @ S, S.T @ Y, Y.T @ Y

    YTZZTY, STZZTY, STAATS = _masked_grams(nx, is_free, True, mats)
    np.testing.assert_allclose(
        YTZZTY, Y[is_free].T @ Y[is_free], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        STZZTY, S[is_free].T @ Y[is_free], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        STAATS, S[~is_free].T @ S[~is_free], rtol=1e-13, atol=1e-13
    )

    # Case 2: few free vars (5%), but they carry 1e16x more energy than active vars.
    # Naive subtraction STS - S_free.T @ S_free would suffer complete cancellation.
    S2 = np.asfortranarray(rng.standard_normal((n, m)))
    Y2 = np.asfortranarray(rng.standard_normal((n, m)))
    is_free2 = np.zeros(n, dtype=bool)
    is_free2[:5] = True
    S2[:5] *= 1e8
    mats.S, mats.Y = S2, Y2
    mats.STS, mats.STY, mats.YTY = S2.T @ S2, S2.T @ Y2, Y2.T @ Y2

    YTZZTY2, STZZTY2, STAATS2 = _masked_grams(nx, is_free2, True, mats)
    np.testing.assert_allclose(
        YTZZTY2, Y2[is_free2].T @ Y2[is_free2], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        STZZTY2, S2[is_free2].T @ Y2[is_free2], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        STAATS2, S2[~is_free2].T @ S2[~is_free2], rtol=1e-13, atol=1e-13
    )


def test_masked_grams_stzzty_cancellation_and_ill_conditioned_psd() -> None:
    """Near-orthogonal STZZTY and ill-conditioned STAATS stay exact and PSD."""
    from lbfgsb.backend import get_numpy_backend
    from lbfgsb.bfgsmats import LBFGSB_MATRICES, form_invMfactors
    from lbfgsb.subspacemin import (
        _masked_grams,
        assemble_k,
        check_k,
        minimize_over_free_variables,
    )

    nx = get_numpy_backend()

    # Case 1: active diagonal energy is < 1% of total, yet s_Z and y_Z are
    # nearly orthogonal so complement subtraction STY - S_A^T Y_A would lose 100%.
    for n in (4, 10):  # exercises both direct slicing and <25% active copy-zero branch
        mats = LBFGSB_MATRICES(n)
        S = np.zeros((n, 1), dtype=np.float64, order="F")
        Y = np.zeros((n, 1), dtype=np.float64, order="F")
        S[:4, 0] = [1e9, 1e10, 0.0, 1.0]
        Y[:4, 0] = [1e9, 0.0, 1e10, -50.0]
        mats.S, mats.Y = S, Y
        mats.STS, mats.STY, mats.YTY = S.T @ S, S.T @ Y, Y.T @ Y
        mats.theta = float(mats.YTY[-1, -1] / mats.STY[-1, -1])
        mats.invMfactors = form_invMfactors(mats.theta, mats.STS, mats.L, mats.D)
        is_free = np.ones(n, dtype=bool)
        is_free[0] = False

        YTZZTY, STZZTY, STAATS = _masked_grams(nx, is_free, True, mats)
        np.testing.assert_allclose(STZZTY, [[-50.0]], rtol=0.0, atol=0.0)
        K = assemble_k(YTZZTY, STZZTY, STAATS, mats.D, mats.L, mats.theta)
        check_k(K, mats.W[is_free].T, mats)

    # Case 2: ill-conditioned S_active where STS - STZZTS would lose PSD and
    # crash Cholesky in factorize_k with LinAlgError.
    a1 = np.sqrt(2.85) * (1.0 + 2.6e-7)
    a2 = -np.sqrt(2.85) * (1.0 + 5.8e-7)
    s1 = np.array([a1 * np.pi, np.pi, 1e-9, 1e-9])
    s2 = np.array([a2 * np.e, np.e, 1e-9 * np.e / np.pi, 0.0])
    y1 = np.array([0.0, 0.0, 0.0, 1.0])
    y2 = np.array([0.0, 1.0, 0.0, 0.0])
    for n in (4, 10):  # exercises both direct slicing and <25% free copy-zero branch
        mats2 = LBFGSB_MATRICES(n)
        S2 = np.zeros((n, 2), dtype=np.float64, order="F")
        Y2 = np.zeros((n, 2), dtype=np.float64, order="F")
        S2[:4, 0], S2[:4, 1] = s1, s2
        Y2[:4, 0], Y2[:4, 1] = y1, y2
        mats2.S, mats2.Y = S2, Y2
        mats2.STS, mats2.STY, mats2.YTY = S2.T @ S2, S2.T @ Y2, Y2.T @ Y2
        mats2.theta = float(mats2.YTY[-1, -1] / mats2.STY[-1, -1])
        mats2.invMfactors = form_invMfactors(mats2.theta, mats2.STS, mats2.L, mats2.D)
        is_free2 = np.zeros(n, dtype=bool)
        is_free2[0] = True

        _, _, STAATS2 = _masked_grams(nx, is_free2, True, mats2)
        assert float(np.linalg.eigvalsh(STAATS2).min()) >= 0.0

        grad = np.zeros(n)
        grad[0] = 1.0
        xbar = minimize_over_free_variables(
            np.zeros(n),
            np.zeros(n),
            is_free2,
            True,
            True,
            np.zeros(4),
            grad,
            np.full(n, -10.0),
            np.full(n, 10.0),
            mats2,
            is_check_factorizations=True,
        )
        expected = np.zeros(n)
        expected[0] = -10.0
        np.testing.assert_allclose(xbar, expected, atol=1e-12)

    # Case 3: direct call with no free variables returns exact STS
    mats3 = LBFGSB_MATRICES(4)
    mats3.S, mats3.Y = S[:4], Y[:4]
    mats3.STS = mats3.S.T @ mats3.S
    yt0, st0, sa0 = _masked_grams(nx, np.zeros(4, dtype=bool), True, mats3)
    np.testing.assert_array_equal(yt0, np.zeros((1, 1)))
    np.testing.assert_array_equal(st0, np.zeros((1, 1)))
    np.testing.assert_array_equal(sa0, mats3.STS)


def test_subspace_minimization_backtracking_branch(lib: Library) -> None:
    """Force the backtracking branch when projected Newton step is not a descent."""
    n = 4
    mats, *_ = make_problem(n, seed=2, has_ties=False)
    x = np.array([0.0, 0.0, 0.0, 0.0])
    x_cp = np.array([0.5, 0.0, 0.0, 0.0])
    # Construct a gradient so (x_proj - x) @ grad >= 0 triggers backtracking
    grad = np.array([10.0, -1.0, -1.0, -1.0])
    lb = np.full(n, -0.5)
    ub = np.full(n, 0.5)
    c = mats.W.T @ (x_cp - x)
    free, active = get_freev(x_cp, lb, ub, 0)

    mats_lib = make_problem(n, seed=2, has_ties=False)[0]
    mats_lib.S, mats_lib.Y = lib.asarray(mats.S), lib.asarray(mats.Y)
    mats_lib.reset_cache()
    xbar_ref = subspace_minimization(x, x_cp, free, active, c, grad, lb, ub, mats)
    xbar_lib = subspace_minimization(
        lib.asarray(x),
        lib.asarray(x_cp),
        free,
        active,
        c,
        lib.asarray(grad),
        lib.asarray(lb),
        lib.asarray(ub),
        mats_lib,
    )
    np.testing.assert_allclose(lib.asnumpy(xbar_lib), xbar_ref, atol=1e-10)
