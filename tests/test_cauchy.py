# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Tests of the generalized Cauchy point."""

from collections import deque
from typing import Any, Tuple

import numpy as np
import pytest
from lbfgsb import cauchy
from lbfgsb.bfgsmats import LBFGSB_MATRICES, update_lbfgs_matrices
from lbfgsb.cauchy import get_cauchy_point
from lbfgsb.types import NDArrayFloat

from .conftest import Library


def reference_cauchy_point(
    x: NDArrayFloat,
    grad: NDArrayFloat,
    lb: NDArrayFloat,
    ub: NDArrayFloat,
    B: NDArrayFloat,
) -> NDArrayFloat:
    """Follow the projected gradient path with a dense B, straight from the paper."""
    t = np.full(x.size, np.inf)
    t[grad < 0] = ((x - ub) / np.where(grad == 0, 1, grad))[grad < 0]
    t[grad > 0] = ((x - lb) / np.where(grad == 0, 1, grad))[grad > 0]

    def point(s: float) -> NDArrayFloat:
        return np.where(t <= s, np.where(grad < 0, ub, lb), x - s * grad)

    start = 0.0
    for end in [*np.unique(t[(t > 0) & np.isfinite(t)]), np.inf]:
        d = np.where(t > start, -grad, 0.0)
        z = (point(start) if start > 0 else np.where(d == 0, x, x)) - x
        slope, curvature = d @ (grad + B @ z), d @ B @ d
        if slope >= 0.0:
            break
        if -slope / curvature < end - start:
            return np.where(d == 0, x + z, point(start - slope / curvature))
        start = end
    return x + z


def make_problem(n: int, seed: int, has_ties: bool) -> Tuple[Any, ...]:
    """Return random matrices, x, gradient and bounds."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A = A @ A.T / n + 0.1 * np.eye(n)
    X = deque([rng.standard_normal(n)])
    G = deque([A @ X[0]])
    mats = LBFGSB_MATRICES(n)
    for _ in range(seed % 5):  # without any pair for the first one
        x_new = X[-1] + rng.standard_normal(n)
        mats = update_lbfgs_matrices(x_new, A @ x_new, X, G, 3, mats, False)
    x = rng.uniform(-1.0, 1.0, n)
    grad = 3.0 * rng.standard_normal(n)
    if has_ties:
        # Variables sharing a breakpoint, at their bounds, or with a null gradient
        x, grad = np.round(2.0 * x) / 2.0, np.round(grad)
    lb, ub = -np.ones(n), np.ones(n)
    lb[::7], ub[1::7] = -np.inf, np.inf
    return mats, x, grad, lb, ub


@pytest.mark.parametrize("has_ties", (False, True))
@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("n", (5, 60))
def test_exact_cauchy_point(
    lib: Library, n: int, seed: int, has_ties: bool, monkeypatch: Any
) -> None:
    """The GCP is the first local minimizer along the projected gradient path."""
    if lib.name == "jax" and seed > 4:
        pytest.skip("Too long to compile")
    monkeypatch.setattr(cauchy, "_FIRST_BLOCK_SIZE", 4)  # to use several blocks
    monkeypatch.setattr(cauchy, "_BLOCK_GROWTH", 2)
    mats, x, grad, lb, ub = make_problem(n, seed, has_ties)
    B = mats.theta * np.eye(n) - mats.W @ mats.M @ mats.W.T
    expected = reference_cauchy_point(x, grad, lb, ub, B)

    mats.S, mats.Y = lib.asarray(mats.S), lib.asarray(mats.Y)
    W = np.hstack([lib.asnumpy(mats.Y), mats.theta * lib.asnumpy(mats.S)])
    args = [lib.asarray(a) for a in (x, grad, lb, ub)]
    x_cp, c = get_cauchy_point(*args, mats, iprint=-1)
    x_cp = lib.asnumpy(x_cp)
    np.testing.assert_allclose(x_cp, expected, atol=1e-8)
    np.testing.assert_allclose(c, W.T @ (x_cp - x), atol=1e-6)
    # Bounds are reached exactly, as the free variables are deduced from it. With
    # ties, the minimizer may be a breakpoint up to rounding errors.
    for bound in (lb, ub) if not has_ties else ():
        is_close = np.isclose(x_cp, bound, rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(x_cp == bound, is_close)


def test_approx_cauchy_point(lib: Library) -> None:
    """The search stops at the first breakpoint, see Fei et al. (2014)."""
    n = 6
    x, grad = np.zeros(n), -np.arange(1.0, n + 1.0)
    lb, ub = -np.ones(n), np.ones(n)
    args = [lib.asarray(a) for a in (x, grad, lb, ub)]
    mats = LBFGSB_MATRICES(n, like=args[0])

    # theta = 1: minimizer at t=1, first breakpoint at t=1/6
    x_cp, _ = get_cauchy_point(*args, mats, iprint=-1, method="approx")
    np.testing.assert_allclose(lib.asnumpy(x_cp), -grad / 6.0)
    # theta = 10: minimizer at t=0.1
    mats.theta = 10.0
    x_cp, _ = get_cauchy_point(*args, mats, iprint=-1, method="approx")
    np.testing.assert_allclose(lib.asnumpy(x_cp), -grad / 10.0)


def test_no_feasible_descent() -> None:
    x = np.zeros(3)
    x_cp, c = get_cauchy_point(x, np.ones(3), x, x + 1.0, LBFGSB_MATRICES(3), -1)
    np.testing.assert_array_equal(x_cp, x)
    np.testing.assert_array_equal(c, 0.0)
