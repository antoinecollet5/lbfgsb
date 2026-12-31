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


@pytest.mark.parametrize(
    "mode", ("unconstrained", "partial_sparse", "partial_half", "boxed", "ties")
)
@pytest.mark.parametrize("n_updates", (0, 5))
def test_cauchy_numpy_large_and_backend_parity(
    mode: str, n_updates: int, monkeypatch: Any
) -> None:
    """Verify NumPy CPU fast path (argpartition & separable M=0) matches generic."""
    import logging
    import sys

    from lbfgsb import backend as backend_module

    from . import fake_cupy

    monkeypatch.setattr(backend_module, "_REGISTRY", [*backend_module._REGISTRY])
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    backend_module.register_backend(backend_module._make_cupy_backend())

    n = 400  # > _NUMPY_SORT_THRESHOLD (256) so argpartition path is exercised
    rng = np.random.default_rng(100 + n_updates)
    a = np.logspace(0.0, 2.0, n)
    X: deque = deque([rng.standard_normal(n)])
    G: deque = deque([a * X[0]])
    mats_np = LBFGSB_MATRICES(n)
    for _ in range(n_updates):
        x_new = X[-1] + rng.standard_normal(n) * 0.1
        mats_np = update_lbfgs_matrices(x_new, a * x_new, X, G, 4, mats_np, False)

    x = rng.uniform(-0.8, 0.8, n)
    grad = 8.0 * rng.standard_normal(n)
    lb = np.full(n, -np.inf)
    ub = np.full(n, np.inf)
    if mode == "partial_sparse":
        lb[::10], ub[::10] = -0.9, 0.9
    elif mode == "partial_half":
        lb[::2], ub[::2] = -0.9, 0.9
    elif mode == "boxed":
        lb[:], ub[:] = -0.9, 0.9
    elif mode == "ties":
        x = np.round(2.0 * x) / 2.0
        grad = np.round(grad)
        lb[:], ub[:] = -1.0, 1.0
        lb[::5], ub[1::5] = -np.inf, np.inf

    # Compare NumPy fast path against generic (fake_cupy) backend
    mats_cp = LBFGSB_MATRICES(n)
    mats_cp.S = fake_cupy.asarray(mats_np.S)
    mats_cp.Y = fake_cupy.asarray(mats_np.Y)
    mats_cp.STS = mats_np.STS.copy()
    mats_cp.STY = mats_np.STY.copy()
    mats_cp.YTY = mats_np.YTY.copy()
    mats_cp.invMfactors = mats_np.invMfactors
    mats_cp.theta = mats_np.theta

    logger = logging.getLogger("test_cauchy_parity")
    iprint = 100 if mode == "boxed" else -1
    x_cp_np, c_np = get_cauchy_point(
        x, grad, lb, ub, mats_np, iprint=iprint, logger=logger
    )
    x_cp_cp, c_cp = get_cauchy_point(
        fake_cupy.asarray(x),
        fake_cupy.asarray(grad),
        fake_cupy.asarray(lb),
        fake_cupy.asarray(ub),
        mats_cp,
        iprint=-1,
    )
    x_cp_cp_host = fake_cupy.asnumpy(x_cp_cp)

    np.testing.assert_allclose(x_cp_np, x_cp_cp_host, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(c_np, c_cp, rtol=1e-10, atol=1e-10)
    if mode != "ties":
        active_np = (x_cp_np == lb) | (x_cp_np == ub)
        active_cp = (x_cp_cp_host == lb) | (x_cp_cp_host == ub)
        np.testing.assert_array_equal(active_np, active_cp)

    # Also verify against dense reference_cauchy_point
    B = mats_np.theta * np.eye(n) - mats_np.W @ mats_np.M @ mats_np.W.T
    expected = reference_cauchy_point(x, grad, lb, ub, B)
    np.testing.assert_allclose(x_cp_np, expected, rtol=1e-8, atol=1e-8)


def test_cauchy_edge_cases_numpy() -> None:
    """Verify non-finite gradients, integer bounds, and all-breakpoints-passed."""
    n = 10
    mats = LBFGSB_MATRICES(n)
    x = np.zeros(n)
    lb = np.full(n, -1)  # integer bounds
    ub = np.full(n, 1)

    # NaN gradient returns x unchanged and zero c
    grad_nan = np.ones(n)
    grad_nan[3] = np.nan
    x_cp, c = get_cauchy_point(x, grad_nan, lb, ub, mats, iprint=-1)
    np.testing.assert_array_equal(x_cp, x)
    np.testing.assert_array_equal(c, 0.0)

    # All bounded variables hit bounds before 1/theta (F_star == 0 fallback path)
    grad_big = np.full(n, 100.0)
    x_cp_all, _ = get_cauchy_point(x, grad_big, lb, ub, mats, iprint=-1)
    np.testing.assert_allclose(x_cp_all, -1.0)

    # All bounded variables hit bounds while 1 variable is unbounded
    lb_mix = np.full(n, -1.0)
    lb_mix[-1] = -np.inf
    ub_mix = np.full(n, 1.0)
    grad_mix = np.full(n, 100.0)
    grad_mix[-1] = 1.0
    mats_mix, _, _, _, _ = make_problem(n, seed=3, has_ties=False)
    x_cp_mix, c_mix = get_cauchy_point(x, grad_mix, lb_mix, ub_mix, mats_mix, iprint=-1)
    B = mats_mix.theta * np.eye(n) - mats_mix.W @ mats_mix.M @ mats_mix.W.T
    expected = reference_cauchy_point(x, grad_mix, lb_mix, ub_mix, B)
    np.testing.assert_allclose(x_cp_mix, expected, atol=1e-8)
    np.testing.assert_allclose(c_mix, mats_mix.W.T @ (x_cp_mix - x), atol=1e-6)


@pytest.mark.parametrize("sign_y", (1.0, -1.0))
def test_cauchy_tied_breakpoints_straddling_argpartition_blocks(
    sign_y: float, monkeypatch: Any
) -> None:
    """Tied breakpoints straddling block boundaries never stop on dt == 0 intervals."""
    import sys

    from lbfgsb import backend as backend_module

    from . import fake_cupy

    monkeypatch.setattr(backend_module, "_REGISTRY", [*backend_module._REGISTRY])
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    backend_module.register_backend(backend_module._make_cupy_backend())

    n = 400  # > _NUMPY_SORT_THRESHOLD (256) so argpartition splits the 300-tie group
    s0 = np.zeros(n)
    y0 = np.zeros(n)
    s0[0:10] = 1.0
    y0[0:10] = 1.0
    s0[10:160] = 0.0
    y0[10:160] = sign_y * 0.2
    s0[160:310] = 0.0
    y0[160:310] = -sign_y * 0.2
    X: deque = deque([np.zeros(n)])
    G: deque = deque([np.zeros(n)])
    mats = update_lbfgs_matrices(s0, y0, X, G, 3, LBFGSB_MATRICES(n), False)

    tau = 0.99 / mats.theta
    x = np.zeros(n)
    lb = np.full(n, -1e6)
    ub = np.full(n, 1e6)
    grad = np.zeros(n)
    grad[0:10] = -100.0
    ub[0:10] = 5.0
    grad[10:310] = 50.0
    lb[10:310] = -50.0 * tau  # 300 tied breakpoints at tau
    grad[310:] = 20.0
    lb[310:] = -40.0

    B = mats.theta * np.eye(n) - mats.W @ mats.M @ mats.W.T
    expected = reference_cauchy_point(x, grad, lb, ub, B)

    # Verify both NumPy CPU fast path and generic non-NumPy (_block_kernel) path
    x_cp_np, c_np = get_cauchy_point(x, grad, lb, ub, mats, iprint=-1)
    np.testing.assert_allclose(x_cp_np, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(c_np, mats.W.T @ (x_cp_np - x), rtol=1e-10, atol=1e-10)

    mats_cp = LBFGSB_MATRICES(n)
    mats_cp.S = fake_cupy.asarray(mats.S)
    mats_cp.Y = fake_cupy.asarray(mats.Y)
    mats_cp.STS = mats.STS.copy()
    mats_cp.STY = mats.STY.copy()
    mats_cp.YTY = mats.YTY.copy()
    mats_cp.invMfactors = mats.invMfactors
    mats_cp.theta = mats.theta
    x_cp_cp, c_cp = get_cauchy_point(
        fake_cupy.asarray(x),
        fake_cupy.asarray(grad),
        fake_cupy.asarray(lb),
        fake_cupy.asarray(ub),
        mats_cp,
        iprint=-1,
    )
    np.testing.assert_allclose(
        fake_cupy.asnumpy(x_cp_cp), expected, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(c_cp, c_np, rtol=1e-10, atol=1e-10)
