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
