# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

import re
from contextlib import nullcontext as does_not_raise

import numpy as np
import pytest
from lbfgsb.benchmarks import rosenbrock, rosenbrock_grad
from lbfgsb.scalar_function import FD_METHODS, ScalarFunction, prepare_scalar_function


@pytest.mark.parametrize(
    "grad, exception",
    (
        (rosenbrock_grad, does_not_raise()),
        ("2-point", does_not_raise()),
        ("3-point", does_not_raise()),
        ("cs", does_not_raise()),
        (
            None,
            pytest.raises(
                ValueError,
                match=re.escape(
                    f"`grad` must be either callable or one of {FD_METHODS}."
                ),
            ),
        ),
        (
            "something_weird",
            pytest.raises(
                ValueError,
                match=re.escape(
                    f"`grad` must be either callable or one of {FD_METHODS}."
                ),
            ),
        ),
    ),
)
def test_ScalarFunction(grad, exception) -> None:
    with exception:
        ScalarFunction(rosenbrock, np.array([0.0, 5.0]), grad, 0.1, (-9.0, 9.0), 0.1)


@pytest.mark.parametrize(
    "jac, exception",
    (
        (rosenbrock_grad, does_not_raise()),
        ("2-point", does_not_raise()),
        ("3-point", does_not_raise()),
        ("cs", does_not_raise()),
        (None, does_not_raise()),
        (
            "something_weird",
            pytest.raises(
                ValueError,
                match=(
                    "jac must be callable, bool, None, or one of"
                    " ['2-point', '3-point', 'cs']."
                ),
            ),
        ),
    ),
)
def test_scalar_function(jac, exception) -> None:
    with exception:
        sf = prepare_scalar_function(rosenbrock, np.array([0.0, 5.0]), jac)
        sf.fun(np.array([0.0, 10.0]))
        sf.grad(np.array([12.0, 10.0]))


def test_scalar_function_numpy() -> None:
    def wrapper(x):
        return np.array(rosenbrock(x))

    sf = prepare_scalar_function(wrapper, np.array([0.0, 5.0]), "cs")
    sf.fun(np.array([0.0, 10.0]))


def test_scalar_function_str() -> None:
    def wrapper(x):
        return [[2.0], []]

    sf = prepare_scalar_function(wrapper, np.array([0.0, 5.0]), "cs")
    with pytest.raises(
        ValueError,
        match="The user-provided objective function must return a scalar value.",
    ):
        sf.fun(np.array([0.0, 10.0]))


def test_memoized_and_jac_true_grad_before_fun() -> None:
    """Test MemoizedObjectiveAndGradient directly and grad-before-fun with jac=True."""
    from lbfgsb.scalar_function import MemoizedObjectiveAndGradient

    calls = 0

    def fg(x):
        nonlocal calls
        calls += 1
        x = x.copy()
        f = float(np.sum(x * x))
        g = 2.0 * x
        x[0] = -999.0  # ensure caller's x is protected
        return f, g

    memo = MemoizedObjectiveAndGradient(fg)
    x0 = np.array([1.0, 2.0])
    assert memo.fun(x0) == 5.0
    np.testing.assert_array_equal(memo.grad(x0), [2.0, 4.0])
    assert calls == 1
    assert x0[0] == 1.0

    # Calling grad() before fun() on prepare_scalar_function(..., jac=True)
    calls = 0
    sf = prepare_scalar_function(fg, x0, jac=True)
    g = sf.grad(x0)
    np.testing.assert_array_equal(g, [2.0, 4.0])
    assert sf.ngev == 1 and sf.nfev == 0 and calls == 1
    f = sf.fun(x0)
    assert f == 5.0
    assert sf.nfev == 1 and sf.ngev == 1 and calls == 1
