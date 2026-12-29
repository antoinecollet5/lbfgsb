# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Test the benchmark functions and their gradients."""

from typing import Callable

import numdifftools as nd
import numpy as np
import pytest
from lbfgsb import (
    ackley,
    ackley_grad,
    beale,
    beale_grad,
    griewank,
    griewank_grad,
    quartic,
    quartic_grad,
    rastrigin,
    rastrigin_grad,
    rosenbrock,
    rosenbrock_grad,
    sphere,
    sphere_grad,
    styblinski_tang,
    styblinski_tang_grad,
)


@pytest.mark.parametrize(
    "function,gradient",
    (
        (ackley, ackley_grad),
        (beale, beale_grad),
        (griewank, griewank_grad),
        (quartic, quartic_grad),
        (rastrigin, rastrigin_grad),
        (rosenbrock, rosenbrock_grad),
        (sphere, sphere_grad),
        (styblinski_tang, styblinski_tang_grad),
    ),
)
def test_benchmark_functions(function: Callable, gradient: Callable) -> None:
    """Test the functions and their gradient."""
    x = np.array([7.0, 1.0, 2.0, 3.0, 9.0])

    np.testing.assert_allclose(
        gradient(x),
        np.asarray(nd.Gradient(function, step=1e-5)(x)),
        atol=1e-5,
        rtol=1e-5,
    )


def test_multidim_rosenbrock() -> None:
    x0 = np.array([-0.8, -1])  # The initial guess

    n = 1000
    x0_large = np.repeat(x0, n).reshape(2, -1)

    values = rosenbrock(x0_large)
    assert np.size(values) == n

    grads = rosenbrock_grad(x0_large)
    assert np.shape(grads) == np.shape(x0_large)

    # Test the equality
    np.testing.assert_allclose(values, np.repeat(rosenbrock(x0), n))
    np.testing.assert_allclose(grads, np.repeat(rosenbrock_grad(x0), n).reshape(2, -1))

    np.testing.assert_allclose(
        rosenbrock_grad(x0),
        np.asarray(nd.Gradient(rosenbrock, step=1e-5)(x0)),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("n", (2, 5))
@pytest.mark.parametrize(
    "function,gradient",
    (
        (ackley, ackley_grad),
        (griewank, griewank_grad),
        (quartic, quartic_grad),
        (rastrigin, rastrigin_grad),
        (rosenbrock, rosenbrock_grad),
        (sphere, sphere_grad),
        (styblinski_tang, styblinski_tang_grad),
    ),
)
def test_gradient_at_random_points(
    function: Callable, gradient: Callable, n: int
) -> None:
    """Periodic terms have no influence for integers, contrary to the previous test."""
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.uniform(-2.0, 2.0, n)
        expected = np.asarray(nd.Gradient(function, step=1e-5)(x))
        np.testing.assert_allclose(gradient(x), expected, atol=1e-5, rtol=1e-5)


def test_ackley_grad_at_minimum() -> None:
    np.testing.assert_array_equal(ackley_grad(np.zeros(3)), 0.0)
