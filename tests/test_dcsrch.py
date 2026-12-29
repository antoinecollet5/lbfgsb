# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Compare the pure-Python Moré-Thuente search with SciPy's implementation."""

import math
from typing import Callable, List, Tuple

import numpy as np
import pytest
from lbfgsb.dcsrch import DcsrchState, dcsrch

DCSRCH = pytest.importorskip(
    "scipy.optimize._dcsrch", reason="needs scipy>=1.12"
).DCSRCH

Func = Callable[[float], float]


def _make_phi(rng: np.random.Generator) -> Tuple[Func, Func]:
    kind = int(rng.integers(0, 6))
    a, b, c = rng.uniform(0.1, 5), rng.uniform(-3, 3), rng.uniform(0.5, 20)
    if kind == 0:
        return (lambda s: 0.5 * c * (s - a) ** 2 - b * s), (lambda s: c * (s - a) - b)
    if kind == 1:
        return (
            (lambda s: math.sin(c * s) + 0.1 * s * s - b * s),
            (lambda s: c * math.cos(c * s) + 0.2 * s - b),
        )
    if kind == 2:
        return (lambda s: s**4 - c * s**2 + b * s), (lambda s: 4 * s**3 - 2 * c * s + b)
    if kind == 3:
        return (lambda s: math.exp(a * s) - c * s), (lambda s: a * math.exp(a * s) - c)
    if kind == 4:
        return (
            (lambda s: -s * math.exp(-a * s) + 0.01 * s * s),
            (lambda s: -math.exp(-a * s) * (1 - a * s) + 0.02 * s),
        )

    def f(s: float) -> float:
        return 100 * (a * s - (1 - s) ** 2) ** 2 + (1 - s) ** 2

    def g(s: float) -> float:
        return 200 * (a * s - (1 - s) ** 2) * (a + 2 * (1 - s)) - 2 * (1 - s)

    return f, g


def _steps_scipy(f, g, stp0, ftol, gtol, xtol, stpmax) -> Tuple[List[float], str]:
    ls = DCSRCH(f, g, ftol, gtol, xtol, 0.0, stpmax)
    task, stp, steps = b"START", stp0, []
    fv, gv = f(0.0), g(0.0)
    for _ in range(40):
        stp, _, _, task = ls._iterate(stp, fv, gv, task)
        if task[:2] != b"FG":
            break
        steps.append(float(stp))
        fv, gv = f(stp), g(stp)
    return steps, {b"CONV": "CONV", b"WARN": "WARN", b"ERROR": "ERROR"}.get(
        task[:4], task[:2].decode()
    )


def _steps_lbfgsb(f, g, stp0, ftol, gtol, xtol, stpmax) -> Tuple[List[float], str]:
    state = DcsrchState()
    stp, _, _, task = dcsrch(stp0, f(0.0), g(0.0), ftol, gtol, xtol, 0.0, stpmax, state)
    steps = [stp] if task == "FG" else []
    for _ in range(40):
        if task != "FG":
            break
        stp, _, _, task = dcsrch(
            stp, f(stp), g(stp), ftol, gtol, xtol, 0.0, stpmax, state
        )
        if task == "FG":
            steps.append(float(stp))
    return steps, task


@pytest.mark.parametrize("seed", range(5))
def test_dcsrch_matches_scipy(seed: int) -> None:
    """Same trial steps and same final status as SciPy on random 1-D problems."""
    rng = np.random.default_rng(seed)
    n_checked = 0
    while n_checked < 150:
        f, g = _make_phi(rng)
        if g(0.0) >= 0.0:
            continue
        ftol = 10 ** rng.uniform(-4, -1)
        gtol = rng.uniform(1.5 * ftol, 0.95)
        xtol = 10 ** rng.uniform(-3, -0.5)
        stp0 = 10 ** rng.uniform(-2, 1)
        stpmax = 10 ** rng.uniform(0.5, 3)
        ref, ref_task = _steps_scipy(f, g, stp0, ftol, gtol, xtol, stpmax)
        got, got_task = _steps_lbfgsb(f, g, stp0, ftol, gtol, xtol, stpmax)
        assert got_task == ref_task
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)
        n_checked += 1
