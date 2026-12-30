# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

import copy
import functools
import logging
import re
import warnings
from collections import deque
from typing import Any, Deque

import lbfgsb.main as main_module
import numpy as np
import pytest
from lbfgsb import InternalState, minimize_lbfgsb
from lbfgsb.main import initialize_X_and_G, is_f0_target_reached
from lbfgsb.types import NDArrayFloat
from scipy.optimize import (
    Bounds,
    LbfgsInvHessProduct,  # noqa : F401
    OptimizeResult,
    minimize,
    rosen,
    rosen_der,
)

logger: logging.Logger = logging.getLogger("L-BFGS-B")
logger.setLevel(logging.INFO)
logging.info("this is a logging test")


# Definition of some test functions
def quad(x: NDArrayFloat) -> float:
    return x.dot(x)


def grad_quad(x: NDArrayFloat) -> NDArrayFloat:
    return x


def test_is_f0_target_reached() -> None:
    istate = InternalState()
    assert istate.is_success is False
    assert istate.task_str == "START"
    assert istate.warnflag == 2

    # No changes to istate
    assert is_f0_target_reached(1e-2, 1e-3, istate) is False
    assert is_f0_target_reached(1e-2, None, istate) is False

    assert istate.is_success is False
    assert istate.task_str == "START"
    assert istate.warnflag == 2

    # Changes to istate
    assert is_f0_target_reached(1e-4, 1e-3, istate) is True

    assert istate.is_success is True
    assert istate.task_str == "CONVERGENCE: F_<=_TARGET"
    assert istate.warnflag == 0


def update_fun_def_does_nothing(
    x: NDArrayFloat,
    f0: float,
    f0_old: float,
    grad: NDArrayFloat,
    X: Deque[NDArrayFloat],
    G: Deque[NDArrayFloat],
):
    """Does nothing, just for the test"""
    return f0, f0_old, grad, G


def test_minimize_quad() -> None:
    # 1) parameters definition
    ftol = 1e-5
    gtol = 1e-5
    lb = np.array([1, 1])
    ub = np.array([np.inf, np.inf])
    bounds = np.array((lb, ub)).T
    x0 = np.array([5, 5])

    # 2) optimizaiton with our implementation
    opt_quad = minimize_lbfgsb(
        x0=x0,
        fun=quad,
        jac=grad_quad,
        bounds=bounds,
        ftol=ftol,
        gtol=gtol,
        update_fun_def=update_fun_def_does_nothing,
        logger=logger,
        iprint=1000,
        is_check_factorizations=True,
    )

    # 3) Check the results correctness
    x_opt = np.array([1, 1])
    np.testing.assert_allclose(x_opt, opt_quad.x)
    np.testing.assert_allclose(quad(x_opt), opt_quad.fun)
    np.testing.assert_allclose(grad_quad(x_opt), opt_quad.jac)

    # 4) optimizaiton with scipy implementation
    minimize(
        quad,
        x0,
        jac=grad_quad,
        bounds=bounds,
        method="l-bfgs-b",
        options={"gtol": gtol, "ftol": ftol},
    )

    # 5) comparison with scipy
    # TODO


## Second example : min Rosenbrock function


def rosenbrock(x) -> float:
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


def grad_rosenbrock(x) -> NDArrayFloat:
    g = np.empty(x.size)
    g[0] = 400 * x[0] * (x[0] ** 2 - x[1]) + 2 * (x[0] - 1)
    g[1] = 200 * (-(x[0] ** 2) + x[1])
    return g


def test_minimize_rozenbrock() -> None:
    # 1) parameters definition
    ftol = 1e-5
    gtol = 1e-5
    lb = np.array([-2, -2])
    ub = np.array([2, 2])
    bounds = np.array((lb, ub)).T
    # x0 = np.array([0.12, 0.12])
    x0 = np.array([-1, -1])

    # 2) optimizaiton with our implementation
    opt_rosenbrock = minimize_lbfgsb(
        x0=x0,
        fun=rosenbrock,
        jac=grad_rosenbrock,
        bounds=bounds,
        ftol=ftol,
        gtol=gtol,
        logger=logger,
        iprint=1000,
        is_check_factorizations=True,
    )
    x_opt = np.array([1, 1])
    np.testing.assert_allclose(x_opt, opt_rosenbrock.x, rtol=1e-3)
    np.testing.assert_allclose(
        rosenbrock(x_opt), opt_rosenbrock.fun, atol=1e-6, rtol=1.0
    )
    np.testing.assert_allclose(
        grad_rosenbrock(x_opt), opt_rosenbrock.jac, atol=1e-20, rtol=1.0
    )

    # 3) Check the results correctness

    # 4) optimizaiton with scipy implementation
    minimize(
        rosenbrock,
        x0,
        jac=grad_rosenbrock,
        bounds=bounds,
        method="l-bfgs-b",
        options={"gtol": gtol, "ftol": ftol},
    )

    # 5) comparison with scipy


def beale(x):
    return (
        (1.5 - x[0] + x[0] * x[1]) ** 2
        + (2.25 - x[0] + x[0] * x[1] ** 2) ** 2
        + (2.625 - x[0] + x[0] * x[1] ** 3) ** 2
    )


def grad_beale(x):
    y1 = x[1]
    y2 = y1 * y1
    y3 = y2 * y1
    f1 = 1.5 - x[0] + x[0] * y1
    f2 = 2.25 - x[0] + x[0] * y2
    f3 = 2.625 - x[0] + x[0] * y3

    return np.array(
        [
            2 * (y1 - 1) * f1 + 2 * (y2 - 1) * f2 + 2 * (y3 - 1) * f3,
            2 * x[0] * f1 + 4 * x[0] * y1 * f2 + 6 * x[0] * y2 * f3,
        ]
    )


def test_minimize_beale() -> None:
    # 1) parameters definition
    ftol = 1e-14
    gtol = 1e-10
    lb = -4.5 * np.ones(2)
    ub = -lb
    bounds = np.array((lb, ub)).T
    x0 = np.array([2.5, -1.3])

    # 2) optimizaiton with our implementation
    opt_res = minimize_lbfgsb(
        x0=x0,
        fun=beale,
        jac=grad_beale,
        bounds=bounds,
        ftol=ftol,
        gtol=gtol,
    )

    # 3) Check the results correctness
    x_opt = np.array([3, 0.5])
    np.testing.assert_allclose(x_opt, opt_res.x)
    np.testing.assert_allclose(beale(x_opt), opt_res.fun, atol=1e-20, rtol=1.0)
    np.testing.assert_allclose(grad_beale(x_opt), opt_res.jac, atol=1e-20, rtol=1.0)

    # 4) optimizaiton with scipy implementation
    minimize(
        beale,
        x0,
        jac=grad_beale,
        bounds=bounds,
        method="l-bfgs-b",
        options={"gtol": gtol, "ftol": ftol},
    )


def test_early_stop() -> None:
    """Early stop because of target stop criterion."""
    x0 = np.array([2.5, -1.3])
    res = minimize_lbfgsb(
        x0=x0,
        fun=quad,
        jac=grad_quad,
        ftarget=1000,
        is_check_factorizations=True,
    )

    assert res.nfev == 1
    assert res.njev == 0
    assert res.nit == 0
    assert res.success is True
    assert res.status == 0
    assert res.message == "CONVERGENCE: F_<=_TARGET"


@pytest.mark.parametrize(
    "x0, expected_msg, is_success",
    (
        (np.array([-50]), "ABNORMAL_TERMINATION_IN_LNSRCH", False),
        (np.array([2.5]), "CONVERGENCE: REL_REDUCTION_OF_F_<=_FTOL", True),
    ),
)
def test_abnormal_termination_linesearch(
    x0: NDArrayFloat, expected_msg: str, is_success
) -> None:
    """Abnormal termination."""

    def func(x: NDArrayFloat) -> float:
        with np.errstate(over="ignore"):
            return np.sum(x + np.exp(-10 * x)).item()

    def jac(x: NDArrayFloat) -> NDArrayFloat:
        with np.errstate(over="ignore"):
            return 1.0 - 10 * np.exp(-10 * x)

    res = minimize_lbfgsb(
        x0=x0,
        fun=func,
        jac=jac,
        maxls=5,
        is_check_factorizations=True,
    )
    assert res.message == expected_msg
    assert res.success is is_success


def test_checkpointing() -> None:
    # 1) parameters definition
    ftol = 1e-10
    gtol = 1e-10
    maxiter = 20
    maxfun = 20
    maxcor = 5
    lb = np.array([-2, -2])
    ub = np.array([2, 2])
    bounds = np.array((lb, ub)).T
    # x0 = np.array([0.12, 0.12])
    x0 = np.array([-1, -1])

    # 2) optimizaiton until the end
    _ = minimize_lbfgsb(
        x0=x0,
        fun=rosenbrock,
        jac=grad_rosenbrock,
        bounds=bounds,
        maxiter=maxiter,
        maxfun=maxfun,
        maxcor=maxcor,
        ftol=ftol,
        gtol=gtol,
        logger=logger,
        iprint=1000,
        is_check_factorizations=True,
    )

    # test an empty checkpoint
    istate = InternalState()
    empty_checkpoint = OptimizeResult(
        fun=0.0,
        jac=np.zeros(2),
        nfev=0,
        njev=0,
        nit=istate.nit,
        status=istate.warnflag,
        message=istate.task_str,
        x=x0,
        success=istate.is_success,
        hess_inv=LbfgsInvHessProduct(
            np.array([]).reshape(-1, 2),
            np.array([]).reshape(-1, 2),
        ),
    )

    # empty checkpoint
    _: OptimizeResult = minimize_lbfgsb(
        x0=x0,
        fun=rosenbrock,
        jac=grad_rosenbrock,
        bounds=bounds,
        maxiter=5,
        maxfun=5,
        maxcor=maxcor,
        ftol=ftol,
        gtol=gtol,
        logger=logger,
        iprint=1000,
        is_check_factorizations=True,
        checkpoint=empty_checkpoint,
    )

    # Non correct checkpoint
    wrong_ckp = copy.copy(empty_checkpoint)
    with np.errstate(divide="ignore"):
        wrong_ckp.hess_inv = LbfgsInvHessProduct(
            np.zeros((2, 3)),  # the second dim should be 2
            np.zeros((2, 3)),  # the second dim should be 2
        )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "The size of correction vector (3) does not match the size of x (2)!"
        ),
    ):
        _: OptimizeResult = minimize_lbfgsb(
            x0=x0,
            fun=rosenbrock,
            jac=grad_rosenbrock,
            bounds=bounds,
            maxiter=5,
            maxfun=5,
            maxcor=maxcor,
            ftol=ftol,
            gtol=gtol,
            logger=logger,
            iprint=1000,
            is_check_factorizations=True,
            checkpoint=wrong_ckp,
        )

    # optimization with max 10 nfev
    opt_rosenbrock2: OptimizeResult = minimize_lbfgsb(
        x0=x0,
        fun=rosenbrock,
        jac=grad_rosenbrock,
        bounds=bounds,
        maxiter=5,
        maxfun=10,
        maxcor=maxcor,
        ftol=ftol,
        gtol=gtol,
        logger=logger,
        iprint=1000,
        is_check_factorizations=True,
    )

    assert opt_rosenbrock2.nfev == 8
    # max determined by maxcor = 5
    assert opt_rosenbrock2.hess_inv.sk.shape[0] == 5  # maxcor
    assert opt_rosenbrock2.hess_inv.yk.shape[0] == 5  # maxcor
    assert opt_rosenbrock2.message == "STOP: TOTAL NO. of ITERATIONS REACHED LIMIT"

    # optimization restart with checkpointing
    with pytest.raises(
        ValueError,
        match=re.escape(
            "When 'checkpoint' is provided (L-BFGS-B restart), "
            "x0 and checkpoint.x should be equal!"
        ),
    ):
        _ = minimize_lbfgsb(
            x0=x0,
            fun=rosenbrock,
            jac=grad_rosenbrock,
            bounds=bounds,
            maxiter=maxiter,
            maxfun=maxfun,
            maxcor=maxcor,
            ftol=ftol,
            gtol=gtol,
            logger=logger,
            iprint=1000,
            checkpoint=copy.deepcopy(opt_rosenbrock2),
        )

    # should yield the same as the original optimization
    opt_rosenbrock3 = minimize_lbfgsb(
        x0=opt_rosenbrock2.x,
        fun=rosenbrock,
        jac=grad_rosenbrock,
        bounds=bounds,
        maxiter=maxiter,
        maxfun=maxfun,
        ftol=ftol,
        gtol=gtol,
        maxcor=maxcor,
        logger=logger,
        iprint=1000,
        checkpoint=opt_rosenbrock2,
    )

    assert opt_rosenbrock3.nfev == 20
    # max determined by maxcor
    assert opt_rosenbrock3.hess_inv.sk.shape[0] == 5
    assert opt_rosenbrock3.hess_inv.yk.shape[0] == 5

    # TODO: this fails while it should not. There is an issue with the checkpointing.
    # np.testing.assert_allclose(opt_rosenbrock.x, opt_rosenbrock3.x)
    # np.testing.assert_allclose(
    # opt_rosenbrock.hess_inv.sk, opt_rosenbrock3.hess_inv.sk)
    # np.testing.assert_allclose(
    # opt_rosenbrock.hess_inv.yk, opt_rosenbrock3.hess_inv.yk)

    # Already converge so should return the checkpoint
    # but with a modified approximated hessien because we changed maxcor to 3
    opt_rosenbrock4 = minimize_lbfgsb(
        x0=opt_rosenbrock3.x,
        fun=rosenbrock,
        jac=grad_rosenbrock,
        bounds=bounds,
        maxiter=maxiter,
        maxfun=maxfun,
        maxcor=3,  # update maxcor to test the reshape
        ftol=ftol,
        gtol=gtol,
        logger=logger,
        iprint=1000,
        checkpoint=opt_rosenbrock3,
    )

    assert opt_rosenbrock4.nfev == 20
    # determined by maxcor
    assert opt_rosenbrock4.hess_inv.sk.shape[0] == 3
    assert opt_rosenbrock4.hess_inv.yk.shape[0] == 3

    np.testing.assert_allclose(opt_rosenbrock3.x, opt_rosenbrock4.x)

    # Last test, we increase the maxiter and maxfun but the target provokes the stop
    opt_rosenbrock5 = minimize_lbfgsb(
        x0=opt_rosenbrock4.x,
        fun=rosenbrock,
        jac=grad_rosenbrock,
        bounds=bounds,
        maxiter=maxiter + 5,
        maxfun=maxfun + 5,
        ftarget=opt_rosenbrock4.fun + 1.0,
        maxcor=3,  # update maxcor to test the reshape
        ftol=ftol,
        gtol=gtol,
        logger=logger,
        iprint=1000,
        checkpoint=opt_rosenbrock4,
    )

    assert opt_rosenbrock5.nfev == 20
    # determined by maxcor
    assert opt_rosenbrock5.hess_inv.sk.shape[0] == 3
    assert opt_rosenbrock5.hess_inv.yk.shape[0] == 3


def test_user_callback() -> None:
    # 1) parameters definition
    ftol = 1e-10
    gtol = 1e-10
    maxiter = 20
    maxfun = 20
    maxcor = 5
    lb = np.array([-2, -2])
    ub = np.array([2, 2])
    bounds = np.array((lb, ub)).T
    # x0 = np.array([0.12, 0.12])
    x0 = np.array([-1, -1])

    def _callback(x: NDArrayFloat, opt: OptimizeResult) -> bool:
        if opt.nfev > 5:
            return True
        return False

    # 2) optimizaiton until the end
    res = minimize_lbfgsb(
        x0=x0,
        fun=rosenbrock,
        jac=grad_rosenbrock,
        bounds=bounds,
        maxiter=maxiter,
        maxfun=maxfun,
        maxcor=maxcor,
        ftol=ftol,
        gtol=gtol,
        logger=logger,
        iprint=1000,
        is_check_factorizations=True,
        callback=_callback,
    )

    assert res.nfev == 7


def test_obj_and_jac():
    def objective(x):
        return x[0] ** 2 + x[1] ** 2

    x0 = np.array([10.0, 10.0])
    bounds = [(0.0, None), (0.0, None)]

    res = minimize_lbfgsb(
        x0=x0,
        fun=objective,
        jac="2-point",
        bounds=np.array(bounds),
    )

    np.testing.assert_allclose(res.x, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(res.fun, 0.0, atol=1e-10)

    def objective_and_gradient(x):
        f = x[0] ** 2 + x[1] ** 2
        g = np.array([2 * x[0], 2 * x[1]])
        return f, g

    x0 = np.array([10.0, 10.0])

    res = minimize_lbfgsb(
        x0=x0,
        fun=objective_and_gradient,
        jac=True,
    )

    np.testing.assert_allclose(res.x, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(res.fun, 0.0, atol=1e-10)


@pytest.mark.parametrize("maxiter", (1, 2, 5, 15))
def test_initialize_X_and_G_restores_correction_pairs(maxiter: int) -> None:
    """The sequences rebuilt from a checkpoint must reproduce sk and yk."""
    res = minimize_lbfgsb(
        x0=np.full(10, -1.0),
        fun=rosen,
        jac=rosen_der,
        maxiter=maxiter,
        ftol=0.0,
        gtol=0.0,
    )
    X, G = initialize_X_and_G(res.x, res, 10)
    X.append(res.x)
    G.append(res.jac)
    np.testing.assert_allclose(np.diff(np.array(X), axis=0), res.hess_inv.sk)
    np.testing.assert_allclose(np.diff(np.array(G), axis=0), res.hess_inv.yk)


def test_stepwise_restarts_match_single_run() -> None:
    """Restarting from a checkpoint at every iteration must not change the path."""
    solve = functools.partial(
        minimize_lbfgsb,
        fun=rosen,
        jac=rosen_der,
        ftol=0.0,
        gtol=0.0,
    )
    x0 = np.full(10, -1.0)
    ref = solve(x0=x0, maxiter=40)
    ckp = None
    x = x0
    for k in range(1, 41):
        ckp = solve(x0=x, checkpoint=ckp, maxiter=k)
        x = ckp.x
    np.testing.assert_allclose(ckp.fun, ref.fun, rtol=1e-6)
    np.testing.assert_allclose(ckp.x, ref.x, rtol=1e-6, atol=1e-8)


def test_past_gradients_modified_by_update_fun_def(monkeypatch) -> None:
    """The matrices must be consistent with the sequence given by update_fun_def."""
    original = main_module.update_lbfgs_matrices
    n_checks = 0

    def checked_update(xk, gk, X, G, *args, **kwargs):
        nonlocal n_checks
        mats = original(xk, gk, X, G, *args, **kwargs)
        np.testing.assert_allclose(mats.Y.T, np.diff(np.array(G), axis=0), atol=1e-10)
        np.testing.assert_allclose(mats.S.T, np.diff(np.array(X), axis=0), atol=1e-10)
        n_checks += 1
        return mats

    monkeypatch.setattr(main_module, "update_lbfgs_matrices", checked_update)

    weight = 10.0
    target = np.linspace(-1.0, 1.0, 8)
    scale = np.linspace(1.0, 50.0, 8)

    def fun(x):
        return 0.5 * (scale * (x - target)) @ (x - target) + 0.5 * weight * x @ x

    def jac(x):
        return scale * (x - target) + weight * x

    def update_fun_def(x, f0, f0_old, grad, X, G):
        # The weight of the regularization decreases
        nonlocal weight
        change = -0.5 * weight if weight > 0.1 else 0.0
        weight += change
        G = deque([g + change * past_x for past_x, g in zip(X, G)])
        return f0 + 0.5 * change * x @ x, f0_old, grad + change * x, G

    res = minimize_lbfgsb(
        x0=np.full(8, 3.0),
        fun=fun,
        jac=jac,
        update_fun_def=update_fun_def,
        ftol=0.0,
        gtol=1e-8,
    )
    assert n_checks > 5
    np.testing.assert_allclose(res.x, scale * target / (scale + weight), atol=1e-7)


@pytest.mark.parametrize("name", ("update_lbfgs_matrices", "minimize_over_free"))
def test_restart_when_a_factorization_fails(name: str, monkeypatch) -> None:
    """The memory is refreshed instead of raising an exception."""
    if name == "minimize_over_free":
        name = "minimize_over_free_variables"
    original = getattr(main_module, name)
    n_calls = 0

    def fail_once(*args, **kwargs):
        nonlocal n_calls
        n_calls += 1
        if n_calls == 5:
            raise np.linalg.LinAlgError("not positive definite")
        return original(*args, **kwargs)

    monkeypatch.setattr(main_module, name, fail_once)
    res = minimize_lbfgsb(
        x0=np.full(4, -1.2),
        fun=rosen,
        jac=rosen_der,
        ftol=0.0,
        gtol=1e-8,
        maxiter=200,
    )
    assert n_calls > 5
    np.testing.assert_allclose(res.x, 1.0, atol=1e-6)


def test_never_evaluated_out_of_bounds() -> None:
    lb, ub = -0.7, 0.85
    n = 30

    def fun(x):
        assert (x >= lb).all() and (x <= ub).all()
        return rosen(x)

    for seed in range(5):
        x0 = np.random.default_rng(seed).uniform(lb, ub, n)
        res = minimize_lbfgsb(
            x0=x0,
            fun=fun,
            jac=rosen_der,
            bounds=Bounds(np.full(n, lb), np.full(n, ub)),
            maxiter=300,
            ftol=1e-13,
        )
        ref = minimize(
            rosen, x0, jac=rosen_der, bounds=[(lb, ub)] * n, method="L-BFGS-B"
        )
        assert res.fun < ref.fun + 1e-3
        assert res.nfev < 1.5 * ref.nfev + 10


def test_wrong_cauchy_method() -> None:
    with pytest.raises(ValueError, match="`cauchy_method` must be one of"):
        minimize_lbfgsb(
            x0=np.ones(2),
            fun=rosen,
            jac=rosen_der,
            cauchy_method="other",  # ty: ignore[invalid-argument-type]
        )


def test_x0_as_list_and_not_modified() -> None:
    x0 = np.array([-1.0, 2.0])
    res = minimize_lbfgsb(x0=x0, fun=rosen, jac=rosen_der, maxiter=5)
    np.testing.assert_array_equal(x0, [-1.0, 2.0])
    res2 = minimize_lbfgsb(x0=[-1, 2], fun=rosen, jac=rosen_der, maxiter=5)
    np.testing.assert_array_equal(res.x, res2.x)


def test_last_iteration_is_counted() -> None:
    """The number of iterations is the same as SciPy when stopped by ftol."""
    scale = np.linspace(1.0, 20.0, 6)
    n_calls = 0

    def callback(x, state) -> bool:
        nonlocal n_calls
        n_calls += 1
        return False

    def fun(x):
        return 0.5 * (scale * x) @ x - x.sum()

    def jac(x):
        return scale * x - 1.0

    x0 = np.full(6, 3.0)
    res = minimize_lbfgsb(
        x0=x0, fun=fun, jac=jac, ftol=1e-6, gtol=0.0, callback=callback
    )
    ref = minimize(
        fun, x0, jac=jac, method="L-BFGS-B", options={"ftol": 1e-6, "gtol": 0.0}
    )
    assert "REL_REDUCTION_OF_F" in res.message
    assert (res.nit, res.nfev) == (ref.nit, ref.nfev)
    assert res.nit == n_calls + 1

    # Same status if the limit is reached at the same time
    again = minimize_lbfgsb(
        x0=x0, fun=fun, jac=jac, ftol=1e-6, gtol=0.0, maxiter=res.nit
    )
    assert again.message == res.message


def test_is_use_numba_jit_is_deprecated() -> None:
    kwargs: Any = dict(x0=np.full(4, -1.2), fun=rosen, jac=rosen_der, maxiter=10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = minimize_lbfgsb(**kwargs)
    for value in (True, False):
        with pytest.warns(DeprecationWarning, match="`is_use_numba_jit` is deprecated"):
            res = minimize_lbfgsb(is_use_numba_jit=value, **kwargs)
        np.testing.assert_array_equal(res.x, ref.x)


@pytest.mark.parametrize("problem", ("quadratic_boxed", "quadratic_partial", "rosen"))
def test_end_to_end_numpy_vs_generic_and_scipy_parity(
    problem: str, monkeypatch: Any
) -> None:
    """End-to-end NumPy fast paths match the generic backend and SciPy L-BFGS-B."""
    import sys

    from lbfgsb import backend as backend_module

    from . import fake_cupy

    monkeypatch.setattr(backend_module, "_REGISTRY", [*backend_module._REGISTRY])
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    backend_module.register_backend(backend_module._make_cupy_backend())

    n = 300  # large enough to exercise argpartition & Gram complements
    rng = np.random.default_rng(7)
    if problem.startswith("quadratic"):
        a = np.logspace(0.0, 2.5, n)
        b = 5.0 * rng.standard_normal(n)
        x0 = rng.uniform(-0.3, 0.4, n)
        bounds = np.empty((n, 2))
        if problem == "quadratic_boxed":
            bounds[:] = -0.3, 0.4
        else:
            bounds[:] = -np.inf, np.inf
            bounds[::5] = -0.3, 0.4

        def fun_np(x):
            ax = a * x
            return float(np.sum(x * (0.5 * ax - b))), ax - b

        a_cp, b_cp = fake_cupy.asarray(a), fake_cupy.asarray(b)

        def fun_cp(x):
            ax = a_cp * x
            return fake_cupy.sum(x * (0.5 * ax - b_cp)), ax - b_cp
    else:
        x0 = rng.uniform(-1.5, 0.8, n)
        bounds = np.empty((n, 2))
        bounds[:] = -2.0, 0.8

        def fun_np(x):
            return float(rosen(x)), rosen_der(x)

        zero_cp = fake_cupy.asarray(np.zeros(1))

        def fun_cp(x):
            head = x[:-1]
            a_r = x[1:] - head * head
            b_r = 1.0 - head
            grad = fake_cupy.concatenate(
                [zero_cp, 200.0 * a_r]
            ) - fake_cupy.concatenate([400.0 * head * a_r + 2.0 * b_r, zero_cp])
            return fake_cupy.sum(100.0 * a_r * a_r + b_r * b_r), grad

    res_np = minimize_lbfgsb(
        x0=x0,
        fun=fun_np,
        jac=True,
        bounds=bounds,
        maxiter=25,
        ftol=0.0,
        gtol=1e-6,
        is_check_factorizations=True,
    )
    res_cp = minimize_lbfgsb(
        x0=fake_cupy.asarray(x0),
        fun=fun_cp,
        jac=True,
        bounds=bounds,
        maxiter=25,
        ftol=0.0,
        gtol=1e-6,
    )
    res_sp = minimize(
        fun_np,
        x0,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 25, "ftol": 0.0, "gtol": 1e-6},
    )

    assert (res_np.nit, res_np.nfev, res_np.njev) == (
        res_cp.nit,
        res_cp.nfev,
        res_cp.njev,
    )
    np.testing.assert_allclose(res_np.fun, res_cp.fun, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        res_np.x, fake_cupy.asnumpy(res_cp.x), rtol=1e-7, atol=1e-8
    )
    np.testing.assert_allclose(res_np.fun, res_sp.fun, rtol=1e-3, atol=1e-3)
