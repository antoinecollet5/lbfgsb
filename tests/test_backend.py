# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Tests of the array backends, and of the solver with each of them."""

import pickle
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any, Callable, Tuple

import numpy as np
import pytest
from lbfgsb import backend as backend_module
from lbfgsb import get_grad_projection_inf_norm, minimize_lbfgsb
from lbfgsb.backend import NumpyBackend, get_backend, register_backend
from scipy.optimize import OptimizeResult

from . import fake_cupy
from .conftest import Library, import_library

N = 40


def quad_problem(lib: Library, seed: int = 0) -> Tuple[Callable, Callable, Any]:
    """Return an ill-conditioned quadratic function, its gradient and its bounds."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    A = lib.asarray((q * np.geomspace(1.0, 1e3, N)) @ q.T)
    b = lib.asarray(5.0 * rng.standard_normal(N))
    bounds = np.stack([np.full(N, -0.3), np.full(N, 0.4)], axis=1)
    bounds[::5] = np.nan  # no bound
    dot = get_backend(A).dot
    return (
        lambda x: 0.5 * dot(x, dot(A, x)) - dot(b, x),
        lambda x: dot(A, x) - b,
        bounds,
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_backend_is_inferred(lib: Library) -> None:
    a = lib.asarray(np.ones(3))
    nx = get_backend(a, None, a)
    assert nx.__name__ == lib.name
    assert nx.is_numpy == (lib.name == "numpy")
    assert repr(nx) == f"<Backend: {lib.name}>"


def test_get_backend_errors(lib: Library) -> None:
    with pytest.raises(ValueError, match="At least one non-None array"):
        get_backend(None)
    with pytest.raises(TypeError, match="No registered backend"):
        get_backend([1.0, 2.0])
    if lib.name != "numpy":
        with pytest.raises(TypeError, match="No registered backend"):
            get_backend(lib.asarray(np.ones(3)), np.ones(3))


def test_import_does_not_load_optional_array_libraries() -> None:
    """``import lbfgsb`` must not import other libraries (slow, GPU initialization)."""
    code = (
        "import sys, lbfgsb;"
        "print([m for m in ('cupy', 'jax', 'torch', 'tensorflow') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, check=True
    )
    assert out.stdout.decode().strip() == "[]"


def test_register_backend_for_a_numpy_subclass(monkeypatch: Any) -> None:
    """The backend with the most specific type is used."""

    class MyArray(np.ndarray):
        pass

    class MyBackend(NumpyBackend):
        __name__ = "custom"
        __type__ = MyArray
        n_calls = 0

        @property
        def is_numpy(self) -> bool:
            return False

        def as_float_vector(self, a: Any) -> Any:
            return np.asarray(a, dtype=float).view(MyArray)

        def from_numpy(self, a: Any, like: Any) -> Any:
            return super().from_numpy(a, like).view(MyArray)

        def call(self, kernel: Any, *args: Any) -> Any:
            type(self).n_calls += 1
            return super().call(kernel, *args)

    monkeypatch.setattr(backend_module, "_REGISTRY", [*backend_module._REGISTRY])
    monkeypatch.setattr(backend_module, "_LAZY_BACKENDS", {})
    register_backend(MyBackend())
    register_backend(MyBackend())  # replaces the first one
    assert [b.__name__ for b in backend_module._REGISTRY].count("custom") == 1

    x0 = np.full(4, -1.2).view(MyArray)
    assert get_backend(x0).__name__ == "custom"
    assert get_backend(np.ones(3)).__name__ == "numpy"

    res = minimize_lbfgsb(x0=x0, fun=lambda x: x @ x, jac=lambda x: 2.0 * x)
    assert MyBackend.n_calls > 0
    assert isinstance(res.x, MyArray)
    np.testing.assert_allclose(res.x, 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def test_operations(lib: Library) -> None:
    """All operations give the same result as NumPy."""
    a_np = np.array([3.0, -1.0, 2.0, np.inf, 2.0])
    M_np = np.arange(6.0).reshape(3, 2)
    a, M = lib.asarray(a_np), lib.asarray(M_np)
    nx = get_backend(a)

    def check(value: Any, expected: Any) -> None:
        assert nx.is_array(value) or np.ndim(expected) == 0
        np.testing.assert_array_equal(lib.asnumpy(value), expected)

    check(nx.where(a > 2.0, a, 0.0), [3.0, 0.0, 0.0, np.inf, 0.0])
    check(nx.abs(a), np.abs(a_np))
    check(nx.isfinite(a), np.isfinite(a_np))
    check(nx.max(a), np.inf)
    check(nx.clip(M, M * 0.0 + 1.0, M * 0.0 + 4.0), M_np.clip(1.0, 4.0))
    check(nx.min(a), -1.0)
    check(nx.any(a > 2.0), True)
    check(nx.all(a > 2.0), False)
    check(nx.sum(M), 15.0)
    check(nx.sum(M, axis=1), M_np.sum(axis=1))
    check(nx.cumsum(M, axis=0), M_np.cumsum(axis=0))
    check(nx.argmax(a < 3.0), 1)  # first True
    check(nx.argsort(a)[:1], [1])
    check(nx.flatnonzero(a == 2.0), [2, 4])
    check(nx.concatenate([M, M], axis=1), np.hstack([M_np, M_np]))
    check(nx.zeros_like(a), np.zeros(5))
    check(nx.copy(a), a_np)
    check(nx.as_float_vector(lib.asarray(np.array([1, 2]))), [1.0, 2.0])
    check(nx.from_numpy([1.0, 2.0], a), [1.0, 2.0])
    assert nx.eps(a) == np.finfo(float).eps
    assert nx.array_equal(a, a)
    assert nx.array_equal(a, nx.copy(a))
    assert not nx.array_equal(a, a[:2])
    assert not nx.array_equal(a, nx.zeros_like(a))

    v, w = lib.asarray(np.array([1.0, 2.0, 3.0])), lib.asarray(np.array([1.0, 2.0]))
    v_np, w_np = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0])
    check(nx.dot(v, v), 14.0)
    check(nx.dot(M, w), M_np @ w_np)
    check(nx.dot(v, M), v_np @ M_np)
    check(nx.tdot(M, v), M_np.T @ v_np)
    check(nx.tdot(M, M), M_np.T @ M_np)
    check(nx.dot(nx.tdot(M, M), nx.tdot(M, M)), (M_np.T @ M_np) @ (M_np.T @ M_np))
    check(nx.take(M, nx.argsort(-v)[:2]), M_np[[2, 1]])
    check(nx.ravel(M), M_np.ravel())

    packed = nx.pack(a, nx.any(a > 2.0), M, a[0])
    is_any, M_host, a0 = nx.unpack(packed, (), (3, 2), ())
    assert (is_any, a0) == (1.0, 3.0)
    assert type(a0) is float and type(M_host) is np.ndarray
    np.testing.assert_array_equal(M_host, M_np)


def test_numpy_pack_unpack_and_array_equal_edge_cases() -> None:
    """Verify tuple fast-path, regrouping, raw-array fallback, and array_equal."""
    nx = backend_module.get_numpy_backend()
    v1 = np.array([1.0, 2.0])
    v2 = np.array([3.0, 4.0])

    # Prefix unpack with 0-d numpy array and scalar
    packed_prefix = nx.pack(v1, np.array(5.0), True, v1)
    s0, s1 = nx.unpack(packed_prefix, (), ())
    assert s0 == 5.0 and s1 == 1.0

    # Regrouped shapes: two (2,) vectors unpacked as one (4,) vector
    packed_pair = nx.pack(v1, v1, v2)
    (combined,) = nx.unpack(packed_pair, (4,))
    np.testing.assert_array_equal(combined, [1.0, 2.0, 3.0, 4.0])

    # Returned array is an independent copy (mutating does not alias input)
    (v1_copy,) = nx.unpack(nx.pack(v1, v1), (2,))
    v1_copy[0] = -99.0
    assert v1[0] == 1.0

    # Raw 1-D ndarray fallback
    raw = np.array([7.0, 8.0, 9.0])
    s, arr = nx.unpack(raw, (), (2,))
    assert s == 7.0
    np.testing.assert_array_equal(arr, [8.0, 9.0])

    # array_equal fast checks
    assert nx.array_equal(v1, v1)
    assert nx.array_equal(v1, v1.copy())
    assert not nx.array_equal(v1, v2)  # differs at index 0
    assert not nx.array_equal(v1, np.array([1.0, 9.0]))  # differs after index 0
    assert not nx.array_equal(v1, np.array([1.0]))  # differs in shape
    nan_arr = np.array([np.nan, 1.0])
    assert not nx.array_equal(nan_arr, nan_arr.copy())


def test_projected_gradient_norm(lib: Library) -> None:
    x, grad, lb, ub = (
        lib.asarray(np.array(a))
        for a in ([1.0, 5.0], [1.0, 5.0], [2.0, 2.0], [5.0, 5.0])
    )
    assert get_grad_projection_inf_norm(x, grad, lb, ub) == 3.0


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cauchy_method", ("exact", "approx"))
@pytest.mark.parametrize("is_bounded", (True, False))
def test_solver_matches_numpy(
    lib: Library, is_bounded: bool, cauchy_method: Any
) -> None:
    """The iterates are the same whatever the library."""
    results = []
    for library in (Library("numpy", np.asarray, np.asarray), lib):
        fun, jac, bounds = quad_problem(library)
        res = minimize_lbfgsb(
            x0=library.asarray(np.zeros(N)),
            fun=fun,
            jac=jac,
            bounds=bounds if is_bounded else None,
            ftol=0.0,
            gtol=1e-6,
            maxiter=15,
            cauchy_method=cauchy_method,
            is_check_factorizations=library.name == "numpy",
        )
        nx = get_backend(res.x, res.jac)
        assert nx.__name__ == library.name
        assert isinstance(res.fun, float)
        assert isinstance(res.hess_inv.sk, np.ndarray)
        results.append((library.asnumpy(res.x), res))
    (x_ref, ref), (x, res) = results
    assert (res.nit, res.nfev) == (ref.nit, ref.nfev)
    np.testing.assert_allclose(x, x_ref, rtol=1e-6, atol=1e-8)


def test_solver_converges_with_jac_true(lib: Library) -> None:
    fun, jac, bounds = quad_problem(lib)
    res = minimize_lbfgsb(
        x0=lib.asarray(np.zeros(N)),
        fun=lambda x: (fun(x), jac(x)),
        jac=True,
        bounds=lib.asarray(bounds),
        ftol=0.0,
        gtol=1e-4,
        maxiter=500,
    )
    assert res.message == "CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_PGTOL"
    x = lib.asnumpy(res.x)
    bounds = np.where(np.isnan(bounds), [-np.inf, np.inf], bounds)
    assert (x >= bounds[:, 0]).all() and (x <= bounds[:, 1]).all()


@pytest.mark.parametrize("jac", (None, "2-point", "3-point"))
def test_finite_differences(lib: Library, jac: Any) -> None:
    res = minimize_lbfgsb(
        x0=lib.asarray(np.array([1.5, -1.0])),
        fun=lambda x: get_backend(x).sum((x - 0.5) * (x - 0.5)),
        jac=jac,
        bounds=[(1.0, None), (None, None)],
    )
    np.testing.assert_allclose(lib.asnumpy(res.x), [1.0, 0.5], atol=1e-5)


def test_complex_step_is_only_for_numpy(lib: Library) -> None:
    def run() -> OptimizeResult:
        return minimize_lbfgsb(
            x0=lib.asarray(np.ones(2)),
            fun=lambda x: get_backend(x).sum(x * x),
            jac="cs",
        )

    if lib.name == "numpy":
        np.testing.assert_allclose(run().x, 0.0, atol=1e-6)
    else:
        with pytest.raises(ValueError, match="only available with NumPy arrays"):
            run()


def test_callback_and_checkpoint(lib: Library) -> None:
    """Restarting at each iteration, from the callback state, gives the same path."""
    fun, jac, bounds = quad_problem(lib)
    kwargs: Any = dict(fun=fun, jac=jac, bounds=bounds, ftol=0.0, gtol=1e-6)
    states = []

    def callback(x: Any, state: OptimizeResult) -> bool:
        get_backend(x, state.x)
        states.append(state)
        return False

    ref = minimize_lbfgsb(
        x0=lib.asarray(np.zeros(N)), maxiter=12, callback=callback, **kwargs
    )
    assert len(states) == 12
    assert "hess_inv" in dict(states[0]) or lib.name != "numpy"
    # The state is still the one of the third iteration
    assert states[2].hess_inv.sk.shape == (3, N)
    with pytest.raises(AttributeError):
        states[2].unknown

    if lib.name != "cupy":  # the stand-in is not importable
        state = pickle.loads(pickle.dumps(states[3]))
        assert type(state) is OptimizeResult
        np.testing.assert_array_equal(state.hess_inv.sk, states[3].hess_inv.sk)

    ckp = None
    x = lib.asarray(np.zeros(N))
    for k in range(1, 13):
        ckp = minimize_lbfgsb(x0=x, maxiter=k, checkpoint=ckp, **kwargs)
        x = ckp.x
    assert ckp is not None
    assert ckp.nfev == ref.nfev
    np.testing.assert_allclose(lib.asnumpy(x), lib.asnumpy(ref.x), rtol=1e-6, atol=1e-8)


def test_gradient_on_the_host(lib: Library) -> None:
    """The gradient may be computed on the CPU for arrays on the GPU."""
    res = minimize_lbfgsb(
        x0=lib.asarray(np.ones(3)),
        fun=lambda x: float(np.sum(lib.asnumpy(x) ** 2)),
        jac=lambda x: 2.0 * lib.asnumpy(x),
    )
    assert get_backend(res.jac).__name__ == lib.name
    np.testing.assert_allclose(lib.asnumpy(res.x), 0.0, atol=1e-6)


@pytest.mark.parametrize("name", ("jax", "torch", "tensorflow"))
def test_single_precision_is_kept(name: str) -> None:
    if name == "jax":
        jnp = pytest.importorskip("jax.numpy")
        x0 = jnp.full((20,), -0.5, dtype="float32")
    elif name == "tensorflow":
        tf = pytest.importorskip("tensorflow")
        x0 = tf.fill((20,), tf.constant(-0.5, dtype=tf.float32))
    else:
        torch = pytest.importorskip("torch")
        x0 = torch.full((20,), -0.5, dtype=torch.float32)

    def fun(x: Any) -> Any:
        assert "float32" in str(x.dtype)
        nx = get_backend(x)
        return nx.sum((x[1:] - x[:-1] ** 2) ** 2) + nx.sum((1.0 - x[:-1]) ** 2)

    for jac in (None, "3-point"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # single precision
            res = minimize_lbfgsb(x0=x0, fun=fun, jac=jac, ftol=1e-9, maxiter=200)
        assert "float32" in str(res.x.dtype)
        np.testing.assert_allclose(np.asarray(res.x), 1.0, atol=0.05)


def test_number_of_transfers(monkeypatch: Any) -> None:
    """The number of synchronizations by iteration must stay low on a GPU."""
    monkeypatch.setattr(backend_module, "_REGISTRY", [*backend_module._REGISTRY])
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    register_backend(backend_module._make_cupy_backend())
    lib = Library("cupy", fake_cupy.asarray, fake_cupy.asnumpy)
    fun, jac, bounds = quad_problem(lib)

    counts = []
    for maxiter in (10, 30):
        start = fake_cupy.n_transfers
        res = minimize_lbfgsb(
            x0=lib.asarray(np.zeros(N)),
            fun=fun,
            jac=jac,
            bounds=bounds,
            ftol=0.0,
            gtol=0.0,
            maxiter=maxiter,
        )
        counts.append((fake_cupy.n_transfers - start, res.nit, res.nfev))
    n_transfers, n_iter, _ = (b - a for a, b in zip(*counts))
    assert n_iter == 20
    assert n_transfers / n_iter < 16


def test_registration_by_several_threads(lib: Library, monkeypatch: Any) -> None:
    """The first use of a library can be made by several threads at the same time."""
    if lib.name == "numpy":
        pytest.skip("Always registered")
    lazy = getattr(backend_module, f"_make_{lib.name}_backend")
    a = lib.asarray(np.ones(3))
    n_threads = 8
    with ThreadPoolExecutor(n_threads) as pool:
        for _ in range(20):
            monkeypatch.setattr(
                backend_module, "_REGISTRY", [backend_module.get_numpy_backend()]
            )
            monkeypatch.setattr(backend_module, "_LAZY_BACKENDS", {lib.name: lazy})
            barrier = Barrier(n_threads)

            def get_name(_: int, barrier: Barrier = barrier) -> str:
                barrier.wait()
                return get_backend(a).__name__

            assert set(pool.map(get_name, range(n_threads))) == {lib.name}
            assert len(backend_module._REGISTRY) == 2


def test_minimizations_in_parallel(lib: Library) -> None:
    """Several threads give the same results as a single one."""

    def solve(seed: int) -> Tuple[np.ndarray, int]:
        fun, jac, bounds = quad_problem(lib, seed)
        res = minimize_lbfgsb(
            x0=lib.asarray(np.zeros(N)),
            fun=fun,
            jac=jac,
            bounds=bounds,
            ftol=0.0,
            gtol=1e-4,
            maxiter=30,
        )
        return lib.asnumpy(res.x), res.nit

    seeds = [0, 1, 2, 3] * 4
    expected = [solve(seed) for seed in seeds[:4]] * 4
    with ThreadPoolExecutor(8) as pool:
        for (x, nit), (x_ref, nit_ref) in zip(pool.map(solve, seeds), expected):
            assert nit == nit_ref
            np.testing.assert_allclose(x, x_ref, rtol=1e-8, atol=1e-10)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # raised by CuPy itself
def test_cupy_stand_in() -> None:
    """The stand-in must not have more functions than CuPy. No GPU is required."""
    cupy = import_library("cupy")
    for name in (*fake_cupy._FUNCTIONS, "asarray", "asnumpy", "finfo"):
        assert hasattr(cupy, name), name
    python_attributes = {*dir(type("Empty", (), {})), "_a"}
    for name in set(dir(fake_cupy.ndarray)) - python_attributes:
        assert hasattr(cupy.ndarray, name), name
    assert hasattr(cupy.cuda.Device, "__enter__")

    # The backend can be built from the real library
    assert backend_module._make_cupy_backend().__type__ is cupy.ndarray
