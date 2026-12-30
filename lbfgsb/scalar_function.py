# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple, Union, cast

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize._numdiff import approx_derivative
from typing_extensions import Literal  # for compatibility with python 3.7

from lbfgsb.backend import Backend, get_backend, get_numpy_backend, to_host
from lbfgsb.types import Array, NDArrayFloat

FDMethod = Literal["2-point", "3-point", "cs"]
FD_METHODS: Tuple[FDMethod, FDMethod, FDMethod] = ("2-point", "3-point", "cs")

# The user-defined functions receive and return arrays of the library of x0. The
# objective value is a Python scalar or any array without dimension.
Objective = Callable[[Any], Any]
Gradient = Callable[[Any], Any]
ObjectiveAndGradient = Callable[[Any], Tuple[Any, Any]]

JacOption = Optional[Union[Gradient, bool, FDMethod]]
GradOption = Union[Gradient, FDMethod]

FiniteDiffBounds = Tuple[Any, Any]


def _as_scalar_for_numdiff(value: Any) -> Union[float, complex]:
    """Convert objective output to a scalar while preserving complex-step values."""
    if not isinstance(value, (float, int, complex)):
        try:
            value = get_backend(value).to_numpy(value)
        except TypeError:  # list, numpy scalar...
            pass
        value = np.asarray(value)
        if value.ndim != 0:
            raise ValueError(
                "The user-provided objective function must return a scalar value."
            )
        value = value.item()

    return value if isinstance(value, complex) else float(value)


def _as_real_float(value: Any) -> float:
    """Convert a scalar objective value to a Python float.

    Complex values with a nonzero imaginary part are rejected.
    """
    scalar = _as_scalar_for_numdiff(value)
    if isinstance(scalar, complex):
        if scalar.imag != 0.0:
            raise ValueError(
                "The user-provided objective function returned a complex value "
                "with a nonzero imaginary part."
            )
        return scalar.real
    return scalar


def _as_gradient(value: Any, nx: Backend, like: Any) -> Any:
    """Convert the gradient to a vector of the backend with the precision of x."""
    if nx.is_array(value):
        value = nx.as_float_vector(value) if nx.is_numpy else value
        return nx.astype_like(value, like)
    # Array of another library (e.g. computed on the CPU) or sequence
    return nx.from_numpy(np.atleast_1d(to_host(value)), like)


def _is_fd_method(value: object) -> bool:
    """Return whether value is a supported finite-difference method."""
    return isinstance(value, str) and value in FD_METHODS


class MemoizedObjectiveAndGradient:
    """Memoized adapter for callables returning ``(f, g)``.

    This adapter allows a SciPy-like objective function

    ``fun(x) -> (f, g)``

    to be exposed as two separate callables:

    ``fun(x) -> f`` and ``grad(x) -> g``.

    The last evaluation is cached so that requesting ``fun(x)`` followed by
    ``grad(x)`` at the same point does not evaluate the user function twice.
    """

    def __init__(self, fun: ObjectiveAndGradient) -> None:
        self._fun = fun
        self._x: Any = None
        self._f: Any = None
        self._g: Any = None

    def _evaluate(self, x: Array) -> None:
        nx = get_backend(x)
        if self._x is not None and nx.array_equal(x, self._x):
            return
        x_eval = nx.copy(x)  # the user function may modify its argument
        self._f, self._g = self._fun(x_eval)
        self._x = nx.copy(x)

    def fun(self, x: Array) -> Any:
        self._evaluate(x)
        return self._f

    def grad(self, x: Array) -> Any:
        self._evaluate(x)
        return self._g


class ScalarFunction:
    """Scalar function and its gradient.

    This class defines a scalar function ``F: R^n -> R`` and methods for
    evaluating its value and gradient. The gradient can either be provided by
    the user or approximated using finite differences.

    Parameters
    ----------
    fun : callable
        Objective function. Must have signature:

        .. code-block:: python

            fun(x) -> float

        where ``x`` is a one-dimensional array with shape ``(n,)``.

    x0 : ndarray, shape (n,)
        Initial point.

    grad : callable or {'2-point', '3-point', 'cs'}
        Gradient evaluation method.

        If callable, it must have signature:

        .. code-block:: python

            grad(x) -> ndarray, shape (n,)

        If one of ``'2-point'``, ``'3-point'``, or ``'cs'``, the gradient is
        approximated numerically using the corresponding finite-difference
        scheme.

    finite_diff_rel_step : array_like or None
        Relative step size used for finite-difference gradient approximation.

    finite_diff_bounds : tuple
        Lower and upper bounds used by finite differences.

    epsilon : array_like or None, optional
        Absolute step size used for finite differences. If ``None``, relative
        steps are used.

    Notes
    -----
    This class implements memoization. Use the public methods ``fun``,
    ``grad``, and ``fun_and_grad``. Calling one of these methods with a new
    point invalidates cached values from the previous point.
    """

    def __init__(
        self,
        fun: Objective,
        x0: Array,
        grad: GradOption,
        finite_diff_rel_step: Optional[ArrayLike],
        finite_diff_bounds: FiniteDiffBounds,
        epsilon: Optional[ArrayLike] = None,
        _fun_and_grad: Optional[ObjectiveAndGradient] = None,
    ) -> None:
        if not callable(grad) and not _is_fd_method(grad):
            raise ValueError(f"`grad` must be either callable or one of {FD_METHODS}.")

        try:
            nx = get_backend(x0)
        except TypeError:  # sequence
            nx = get_numpy_backend()
            x0 = np.asarray(x0, dtype=np.float64)
        self._nx: Backend = nx

        self.x: Any = nx.as_float_vector(x0)
        self.n: int = self.x.shape[0]

        self.nfev: int = 0
        self.ngev: int = 0
        self.nhev: int = 0

        self.f_updated: bool = False
        self.g_updated: bool = False
        self.H_updated: bool = False

        self.f: float = float("inf")
        self.g: Any = nx.zeros_like(self.x)
        self._pending_f: Any = None
        self._pending_g: Any = None

        def fun_wrapped(x: Array) -> Any:
            self.nfev += 1
            return fun(nx.copy(x))

        def to_scalar(convert: Callable[[Any], Any], value: Any) -> Any:
            try:
                return convert(value)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    "The user-provided objective function must return a scalar value."
                ) from e

        if _fun_and_grad is not None:
            combined_fun = _fun_and_grad

            def update_fun() -> None:
                self.nfev += 1
                if self._pending_f is not None:
                    f_raw = self._pending_f
                    self._pending_f = None
                else:
                    f_raw, g_raw = combined_fun(nx.copy(self.x))
                    self._pending_g = g_raw
                self.f = to_scalar(_as_real_float, f_raw)

            def update_grad() -> None:
                self.ngev += 1
                if self._pending_g is not None:
                    g_raw = self._pending_g
                    self._pending_g = None
                else:
                    f_raw, g_raw = combined_fun(nx.copy(self.x))
                    self._pending_f = f_raw
                self.g = _as_gradient(g_raw, nx, self.x)

            self._update_fun_impl: Callable[[], None] = update_fun
            self._update_grad_impl: Callable[[], None] = update_grad
            return

        def update_fun() -> None:
            self.f = to_scalar(_as_real_float, fun_wrapped(self.x))

        self._update_fun_impl = update_fun

        if callable(grad):
            grad_callable = grad

            def update_grad() -> None:
                self.ngev += 1
                self.g = _as_gradient(grad_callable(nx.copy(self.x)), nx, self.x)

        else:
            finite_diff_options: Dict[str, Any] = {
                "method": grad,
                "rel_step": finite_diff_rel_step,
                "abs_step": epsilon,
                "bounds": self._bounds_to_host(finite_diff_bounds),
            }
            if not nx.is_numpy and grad == "cs":
                raise ValueError(
                    "The complex-step scheme 'cs' is only available with NumPy arrays."
                )
            eps = nx.eps(self.x)
            if eps > 1e-10 and finite_diff_rel_step is None:
                # The default steps are meant for double precision
                order = 3 if grad == "3-point" else 2
                finite_diff_options["rel_step"] = eps ** (1.0 / order)
                finite_diff_options["abs_step"] = None

            def fun_for_numdiff(x: NDArrayFloat) -> Union[float, complex]:
                x_nx = x if nx.is_numpy else nx.from_numpy(x, self.x)
                return to_scalar(_as_scalar_for_numdiff, fun_wrapped(x_nx))

            def update_grad() -> None:
                self._update_fun()
                self.ngev += 1
                g = approx_derivative(
                    fun_for_numdiff,
                    to_host(self.x),
                    f0=self.f,
                    **finite_diff_options,
                )
                self.g = nx.from_numpy(np.atleast_1d(g), self.x)

        self._update_grad_impl = update_grad

    @staticmethod
    def _bounds_to_host(bounds: Any) -> Any:
        """Return finite differences bounds as NumPy arrays."""
        if not isinstance(bounds, tuple):
            return bounds
        return tuple(to_host(b) for b in bounds)

    def _set_x(self, x: Array) -> None:
        """Update the current point if it is a new one."""
        if not self._nx.array_equal(x, self.x):
            self.update_x(x)

    def update_x(self, x: Array) -> None:
        """Update the current point and invalidate cached values."""
        self.x = self._nx.as_float_vector(x)
        self.f_updated = False
        self.g_updated = False
        self.H_updated = False
        self._pending_f = None
        self._pending_g = None

    def _update_fun(self) -> None:
        if not self.f_updated:
            self._update_fun_impl()
            self.f_updated = True

    def _update_grad(self) -> None:
        if not self.g_updated:
            self._update_grad_impl()
            self.g_updated = True

    def fun(self, x: Array) -> float:
        """Return the objective value at ``x``."""
        self._set_x(x)
        self._update_fun()
        return self.f

    def grad(self, x: Array) -> Any:
        """Return the gradient at ``x``."""
        self._set_x(x)
        self._update_grad()
        return self.g

    def fun_and_grad(self, x: Array) -> Tuple[float, Any]:
        """Return both the objective value and gradient at ``x``."""
        self._set_x(x)
        self._update_fun()
        self._update_grad()
        return self.f, self.g


def prepare_scalar_function(
    fun: Union[Objective, ObjectiveAndGradient],
    x0: Array,
    jac: JacOption = None,
    bounds: Optional[FiniteDiffBounds] = None,
    epsilon: Optional[ArrayLike] = None,
    finite_diff_rel_step: Optional[ArrayLike] = None,
) -> ScalarFunction:
    """Create a :class:`ScalarFunction` for scalar minimizers.

    Parameters
    ----------
    fun : callable
        Objective function.

        If ``jac`` is not ``True``, ``fun`` must return a scalar:

        .. code-block:: python

            fun(x) -> float

        If ``jac`` is ``True``, ``fun`` must return both the objective value and
        the gradient:

        .. code-block:: python

            fun(x) -> tuple[float, ndarray]

    x0 : ndarray, shape (n,)
        Initial point.

    jac : callable, bool, {'2-point', '3-point', 'cs'} or None, optional
        Gradient evaluation method.

        If callable, ``jac`` must return the gradient vector.

        If ``jac=True``, ``fun`` is assumed to return ``(f, g)``.

        If ``jac`` is one of ``'2-point'``, ``'3-point'``, or ``'cs'``, the
        gradient is approximated using the selected finite-difference method.

        If ``jac`` is ``None`` or ``False``, two-point finite differences with
        absolute step size ``epsilon`` are used.

    bounds : tuple, optional
        Lower and upper bounds used for finite differences. If ``None``, no
        bounds are used.

    epsilon : array_like or None, optional
        Absolute finite-difference step size.

    finite_diff_rel_step : array_like or None, optional
        Relative finite-difference step size.

    Returns
    -------
    ScalarFunction
        Wrapped scalar function with memoized objective and gradient evaluations.
    """
    scalar_fun: Objective
    grad: GradOption
    fun_and_grad_fn: Optional[ObjectiveAndGradient] = None

    if jac is True:
        fun_and_grad_fn = cast(ObjectiveAndGradient, fun)
        memoized = MemoizedObjectiveAndGradient(fun_and_grad_fn)
        scalar_fun = memoized.fun
        grad = memoized.grad

    elif jac is False or jac is None:
        scalar_fun = cast(Objective, fun)
        grad = "2-point"

    elif callable(jac):
        scalar_fun = cast(Objective, fun)
        grad = jac

    elif _is_fd_method(jac):
        scalar_fun = cast(Objective, fun)
        grad = jac
        # Explicit finite-difference methods use relative steps.
        epsilon = None

    else:
        raise ValueError(
            "jac must be callable, bool, None, or one of ['2-point', '3-point', 'cs']."
        )

    if bounds is None:
        bounds = (-np.inf, np.inf)

    return ScalarFunction(
        scalar_fun,
        x0,
        grad,
        finite_diff_rel_step,
        bounds,
        epsilon=epsilon,
        _fun_and_grad=fun_and_grad_fn,
    )
