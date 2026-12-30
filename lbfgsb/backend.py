# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

r"""
Multi-library backend for lbfgsb.

As in `POT <https://pythonot.github.io>`_ (Python Optimal Transport), the numerical
code is written once against a small set of array operations, and the library which
runs it is inferred from the type of the arrays given by the user:

.. code-block:: python

    def f(a, b):
        nx = get_backend(a, b)  # infer the backend from the arguments
        return nx.sum(a * b)

By convention, a backend instance is called ``nx``.

================== ========================= =====================================
Backend            Array type                Devices
================== ========================= =====================================
:class:`Backend`   ``numpy.ndarray``         CPU
CuPy               ``cupy.ndarray``          NVIDIA (and AMD ROCm) GPUs
JAX                ``jax.Array``             CPU, GPU, TPU
PyTorch            ``torch.Tensor``          CPU, CUDA, ROCm, MPS...
TensorFlow         ``tensorflow.Tensor``     CPU, GPU
================== ========================= =====================================

Design
^^^^^^

Vectors with the size of the problem (``n``) stay on the device of ``x0``, while the
small :math:`2m \times 2m` matrices of the compact L-BFGS representation (``m`` is
``maxcor``, around 10) are always handled on the host by LAPACK: factorizing such
small matrices is much slower on a GPU than on a CPU.

The device code is gathered in *kernels*: functions ``kernel(nx, *arrays)`` without any
data-dependent shape nor control flow, executed with :meth:`Backend.call`. What the
host needs to take decisions is packed by the kernel in a single vector
(:meth:`Backend.pack`) so that it is transferred at once (:meth:`Backend.unpack`):
GPU/CPU synchronizations are what limits a GPU implementation. Static shapes also
allow JAX and TensorFlow to compile the kernels.

Adding a backend
^^^^^^^^^^^^^^^^

Subclass :class:`Backend` (or :class:`ArrayModuleBackend` if the library mimics the
NumPy API), set ``__name__`` and ``__type__``, and give an instance to
:func:`register_backend`.

.. autosummary::
   :toctree: _autosummary

    Backend
    ArrayModuleBackend
    NumpyBackend
    get_backend
    get_numpy_backend
    register_backend
"""

from __future__ import annotations

import sys
import threading
import warnings
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lbfgsb.types import NDArrayFloat

__all__ = [
    "Backend",
    "ArrayModuleBackend",
    "NumpyBackend",
    "get_backend",
    "get_numpy_backend",
    "register_backend",
]


class Backend(ABC):
    """
    Operations required from an array library.

    Reductions (``all``, ``any``, ``min``, ``max``, ``sum``) return zero-dimensional
    arrays and not Python scalars, so that they can be used in kernels without
    synchronizing the device with the host.
    """

    __name__: str = ""
    __type__: type = type(None)

    def __repr__(self) -> str:
        return f"<Backend: {self.__name__}>"

    @property
    def is_numpy(self) -> bool:
        """Whether arrays are plain NumPy arrays, in the host memory."""
        return False

    def is_array(self, a: Any) -> bool:
        """Return whether `a` is an array of this backend."""
        return isinstance(a, self.__type__)

    # -- Creation and conversion -------------------------------------------------

    @abstractmethod
    def as_float_vector(self, a: Any) -> Any:
        """Return `a` as an array of floats with at least one dimension."""

    @abstractmethod
    def to_numpy(self, a: Any) -> np.ndarray:
        """Return a NumPy copy (or view) of `a` in the host memory."""

    @abstractmethod
    def from_numpy(self, a: Any, like: Any) -> Any:
        """Return the host array `a` with the data type and device of `like`."""

    @abstractmethod
    def astype_like(self, a: Any, like: Any) -> Any:
        """Return `a` with the data type of `like`."""

    @abstractmethod
    def copy(self, a: Any) -> Any:
        """Return a copy of `a` (immutable arrays can be returned as is)."""

    @abstractmethod
    def zeros_like(self, a: Any) -> Any:
        """Return zeros with the shape, data type and device of `a`."""

    @abstractmethod
    def eps(self, a: Any) -> float:
        """Return the machine precision of the data type of `a`."""

    # -- Element-wise operations -------------------------------------------------

    @abstractmethod
    def where(self, cond: Any, a: Any, b: Any) -> Any:
        """Select elements of `a` or `b` (at least one is an array)."""

    @abstractmethod
    def abs(self, a: Any) -> Any:
        """Return the element-wise absolute value."""

    @abstractmethod
    def isfinite(self, a: Any) -> Any:
        """Return the mask of finite elements."""

    @abstractmethod
    def clip(self, a: Any, lb: Any, ub: Any) -> Any:
        """Clip `a` between the arrays `lb` and `ub`."""

    # -- Reductions and scans ----------------------------------------------------

    @abstractmethod
    def all(self, a: Any) -> Any:
        """Return whether all elements are true."""

    @abstractmethod
    def any(self, a: Any) -> Any:
        """Return whether any element is true."""

    @abstractmethod
    def min(self, a: Any) -> Any:
        """Return the smallest element."""

    @abstractmethod
    def max(self, a: Any) -> Any:
        """Return the largest element."""

    @abstractmethod
    def sum(self, a: Any, axis: Optional[int] = None) -> Any:
        """Return the sum of the elements along `axis`."""

    @abstractmethod
    def cumsum(self, a: Any, axis: int = 0) -> Any:
        """Return the cumulative sum along `axis`."""

    @abstractmethod
    def argmax(self, a: Any) -> Any:
        """Return the index of the first largest element (or first ``True``)."""

    @abstractmethod
    def argsort(self, a: Any) -> Any:
        """Return the indices sorting the vector `a`."""

    @abstractmethod
    def flatnonzero(self, a: Any) -> Any:
        """Return the indices of nonzero elements. Not usable in a kernel."""

    # -- Linear algebra ----------------------------------------------------------

    def dot(self, a: Any, b: Any) -> Any:
        """Return the product of two arrays with one or two dimensions."""
        return a @ b

    def tdot(self, A: Any, b: Any) -> Any:
        """Return the product of the transpose of the matrix `A` with `b`."""
        return A.T @ b

    # -- Shapes and indexing -----------------------------------------------------

    def take(self, a: Any, idx: Any) -> Any:
        """Return the elements, or the rows, of `a` with the given indices."""
        return a[idx]

    def ravel(self, a: Any) -> Any:
        """Return `a` as a vector."""
        return a.reshape((-1,))

    @abstractmethod
    def concatenate(self, arrays: Sequence[Any], axis: int = 0) -> Any:
        """Join arrays along an existing axis."""

    def pack(self, like: Any, *items: Any) -> Any:
        """Flatten arrays into a single vector with the data type of `like`."""
        return self.concatenate([self.ravel(self.astype_like(i, like)) for i in items])

    def unpack(self, packed: Any, *shapes: Tuple[int, ...]) -> List[Any]:
        """
        Transfer to the host a vector built by :meth:`pack`.

        The empty shape ``()`` gives a Python float, any other a float64 NumPy array.
        """
        host = np.asarray(self.to_numpy(packed), dtype=np.float64)
        out: List[Any] = []
        start = 0
        for shape in shapes:
            if shape == ():
                out.append(float(host[start]))
                start += 1
            else:
                size = 1
                for dim in shape:
                    size *= dim
                out.append(host[start : start + size].reshape(shape).copy())
                start += size
        return out

    # -- Execution ---------------------------------------------------------------

    def call(self, kernel: Callable[..., Any], *args: Any) -> Any:
        """
        Execute ``kernel(self, *args)``.

        Backends override it to compile the kernel or set an execution context.
        """
        return kernel(self, *args)

    def array_equal(self, a: Any, b: Any) -> bool:
        """Return whether `a` and `b` have the same shape and elements."""
        if a is b:
            return True
        return tuple(a.shape) == tuple(b.shape) and bool(self.all(a == b))


class ArrayModuleBackend(Backend):
    """
    Backend for libraries with a NumPy-like API.

    Parameters
    ----------
    xp : Any
        Module with the NumPy API, e.g. ``numpy``, ``cupy`` or ``jax.numpy``.
    """

    def __init__(self, xp: Any) -> None:
        self.xp = xp

    def as_float_vector(self, a: Any) -> Any:
        a = self.xp.atleast_1d(a)
        # Keep the precision chosen by the user
        return a if a.dtype.kind == "f" else a.astype(self.xp.asarray(0.0).dtype)

    def from_numpy(self, a: Any, like: Any) -> Any:
        return self.xp.asarray(a, dtype=like.dtype)

    def astype_like(self, a: Any, like: Any) -> Any:
        return self.xp.asarray(a).astype(like.dtype)

    def copy(self, a: Any) -> Any:
        return a.copy()

    def zeros_like(self, a: Any) -> Any:
        return self.xp.zeros_like(a)

    def eps(self, a: Any) -> float:
        return float(self.xp.finfo(a.dtype).eps)

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        return self.xp.where(cond, a, b)

    def abs(self, a: Any) -> Any:
        return self.xp.abs(a)

    def isfinite(self, a: Any) -> Any:
        return self.xp.isfinite(a)

    def clip(self, a: Any, lb: Any, ub: Any) -> Any:
        return self.xp.clip(a, lb, ub)

    def all(self, a: Any) -> Any:
        return self.xp.all(a)

    def any(self, a: Any) -> Any:
        return self.xp.any(a)

    def min(self, a: Any) -> Any:
        return self.xp.min(a)

    def max(self, a: Any) -> Any:
        return self.xp.max(a)

    def sum(self, a: Any, axis: Optional[int] = None) -> Any:
        return self.xp.sum(a, axis=axis)

    def cumsum(self, a: Any, axis: int = 0) -> Any:
        return self.xp.cumsum(a, axis=axis)

    def argmax(self, a: Any) -> Any:
        return self.xp.argmax(a)

    def argsort(self, a: Any) -> Any:
        return self.xp.argsort(a)

    def flatnonzero(self, a: Any) -> Any:
        return self.xp.flatnonzero(a)

    def concatenate(self, arrays: Sequence[Any], axis: int = 0) -> Any:
        return self.xp.concatenate(arrays, axis=axis)


class NumpyBackend(ArrayModuleBackend):
    """Backend for NumPy arrays. Computations are always in double precision."""

    __name__ = "numpy"
    __type__ = np.ndarray

    def __init__(self) -> None:
        super().__init__(np)

    @property
    def is_numpy(self) -> bool:
        return True

    def as_float_vector(self, a: Any) -> Any:
        return np.atleast_1d(np.asarray(a, dtype=np.float64))

    def to_numpy(self, a: Any) -> np.ndarray:
        return np.asarray(a)

    def astype_like(self, a: Any, like: Any) -> Any:
        return np.asarray(a, dtype=like.dtype)

    def pack(self, like: Any, *items: Any) -> Any:
        """Keep items in a tuple to avoid flattening and copying on the host."""
        return items

    def unpack(self, packed: Any, *shapes: Tuple[int, ...]) -> List[Any]:
        """Unpack items from a host tuple without flattening when shapes match."""
        if not isinstance(packed, tuple):
            return super().unpack(packed, *shapes)
        if len(shapes) <= len(packed):
            out: List[Any] = []
            matched = True
            for item, shape in zip(packed, shapes):
                if shape == ():
                    if isinstance(item, (float, int, bool, np.generic)):
                        out.append(float(item))
                    elif isinstance(item, np.ndarray) and item.ndim == 0:
                        out.append(float(item))
                    else:
                        matched = False
                        break
                elif isinstance(item, np.ndarray) and item.shape == shape:
                    out.append(np.array(item, dtype=np.float64, copy=True))
                else:
                    matched = False
                    break
            if matched:
                return out
        flat = np.concatenate([np.asarray(i, dtype=np.float64).ravel() for i in packed])
        return super().unpack(flat, *shapes)

    def array_equal(self, a: Any, b: Any) -> bool:
        if a is b:
            return True
        if a.shape != b.shape:
            return False
        if a.ndim == 1 and a.size > 0 and a[0] != b[0]:
            return False
        return bool(np.array_equal(a, b))

    def call(self, kernel: Callable[..., Any], *args: Any) -> Any:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return kernel(self, *args)


def _make_cupy_backend() -> Backend:
    """Build the CuPy backend."""
    import cupy as cp

    class CupyBackend(ArrayModuleBackend):
        """Backend for CuPy arrays (GPU)."""

        __name__ = "cupy"
        __type__ = cp.ndarray

        def to_numpy(self, a: Any) -> np.ndarray:
            return cp.asnumpy(a)

        def from_numpy(self, a: Any, like: Any) -> Any:
            with like.device:  # x0 may not be on the current device
                return cp.asarray(a, dtype=like.dtype)

    return CupyBackend(cp)


def _make_jax_backend() -> Backend:
    """Build the JAX backend."""
    import jax
    import jax.numpy as jnp

    class JaxBackend(ArrayModuleBackend):
        """Backend for JAX arrays. Kernels are compiled with ``jax.jit``."""

        __name__ = "jax"
        __type__ = jax.Array

        def __init__(self) -> None:
            super().__init__(jnp)
            self._compiled: Dict[Callable[..., Any], Callable[..., Any]] = {}

        def as_float_vector(self, a: Any) -> Any:
            a = super().as_float_vector(a)
            if self.eps(a) > 1e-10:
                warnings.warn(
                    "`x0` is a single precision JAX array, which limits the accuracy "
                    "of the solution. Double precision is enabled with "
                    "`jax.config.update('jax_enable_x64', True)`.",
                    stacklevel=3,
                )
            return a

        def to_numpy(self, a: Any) -> np.ndarray:
            return np.asarray(a)

        def copy(self, a: Any) -> Any:
            return a  # immutable

        def call(self, kernel: Callable[..., Any], *args: Any) -> Any:
            compiled = self._compiled.get(kernel)
            if compiled is None:

                def with_backend(*a: Any) -> Any:
                    return kernel(self, *a)

                compiled = self._compiled[kernel] = jax.jit(with_backend)
            return compiled(*args)

    return JaxBackend()


def _make_torch_backend() -> Backend:
    """Build the PyTorch backend."""
    import torch

    class TorchBackend(Backend):
        """Backend for PyTorch tensors."""

        __name__ = "torch"
        __type__ = torch.Tensor

        def as_float_vector(self, a: Any) -> Any:
            a = torch.atleast_1d(a.detach())
            return a if a.is_floating_point() else a.to(torch.get_default_dtype())

        def to_numpy(self, a: Any) -> np.ndarray:
            return a.detach().cpu().numpy()

        def from_numpy(self, a: Any, like: Any) -> Any:
            return torch.as_tensor(
                np.ascontiguousarray(a), dtype=like.dtype, device=like.device
            )

        def astype_like(self, a: Any, like: Any) -> Any:
            return a.detach().to(like.dtype)

        def copy(self, a: Any) -> Any:
            return a.detach().clone()

        def zeros_like(self, a: Any) -> Any:
            return torch.zeros_like(a)

        def eps(self, a: Any) -> float:
            return float(torch.finfo(a.dtype).eps)

        def where(self, cond: Any, a: Any, b: Any) -> Any:
            return torch.where(cond, a, b)

        def abs(self, a: Any) -> Any:
            return torch.abs(a)

        def isfinite(self, a: Any) -> Any:
            return torch.isfinite(a)

        def clip(self, a: Any, lb: Any, ub: Any) -> Any:
            return torch.clamp(a, lb, ub)

        def all(self, a: Any) -> Any:
            return torch.all(a)

        def any(self, a: Any) -> Any:
            return torch.any(a)

        def min(self, a: Any) -> Any:
            return torch.min(a)

        def max(self, a: Any) -> Any:
            return torch.max(a)

        def sum(self, a: Any, axis: Optional[int] = None) -> Any:
            return torch.sum(a) if axis is None else torch.sum(a, dim=axis)

        def cumsum(self, a: Any, axis: int = 0) -> Any:
            return torch.cumsum(a, dim=axis)

        def argmax(self, a: Any) -> Any:
            # not implemented for booleans
            return torch.argmax(a.to(torch.uint8) if a.dtype == torch.bool else a)

        def argsort(self, a: Any) -> Any:
            return torch.argsort(a)

        def flatnonzero(self, a: Any) -> Any:
            return torch.nonzero(a.reshape(-1)).reshape(-1)

        def concatenate(self, arrays: Sequence[Any], axis: int = 0) -> Any:
            return torch.cat(list(arrays), dim=axis)

        def call(self, kernel: Callable[..., Any], *args: Any) -> Any:
            with torch.no_grad():
                return kernel(self, *args)

    return TorchBackend()


def _make_tensorflow_backend() -> Backend:
    """Build the TensorFlow backend."""
    import tensorflow as tf

    class TensorflowBackend(Backend):
        """Backend for TensorFlow tensors. Kernels are compiled with ``tf.function``."""

        __name__ = "tensorflow"
        __type__ = tf.Tensor

        def __init__(self) -> None:
            self._compiled: Dict[Any, Callable[..., Any]] = {}

        def as_float_vector(self, a: Any) -> Any:
            a = a if a.dtype.is_floating else tf.cast(a, tf.float64)
            return a if len(a.shape) > 0 else self.ravel(a)

        def to_numpy(self, a: Any) -> np.ndarray:
            return a.numpy()

        def from_numpy(self, a: Any, like: Any) -> Any:
            with tf.device(like.device):
                return tf.convert_to_tensor(
                    np.asarray(a, dtype=like.dtype.as_numpy_dtype)
                )

        def astype_like(self, a: Any, like: Any) -> Any:
            return tf.cast(a, like.dtype)

        def copy(self, a: Any) -> Any:
            return a  # immutable

        def zeros_like(self, a: Any) -> Any:
            return tf.zeros_like(a)

        def eps(self, a: Any) -> float:
            return float(np.finfo(a.dtype.as_numpy_dtype).eps)

        def where(self, cond: Any, a: Any, b: Any) -> Any:
            # Python scalars would be considered as single precision
            if not self.is_array(a):
                a = tf.cast(a, b.dtype)
            elif not self.is_array(b):
                b = tf.cast(b, a.dtype)
            return tf.where(cond, a, b)

        def abs(self, a: Any) -> Any:
            return tf.abs(a)

        def isfinite(self, a: Any) -> Any:
            return tf.math.is_finite(a)

        def clip(self, a: Any, lb: Any, ub: Any) -> Any:
            return tf.minimum(tf.maximum(a, lb), ub)

        def all(self, a: Any) -> Any:
            return tf.reduce_all(a)

        def any(self, a: Any) -> Any:
            return tf.reduce_any(a)

        def min(self, a: Any) -> Any:
            return tf.reduce_min(a)

        def max(self, a: Any) -> Any:
            return tf.reduce_max(a)

        def sum(self, a: Any, axis: Optional[int] = None) -> Any:
            return tf.reduce_sum(a, axis=axis)

        def cumsum(self, a: Any, axis: int = 0) -> Any:
            return tf.cumsum(a, axis=axis)

        def argmax(self, a: Any) -> Any:
            if a.dtype == tf.bool:
                # There is no guarantee on which one of the largest elements is returned
                n = a.shape[0]
                a = tf.where(a, tf.range(n, 0, -1), 0)
            return tf.argmax(a)

        def argsort(self, a: Any) -> Any:
            return tf.argsort(a)

        def flatnonzero(self, a: Any) -> Any:
            return self.ravel(tf.where(self.ravel(a)))

        def concatenate(self, arrays: Sequence[Any], axis: int = 0) -> Any:
            return tf.concat(list(arrays), axis=axis)

        def dot(self, a: Any, b: Any) -> Any:
            if len(a.shape) == 1 and len(b.shape) == 1:
                return tf.reduce_sum(a * b)
            if len(a.shape) == 1:
                return self.tdot(b, a)
            return tf.matmul(a, b) if len(b.shape) > 1 else tf.linalg.matvec(a, b)

        def tdot(self, A: Any, b: Any) -> Any:
            if len(b.shape) == 1:
                return tf.linalg.matvec(A, b, transpose_a=True)
            return tf.matmul(A, b, transpose_a=True)

        def take(self, a: Any, idx: Any) -> Any:
            return tf.gather(a, idx)

        def ravel(self, a: Any) -> Any:
            return tf.reshape(a, (-1,))

        def call(self, kernel: Callable[..., Any], *args: Any) -> Any:
            # The kernel would be compiled again for each new value of a Python float
            like = next(a for a in args if self.is_array(a) and a.dtype.is_floating)
            args = tuple(
                a if self.is_array(a) else self.from_numpy(a, like) for a in args
            )
            # One function by set of shapes, because TensorFlow displays warnings if a
            # function is compiled several times
            key = (kernel, *(tuple(a.shape) for a in args))
            compiled = self._compiled.get(key)
            if compiled is None:

                def with_backend(*a: Any) -> Any:
                    return kernel(self, *a)

                compiled = tf.function(with_backend, autograph=False)
                self._compiled[key] = compiled
            return compiled(*args)

    return TensorflowBackend()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_NUMPY_BACKEND = NumpyBackend()
_REGISTRY: List[Backend] = [_NUMPY_BACKEND]
# Several minimizations may be run in parallel by different threads
_REGISTRY_LOCK = threading.RLock()

# Importing these libraries is slow and may initialize a GPU. An array of these
# libraries only exists if they are already imported by the user, hence the backends
# are built when the module is found in `sys.modules`.
_LAZY_BACKENDS: Dict[str, Callable[[], Backend]] = {
    "cupy": _make_cupy_backend,
    "jax": _make_jax_backend,
    "torch": _make_torch_backend,
    "tensorflow": _make_tensorflow_backend,
}


def register_backend(backend: Backend) -> None:
    """
    Register a backend.

    It replaces a previously registered backend with the same name. If an array
    matches several backends, the one with the most specific array type is used, so it
    is possible to register a backend for a subclass of ``numpy.ndarray``.
    """
    with _REGISTRY_LOCK:
        others = [b for b in _REGISTRY if b.__name__ != backend.__name__]
        _REGISTRY[:] = [*others, backend]
        # The built-in one would otherwise be registered later on
        _LAZY_BACKENDS.pop(backend.__name__, None)


def get_backend(*arrays: Any) -> Backend:
    """
    Return the backend matching the type of the given arrays.

    Parameters
    ----------
    *arrays : Any
        Arrays, which must all belong to the same library. ``None`` is ignored.

    Returns
    -------
    Backend
        The backend instance.

    Raises
    ------
    ValueError
        If no array is given.
    TypeError
        If the arrays belong to different libraries or to an unknown one.
    """
    live = [a for a in arrays if a is not None]
    if not live:
        raise ValueError("At least one non-None array is required.")

    # fast path for the most common case
    if all(type(a) is np.ndarray for a in live) and _NUMPY_BACKEND in _REGISTRY:
        return _NUMPY_BACKEND

    with _REGISTRY_LOCK:
        for name in [n for n in _LAZY_BACKENDS if n in sys.modules]:
            try:
                register_backend(_LAZY_BACKENDS[name]())
            except (ImportError, AttributeError):  # broken or partially imported
                pass
        registry = list(_REGISTRY)

    matching = [b for b in registry if all(b.is_array(a) for a in live)]
    if matching:
        # The most specific type has the longest method resolution order. The last
        # registered backend wins in case of equality.
        return max(reversed(matching), key=lambda b: len(b.__type__.__mro__))

    types = [f"{type(a).__module__}.{type(a).__qualname__}" for a in live]
    raise TypeError(
        f"No registered backend for array types {types}. All arrays must belong to "
        f"one of the supported libraries: {[b.__name__ for b in registry]}. "
        "Others can be added with lbfgsb.backend.register_backend()."
    )


def get_numpy_backend() -> NumpyBackend:
    """Return the NumPy backend."""
    return _NUMPY_BACKEND


def to_host(a: Any) -> NDArrayFloat:
    """Return any array (or sequence) as a float64 NumPy array."""
    try:
        a = get_backend(a).to_numpy(a)
    except TypeError:  # not an array: list, tuple...
        pass
    return np.asarray(a, dtype=np.float64)
