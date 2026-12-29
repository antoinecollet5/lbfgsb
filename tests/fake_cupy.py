# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""
Stand-in for CuPy, so that its backend can be tested without a GPU.

The arrays are stored by NumPy, but behave as if they were on a device: like the ones
of CuPy, they cannot be mixed with NumPy arrays nor implicitly converted. The number of
transfers from the device to the host is counted.
"""

from __future__ import annotations

import operator
from typing import Any, Tuple

import numpy as np

_SCALARS = (bool, int, float, np.number, np.bool_)
# Functions which exist in CuPy with the same behavior. Others are not available.
_FUNCTIONS = (
    "abs all any argmax argsort atleast_1d clip concatenate cumsum flatnonzero"
    " isfinite max min sum where zeros_like"
).split()

n_transfers: int = 0


def _unwrap(a: Any) -> Any:
    if isinstance(a, ndarray):
        return a._a
    if isinstance(a, (list, tuple)):
        return type(a)(_unwrap(i) for i in a)
    if a is None or a is Ellipsis or isinstance(a, _SCALARS + (slice,)):
        return a
    raise TypeError(f"Unsupported type {type(a)}")


def _to_host(a: ndarray) -> np.ndarray:
    global n_transfers
    n_transfers += 1
    return a._a.copy()


class _Device:
    def __enter__(self) -> None: ...

    def __exit__(self, *args: Any) -> None: ...


class ndarray:
    """Array on the fake device."""

    __array_ufunc__ = None

    def __init__(self, a: Any) -> None:
        self._a = np.asarray(a)

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("Implicit conversion to a NumPy array is not allowed.")

    device = _Device()
    shape = property(lambda self: self._a.shape)
    dtype = property(lambda self: self._a.dtype)
    T = property(lambda self: ndarray(self._a.T))

    def __getitem__(self, key: Any) -> ndarray:
        return ndarray(self._a[_unwrap(key)])

    def __bool__(self) -> bool:
        return bool(_to_host(self))

    def __float__(self) -> float:
        return float(_to_host(self))

    def reshape(self, shape: Tuple[int, ...]) -> ndarray:
        return ndarray(self._a.reshape(shape))

    def astype(self, dtype: Any) -> ndarray:
        return ndarray(self._a.astype(dtype))

    def copy(self) -> ndarray:
        return ndarray(self._a.copy())

    def __neg__(self) -> ndarray:
        return ndarray(-self._a)

    def __invert__(self) -> ndarray:
        return ndarray(~self._a)

    def __abs__(self) -> ndarray:
        return ndarray(abs(self._a))


def _add_operators() -> None:
    def make(op: Any, is_reflected: bool) -> Any:
        def method(self: ndarray, other: Any) -> ndarray:
            a, b = self._a, _unwrap(other)
            with np.errstate(all="ignore"):  # there is no warning with CuPy
                return ndarray(op(b, a) if is_reflected else op(a, b))

        return method

    names: Any = "add sub mul truediv matmul pow and or".split()
    for name in names + "lt le gt ge eq ne".split():
        op = getattr(operator, f"__{name}__")
        setattr(ndarray, f"__{name}__", make(op, False))
        if name in names:
            setattr(ndarray, f"__r{name}__", make(op, True))


_add_operators()


def __getattr__(name: str) -> Any:
    if name not in _FUNCTIONS:
        raise AttributeError(name)
    function = getattr(np, name)

    def wrapped(*args: Any, **kwargs: Any) -> ndarray:
        with np.errstate(all="ignore"):
            return ndarray(function(*map(_unwrap, args), **kwargs))

    return wrapped


finfo = np.finfo


def asarray(a: Any, dtype: Any = None) -> ndarray:
    return ndarray(np.array(a._a if isinstance(a, ndarray) else a, dtype=dtype))


def asnumpy(a: Any) -> np.ndarray:
    return _to_host(a) if isinstance(a, ndarray) else np.asarray(a)
