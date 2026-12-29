# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Shared fixtures."""

import importlib
import os
import sys
from typing import Any, Callable, Iterator, NamedTuple

import numpy as np
import pytest
from lbfgsb import backend as backend_module

from . import fake_cupy


class Library(NamedTuple):
    """Array library to test."""

    name: str
    asarray: Callable[[Any], Any]
    asnumpy: Callable[[Any], np.ndarray]


def import_library(name: str) -> Any:
    """
    Import an optional library, or skip the test if it is not installed.

    The test fails if it is the one given by LBFGSB_REQUIRED_LIBRARY. This is for the
    continuous integration, in which a broken installation must not be ignored.
    """
    if os.environ.get("LBFGSB_REQUIRED_LIBRARY") == name:
        return importlib.import_module(name)
    return pytest.importorskip(name)


@pytest.fixture(params=["numpy", "cupy", "jax", "torch", "tensorflow"])
def lib(request: Any, monkeypatch: Any) -> Iterator[Library]:
    """
    Array library in double precision. The tests are skipped if it is not installed.

    CuPy is always replaced by a stand-in, see `fake_cupy.py`.
    """
    monkeypatch.setattr(backend_module, "_REGISTRY", [*backend_module._REGISTRY])
    monkeypatch.setattr(
        backend_module, "_LAZY_BACKENDS", {**backend_module._LAZY_BACKENDS}
    )
    name = request.param
    if name == "numpy":
        yield Library(name, np.asarray, np.asarray)
    elif name == "cupy":
        monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
        backend_module.register_backend(backend_module._make_cupy_backend())
        yield Library(name, fake_cupy.asarray, fake_cupy.asnumpy)
    elif name == "torch":
        torch = import_library("torch")
        yield Library(
            name, lambda a: torch.tensor(np.asarray(a)), lambda a: a.cpu().numpy()
        )
    elif name == "tensorflow":
        tf = import_library("tensorflow")
        yield Library(
            name, lambda a: tf.convert_to_tensor(np.asarray(a)), lambda a: a.numpy()
        )
    else:
        jax = import_library("jax")
        is_x64 = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
        yield Library(name, jax.numpy.asarray, np.asarray)
        jax.config.update("jax_enable_x64", is_x64)
