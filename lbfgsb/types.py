# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""
Array type aliases for lbfgsb.

- :data:`NDArrayFloat` / :data:`NDArrayInt`: NumPy arrays. They are used for the small
  matrices which always live on the host.
- :data:`Array`: array of any supported library (NumPy, CuPy, JAX, PyTorch...), for the
  backend-agnostic functions. There is no type common to these libraries: it is an alias
  of ``Any``, which documents the signatures but is not checked statically.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

NDArrayFloat = npt.NDArray[np.float64]
NDArrayInt = npt.NDArray[np.int64]
Array = Any
