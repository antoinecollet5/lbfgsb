==============
Changelog
==============

Unreleased
----------

Fixed
~~~~~

* Generalized Cauchy point: ignore zero-length intervals (``dt == 0``) between tied
  breakpoints in ``_block_kernel`` so an intermediate partial-subset derivative
  cannot trigger an early stop with a negative local minimizer. This fix may change
  the solver iterates on problems with tied breakpoints.

1.2.0 (2026-12-30)
------------------

The fixes listed below modify the iterates of the solver, and thus the number of
iterations and of function evaluations.

Added
~~~~~

* Support of CuPy, JAX, PyTorch and TensorFlow arrays in addition to NumPy, on CPU and GPU. As in
  POT, the library is inferred from the type of ``x0``. Vectors with the size of the
  problem stay on the device. See ``lbfgsb.backend``, and ``register_backend`` to
  support other libraries.
* Data-parallel computation of the generalized Cauchy point, which does not examine the
  breakpoints one after the other. It is exact, contrary to the approximation proposed
  by Fei et al. (2014) for GPUs, which is available with ``cauchy_method="approx"``.
* Support of Python 3.15, and of the free-threaded builds of Python 3.14 and 3.15
  (3.14t and 3.15t). Independent minimizations can be run in parallel by several threads.
* ``dev/benchmark_backends.py``: script comparing the speed of SciPy and of the array
  libraries, which gives a table for the README.
* ``bounds`` can be an instance of ``scipy.optimize.Bounds``, as documented.
* ``lbfgsb.dcsrch``: pure Python Moré-Thuente line search, replacing the private
  functions of SciPy. It is tested against the implementation of SciPy.

Changed
~~~~~~~

* The minimizer of the subspace problem is projected onto the bounds, as proposed by
  Morales and Nocedal (2011) and as done in SciPy, instead of being truncated at the
  first bound. It reduces the number of iterations when several bounds are active.
* When the line search converges, the converged step is used even if a previous one had
  a lower objective value, so that no additional evaluation is required.
* If a factorization fails because of rounding errors, the memory of the solver is
  refreshed instead of raising an exception.
* The products between correction pairs are updated instead of being recomputed.
* ``D``, ``L`` and ``W`` are read-only properties of ``LBFGSB_MATRICES``.
* ``isave`` and ``dsave`` are ignored by ``line_search``.
* Numba is no longer used. The vectorized implementation has a similar speed, without
  compilation, and there is a single implementation to maintain. ``is_use_numba_jit`` is
  deprecated and ignored by ``minimize_lbfgsb``, and is removed from the internal
  functions, as well as the ``*_numba`` functions.
* The notebooks are now `marimo <https://marimo.io>`_ notebooks, stored as Python files.
  Jupyter is no longer needed, including to build the documentation.
* ``packaging`` is no longer a dependency, and the required version of NumPy is now the
  one which is really needed (1.21).

Fixed
~~~~~

* Generalized Cauchy point with ``is_use_numba_jit=False``: the second breakpoint was skipped, and the
  result was often wrong when more than one bound was reached.
* Generalized Cauchy point with ``is_use_numba_jit=True``: once all bounded variables had reached their
  bounds, the variables without bound were not moved.
* Variables reaching a bound could be considered as free because of rounding errors, and
  the objective function could be evaluated slightly outside of the bounds.
* The last iteration was not counted in ``nit`` when the solver stopped because of
  ``ftol`` or ``ftarget``. In that case, the message is also no longer replaced if
  ``maxiter`` or ``maxfun`` is reached at the same time.
* ``lbfgsb.benchmarks.ackley_grad`` was not the gradient of ``ackley``.
* With ``update_fun_def``, the past gradients modified by the user were not used to
  update the approximation of the Hessian, except for the most recent one.

1.1.1 (2026-12-28)
------------------

Fixed
~~~~~

* Fixed the restoration of the correction pairs when restarting from a
  ``checkpoint``: past points and gradients were rebuilt in the wrong order as soon
  as two or more pairs were stored, which corrupted the L-BFGS approximation.

1.1.0 (2026-06-05)
------------------

Added
~~~~~

* Added SciPy-compatible support for ``jac=True`` in ``minimize_lbfgsb`` and
  ``prepare_scalar_function``. When ``jac=True``, the objective function may now
  return both the objective value and gradient as ``fun(x) -> (f, g)``.
* Added memoization support for objective functions returning ``(f, g)`` to avoid
  duplicate evaluations when both the function value and gradient are requested
  at the same point.

Changed
~~~~~~~

* Improved typing annotations for objective functions, gradients, finite-difference
  options, and scalar-function wrappers.
* Improved compatibility with static type checkers, including ``ty``.
* Improved Python 3.7 compatibility for typing-related constructs.
* Updated line-search handling to be more defensive against non-finite trial
  points, non-finite directional derivatives, and invalid step lengths.
* Improved numerical robustness of line-search utilities, including safer dot
  products, safer squared-norm computations, and safer maximum step-length
  detection.
* Replaced mutable default work arrays in the line-search routine with
  ``None`` defaults initialized inside the function.

Fixed
~~~~~

* Fixed scalar objective normalization in ``ScalarFunction`` so that objective
  values are consistently converted to plain Python ``float`` values.
* Fixed support for complex-step finite differences by preserving complex
  objective values during numerical differentiation.
* Fixed typing issues caused by broad NumPy scalar/object unions in objective
  function evaluation.
* Fixed potential use of uninitialized line-search step variables.

1.0.1 (2026-02-10)
------------------

* FIX: `typing_extensions` and `packaging` dependencies for all python versions.

1.0.0 (2025-12-31)
------------------

This is the first stable release with a non negligible number of new features and
performance improvement:

* Checkpointing (start and stop mechanisms)
* On-the-fly modification of the objective function
* Added benchmarks with scipy
* Provide an optional numba jit implementation for the expensive parts of the code.
* Enhanced documentation and tests.

0.1.1 (2024-06-29)
------------------

* First release on PyPI.
