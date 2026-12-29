"""
Compare the speed of SciPy and of lbfgsb with each array library.

It prints a table which can be pasted in the README, with the characteristics of the
computer and the versions of the libraries. The libraries which are not installed are
skipped, as well as the GPU if there is none.

Usage::

    python dev/benchmark_backends.py > table.rst
    python dev/benchmark_backends.py --sizes 1000 1000000 --devices gpu --format md

AI Disclosure
    This script was written with the assistance of Claude.
"""

import argparse
import contextlib
import os
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

# Several libraries are used by the same process: they must share the memory of the GPU
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
from lbfgsb import minimize_lbfgsb  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

# Stop repeating a measure after this time, in seconds
MAX_TIME = 3.0

LIBRARIES = ("numpy", "cupy", "jax", "torch", "tensorflow")
NAMES = {
    "scipy": "SciPy",
    "numpy": "NumPy",
    "cupy": "CuPy",
    "jax": "JAX",
    "torch": "PyTorch",
    "tensorflow": "TensorFlow",
}


class Library(NamedTuple):
    """What is needed from an array library to define the problems."""

    asarray: Callable[[np.ndarray], Any]
    cos: Callable[[Any], Any]
    sin: Callable[[Any], Any]
    sum: Callable[[Any], Any]
    concatenate: Callable[[List[Any]], Any]
    compile: Callable[[Any], Any] = lambda fun: fun
    # Context in which the computations are performed
    device: Callable[[], Any] = contextlib.nullcontext


# ---------------------------------------------------------------------------
# Problems: fun(x) returns the objective function and its gradient. The code is the
# same for all libraries.
# ---------------------------------------------------------------------------


def make_quadratic(xp: Library, n: int) -> Any:
    """Ill-conditioned quadratic function."""
    a = xp.asarray(np.logspace(0.0, 3.0, n))
    b = xp.asarray(5.0 * np.random.default_rng(1).standard_normal(n))

    def fun(x: Any) -> Tuple[Any, Any]:
        ax = a * x
        return xp.sum(x * (0.5 * ax - b)), ax - b

    return fun


def make_rosenbrock(xp: Library, n: int) -> Any:
    """Rosenbrock function, in which each variable is linked to the next one."""
    zero = xp.asarray(np.zeros(1))

    def fun(x: Any) -> Tuple[Any, Any]:
        head = x[:-1]
        a = x[1:] - head * head
        b = 1.0 - head
        grad = xp.concatenate([zero, 200.0 * a]) - xp.concatenate(
            [400.0 * head * a + 2.0 * b, zero]
        )
        return xp.sum(100.0 * a * a + b * b), grad

    return fun


def make_rastrigin(xp: Library, n: int) -> Any:
    """Rastrigin function, which has many local minima."""
    w = 2.0 * np.pi

    def fun(x: Any) -> Tuple[Any, Any]:
        value = 10.0 * n + xp.sum(x * x - 10.0 * xp.cos(w * x))
        return value, 2.0 * x + 10.0 * w * xp.sin(w * x)

    return fun


def make_styblinski_tang(xp: Library, n: int) -> Any:
    """Styblinski-Tang function."""

    def fun(x: Any) -> Tuple[Any, Any]:
        x2 = x * x
        value = 0.5 * xp.sum(x2 * x2 - 16.0 * x2 + 5.0 * x)
        return value, 2.0 * x2 * x - 16.0 * x + 2.5

    return fun


# name: (function, lower bound, upper bound)
PROBLEMS: Dict[str, Tuple[Any, float, float]] = {
    "Quadratic": (make_quadratic, -0.3, 0.4),
    "Rosenbrock": (make_rosenbrock, -2.0, 0.8),
    "Rastrigin": (make_rastrigin, -5.12, 5.12),
    "Styblinski-Tang": (make_styblinski_tang, -5.0, 5.0),
}


# ---------------------------------------------------------------------------
# Array libraries
# ---------------------------------------------------------------------------


def get_library(name: str, device: str) -> Optional[Library]:
    """Return the library, or None if it cannot be used with this device."""
    is_gpu = device == "gpu"
    if name == "numpy":
        if is_gpu:
            return None
        return Library(np.asarray, np.cos, np.sin, np.sum, np.concatenate)

    if name == "cupy":
        if not is_gpu:
            return None
        import cupy as cp

        if not cp.cuda.is_available():
            return None
        return Library(cp.asarray, cp.cos, cp.sin, cp.sum, cp.concatenate)

    if name == "jax":
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        try:
            jax_device = jax.devices(device)[0]
        except RuntimeError:  # not available
            return None
        return Library(
            lambda a: jax.device_put(a, jax_device),
            jnp.cos,
            jnp.sin,
            jnp.sum,
            jnp.concatenate,
            jax.jit,
            lambda: jax.default_device(jax_device),
        )

    if name == "torch":
        import torch

        if is_gpu and not torch.cuda.is_available():
            return None
        torch_device = "cuda" if is_gpu else "cpu"
        return Library(
            lambda a: torch.as_tensor(a, device=torch_device),
            torch.cos,
            torch.sin,
            torch.sum,
            torch.cat,
        )

    import tensorflow as tf

    if is_gpu and not tf.config.list_physical_devices("GPU"):
        return None
    return Library(
        tf.convert_to_tensor,
        tf.cos,
        tf.sin,
        tf.reduce_sum,
        lambda arrays: tf.concat(arrays, axis=0),
        tf.function,
        lambda: tf.device(f"/{device.upper()}:0"),
    )


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------


def measure(
    xp: Library, problem: str, n: int, n_iter: int, n_trials: int, is_scipy: bool
) -> Tuple[float, float]:
    """Return the time per iteration in ms, and the final objective function."""
    make_fun, lb, ub = PROBLEMS[problem]
    x0 = np.random.default_rng(0).uniform(lb, ub, n)
    bounds = np.empty((n, 2))
    bounds[:] = lb, ub
    options = {"maxiter": n_iter, "ftol": 0.0, "gtol": 0.0}

    with xp.device():
        fun = xp.compile(make_fun(xp, n))
        x = xp.asarray(x0)

        def solve(maxiter: int = n_iter) -> Any:
            opts: Any = {**options, "maxiter": maxiter}
            if is_scipy:
                return minimize(
                    fun, x0, jac=True, bounds=bounds, method="L-BFGS-B", options=opts
                )
            return minimize_lbfgsb(x0=x, fun=fun, jac=True, bounds=bounds, **opts)

        solve()  # compilation, and allocation of the memory
        times = []
        for _ in range(n_trials):
            # The solver needs the results of each iteration on the host, so that there
            # is no pending computation on the GPU when it returns
            start = perf_counter()
            res = solve()
            duration = perf_counter() - start
            times.append(1e3 * duration / max(res.nit, 1))
            # Large problems take time, and their measures are less noisy
            if duration * len(times) > MAX_TIME:
                break
    return min(times), float(res.fun)


# ---------------------------------------------------------------------------
# Characteristics of the computer
# ---------------------------------------------------------------------------


def run_command(*command: str) -> str:
    """Return the output of a command, empty if it is not available."""
    try:
        res = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return res.stdout.decode(errors="replace").strip() if res.returncode == 0 else ""


def read_file(path: str) -> str:
    """Return the content of a file, empty if it does not exist."""
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return ""


def read_powershell(cls: str, prop: str) -> str:
    """Return a property of the computer on Windows."""
    query = f"(Get-CimInstance {cls} | Select-Object -First 1).{prop}"
    return run_command("powershell", "-NoProfile", "-Command", query)


def get_machine() -> Tuple[str, str, float]:
    """Return the model of the computer, the processor, and the memory in bytes."""
    system = platform.system()
    if system == "Darwin":
        return (
            run_command("sysctl", "-n", "hw.model"),
            run_command("sysctl", "-n", "machdep.cpu.brand_string"),
            float(run_command("sysctl", "-n", "hw.memsize") or 0),
        )
    if system == "Windows":
        return (
            read_powershell("Win32_ComputerSystem", "Model"),
            read_powershell("Win32_Processor", "Name"),
            float(read_powershell("Win32_ComputerSystem", "TotalPhysicalMemory") or 0),
        )
    dmi = "/sys/devices/virtual/dmi/id/"
    # The commercial name is in product_version for some manufacturers (e.g. Lenovo)
    parts = [read_file(dmi + f) for f in ("sys_vendor", "product_name")]
    if parts[0].lower() == "lenovo":
        parts.append(read_file(dmi + "product_version"))
    cpu = ""
    for line in read_file("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            cpu = line.split(":", 1)[1]
            break
    memory = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    return " ".join(p for p in parts if p), cpu, memory


def get_os() -> str:
    """Return the name of the operating system."""
    for line in read_file("/etc/os-release").splitlines():
        if line.startswith("PRETTY_NAME="):
            name = line.split("=", 1)[1].strip('"')
            return f"{name} (Linux {platform.release()})"
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return f"{platform.system()} {platform.release()}"


def get_version(library: str) -> str:
    """Return the version of an imported library."""
    return str(getattr(sys.modules.get(library), "__version__", "unknown"))


def get_environment(libraries: List[str]) -> List[Tuple[str, str]]:
    """Return the characteristics of the computer and of the libraries."""
    model, cpu, memory = get_machine()
    gpu = run_command(
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader",
    )
    gpus = []
    for line in gpu.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) == 3:
            gpus.append(f"{fields[0]} ({fields[1]}, driver {fields[2]})")
    versions = [f"lbfgsb {get_version('lbfgsb')}"]
    versions += [f"{NAMES[lib]} {get_version(lib)}" for lib in libraries]
    return [
        ("Computer", model or "unknown"),
        (
            "Processor",
            f"{' '.join(cpu.split()) or platform.machine()}"
            f" ({os.cpu_count()} logical cores)",
        ),
        ("Memory", f"{memory / 1024**3:.0f} GB" if memory else "unknown"),
        ("GPU", ", ".join(gpus) or "none detected"),
        ("System", get_os()),
        ("Python", platform.python_version()),
        ("Libraries", ", ".join(versions)),
        ("Date", date.today().isoformat()),
    ]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def format_time(time: float) -> str:
    """Format a time with around three significant digits."""
    return f"{time:.0f}" if time >= 100.0 else f"{time:.{1 if time >= 10.0 else 2}f}"


def format_table(rows: List[List[str]], fmt: str) -> str:
    """Return a table, in reStructuredText or Markdown. The first row is the header."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]

    def align(row: List[str], sep: str) -> str:
        # The first column contains text, and the others numbers
        cells = [row[0].ljust(widths[0])]
        cells += [c.rjust(w) for c, w in zip(row[1:], widths[1:])]
        return sep.join(cells)

    if fmt == "md":
        lines = [f"| {align(row, ' | ')} |" for row in rows]
        rule = [":" + "-" * (widths[0] - 1)] + ["-" * (w - 1) + ":" for w in widths[1:]]
        lines.insert(1, f"| {' | '.join(rule)} |")
        return "\n".join(lines)

    border = "  ".join("=" * w for w in widths)
    body = [align(row, "  ").rstrip() for row in rows]
    return "\n".join([border, body[0], border, *body[1:], border])


def format_results(
    results: Dict[str, Dict[Tuple[str, int], float]],
    sizes: List[int],
    environment: List[Tuple[str, str]],
    n_iter: int,
    fmt: str,
) -> str:
    """Return the text to paste in the README."""
    columns = list(results)
    rows = [["Function", "Variables", *columns]]
    for problem in PROBLEMS:
        for n in sizes:
            times = [results[c].get((problem, n)) for c in columns]
            best = min((t for t in times if t is not None), default=None)
            cells = [
                "n/a"
                if t is None
                else (f"**{format_time(t)}**" if t == best else format_time(t))
                for t in times
            ]
            rows.append([problem, f"{n:,}", *cells])
    code = "`" if fmt == "md" else "``"
    text = (
        f"Time per iteration in milliseconds (lower is better, the best is in bold),\n"
        f"including the evaluation of the function and of its gradient, for {n_iter}\n"
        "iterations in double precision. The first column of results is the L-BFGS-B\n"
        f"implementation of SciPy, and the others are {code}minimize_lbfgsb{code}\n"
        "with each array library."
    )
    bullets = "\n".join(f"- **{key}**: {value}" for key, value in environment)
    return f"{text}\n\n{format_table(rows, fmt)}\n\n{bullets}\n"


def log(message: str) -> None:
    """Print to the standard error, as the standard output only contains the table."""
    print(message, file=sys.stderr, flush=True)


def main() -> None:
    """Run the benchmark."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[1_000, 100_000, 1_000_000]
    )
    parser.add_argument(
        "--libraries", nargs="+", choices=LIBRARIES, default=list(LIBRARIES)
    )
    parser.add_argument(
        "--devices", nargs="+", choices=("cpu", "gpu"), default=["cpu", "gpu"]
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--format", choices=("rst", "md"), default="rst")
    args = parser.parse_args()
    if min(args.sizes) < 2:
        parser.error("at least two variables are required")

    numpy_library = get_library("numpy", "cpu")
    assert numpy_library is not None
    runs: List[Tuple[str, Library, bool]] = [("SciPy", numpy_library, True)]
    used = ["scipy", "numpy"]
    for name in args.libraries:
        for device in args.devices:
            try:
                library = get_library(name, device)
            except Exception as e:  # not installed, or broken installation
                log(f"{NAMES[name]} is skipped: {type(e).__name__}: {e}")
                break
            if library is None:
                continue
            label = NAMES[name]
            if name not in ("numpy", "cupy"):
                label += f" {device.upper()}"
            runs.append((label, library, False))
            if name not in used:
                used.append(name)

    results: Dict[str, Dict[Tuple[str, int], float]] = {}
    for label, library, is_scipy in runs:
        results[label] = {}
        for problem in PROBLEMS:
            for n in args.sizes:
                try:
                    time, fun = measure(
                        library, problem, n, args.iterations, args.trials, is_scipy
                    )
                except Exception as e:  # e.g. not enough memory on the GPU
                    log(f"{label:15s} {problem:15s} {n:>10,} failed: {e}")
                    continue
                results[label][problem, n] = time
                log(f"{label:15s} {problem:15s} {n:>10,} {time:10.3f} ms  f={fun:.8g}")

    environment = get_environment(used)
    print(
        format_results(results, args.sizes, environment, args.iterations, args.format)
    )


if __name__ == "__main__":
    main()
