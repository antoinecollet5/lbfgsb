import marimo

__generated_with = "0.26.1"
app = marimo.App(app_title="lbfgsb - Benchmarks")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Benchmarks

    `minimize_lbfgsb` is compared with the L-BFGS-B implementation of SciPy, which is
    written in C. Both are given the same problems, starting points and stop criteria.
    """)


@app.cell
def _():
    import io
    import logging
    from time import perf_counter

    import matplotlib.pyplot as plt
    import numpy as np
    from lbfgsb import benchmarks, minimize_lbfgsb
    from scipy.optimize import minimize

    return (
        benchmarks,
        io,
        logging,
        minimize,
        minimize_lbfgsb,
        np,
        perf_counter,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Test functions

    The first problem is the minimization of $10 x_1^2 + x_2^2$ with $x \geq 1$, whose
    solution is on the bounds. The others are the usual functions of `lbfgsb.benchmarks`.
    The distance is the one to the global minimum.
    """)


@app.cell
def _(benchmarks, np):
    def quad(x):
        return 10.0 * x[0] ** 2 + x[1] ** 2

    def quad_grad(x):
        return np.array([20.0 * x[0], 2.0 * x[1]])

    # name: (function, gradient, x0, lower bound, upper bound, solution)
    problems = {
        "Quadratic": (quad, quad_grad, [5.0, 5.0], 1.0, 8.0, [1.0, 1.0]),
        "Rosenbrock": (
            benchmarks.rosenbrock,
            benchmarks.rosenbrock_grad,
            [-0.8, -1.0],
            -2.0,
            2.0,
            [1.0, 1.0],
        ),
        "Beale": (
            benchmarks.beale,
            benchmarks.beale_grad,
            [2.5, -1.3],
            -4.5,
            4.5,
            [3.0, 0.5],
        ),
        "Ackley": (
            benchmarks.ackley,
            benchmarks.ackley_grad,
            [-0.8, -1.0],
            -2.0,
            2.0,
            [0.0, 0.0],
        ),
        "Styblinski-Tang": (
            benchmarks.styblinski_tang,
            benchmarks.styblinski_tang_grad,
            [-0.5, 1.0],
            -5.0,
            5.0,
            [-2.903534, -2.903534],
        ),
    }
    return (problems,)


@app.cell
def _(minimize, minimize_lbfgsb, np, problems):
    def solve(name, ftol=1e-10, gtol=1e-8):
        """Return the results and the successive points of both implementations."""
        fun, jac, x0, lb, ub, _ = problems[name]
        x0 = np.array(x0)
        bounds = np.full((x0.size, 2), [lb, ub])
        paths = {"lbfgsb": [x0], "SciPy": [x0]}
        results = {
            "lbfgsb": minimize_lbfgsb(
                x0=x0,
                fun=fun,
                jac=jac,
                bounds=bounds,
                ftol=ftol,
                gtol=gtol,
                callback=lambda x, state: bool(paths["lbfgsb"].append(x)),
            ),
            "SciPy": minimize(
                fun,
                x0,
                jac=jac,
                bounds=bounds,
                method="L-BFGS-B",
                options={"ftol": ftol, "gtol": gtol},
                callback=lambda x: paths["SciPy"].append(x.copy()),
            ),
        }
        for key, res in results.items():
            if not np.array_equal(paths[key][-1], res.x):
                paths[key].append(res.x)
        return results, {key: np.array(path) for key, path in paths.items()}

    return (solve,)


@app.cell
def _(mo, np, problems, solve):
    def get_rows():
        for name, (*_, solution) in problems.items():
            for solver, res in solve(name)[0].items():
                yield {
                    "Problem": name,
                    "Solver": solver,
                    "Iterations": int(res.nit),
                    "Evaluations": int(res.nfev),
                    "Objective": f"{res.fun:.3e}",
                    "Distance": f"{np.abs(res.x - solution).max():.1e}",
                }

    mo.ui.table(list(get_rows()), selection=None, pagination=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    L-BFGS-B is a local method: for functions with several minima (Ackley and
    Styblinski-Tang), the solution which is found depends on the starting point.

    The successive points can be displayed for each problem:
    """)


@app.cell
def _(mo, problems):
    problem = mo.ui.dropdown(list(problems), value="Rosenbrock", label="Problem")
    problem
    return (problem,)


@app.cell
def _(np, plt, problem, problems, solve):
    # Colors, line styles and markers of the solvers
    styles = {
        "SciPy": dict(color="#f47230", ls="-", marker="o", ms=8, lw=2),
        "lbfgsb": dict(color="#257de0", ls="--", marker="o", ms=4, lw=2),
    }

    def plot_paths(name):
        fun, _, _, lb, ub, solution = problems[name]
        results, paths = solve(name)

        fig, (ax_path, ax_conv) = plt.subplots(
            1, 2, figsize=(11, 4.8), constrained_layout=True
        )
        grid = np.linspace(lb, ub, 150)
        values = np.array([[fun(np.array([x1, x2])) for x1 in grid] for x2 in grid])
        levels = np.logspace(-2, 0, 14) * np.ptp(values) + values.min()
        ax_path.contour(grid, grid, values, levels=levels, colors="#cccccc", zorder=0)
        ax_path.plot(*solution, "*", ms=14, color="#191919", label="Solution", ls="")
        ax_path.set(xlabel="$x_1$", ylabel="$x_2$", title=f"{name}: path")

        lowest = min(res.fun for res in results.values())
        for solver, style in styles.items():
            path = paths[solver]
            gap = np.array([fun(x) for x in path]) - lowest
            ax_path.plot(path[:, 0], path[:, 1], label=solver, **style)
            ax_conv.semilogy(np.maximum(gap, 1e-16), label=solver, **style)
        ax_conv.set(
            xlabel="Iteration",
            ylabel="Difference with the lowest value found",
            title=f"{name}: convergence",
        )
        ax_conv.grid(color="#e5e5e5")
        for ax in (ax_path, ax_conv):
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False)
        return fig

    plot_paths(problem.value)
    return (styles,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Time per iteration

    The Rosenbrock function of the previous section is now repeated for many independent
    pairs of variables. An implementation in Python cannot be as fast as SciPy when the
    objective function takes no time to evaluate, as here. The difference is negligible for
    expensive ones, and the gap closes when the number of variables increases.
    """)


@app.cell
def _(benchmarks, minimize, minimize_lbfgsb, np, perf_counter):
    def rosenbrock_large(x):
        return np.sum(benchmarks.rosenbrock(x.reshape(2, -1)))

    def rosenbrock_large_grad(x):
        return benchmarks.rosenbrock_grad(x.reshape(2, -1)).ravel()

    def measure(n, n_trials=5):
        """Return the time per iteration in ms for n variables."""
        rng = np.random.default_rng(0)
        x0 = np.repeat([-0.8, -1.0], n // 2) + rng.uniform(-0.2, 0.2, n)
        bounds = np.full((n, 2), [-2.0, 2.0])
        kwargs = dict(x0=x0, fun=rosenbrock_large, jac=rosenbrock_large_grad)
        options = dict(maxiter=20, ftol=0.0, gtol=0.0)
        solvers = {
            "SciPy": lambda: minimize(
                **kwargs, bounds=bounds, method="L-BFGS-B", options=options
            ),
            "lbfgsb": lambda: minimize_lbfgsb(**kwargs, bounds=bounds, **options),
        }
        times = {}
        for solver, run in solvers.items():
            trials = []
            for _ in range(n_trials):
                start = perf_counter()
                res = run()
                trials.append(1e3 * (perf_counter() - start) / res.nit)
            times[solver] = min(trials)
        return times

    sizes = [10, 100, 1_000, 10_000, 100_000]
    times = [measure(n) for n in sizes]
    return sizes, times


@app.cell
def _(mo, sizes, times):
    mo.ui.table(
        [
            {
                "Variables": f"{n:,}",
                "SciPy (ms)": round(t["SciPy"], 3),
                "lbfgsb (ms)": round(t["lbfgsb"], 3),
                "Ratio": round(t["lbfgsb"] / t["SciPy"], 1),
            }
            for n, t in zip(sizes, times)
        ],
        selection=None,
        pagination=False,
    )


@app.cell
def _(plt, sizes, styles, times):
    def plot_times():
        fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
        for solver, style in styles.items():
            ax.loglog(
                sizes, [t[solver] for t in times], label=solver, **{**style, "ms": 8}
            )
        ax.set(xlabel="Number of variables", ylabel="Time per iteration (ms)")
        ax.grid(color="#e5e5e5")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        return fig

    plot_times()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The array libraries (NumPy, CuPy, JAX, PyTorch and TensorFlow) are compared by the script
    `dev/benchmark_backends.py`.

    ## Display and abnormal termination

    Details are given at each iteration if a logger is provided, depending on `iprint`.
    Here, the solver stops immediately because the gradient is so large at the starting point
    that its squared norm cannot be represented by a float.
    """)


@app.cell
def _(io, logging, minimize_lbfgsb, mo, np):
    def func(x):
        return np.sum(x + np.exp(-10.0 * x))

    def func_grad(x):
        return 1.0 - 10.0 * np.exp(-10.0 * x)

    stream = io.StringIO()
    logger = logging.Logger("L-BFGS-B", level=logging.INFO)
    logger.addHandler(logging.StreamHandler(stream))

    res_abnormal = minimize_lbfgsb(
        x0=np.array([-50.0]),
        fun=func,
        jac=func_grad,
        logger=logger,
        iprint=100,
    )
    mo.plain_text(f"{stream.getvalue()}\n{res_abnormal}")


if __name__ == "__main__":
    app.run()
