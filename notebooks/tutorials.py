import marimo

__generated_with = "0.26.1"
app = marimo.App(app_title="lbfgsb - Tutorials")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tutorials

    ## 🚀 Quick start

    To install `lbfgsb`, the easiest way is through `pip`:

    ```bash
    pip install lbfgsb
    ```

    Or alternatively using `conda`

    ```bash
    conda install lbfgsb
    ```

    You might also clone the repository and install from source

    ```bash
    pip install -e .
    ```

    Once the installation is done, given an optimization problem defined by an objective
    function and a feasible space:
    """)


@app.cell
def _():
    import numpy as np
    from lbfgsb.types import NDArrayFloat  # for type hints, numpy array of floats

    return NDArrayFloat, np


@app.cell
def _(NDArrayFloat, np):
    def rosenbrock(x: NDArrayFloat) -> float:
        """
        The Rosenbrock function.

        Parameters
        ----------
        x : array_like
            Array of points at which the Rosenbrock function is to be computed.
            It can be of shape (m,) or (m, n), m being the number of variables per
            vector of parameters and n the number of different vectors.

        Returns
        -------
        float
            The Rosenbrock function with size (n,).
        """
        x = np.asarray(x)
        sum1 = ((x[1:] - x[:-1] ** 2.0) ** 2.0).sum(axis=0)
        sum2 = np.square(1.0 - x[:-1]).sum(axis=0)
        return 100.0 * sum1 + sum2

    def rosenbrock_grad(x: NDArrayFloat) -> NDArrayFloat:
        """
        The gradient of the Rosenbrock function.

        Parameters
        ----------
        x : array_like
            Array of points at which the gradient is to be computed.
            It can be of shape (m,) or (m, n), m being the number of variables per
            vector of parameters and n the number of different vectors.

        Returns
        -------
        NDArrayFloat
            The gradient(s) of the Rosenbrock function with the same shape as x.
        """
        x = np.asarray(x)
        g = np.zeros(x.shape)
        # derivation of sum1
        g[1:] += 100.0 * (2.0 * x[1:] - 2.0 * x[:-1] ** 2.0)
        g[:-1] += 100.0 * (-4.0 * x[1:] * x[:-1] + 4.0 * x[:-1] ** 3.0)
        # derivation of sum2
        g[:-1] += 2.0 * (x[:-1] - 1.0)
        return g

    lb = np.array([-2, -2])  # lower bounds
    ub = np.array([2, 2])  # upper bounds
    # The number of variables to optimize is len(bounds)
    bounds = np.array((lb, ub)).T
    x0 = np.array([-0.8, -1])  # The initial guess
    return bounds, rosenbrock, rosenbrock_grad, x0


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The optimal solution can be found following:
    """)


@app.cell
def _(bounds, rosenbrock, rosenbrock_grad, x0):
    from lbfgsb import minimize_lbfgsb

    res = minimize_lbfgsb(
        x0=x0,
        fun=rosenbrock,
        jac=rosenbrock_grad,
        bounds=bounds,
        ftol=1e-5,
        gtol=1e-5,
    )
    return minimize_lbfgsb, res


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `minimize_lbfgsb` returns an `OptimizeResult` instance (from
    [Scipy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.OptimizeResult.html))
    that contains the results of the optimization:
    """)


@app.cell
def _(mo, res):
    mo.plain_text(str(res))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Note that unlike `minimize` from scipy, `minimize_lbfgsb` does not accept `args` nor
    `kwargs`. Hence you will have to define wrappers if needed.
    """)


@app.cell
def _(NDArrayFloat):
    # This cannot be passed to minimize_lbfgsb
    def my_cost_function(
        x: NDArrayFloat,
        arg1: int,
        arg2: float,
        *,
        kwargs1: int = 0,
        kwargs2: str = "blabla",
    ) -> float:
        """Return a float and takes args and kwargs."""
        return 5657.0  # just do something and return a float

    # This can be passed to minimize_lbfgsb
    def my_wrapper(x: NDArrayFloat) -> float:
        """Return a float and only takes x."""
        return my_cost_function(x, 10, 239.9, kwargs1=1, kwargs2="blabla2")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 🛠️ Unique features

    Here are some of the unique features that this implementation provides (to the best of
    our knowledge in 2025).

    ### ✨ Checkpointing

    In quasi-Newtons (L-BFGS-B is one of them), the inverse of the Hessian is approximated
    from the series of the (`m` last) past gradients. If the optimization is stopped, the
    history is lost and restarting the optimization would result in a slower convergence
    (more total objective function and gradient calls) because the inverse Hessian would be
    reinitiated as the identity.

    Let's take the previous example with the rosenbrock objective function. But this time,
    the process is stopped after three calls of the function (`maxfun=3`)
    """)


@app.cell
def _(bounds, minimize_lbfgsb, mo, rosenbrock, rosenbrock_grad, x0):
    res_3_fun = minimize_lbfgsb(
        x0=x0,
        fun=rosenbrock,
        jac=rosenbrock_grad,
        bounds=bounds,
        ftol=1e-5,
        gtol=1e-5,
        maxfun=3,
    )
    mo.plain_text(str(res_3_fun))
    return (res_3_fun,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Resuming the minimization from the previous parameters state (`x0=res_3_fun.x`):
    """)


@app.cell
def _(bounds, minimize_lbfgsb, mo, res_3_fun, rosenbrock, rosenbrock_grad):
    res_final = minimize_lbfgsb(
        x0=res_3_fun.x,
        fun=rosenbrock,
        jac=rosenbrock_grad,
        bounds=bounds,
        ftol=1e-5,
        gtol=1e-5,
    )
    mo.plain_text(str(res_final))
    return (res_final,)


@app.cell(hide_code=True)
def _(mo, res, res_3_fun, res_final):
    mo.md(f"""
    The total number of calls to the objective function and to its gradient is
    `{res_3_fun.nfev} + {res_final.nfev} = {res_3_fun.nfev + res_final.nfev}`, versus
    `{res.nfev}` originally. In addition, one needs to compute it manually because it
    loses track of the state when restarting `L-BFGS-B`. Also one sees that the final
    result is different.

    With the checkpointing, it is possible to restore the last state in a straightforward
    manner and obtain the same results:
    """)


@app.cell
def _(bounds, minimize_lbfgsb, mo, res_3_fun, rosenbrock, rosenbrock_grad):
    res_checkpoint = minimize_lbfgsb(
        x0=res_3_fun.x,
        fun=rosenbrock,
        jac=rosenbrock_grad,
        bounds=bounds,
        ftol=1e-5,
        gtol=1e-5,
        checkpoint=res_3_fun,
    )
    mo.plain_text(str(res_checkpoint))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Note that this time, we keep track of `nfev` and `njev`. In addition, the result is the
    same as minimizing the function in a single run. This can be pretty useful if computing
    the objective function and its gradient is expensive but one is not so sure about what
    stopping criteria to use.

    ### ✨ Callback

    Our implementation of L-BFGS-B allows to use several standard stop criteria:

    - The absolute value of the objective function.
    - The change in objective function value between two iterations.
    - The norm of the objective function gradient.
    - The maximum number of iterations.
    - The maximum number of objective function calls.

    The callback mechanism allows to enhance these possibilities and define custom stopping
    criteria. For example, one can redefine the criterion based on the number of objective
    function evaluations (`maxfun`). If the algorithm should stop, the callback must return
    `True`.
    """)


@app.cell
def _(
    NDArrayFloat,
    bounds,
    minimize_lbfgsb,
    mo,
    rosenbrock,
    rosenbrock_grad,
    x0,
):
    from scipy.optimize import OptimizeResult

    def my_custom_callback(xk: NDArrayFloat, state: OptimizeResult) -> bool:
        # if the objective function has been called 10 times or more => stop
        return state.nfev >= 10

    res_callback = minimize_lbfgsb(
        x0=x0,
        fun=rosenbrock,
        jac=rosenbrock_grad,
        bounds=bounds,
        ftol=1e-5,
        gtol=1e-5,
        callback=my_custom_callback,
    )
    mo.plain_text(str(res_callback))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### ✨ Cost function update

    Function to update the gradient sequence. This allows changing the objective function
    definition on the fly. In the first place this functionality is dedicated to regularized
    problems for which the regularization weight is computed while optimizing the cost
    function. In order to get a Hessian matching the new definition of `fun`, the gradient
    sequence must be updated.

    ```python
    update_fun_def(x, f0, f0_old, grad, x_deque, grad_deque)
    # -> f0, f0_old, grad, updated grad_deque
    ```

    🏗️ Complete example with supporting paper coming Q1 2026.
    """)


if __name__ == "__main__":
    app.run()
