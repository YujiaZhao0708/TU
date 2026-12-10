# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""Lightweight symbolic regression via evolutionary search over sympy trees.

Unlike PySR (which requires a Julia runtime), this module builds expression
trees from a small grammar and evolves them with tournament selection,
crossover, and mutation.  Numeric constants in each candidate are optimised
by ``scipy.optimize.minimize`` before scoring, so the search explores
*structure* while leaving continuous parameters to a proper optimiser.

The result is returned in the same dict format as every other family in
``TU.science.families``, so it plugs into the holdout / extrapolation /
unseen-family validation without any special casing.
"""

from __future__ import annotations

import math
import operator
import signal
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import sympy

# ---------------------------------------------------------------------------
# Expression-tree representation
# ---------------------------------------------------------------------------

#: THE SYMBOLIC FORM MUST BE THE FUNCTION THAT WAS FITTED.
#:
#: Three of these operators are guarded numerically so the search cannot blow
#: up on a negative logarithm or a fractional power of a negative base, and for
#: a long time only the *numerics* were guarded: `to_sympy` emitted the plain
#: mathematical operator. A discovered law therefore printed as
#:
#:     a = 0.1834*closing**0.5875 + 0.1199
#:
#: while computing `0.1834*Abs(closing)**0.5875 + 0.1199`. At a closing speed
#: of -4 m/s a reader works out -0.35 and the model returns +0.42: not a
#: rounding difference, the opposite sign. Every downstream use of a symbolic
#: result - the statement in the knowledge graph, the formula in a report, a
#: human checking it against a mechanism - was reading a different function
#: from the one that was scored, and the whole value of symbolic regression
#: over a parametric family is that the result can be read.
#:
#: So each guarded operator now emits its guard. The expressions are uglier
#: and they are true.
_LOG_FLOOR = sympy.Float(1e-300)
_POW_FLOOR = sympy.Float(1e-12)
_POW_CEIL = sympy.Float(1e6)
_DIV_FLOOR = 1e-12

#: Unary functions the grammar may use, mapped to numpy implementations.
_UNARY = {
    "exp": (lambda a: sympy.exp(sympy.Min(sympy.Max(a, -700), 700)),
            lambda a: np.exp(np.clip(a, -700, 700))),
    "log": (lambda a: sympy.log(sympy.Max(a, _LOG_FLOOR)),
            lambda a: np.log(np.clip(a, 1e-300, None))),
    "sqrt": (lambda a: sympy.sqrt(sympy.Max(a, 0)),
             lambda a: np.sqrt(np.clip(a, 0, None))),
    "abs": (sympy.Abs, np.abs),
    "tanh": (sympy.tanh, np.tanh),
}

#: Binary operators.
_BINARY = {
    "+": (operator.add, np.add),
    "-": (operator.sub, np.subtract),
    "*": (operator.mul, np.multiply),
    # The denominator floor only bites at a singularity the expression would
    # not survive anyway, so it is rendered plainly; the reader of `x/y` is
    # not misled about the sign or the shape of anything.
    "/": (operator.truediv, lambda a, b: np.divide(a, np.where(np.abs(b) < _DIV_FLOOR, _DIV_FLOOR, b))),
    "**": (lambda a, b: sympy.Pow(
               sympy.Min(sympy.Max(sympy.Abs(a), _POW_FLOOR), _POW_CEIL),
               sympy.Min(sympy.Max(b, -10), 10)),
           lambda a, b: np.power(np.clip(np.abs(a), 1e-12, 1e6),
                                 np.clip(b, -10, 10))),
}


#: The key a bare array is filed under when a caller passes one instead of a
#: mapping. Never appears in a rendered expression: `to_sympy` is always given
#: real names by the fitter that produced the tree.
_SOLE_VARIABLE = "__x__"


def _column(data: "Mapping[str, Any]", name: Any) -> Any:
    """One variable's column, tolerating a tree built before names existed.

    A `var` node carried no name while the grammar had one variable, and the
    fits that grammar produced are on disk. `None` therefore means "the only
    variable", which is unambiguous exactly when there is one.
    """
    if name is None or name not in data:
        if len(data) == 1:
            return next(iter(data.values()))
        raise KeyError(
            f"expression reads variable {name!r}, which is not among "
            f"{sorted(data)}")
    return data[name]


def _any_column(data: "Mapping[str, np.ndarray]") -> np.ndarray:
    """Any column, for shaping a constant. They all have the same length."""
    return next(iter(data.values()))


@dataclass
class _Node:
    """One node in a symbolic expression tree."""
    kind: str          # "var", "const", "unary", "binary"
    value: Any = None  # variable name, constant float, op name
    children: tuple["_Node", ...] = ()

    @property
    def size(self) -> int:
        return 1 + sum(c.size for c in self.children)

    def constants(self) -> list[float]:
        """Collect all constant values in depth-first order."""
        if self.kind == "const":
            return [float(self.value)]
        out: list[float] = []
        for c in self.children:
            out.extend(c.constants())
        return out

    def set_constants(self, values: Sequence[float]) -> int:
        """Set constants in depth-first order; return count consumed."""
        if self.kind == "const":
            self.value = float(values[0])
            return 1
        pos = 0
        for c in self.children:
            pos += c.set_constants(values[pos:])
        return pos

    def evaluate(self, data: "Mapping[str, np.ndarray]") -> np.ndarray:
        """Evaluate the tree over a mapping of variable name to column.

        A mapping rather than one array because a car-following law is a
        function of three measured quantities - spacing, speed and the speed
        difference - and a one-variable grammar cannot represent it at all.
        `_column` keeps the single-variable case working unchanged: a tree
        built with one name reads that name whatever it was called.
        """
        if not isinstance(data, Mapping):
            # A bare array is the single-variable call this module had for its
            # whole life, and `families.py` still makes it. Wrapped at the
            # root only: the recursion below passes the mapping down, so the
            # check costs one isinstance per node and no allocation.
            data = {_SOLE_VARIABLE: np.asarray(data, dtype=float)}
        if self.kind == "var":
            return _column(data, self.value).copy()
        if self.kind == "const":
            return np.full_like(_any_column(data), self.value, dtype=float)
        if self.kind == "unary":
            _, fn = _UNARY[self.value]
            child_val = self.children[0].evaluate(data)
            return fn(child_val)
        # binary
        _, fn = _BINARY[self.value]
        left = self.children[0].evaluate(data)
        right = self.children[1].evaluate(data)
        return fn(left, right)

    def to_sympy(self, symbols: "Mapping[str, sympy.Symbol]") -> sympy.Expr:
        """Convert to a sympy expression for pretty-printing."""
        if self.kind == "var":
            return _column(symbols, self.value)
        if self.kind == "const":
            return sympy.Float(self.value, 6)
        if self.kind == "unary":
            sym_fn, _ = _UNARY[self.value]
            return sym_fn(self.children[0].to_sympy(symbols))
        sym_fn, _ = _BINARY[self.value]
        return sym_fn(self.children[0].to_sympy(symbols),
                      self.children[1].to_sympy(symbols))

    def copy(self) -> "_Node":
        return _Node(self.kind, self.value,
                     tuple(c.copy() for c in self.children))


# ---------------------------------------------------------------------------
# Random tree generation
# ---------------------------------------------------------------------------

def _random_tree(rng: np.random.Generator, depth: int, max_depth: int,
                 names: Sequence[str] = ()) -> _Node:
    """Build a random expression tree up to *max_depth*.

    `names` are the variables the grammar may read. The single-variable case
    draws no extra random number - `rng.choice` over one name would still
    consume one, and every fit already on disk was produced by a sequence
    that did not - so a one-variable search is bit-identical to what it was.
    """
    if depth >= max_depth or (depth >= 1 and rng.random() < 0.4):
        # leaf
        if rng.random() < 0.5:
            return _Node("var", _pick_name(rng, names))
        return _Node("const", float(rng.uniform(-2, 2)))
    if rng.random() < 0.3:
        name = rng.choice(list(_UNARY))
        return _Node("unary", name,
                     (_random_tree(rng, depth + 1, max_depth, names),))
    name = rng.choice(list(_BINARY))
    return _Node("binary", name,
                 (_random_tree(rng, depth + 1, max_depth, names),
                  _random_tree(rng, depth + 1, max_depth, names)))


# ---------------------------------------------------------------------------
# Genetic operations
# ---------------------------------------------------------------------------

def _pick_name(rng: np.random.Generator, names: Sequence[str]) -> Any:
    """Which variable a leaf reads. See `_random_tree` on the RNG sequence."""
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    return str(rng.choice(list(names)))


def _all_nodes(tree: _Node) -> list[_Node]:
    """Flat list of every node in *tree*."""
    out = [tree]
    for c in tree.children:
        out.extend(_all_nodes(c))
    return out


def _replace_subtree(tree: _Node, target: _Node, replacement: _Node) -> _Node:
    """Return a copy of *tree* with *target* replaced by *replacement*."""
    if tree is target:
        return replacement.copy()
    new_children = tuple(_replace_subtree(c, target, replacement)
                         for c in tree.children)
    return _Node(tree.kind, tree.value, new_children)


def _mutate(tree: _Node, rng: np.random.Generator, max_depth: int = 4,
            names: Sequence[str] = ()) -> _Node:
    nodes = _all_nodes(tree)
    pick = nodes[rng.integers(len(nodes))]
    new_sub = _random_tree(rng, 0, max(1, max_depth - 1), names)
    return _replace_subtree(tree, pick, new_sub)


def _crossover(a: _Node, b: _Node, rng: np.random.Generator) -> _Node:
    nodes_a = _all_nodes(a)
    nodes_b = _all_nodes(b)
    pick_a = nodes_a[rng.integers(len(nodes_a))]
    pick_b = nodes_b[rng.integers(len(nodes_b))]
    return _replace_subtree(a, pick_a, pick_b)


# ---------------------------------------------------------------------------
# Constant optimisation
# ---------------------------------------------------------------------------

def _optimise_constants(tree: _Node, x: "Mapping[str, np.ndarray]",
                        y: np.ndarray) -> _Node:
    """Optimise numeric constants in *tree* by least-squares."""
    consts = tree.constants()
    if not consts:
        return tree

    def objective(vals):
        tree.set_constants(vals)
        try:
            pred = tree.evaluate(x)
        except (ArithmeticError, ValueError, FloatingPointError):
            return 1e30
        pred = np.asarray(pred, dtype=float)
        if not np.all(np.isfinite(pred)):
            return 1e30
        with np.errstate(over="ignore", invalid="ignore"):
            mse = float(np.mean(np.square(y - pred)))
        return mse if math.isfinite(mse) else 1e30

    from scipy.optimize import minimize
    try:
        result = minimize(objective, np.array(consts, dtype=float),
                          method="Nelder-Mead",
                          options={"maxiter": 500, "xatol": 1e-8,
                                   "fatol": 1e-10, "adaptive": True})
        tree.set_constants(result.x)
    except Exception:
        tree.set_constants(consts)  # restore
    return tree


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _mse(tree: _Node, x: "Mapping[str, np.ndarray]",
         y: np.ndarray) -> float:
    try:
        pred = tree.evaluate(x)
    except (ArithmeticError, ValueError, FloatingPointError):
        return float("inf")
    pred = np.asarray(pred, dtype=float)
    if not np.all(np.isfinite(pred)):
        return float("inf")
    with np.errstate(over="ignore", invalid="ignore"):
        mse = float(np.mean(np.square(y - pred)))
    return mse if math.isfinite(mse) else float("inf")


def _bic_score(tree: _Node, x: "Mapping[str, np.ndarray]",
               y: np.ndarray, mse_floor: float = 1e-18) -> float:
    """BIC = n*ln(mse) + k*ln(n), with k = number of constants + 1."""
    mse = _mse(tree, x, y)
    if not math.isfinite(mse):
        return float("inf")
    n = len(y)
    k = len(tree.constants()) + 1  # +1 for noise variance
    return n * math.log(max(mse, mse_floor)) + k * math.log(n)


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------

def _evolve(x: "Mapping[str, np.ndarray]", y: np.ndarray,
            *, max_complexity: int, n_candidates: int,
            seed: int, names: Sequence[str] = ()) -> _Node | None:
    """Run a GP search and return the best tree, or None."""
    rng = np.random.default_rng(seed)
    pop_size = min(n_candidates, 200)
    n_gen = max(1, n_candidates // pop_size)
    max_depth = 4  # initial tree depth

    # Seed the population
    population: list[_Node] = []
    for _ in range(pop_size):
        t = _random_tree(rng, 0, max_depth, names)
        if t.size <= max_complexity:
            population.append(t)
    # Always include the simple candidates: x, a*x+b, a*x**2+b*x+c.
    # With several variables the same three are seeded for each of them: a
    # search that has to *discover* "the answer depends on spacing" before it
    # can refine that dependence wastes most of its budget rediscovering
    # linearity, and every published car-following model is at least linear
    # in one of its inputs.
    for _name in (names or (None,)):
        population.append(_Node("var", _name))
        population.append(_Node("binary", "+",
                                (_Node("binary", "*",
                                       (_Node("const", 1.0),
                                        _Node("var", _name))),
                                 _Node("const", 0.0))))
        population.append(
            _Node("binary", "+",
                  (_Node("binary", "+",
                         (_Node("binary", "*",
                                (_Node("const", 1.0),
                                 _Node("binary", "**",
                                       (_Node("var", _name),
                                        _Node("const", 2.0))))),
                          _Node("binary", "*",
                                (_Node("const", 1.0), _Node("var", _name))))),
                   _Node("const", 0.0))))

    # Optimise initial constants
    for t in population:
        _optimise_constants(t, x, y)

    def score(t: _Node) -> float:
        return _bic_score(t, x, y)

    best_tree: _Node | None = None
    best_score = float("inf")

    for _gen in range(n_gen):
        # Evaluate
        scores = [(score(t), t) for t in population]
        scores.sort(key=lambda pair: pair[0])

        # Track the best
        if scores and scores[0][0] < best_score:
            best_score = scores[0][0]
            best_tree = scores[0][1].copy()

        # Tournament selection + reproduction
        new_pop: list[_Node] = []
        # Keep top 10% (elitism)
        elite_n = max(2, pop_size // 10)
        for s, t in scores[:elite_n]:
            new_pop.append(t.copy())

        while len(new_pop) < pop_size:
            # Tournament of size 4
            idx = rng.integers(0, len(scores), size=min(4, len(scores)))
            candidates = [scores[i] for i in idx]
            winner = min(candidates, key=lambda p: p[0])[1]

            r = rng.random()
            if r < 0.3:
                # Mutation
                child = _mutate(winner.copy(), rng, max_depth, names)
            elif r < 0.7:
                # Crossover
                idx2 = rng.integers(0, len(scores), size=min(4, len(scores)))
                partner = min((scores[i] for i in idx2), key=lambda p: p[0])[1]
                child = _crossover(winner.copy(), partner.copy(), rng)
            else:
                # Reproduction
                child = winner.copy()

            # Enforce complexity limit
            if child.size <= max_complexity:
                _optimise_constants(child, x, y)
                new_pop.append(child)

        population = new_pop

    # Final evaluation
    for t in population:
        s = score(t)
        if s < best_score:
            best_score = s
            best_tree = t.copy()

    return best_tree


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

#: Significant digits kept when a discovered expression is written down.
#: Four is more than the search can justify and few enough to read.
_RENDER_DIGITS = 4

#: How long the tidying step may run before the expression is written down
#: untidied instead. A seed of the car-following search held a full core for
#: 29 hours. Sampling the live process gave 3,056 frames of
#: arbitrary-precision integer arithmetic - `k_mul`, `x_divrem`, `long_mod` -
#: and not one frame of numpy, scipy or BLAS; the only pure-Python
#: big-integer arithmetic anywhere on that path is sympy's, over the
#: rationals a Float turns into. Replaying the search's own grammar under its
#: own seed produced a 21-node tree at generation 37 that takes 42.9s to
#: render, after 0.04s, 0.34s, 2.72s and 7.10s in the generations before it.
#:
#: Every measured quantity about such a candidate - trajectory loss,
#: constants, accel r2, node count - is computed before the rendering starts.
#: The search hangs on the pretty-printing, and the guard beneath it was a
#: `try`, which catches a failure and cannot catch a step that does not stop.
RENDER_BUDGET_S = 10.0


class _RenderTimeout(Exception):
    """Raised into `sympy.simplify` when it has had its budget."""


def _bounded_simplify(expr: Any, budget_s: float = RENDER_BUDGET_S) -> Any:
    """`sympy.simplify`, or the expression unchanged if it runs too long.

    The bound is an interval timer, which only the main thread of a process
    may arm. Off the main thread the tidying is **skipped rather than run
    unbounded**: an untidied expression still reads, and a background thread
    that never returns is the failure this exists to prevent. Every
    unattended entry point in this repository - the CLI, the campaign
    daemon's spawned workers, the verification subprocesses - is the main
    thread of its own process, so the bound is armed where it matters.

    An alarm belonging to the caller is put back with the time this call
    consumed already deducted, so a deadline set outside still expires when
    it was going to, or immediately if it expired while we were inside.
    """
    if budget_s <= 0 or not hasattr(signal, "setitimer"):
        return expr
    if threading.current_thread() is not threading.main_thread():
        return expr

    def stop(signum: int, frame: Any) -> None:
        raise _RenderTimeout

    try:
        previous = signal.signal(signal.SIGALRM, stop)
    except ValueError:                  # not the main thread of the process
        return expr
    outer, _ = signal.setitimer(signal.ITIMER_REAL, budget_s)
    started = time.monotonic()
    try:
        return sympy.simplify(expr)
    except (_RenderTimeout, TypeError, ValueError, AttributeError,
            RecursionError, OverflowError):
        return expr
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if outer:
            signal.setitimer(signal.ITIMER_REAL,
                             max(outer - (time.monotonic() - started), 1e-6))


def _render(expr: Any) -> str:
    """A discovered expression, written so a person can read it.

    THE PREVIOUS RENDERING WAS UNUSABLE, AND THAT IS A RESULT, NOT A COSMETIC
    COMPLAINT. ``nsimplify`` was asked to tidy the constants and answered with
    ``(-119/9360)**(_v - 1829/8813)``: nine-digit rationals standing in for
    floats the optimiser had fitted to two. An expression in that form cannot
    be checked against a mechanism, cannot be quoted in a statement, and
    cannot be recognised as the same law twice - which is the entire value
    symbolic regression has over the parametric families. Rounding the floats
    and leaving them floats loses nothing the search ever knew.

    ``simplify`` is applied first and neither its failure nor its refusal to
    finish is an error: it is a best effort on an expression the evolutionary
    search had no reason to keep tidy, and an untidied expression still
    reads. See `_bounded_simplify` for what the second of those cost.
    """
    try:
        expr = _bounded_simplify(expr, RENDER_BUDGET_S)
    except _RenderTimeout:              # delivered after the timer was off
        pass
    try:
        rounded = {a: sympy.Float(round(float(a), _RENDER_DIGITS - 1
                                        - int(math.floor(math.log10(abs(float(a))))))
                                  if float(a) else 0.0)
                   for a in expr.atoms(sympy.Float, sympy.Rational)
                   if not a.is_Integer and math.isfinite(float(a))}
        expr = expr.xreplace(rounded)
    except (TypeError, ValueError, AttributeError, OverflowError):
        pass
    return str(expr)


def symbolic_fit(x: np.ndarray, y: np.ndarray, var: str, *,
                 max_complexity: int = 20, n_candidates: int = 500,
                 seed: int = 0) -> dict[str, Any] | None:
    """Search for an arbitrary mathematical expression fitting (x, y).

    One independent variable. `symbolic_fit_multi` is the general form; this
    is kept as its own entry point because it is what `science.families`
    calls, its signature is in every fit already on disk, and a one-variable
    search must keep producing exactly the expression it used to.

    Parameters
    ----------
    x, y : array-like
        The data to fit.  Must be 1-D with the same length.
    var : str
        The name of the independent variable (used in the expression string).
    max_complexity : int
        Maximum number of nodes in the expression tree (default 20).
    n_candidates : int
        Total evolutionary budget: population_size * generations (default 500).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict or None
        A dict with ``expr``, ``parameters``, ``family``, ``form``, ``n_params``,
        ``nodes``, and the numpy prediction function attached internally.
        Returns ``None`` when the search fails to produce any finite fit.
    """
    return symbolic_fit_multi({var: np.asarray(x, dtype=float)}, y,
                              max_complexity=max_complexity,
                              n_candidates=n_candidates, seed=seed)


def symbolic_fit_multi(columns: "Mapping[str, np.ndarray]", y: np.ndarray, *,
                       max_complexity: int = 20, n_candidates: int = 500,
                       seed: int = 0) -> dict[str, Any] | None:
    """Search for an expression in SEVERAL measured variables.

    WHY THIS EXISTS. A car-following model is a statement about how a driver's
    acceleration depends on the gap ahead, on their own speed, and on how fast
    that gap is closing - three quantities at once. The one-variable grammar
    could not represent such a law at all, so "discover a new car-following
    model" was not a question this system could be asked, only one it could be
    asked about a slice.

    The variables are named, and the names travel into the expression, because
    the whole value of symbolic regression over a parametric family is that a
    person can read the result and recognise a mechanism. `a = c*dv/s` is a
    sentence about relative speed and spacing; `a = c*x1/x0` is not.

    Every guard the one-variable path had still applies: constants are
    optimised by a proper optimiser rather than evolved, BIC pays for each
    one, and the caller scores the result on data the search never saw.
    """
    data = {str(name): np.asarray(col, dtype=float)
            for name, col in columns.items()}
    if not data:
        raise ValueError("symbolic regression needs at least one variable")
    y = np.asarray(y, dtype=float)
    lengths = {col.size for col in data.values()} | {y.size}
    if len(lengths) != 1:
        raise ValueError(
            f"every column and the response must have the same length; got "
            f"{ {k: v.size for k, v in data.items()} } against y={y.size}")
    names = tuple(data)

    tree = _evolve(data, y, max_complexity=max_complexity,
                   n_candidates=n_candidates, seed=seed, names=names)
    if tree is None:
        return None

    # Final constant optimisation
    _optimise_constants(tree, data, y)

    # Check that the fit is finite
    try:
        pred = tree.evaluate(data)
    except (ArithmeticError, ValueError, FloatingPointError, KeyError):
        return None
    pred = np.asarray(pred, dtype=float)
    if not np.all(np.isfinite(pred)):
        return None

    symbols = {name: sympy.Symbol(name) for name in names}
    expr_str = _render(tree.to_sympy(symbols))

    constants = tree.constants()
    nodes = tree.size

    # We store the tree itself so the Family predict/express callbacks can use it.
    return {
        "expr": expr_str,
        "parameters": constants if constants else [0.0],
        "family": "symbolic",
        "form": "symbolic",
        "n_params": max(len(constants), 1),
        "nodes": nodes,
        "variables": list(names),
        "_tree": tree,
    }


def symbolic_predict(fit: Mapping[str, Any],
                     columns: "Mapping[str, np.ndarray]") -> np.ndarray:
    """Predictions from a stored multi-variable fit, on new data.

    The tree is the fit. Re-parsing `expr` would be a second implementation of
    the grammar and a second chance to disagree with the first.
    """
    tree = fit.get("_tree")
    if tree is None:
        raise ValueError("this fit carries no expression tree; it cannot be "
                         "re-evaluated on new data")
    data = {str(name): np.asarray(col, dtype=float)
            for name, col in columns.items()}
    return np.asarray(tree.evaluate(data), dtype=float)
