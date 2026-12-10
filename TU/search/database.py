# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""The program database: what a search remembers, and what it throws away.

A HILL CLIMB REMEMBERS ONE THING. `board_search.Ledger` keeps every move it
measured, but the only one that steers the next round is the incumbent best.
Anything that scored worse is history, including the structurally novel
candidate that was two moves away from something better than the incumbent
will ever reach. AlphaEvolve's ablation is unambiguous about the cost of that:
removing the archive that keeps such candidates visibly slows the discovery
curve.

SO THIS KEEPS A GRID INSTEAD OF A CHAMPION. Candidates are filed by declared
feature axes - complexity band, model family, score band, whatever the domain
says distinguishes one kind of solution from another - and each cell keeps its
own best. A candidate that loses outright still survives if it is the best of
its kind, and that is the whole mechanism: the search samples parents from
cells, not from a leaderboard.

AND SEVERAL POPULATIONS RATHER THAN ONE. Islands evolve independently and are
periodically culled: the worst half are emptied and reseeded from the best
island's survivors. FunSearch does this every few hours for the same reason it
is done here - a single population converges onto one basin and then spends
the rest of its budget polishing it.

TWO CANDIDATES THAT BEHAVE IDENTICALLY ARE ONE CANDIDATE. Each carries a
behavioural signature: its outputs at a fixed set of probe points the domain
chooses. Same signature, same function, whatever the source says - so the
shorter one is kept and the longer refused. That is FunSearch's parsimony
pressure, and without it an archive fills with re-parameterisations of one
idea.

EVERYTHING RANDOM IS INJECTED. `sample_parent` and `sample_inspirations` take
an rng rather than owning one, so a search is reproducible from its seed and
a resumed run continues the same trajectory rather than a plausible-looking
different one.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class Candidate:
    """One thing that was measured, and everything the search knows about it.

    `payload` is whatever the domain deals in - a `Move`, slot source, an
    expression tree, a family configuration - and this module never inspects
    it beyond serialising it. `key` is the identity the domain declares;
    two candidates with the same key are the same candidate.
    """

    key: str
    payload: Any
    scores: dict[str, float]
    signature: tuple = ()
    island: int = 0
    parent: str = ""
    operator: str = ""
    cost_s: float = 0.0
    #: How big the candidate is, in whatever unit the domain counts - nodes in
    #: an expression, characters of source, features in a move. Only ever
    #: compared against another candidate's, and only to break a tie between
    #: two that behave identically. Zero means "the domain did not say", and
    #: then the serialised payload's length stands in.
    size: int = 0
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "payload": self.payload,
                "scores": dict(self.scores), "signature": list(self.signature),
                "island": self.island, "parent": self.parent,
                "operator": self.operator, "cost_s": self.cost_s,
                "size": self.size, "note": self.note}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Candidate":
        return cls(key=str(payload["key"]), payload=payload.get("payload"),
                   scores={str(k): float(v) for k, v
                           in (payload.get("scores") or {}).items()},
                   signature=tuple(payload.get("signature") or ()),
                   island=int(payload.get("island", 0)),
                   parent=str(payload.get("parent") or ""),
                   operator=str(payload.get("operator") or ""),
                   cost_s=float(payload.get("cost_s", 0.0)),
                   size=int(payload.get("size", 0)),
                   note=str(payload.get("note") or ""))


def _size_of(c: Candidate) -> int:
    if c.size:
        return c.size
    try:
        return len(json.dumps(c.payload, sort_keys=True, default=str))
    except (TypeError, ValueError):
        return len(str(c.payload))


@dataclass(frozen=True)
class Axis:
    """One dimension of the archive, as the domain sees its own solutions.

    `of` returns a bucket label, not a number: "family = gipps" and
    "complexity band 2" are both legitimate coordinates and the archive does
    not need them to be ordered.
    """

    name: str
    of: Callable[[Candidate], Any]


@dataclass(frozen=True)
class FeatureAxes:
    """The archive's coordinate system, plus which score decides a cell.

    `minimise` is not a detail. Half this repository's objectives are errors
    and half are skills, and a database that guessed would silently keep the
    worst candidate in every cell of one of them.
    """

    axes: tuple[Axis, ...] = ()
    objective: str = "score"
    minimise: bool = True

    def cell(self, c: Candidate) -> tuple:
        return tuple(str(axis.of(c)) for axis in self.axes)

    def value(self, c: Candidate) -> float:
        v = c.scores.get(self.objective)
        if v is None or not math.isfinite(float(v)):
            return float("inf") if self.minimise else float("-inf")
        return float(v)

    def better(self, a: Candidate, b: Candidate) -> bool:
        """Is `a` better than `b` on the objective?"""
        va, vb = self.value(a), self.value(b)
        return va < vb if self.minimise else va > vb


def complexity_axis(name: str = "complexity", *,
                    edges: Sequence[float] = (10, 40, 120, 400)) -> Axis:
    """A size axis with declared band edges.

    Bands rather than the raw size, because one cell per distinct node count
    is not an archive, it is a list.
    """
    def of(c: Candidate) -> str:
        size = _size_of(c)
        for i, edge in enumerate(edges):
            if size < edge:
                return f"<{edge:g}"
        return f">={edges[-1]:g}" if edges else "all"
    return Axis(name=name, of=of)


def score_axis(objective: str, *, edges: Sequence[float],
               name: str = "score") -> Axis:
    """A band axis on the objective itself.

    WHY BANDING THE OBJECTIVE IS NOT CIRCULAR. It keeps a *range* of quality
    alive rather than only the frontier: a mediocre candidate with an unusual
    structure stays reachable as a parent instead of being displaced by the
    incumbent the moment it is measured. Without it, an archive whose other
    axes are coarse collapses back into a hill climb.
    """
    def of(c: Candidate) -> str:
        v = c.scores.get(objective)
        if v is None or not math.isfinite(float(v)):
            return "unscored"
        for edge in edges:
            if float(v) < edge:
                return f"<{edge:g}"
        return f">={edges[-1]:g}" if edges else "all"
    return Axis(name=name, of=of)


@dataclass(frozen=True)
class AddResult:
    """What the archive did with a candidate, and why."""

    accepted: bool
    reason: str
    cell: tuple = ()
    displaced: str = ""

    def __bool__(self) -> bool:                     # `if db.add(c):`
        return self.accepted


@dataclass(frozen=True)
class MigrationReport:
    """Which islands were emptied and where their replacements came from."""

    reseeded: tuple[int, ...] = ()
    source_island: int = -1
    carried: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"reseeded": list(self.reseeded),
                "source_island": self.source_island, "carried": self.carried}


class Database:
    """MAP-Elites over several islands, with behavioural deduplication."""

    def __init__(self, *, islands: int = 4,
                 axes: FeatureAxes | None = None) -> None:
        if islands < 1:
            raise ValueError("a search needs at least one island")
        self.islands = int(islands)
        self.axes = axes if axes is not None else FeatureAxes()
        #: island -> cell -> the best candidate in it
        self._grid: list[dict[tuple, Candidate]] = [
            {} for _ in range(self.islands)]
        #: every key ever offered, so a repeat costs nothing to refuse
        self._seen: set[str] = set()
        #: signature -> key of the candidate currently holding it
        self._by_signature: dict[tuple, str] = {}
        self._generation = 0

    # ------------------------------------------------------------- adding

    def add(self, c: Candidate) -> AddResult:
        island = int(c.island) % self.islands
        if c.key in self._seen:
            return AddResult(False, "already measured")
        self._seen.add(c.key)

        # An archive is a record of measurements. A candidate carrying no
        # finite value on the objective was not measured - it failed, or its
        # evaluation never ran - and filing it would put something that can
        # never be beaten into a cell and offer it as a parent forever.
        if not math.isfinite(self.axes.value(c)):
            return AddResult(False, f"carries no finite {self.axes.objective}")

        if c.signature:
            holder = self._by_signature.get(tuple(c.signature))
            if holder is not None:
                incumbent = self._find(holder)
                if incumbent is not None:
                    # PARSIMONY BEATS SCORE HERE, DELIBERATELY, AND IT IS ONLY
                    # SOUND BECAUSE THE PREMISE IS THAT THE SIGNATURE
                    # DETERMINES THE BEHAVIOUR. Two candidates that genuinely
                    # compute the same function score the same, so the score
                    # difference between them is noise and the shorter one is
                    # the better record of the idea (FunSearch's rule).
                    #
                    # A DOMAIN THAT RETURNS A COARSE SIGNATURE BREAKS THAT
                    # PREMISE AND LOSES ITS BEST CANDIDATE SILENTLY. Measured:
                    # the lane-change adapter's first signature was two banded
                    # numbers, its reference scored +0.2113, an `improve` on it
                    # scored +0.1933, they landed in the same two bands, the
                    # shorter one evicted the better one, and the archive then
                    # reported a best that contradicted the line the run had
                    # printed a moment earlier.
                    #
                    # The fix belongs in the domain and that is where it went:
                    # a signature is either fine enough to mean what it says or
                    # it is `()`. See `TU.search.domain.SearchDomain.
                    # signature`, which now says so with the cost attached.
                    if _size_of(incumbent) <= _size_of(c):
                        return AddResult(
                            False, f"behaves identically to {holder} and is "
                                   f"not shorter")
                    self._remove(holder)

        cell = self.axes.cell(c)
        current = self._grid[island].get(cell)
        if current is not None and not self.axes.better(c, current):
            return AddResult(False, f"cell {cell} already holds a better one",
                             cell=cell)
        self._grid[island][cell] = c
        if c.signature:
            self._by_signature[tuple(c.signature)] = c.key
        return AddResult(True, "filed", cell=cell,
                         displaced=current.key if current else "")

    def note_measured(self, key: str) -> bool:
        """Record that this key was evaluated, whatever the evaluation said.

        THE HALF OF `knows` THAT WAS MISSING, AND IT COST REAL EVALUATIONS.
        `_seen` is written by `add`, and a candidate that fails the cascade
        never reaches `add` - so a proposal that was measured and refused was
        not remembered, and the identical text could be measured again
        indefinitely. `knows`'s own docstring says the set has to mean "was
        measured" rather than "is in the archive", for exactly the reason that
        applies here: it was paid for either way.

        Measured on the lane-change board: one failing candidate was evaluated
        six times in six rounds, scoring -0.9397 to four decimal places every
        time, while the `debug` operator produced repairs that failed the same
        way and nothing recalled having seen them.

        Repairs are not blocked by this. A repair is a different source and so
        a different key; what is blocked is spending a training budget to
        re-derive a number the run already has.

        Returns whether the key was new, so a caller can count what it saved.
        """
        if key in self._seen:
            return False
        self._seen.add(key)
        return True

    def knows(self, key: str) -> bool:
        """Has this key ever been offered? Includes candidates since displaced.

        The novelty screen asks this, and it has to mean "was measured" rather
        than "is in the archive": a candidate that lost its cell was still
        paid for, and re-measuring it would buy the same number twice. A
        candidate that *failed* was equally paid for - see `note_measured`.
        """
        return key in self._seen

    def holder_of(self, signature: Sequence[Any]) -> Candidate | None:
        """Whoever currently occupies this behavioural signature."""
        key = self._by_signature.get(tuple(signature))
        return self._find(key) if key else None

    def find(self, key: str) -> Candidate | None:
        return self._find(key)

    def _find(self, key: str) -> Candidate | None:
        for grid in self._grid:
            for c in grid.values():
                if c.key == key:
                    return c
        return None

    def _remove(self, key: str) -> None:
        for grid in self._grid:
            for cell, c in list(grid.items()):
                if c.key == key:
                    del grid[cell]
        for sig, held in list(self._by_signature.items()):
            if held == key:
                del self._by_signature[sig]

    # ----------------------------------------------------------- sampling

    def elites(self, island: int | None = None) -> list[Candidate]:
        """Every cell's occupant, best first. Deterministic order."""
        grids = (self._grid if island is None
                 else [self._grid[int(island) % self.islands]])
        out = [c for grid in grids for c in grid.values()]
        out.sort(key=lambda c: (self.axes.value(c) if self.axes.minimise
                                else -self.axes.value(c), c.key))
        return out

    def best(self, island: int | None = None) -> Candidate | None:
        elites = self.elites(island)
        return elites[0] if elites else None

    def sample_parent(self, island: int, rng) -> Candidate | None:
        """A parent from this island, biased towards but not fixed on the best.

        Rank weights rather than score weights, because the objectives across
        the four pillars live on incomparable scales - metres of RMSE, Brier
        skill, R^2 - and a softmax over raw scores would be almost uniform on
        one and almost degenerate on another.
        """
        elites = self.elites(island)
        if not elites:
            return None
        weights = np.array([1.0 / (1.0 + i) for i in range(len(elites))])
        weights /= weights.sum()
        return elites[int(rng.choice(len(elites), p=weights))]

    def sample_inspirations(self, island: int, k: int, rng
                            ) -> list[Candidate]:
        """Others to show the proposer, drawn from every island.

        Deliberately not restricted to the parent's island: an inspiration is
        read, not bred with, so it cannot collapse the islands' independence,
        and the whole point of keeping several is that they hold different
        ideas.
        """
        pool = [c for c in self.elites()
                if c.island % self.islands != int(island) % self.islands]
        pool = pool or self.elites()
        if not pool or k <= 0:
            return []
        take = min(int(k), len(pool))
        idx = rng.choice(len(pool), size=take, replace=False)
        return [pool[int(i)] for i in sorted(int(j) for j in idx)]

    # ---------------------------------------------------------- migration

    def island_value(self, island: int) -> float:
        best = self.best(island)
        if best is None:
            return float("inf") if self.axes.minimise else float("-inf")
        return self.axes.value(best)

    def migrate(self) -> MigrationReport:
        """Empty the worst half of the islands and reseed from the best.

        Catastrophic rather than gradual, which is what FunSearch does and
        what a trickle of migrants does not achieve: a slow exchange makes
        every island converge on the same thing, which is the failure the
        islands were introduced to avoid.
        """
        if self.islands < 2:
            return MigrationReport()
        ranked = sorted(range(self.islands),
                        key=lambda i: (self.island_value(i)
                                       if self.axes.minimise
                                       else -self.island_value(i), i))
        source = ranked[0]
        doomed = tuple(sorted(ranked[len(ranked) // 2:]))
        survivors = self.elites(source)
        carried = 0
        for island in doomed:
            self._grid[island] = {}
            for c in survivors:
                moved = replace(c, island=island,
                                key=f"{c.key}@island{island}g{self._generation}")
                if moved.key in self._seen:
                    continue
                self._seen.add(moved.key)
                self._grid[island][self.axes.cell(moved)] = moved
                carried += 1
        self._generation += 1
        return MigrationReport(reseeded=doomed, source_island=source,
                               carried=carried)

    # ------------------------------------------------------------- on disk

    def as_dict(self) -> dict[str, Any]:
        return {"islands": self.islands, "generation": self._generation,
                "objective": self.axes.objective,
                "minimise": self.axes.minimise,
                "seen": sorted(self._seen),
                "candidates": [c.as_dict() for c in
                               (c for grid in self._grid
                                for c in grid.values())]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *,
                  axes: FeatureAxes | None = None) -> "Database":
        """Rebuild an archive from JSON.

        `axes` has to be supplied rather than read back: an axis is a
        function, and a database that silently reconstructed a *different*
        coordinate system from names alone would refile every candidate into
        the wrong cell without saying so.
        """
        db = cls(islands=int(payload.get("islands", 4)), axes=axes)
        db._generation = int(payload.get("generation", 0))
        for row in payload.get("candidates") or []:
            c = Candidate.from_dict(row)
            island = c.island % db.islands
            db._grid[island][db.axes.cell(c)] = c
            if c.signature:
                db._by_signature[tuple(c.signature)] = c.key
        db._seen = set(str(k) for k in (payload.get("seen") or []))
        db._seen.update(c.key for grid in db._grid for c in grid.values())
        return db

    # ---------------------------------------------------------- reporting

    def occupancy(self) -> dict[int, int]:
        return {i: len(grid) for i, grid in enumerate(self._grid)}

    def __len__(self) -> int:
        return sum(len(grid) for grid in self._grid)


__all__ = ["AddResult", "Axis", "Candidate", "Database", "FeatureAxes",
           "MigrationReport", "complexity_axis", "score_axis"]
