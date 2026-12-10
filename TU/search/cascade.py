# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""Cheap gates first, so a bad candidate never buys an expensive answer.

THE MEASUREMENT THAT MOTIVATES THIS. The transformer slot on the NGSIM board
costs a thirty-minute training budget, and it costs it for a candidate that
imports something the sandbox forbids exactly as it does for one that might
win. A search that pays full price for every proposal spends most of an
overnight run finding out that a candidate did not compile.

SO EVERY CANDIDATE WALKS A LADDER. Contract check, then a probe on a handful
of rows, then a subset fit on a tenth of the data, then the full evaluation,
then multi-seed confirmation. Each rung costs more than the last and each one
can end the walk. AlphaEvolve and ArchPilot both report the same shape, and
the reason is arithmetic rather than clever: if the first rung kills four
fifths of proposals for a thousandth of the cost, the budget buys five times
the candidates.

THE DIRECTION OF "WORSE" IS DECLARED, NOT GUESSED. Half the objectives in
this repository are errors and half are skills. A threshold field called
`kill_below` would read correctly in one and backwards in the other, and
backwards means the cascade silently discards every good candidate while its
pass-rate statistics look healthy. `Cascade.minimise` says which way is worse
and the threshold is named for that meaning.

WHAT THE STATISTICS ARE FOR. Per-stage seconds and pass rates go back to the
caller and into `runs/`, because the outer loop's budget decisions - how many
proposals to draw before evaluating, whether the subset rung is earning its
place - are answerable from them and from nothing else.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class StageResult:
    """What one rung concluded."""

    passed: bool
    score: float = float("nan")
    detail: str = ""
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"passed": self.passed,
                "score": None if math.isnan(self.score) else self.score,
                "detail": self.detail, "seconds": round(self.seconds, 4)}


@dataclass(frozen=True)
class Stage:
    """One rung: what it is called, what it runs, and when it gives up.

    `run` returns a `StageResult`; raising is also allowed and is caught by
    the cascade, because a stage that throws is a candidate that failed, and
    making every domain wrap its own evaluator in a try block would guarantee
    one of them forgets.
    """

    name: str
    run: Callable[[Any], StageResult]
    #: Kill the candidate when this rung's score is worse than the bound.
    #: `None` means the rung only decides pass/fail.
    kill_worse_than: float | None = None
    #: Roughly what this rung costs, for reporting a budget before it is
    #: spent. Never used to decide anything.
    nominal_seconds: float = 0.0


@dataclass
class CascadeResult:
    """The walk: how far it got, what each rung said, and what it cost."""

    passed: bool = False
    score: float = float("nan")
    stages: list[tuple[str, StageResult]] = field(default_factory=list)
    stopped_at: str = ""
    reason: str = ""
    #: The rung ran, produced a number, and the number was not good enough.
    #:
    #: A DIFFERENT KIND OF FAILURE FROM EVERY OTHER ONE HERE, AND CONFLATING
    #: THEM COST MOST OF TWO SEARCHES. `run` has two exits: a rung that
    #: *refused* the candidate - it did not parse, it violated the contract, it
    #: raised - and a rung that scored it below the bound. The first is a bug
    #: and the debug operator can repair it. The second is a working program
    #: that is merely worse than the incumbent, and asking a model to "fix" it
    #: is a category error: there is nothing to fix, and the repair it invents
    #: is a redraft with a misleading prompt.
    #:
    #: The loop queued both for repair. Measured across every recorded run of
    #: the two learned boards: `debug` took more rounds than `draft` and
    #: `improve` combined (61 against 44), cost about half of all wall clock,
    #: and was the least productive operator per acceptance on both - 75
    #: minutes per acceptance against 7.6 on the lane-change board.
    underperformed: bool = False

    @property
    def seconds(self) -> float:
        return sum(r.seconds for _, r in self.stages)

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.stages]

    def as_dict(self) -> dict[str, Any]:
        return {"passed": self.passed,
                "score": None if math.isnan(self.score) else self.score,
                "stopped_at": self.stopped_at, "reason": self.reason,
                "underperformed": self.underperformed,
                "seconds": round(self.seconds, 3),
                "stages": [{"stage": n, **r.as_dict()} for n, r in self.stages]}


class Cascade:
    """A sequence of rungs, run in order until one refuses."""

    def __init__(self, stages: Sequence[Stage], *, minimise: bool = True
                 ) -> None:
        if not stages:
            raise ValueError("a cascade with no stages evaluates nothing")
        self.stages = tuple(stages)
        self.minimise = bool(minimise)
        #: stage name -> [entered, passed, seconds]
        self._stats: dict[str, list[float]] = {
            s.name: [0.0, 0.0, 0.0] for s in self.stages}

    def _worse(self, score: float, bound: float) -> bool:
        if math.isnan(score):
            return True
        return score > bound if self.minimise else score < bound

    def run(self, payload: Any) -> CascadeResult:
        out = CascadeResult()
        for stage in self.stages:
            t0 = time.time()
            try:
                result = stage.run(payload)
            except Exception as exc:                            # noqa: BLE001
                # A stage that raises is a candidate that failed there. The
                # message is kept verbatim: it is what the debug operator is
                # given, and a paraphrase is a second chance to be wrong.
                result = StageResult(False, detail=f"{type(exc).__name__}: "
                                                   f"{exc}",
                                     seconds=time.time() - t0)
            if not result.seconds:
                result = StageResult(result.passed, result.score,
                                     result.detail, time.time() - t0)
            stats = self._stats.setdefault(stage.name, [0.0, 0.0, 0.0])
            stats[0] += 1
            stats[2] += result.seconds
            out.stages.append((stage.name, result))

            if not result.passed:
                out.stopped_at = stage.name
                out.reason = result.detail or f"{stage.name} refused it"
                return out
            if (stage.kill_worse_than is not None
                    and self._worse(result.score, stage.kill_worse_than)):
                out.stopped_at = stage.name
                out.underperformed = True
                out.reason = (f"{stage.name} scored {result.score:.4f}, worse "
                              f"than the {stage.kill_worse_than:.4f} bound")
                return out
            stats[1] += 1
            if not math.isnan(result.score):
                out.score = result.score
        out.passed = True
        return out

    # ---------------------------------------------------------- reporting

    def statistics(self) -> dict[str, dict[str, float]]:
        """Entered, passed and seconds per rung, for the outer loop's budget."""
        out: dict[str, dict[str, float]] = {}
        for name, (entered, passed, seconds) in self._stats.items():
            out[name] = {
                "entered": entered, "passed": passed,
                "pass_rate": (passed / entered) if entered else 0.0,
                "seconds": round(seconds, 3),
                "seconds_each": round(seconds / entered, 4) if entered else 0.0}
        return out

    def write_statistics(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(
            {"minimise": self.minimise, "stages": self.statistics()},
            indent=2), encoding="utf-8")


def stage_from(name: str, fn: Callable[[Any], Any], *,
               kill_worse_than: float | None = None,
               nominal_seconds: float = 0.0) -> Stage:
    """A rung from a plain scorer.

    The convention: a float is a score and passing, `None` is a refusal, and
    a `StageResult` is passed through. It exists so a domain can put an
    existing `evaluate(move) -> float` into a cascade without wrapping it.
    """
    def run(payload: Any) -> StageResult:
        value = fn(payload)
        if isinstance(value, StageResult):
            return value
        if value is None:
            return StageResult(False, detail=f"{name} returned nothing")
        return StageResult(True, float(value))
    return Stage(name=name, run=run, kill_worse_than=kill_worse_than,
                 nominal_seconds=nominal_seconds)


__all__ = ["Cascade", "CascadeResult", "Stage", "StageResult", "stage_from"]
