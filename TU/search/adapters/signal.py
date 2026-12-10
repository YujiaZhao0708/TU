# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""A signal controller's source as a search candidate, scored on a suite.

WHAT MOVES HERE THAT DOES NOT MOVE ANYWHERE ELSE. `TU control search
sumo_intersection` searches a **symbolic expression** over five scalars: one
tree, one shape, mutation and elitism. This searches the **source file**, so a
candidate can hold state between calls, branch on a regime, carry its own
constants and be repaired by `debug` from a traceback. That is the difference
between a search over formulas and a search over programs, and it is the whole
reason `TU/search/` exists as a separate kernel.

THE SCORE IS THE PAIRED DIFFERENCE AGAINST THE BEST FIXED PLAN, AND THAT
CHOICE IS THE POINT. Ranking on delay would rank on the scenario: a controller
measured at 800 veh/h beats every controller measured at 2,600 without doing
anything. Ranking on the difference against `no_control` - which is what
`closed_loop` requires and what `control_bridge` declares - is better and
still not enough, because *any* sensible controller beats an even split on an
asymmetric junction, so the whole population passes and the archive ranks on
noise. `simctl/floor.py` computes the best fixed plan per scenario and this
ranks on the difference against **that**, which has a property the others do
not: **a constant cannot win it**, because the best constant is the thing
being subtracted. A candidate that ignores its observation scores zero by
construction, and a candidate that scores above zero has used the state.

THE SUITE IS TWELVE JUNCTIONS AND THE SEARCH SEES ONLY THOSE. `suite.TUNE` is
three demand levels crossed with two asymmetries and two turn profiles;
`suite.HOLDOUT` holds the levels between them and one beyond them, and nothing
on this path can reach it - there is no argument, no flag and no method. That
is `domain.holdout()`'s contract, and here it matters more than usual: a
controller tuned on one junction is a lookup table with a docstring.

THE ARCHIVE'S TWO AXES ARE THE TWO WAYS A CONTROLLER CAN BE GOOD, AND THEY
COME APART. Mean delay over the junction is one. The **worst scenario in the
suite** is the other, and the pair is not redundant: a controller that empties
the main road by starving the side street is excellent on the mean and
terrible on the worst case, and on a single-axis archive it deletes the
balanced controller on arrival. That is not hypothetical - it is
`lanechange_nn`'s measured lesson (AUC 0.813 with skill -0.586 against AUC
0.816 with skill +0.211, identical rankers, one worse than a constant) applied
to a different pair of numbers.

THE CASCADE IS WHERE THE MONEY IS. A full evaluation is twelve scenarios times
three seeds - thirty-six SUMO runs, about fifteen seconds on this machine's
pool and a lot more on one core. Most proposals die on `verify`, which is
arithmetic on five probe states and costs milliseconds. Then one scenario at
one seed, which catches a controller that is valid and useless. Then the whole
tune suite.

NOTHING HERE RAISES AN EVIDENCE LEVEL. Every number is C3 - a timing plan
nobody installed, on a generated junction - and no amount of searching moves
that. `conformance.py` says the same thing about a second simulator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from TU.agent import board_signal as slot
from TU.search.cascade import Cascade, Stage, StageResult
from TU.search.database import Axis, FeatureAxes, score_axis
from TU.search.domain import Parsed

#: What the archive ranks on. Named for what it is: seconds of mean delay
#: saved against the best fixed plan for the same scenario and seeds. Positive
#: is better, so the search MAXIMISES - `Cascade(minimise=False)`, and
#: `SeedEnsemble.mean`'s convention makes the caller negate rather than this
#: module guessing.
OBJECTIVE = "delay_saved_vs_tuned_fixed"

#: Where the suite's scenarios are built once and read many times. Under
#: `.TU/engine/` rather than `runs/`: they are rebuildable inputs, and
#: `scenario_manifest.json` is what makes them reproducible.
SCENARIO_ROOT = Path(".TU") / "engine" / "suite_scenarios"

#: One scenario and one seed, for the screening rung. The mid demand level,
#: a real asymmetry, and a **peaked** arrival profile - the screen has to be a
#: junction where adaptation can help at all, or it screens out exactly the
#: candidates worth keeping. A controller that cannot help here will not help
#: anywhere, and one that helps here still has 23 junctions to fail on.
SCREEN_CASE = "d1600_s750_th_peak"
SCREEN_SEED = 0

#: Seeds every scored cell uses. Three is what the floors were computed on and
#: the two must match: a controller scored on seeds the floor never saw has
#: not been compared with it.
SEEDS: tuple[int, ...] = (0, 1, 2)

#: A candidate must beat the floor by this much, in seconds of mean delay,
#: before the run reports that it beat it. The seed spread on a 900 s junction
#: is around 0.15 s/veh, so anything under this is a re-roll - `lessons.py`'s
#: rule and `improvement_floor`'s reason.
IMPROVEMENT_FLOOR_S = 0.30

#: Named regions for `draft` to rotate through. WHY THESE EXIST: told only "be
#: different", a model answers with its prior - measured on the NGSIM slot,
#: where DeepSeek wrote a GRU encoder-decoder in about ninety per cent of
#: forty drafts and both of the run's improvements came from the two that were
#: not one. These name the ways a signal controller can differ in kind rather
#: than in constants.
DIRECTIONS: tuple[str, ...] = (
    "proportional: the split is a smooth function of the two approaches' "
    "demands, with no state and no thresholds",
    "queue-clearing: estimate how many seconds each group needs to discharge "
    "what it can see, and split in that ratio",
    "hysteretic: keep state between calls so the split does not chase noise, "
    "and only move when the imbalance has persisted",
    "saturation-aware: behave differently when the junction is near capacity "
    "from when it is empty, because the right answer differs by regime",
    "asymmetric-cost: weight a queue on the minor approach more heavily than "
    "one on the major, so the worst-served approach bounds the decision",
    "predictive: use the difference between vehicles present and vehicles "
    "halted as an arrival-rate estimate and split on where demand is going",
)

#: What to read for this domain. `TU search` used to hand every domain
#: NGSIM's three terms whatever it was running - `domain.keywords`'s reason.
KEYWORDS: tuple[str, ...] = (
    "adaptive traffic signal control", "green split optimisation",
    "max pressure control", "webster cycle", "traffic signal timing",
    "urban intersection delay",
)


@dataclass(frozen=True)
class Controller:
    """A candidate: its source, and what verification found.

    The report travels with the source because the cascade's later stages
    would otherwise re-verify, and because `spread` decides one of the
    archive's coordinates.
    """

    source: str
    report: slot.SlotReport
    note: str = ""

    @property
    def size(self) -> int:
        return len(self.source.splitlines())


@dataclass
class SignalDomain:
    """The signal-control slot, as a `SearchDomain`.

    `floors` is injected rather than computed here, and that is deliberate: a
    floor costs about 175 SUMO runs per scenario and a domain constructed
    inside a `--help` handler must not start a two-hour computation. The CLI
    starter computes or loads them and hands them in, which is also what makes
    "this controller was measured against a floor found by a descent, not an
    exhaustive sweep" answerable from the record.
    """

    floors: Mapping[str, Any]
    scenario_root: Path = SCENARIO_ROOT
    seeds: tuple[int, ...] = SEEDS
    workers: int = 0
    name: str = "signal"
    #: Set by the starter when it has already built every tune scenario.
    _built: set = field(default_factory=set)

    # ------------------------------------------------------------- contract

    def brief(self) -> str:
        from TU.simctl import suite                        # noqa: PLC0415

        cases = suite.TUNE
        lines = [slot.brief(), "",
                 f"THE SUITE YOU ARE SCORED ON ({len(cases)} junctions, all "
                 "measured, the mean reported):"]
        for case in cases:
            floor = self.floors.get(case.name)
            best = (f"best fixed plan {floor['label']} at "
                    f"{float(floor['value']):.2f} s/veh"
                    if floor else "floor not computed")
            lines.append(f"  {case.name}: {case.demand_veh_per_h:g} veh/h, "
                         f"{case.major_share:.0%} on the main road, "
                         f"{case.turn_profile}; {best}")
        lines += ["",
                  "THE REFERENCE, WHICH IS MEASURED BEFORE ROUND 0 AND IS THE "
                  "THING TO BEAT:", "", slot.REFERENCE]
        return "\n".join(lines)

    def axes(self) -> FeatureAxes:
        return FeatureAxes(
            axes=(Axis("responsiveness", _responsiveness_band),
                  Axis("worst_case", _worst_case_band),
                  score_axis(OBJECTIVE, edges=(0.0, 0.5, 1.5, 3.0))),
            objective=OBJECTIVE, minimise=False)

    def parse(self, proposal_text: str) -> Parsed:
        """Text to a verified controller. Raising is debug material."""
        text = str(proposal_text)
        if "```" in text:
            # A model that fenced its code is being helpful, not wrong.
            parts = text.split("```")
            if len(parts) >= 3:
                body = parts[1]
                if body.lstrip().lower().startswith("python"):
                    body = body.lstrip()[6:]
                text = body
        source = text.strip() + "\n"
        if not source.strip():
            raise ValueError("the proposal is empty")
        report = slot.verify(source)
        if not report.ok:
            raise ValueError(report.reason)
        controller = Controller(source=source, report=report)
        return Parsed(payload=controller, key=_key(source),
                      size=controller.size,
                      note=f"spread {report.spread:.3f} over the probes")

    def render(self, payload: Controller) -> str:
        """A payload back to the text `parse` reads.

        REQUIRED, AND ITS ABSENCE IS SILENT IN THE WORST WAY. `loop.py` turns
        every payload back into text before re-parsing it - the reference, and
        every candidate the provider-less fallback enumerates. Without this
        the loop emits the dataclass's `repr`, `parse` reads it, and the
        refusal is "no ``decide`` function", which reads as a defect in the
        *candidate*. Measured on the first run of this domain: four drafts
        refused, the reference refused, `best -`, and the journal blaming the
        proposals.
        """
        return payload.source

    def signature(self, payload: Controller) -> tuple:
        """What the controller does at the probe states, banded.

        FINE ENOUGH TO MEAN WHAT IT SAYS. The archive collapses two candidates
        with one signature and keeps the *shorter*, score-blind, on the
        premise that things computing the same function score the same. A
        coarse signature makes that premise false and a worse candidate evicts
        a better one, silently.

        THE CYCLES ARE IN HERE AND THE FIRST VERSION LEFT THEM OUT. It signed
        the splits alone, so two controllers that agree on every split and
        disagree on every cycle were one candidate - and once the cycle became
        part of the answer, that is most of the design space. Measured on the
        first run after the cycle dimension landed: the archive's best went
        from -1.68 at round 2 to **-2.81** by round 13. A best that gets worse
        is not a search exploring; it is an eviction, and it is exactly the
        failure `lanechange_nn` paid a round for and that this module's own
        docstring cites.
        """
        report = payload.report
        splits = tuple(round(float(v), 2) for v in report.outputs)
        # Whole seconds, because that is what gets installed: 47.3 s and 47 s
        # are the same plan and must not be two archive cells.
        cycles = tuple(int(round(float(c))) for c in report.cycles)
        return splits + cycles

    def enumerate(self, parent: Controller) -> list[Controller]:
        """The neighbourhood without a provider: the reference and its constants.

        Small on purpose and honest about it. There is no way to write new
        source without a model, so what an offline run searches is the
        reference's own clamp bounds and weighting - a real, attributable,
        one-line change, which is the bargain `ngsim_nn` and `board_propose`
        both struck. An offline run of this domain is a smoke test, not a
        search, and `literature_gap`'s lesson says to state which.
        """
        out: list[Controller] = []
        base = parent.source if parent is not None else slot.REFERENCE
        for low, high in ((0.15, 0.85), (0.20, 0.80), (0.10, 0.90),
                          (0.25, 0.75)):
            for weight in (0.0, 0.5, 1.0):
                source = (base.replace("min(0.85, max(0.15, share))",
                                       f"min({high}, max({low}, share))")
                              .replace("0.5 * observation[\"o_first\"]",
                                       f"{weight} * observation[\"o_first\"]")
                              .replace("0.5 * observation[\"o_second\"]",
                                       f"{weight} * observation[\"o_second\"]"))
                if source == base:
                    continue
                report = slot.verify(source)
                if report.ok:
                    out.append(Controller(source, report,
                                          note=f"clamp [{low}, {high}], "
                                               f"running weight {weight}"))
        return out

    def ablate(self, payload: Controller) -> dict[str, float] | None:
        """What each part of this controller is worth. Not answerable here.

        `None` and not an empty dict. An ablation means removing a component
        and re-measuring, and a controller is a source file: there is no
        declared decomposition to remove a piece of, and inventing one - "the
        clamp", "the weighting" - would mean pattern-matching the reference's
        own shape and reporting zero for every candidate that did not happen
        to have it. An empty dict would read as "nothing contributed".
        """
        return None

    def directions(self) -> Sequence[str]:
        return DIRECTIONS

    def keywords(self) -> Sequence[str]:
        return KEYWORDS

    def improvement_floor(self) -> float:
        return IMPROVEMENT_FLOOR_S

    def initial(self) -> Sequence[Controller]:
        """The reference, measured through the same cascade before round 0.

        WHAT ITS ABSENCE COSTS, MEASURED ELSEWHERE IN THIS REPOSITORY: both
        learned domains put a reference file in the brief and told the model
        to beat it while nothing ever scored it, so `improve` could not take
        it as a parent and the run's "best" was not comparable with the file
        it started from. The lane-change board showed it in one iteration -
        four drafts, best -0.041, against a reference at +0.211.
        """
        report = slot.verify(slot.REFERENCE)
        if not report.ok:                                   # pragma: no cover
            return ()
        return (Controller(slot.REFERENCE, report, note="the declared "
                                                        "reference"),)

    def holdout(self) -> str:
        from TU.simctl import suite                        # noqa: PLC0415

        return (f"{len(suite.HOLDOUT)} junctions: "
                f"{len(suite.cases('holdout', 'interpolation'))} at demand "
                "levels and asymmetries between the tuned ones, and "
                f"{len(suite.cases('holdout', 'extrapolation'))} beyond every "
                "tuned level at near-saturation. Nothing on the search path "
                "reaches them; `TU signal holdout` is a person")

    # -------------------------------------------------------------- cascade

    def cascade(self) -> Cascade:
        return Cascade([
            Stage("verify", self._verify, nominal_seconds=0.4),
            Stage("screen", self._screen, nominal_seconds=2.0),
            Stage("suite", self._suite, nominal_seconds=20.0),
        ], minimise=False)

    def _verify(self, controller: Controller) -> StageResult:
        """Already done at parse time; re-stated so the rung exists.

        The cascade's first rung has to be the cheap refusal even when the
        parse did it, because `initial()` and `enumerate()` produce payloads
        that did not come through `parse`.
        """
        report = controller.report
        if not report.ok:
            return StageResult(False, detail=report.reason)
        if report.spread <= 1e-9:
            # NOT REFUSED, AND THE SCORE IS WHY. A constant is a legitimate
            # controller; it simply cannot win, because the floor it is
            # scored against is the best constant there is. Letting it through
            # and having it score ~0 is more informative than a refusal, which
            # would send `debug` after a candidate that is not broken.
            return StageResult(True, score=0.0,
                               detail="constant over every probe: it can only "
                                      "tie the floor, never beat it")
        return StageResult(True, detail=f"spread {report.spread:.3f}")

    def _screen(self, controller: Controller) -> StageResult:
        """One junction, one seed. Where a valid but useless candidate dies."""
        from TU.simctl import suite                        # noqa: PLC0415

        case = suite.by_name(SCREEN_CASE)
        floor = self.floors.get(case.name)
        if floor is None:
            return StageResult(False, detail=(
                f"no floor for {case.name}; a controller cannot be screened "
                "against a comparison that was never computed"))
        try:
            value = self._run_case(case, controller, (SCREEN_SEED,))
        except Exception as exc:                             # noqa: BLE001
            return StageResult(False, detail=f"{type(exc).__name__}: {exc}")
        saved = float(floor["value"]) - value
        return StageResult(True, score=saved,
                           detail=f"{case.name} seed {SCREEN_SEED}: "
                                  f"{value:.3f} against floor "
                                  f"{float(floor['value']):.3f}")

    def _suite(self, controller: Controller) -> StageResult:
        """Every tune junction, every seed, and the mean saving.

        ACROSS PROCESSES WHEN THERE IS A POOL, and this is the search's hot
        path: twelve junctions at three seeds is 36 simulations, measured at
        57.4 s per candidate sequentially. Discovery rate is bounded by
        experiment throughput before it is bounded by anything clever - the
        argument `evaluator.py` opens with - and a search that pays 57 s per
        candidate evaluates one tenth as many controllers overnight as one
        that pays 6.
        """
        from TU.simctl import evaluator, suite             # noqa: PLC0415

        missing = [c.name for c in suite.TUNE if c.name not in self.floors]
        if missing:
            return StageResult(False, detail=f"no floor for {missing[0]}")
        per_case: dict[str, float] = {}
        try:
            values = self._run_suite(suite.TUNE, controller, self.seeds)
        except Exception as exc:                             # noqa: BLE001
            return StageResult(False,
                               detail=f"{type(exc).__name__}: {exc}")
        for case, value in zip(suite.TUNE, values):
            per_case[case.name] = float(self.floors[case.name]["value"]) - value
        if not per_case:                                    # pragma: no cover
            return StageResult(False, detail="the suite is empty")
        mean = sum(per_case.values()) / len(per_case)
        worst = min(per_case.values())
        return StageResult(True, score=mean,
                           detail=(f"mean {mean:+.3f} s/veh saved over "
                                   f"{len(per_case)} junctions; worst "
                                   f"{worst:+.3f} on "
                                   f"{min(per_case, key=per_case.get)}"),
                           )

    # ---------------------------------------------------------------- runs

    def _run_suite(self, cases: Sequence[Any], controller: Controller,
                   seeds: Sequence[int]) -> list[float]:
        """Mean objective per case, evaluated in one batch.

        The batch is the whole cross product, so the pool stays full to the
        last job rather than draining once per junction.
        """
        from TU.simctl import evaluator                    # noqa: PLC0415

        pairs = []
        for case in cases:
            spec = case.spec(seeds=tuple(seeds))
            pairs.append((str(self._scenario_dir(case, spec)), spec))
        jobs = evaluator.policy_jobs(pairs, controller.source, seeds)
        batch = evaluator.evaluate_many(jobs, workers=self.workers)
        grouped = evaluator.group_by_plan(jobs, batch.metrics, len(seeds))
        out = []
        for (_, spec), rows in zip(pairs, grouped):
            values = [float(m.objective(spec.objective)) for m in rows]
            out.append(sum(values) / len(values))
        return out

    def _scenario_dir(self, case: Any, spec: Any) -> Path:
        """The scenario for one case, built only if it is not already there.

        `ensure` and not `build`: two searches against the same suite is a
        real situation - it happened while this was being written - and a
        rebuild under a concurrent reader is what the digest check exists to
        catch. Nothing here writes a scenario that already matches.
        """
        from TU.simctl.scenario import ensure                # noqa: PLC0415

        directory = Path(self.scenario_root) / case.name
        if case.name not in self._built:
            directory.mkdir(parents=True, exist_ok=True)
            ensure(spec, directory)
            self._built.add(case.name)
        return directory

    def _run_case(self, case: Any, controller: Controller,
                  seeds: Sequence[int]) -> float:
        """Mean objective for one controller on one junction.

        IN THIS PROCESS AND NOT THE POOL, and the reason is the contract
        rather than convenience: `evaluator.SimJob` carries a plan, which is
        three floats, and a policy is a function. Shipping a function to a
        worker means shipping the source and compiling it there, which is a
        second execution path for model-written code with its own trust
        story. One is enough. The parallelism this domain gets is over
        *candidates* in the search's own worker pool, not over seeds here.
        """
        from TU.simctl import drivers                      # noqa: PLC0415
        from TU.simctl.scenario import load as load_scenario

        spec = case.spec(seeds=tuple(seeds))
        directory = self._scenario_dir(case, spec)
        bundle = load_scenario(directory)
        engine = drivers.get(spec.simulator)
        values = []
        for seed in seeds:
            # COMPILED INSIDE THE LOOP. A stateful controller reused across
            # seeds carries seed 0's state into seed 1, which stops the draws
            # being independent and does it silently. `evaluator._policy_for`
            # has the same rule and the same comment.
            policy = slot.load_policy(controller.source)
            metrics = engine.run(bundle, _clamped(policy), seed=int(seed),
                                 spec=spec)
            values.append(float(metrics.objective(spec.objective)))
        return sum(values) / len(values)


# ------------------------------------------------------------------ helpers


def _clamped(policy):
    """The policy, with its output forced into the legal range.

    Verification already refuses a candidate that leaves the range at a probe,
    so this catches the case verification cannot: a controller that is in
    range at five probe states and out of it at some state the simulator
    actually reaches. Clamping rather than raising, because the alternative is
    a driver error in the middle of a 900 s run, and a controller that
    saturates is a controller that scores badly - which is the right outcome
    and the one the search can learn from.
    """
    def call(observation: Mapping[str, float]):
        try:
            answer = policy(dict(observation))
        except Exception:                                    # noqa: BLE001
            return 0.5
        if isinstance(answer, (tuple, list)):
            if len(answer) != 2:
                return 0.5
            cycle, split = float(answer[0]), float(answer[1])
            if not (math.isfinite(cycle) and math.isfinite(split)):
                return 0.5
            return (min(slot.CYCLE_MAX, max(slot.CYCLE_MIN, cycle)),
                    min(slot.SPLIT_MAX, max(slot.SPLIT_MIN, split)))
        value = float(answer)
        if not math.isfinite(value):
            return 0.5
        return min(slot.SPLIT_MAX, max(slot.SPLIT_MIN, value))
    return call


def _key(source: str) -> str:
    import hashlib

    normalised = "\n".join(line.rstrip() for line in source.strip().splitlines()
                           if line.strip() and not line.strip().startswith("#"))
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:16]


def _responsiveness_band(candidate) -> int:
    """How much the controller's split moves across the probe states.

    One of the two archive coordinates. A controller that barely moves and one
    that swings from clamp to clamp are different kinds of answer, and the
    archive should hold the best of each rather than the better of the two.
    """
    payload = getattr(candidate, "payload", candidate)
    report = getattr(payload, "report", None)
    spread = float(getattr(report, "spread", 0.0))
    # A CONTROLLER THAT MOVES THE CYCLE IS A DIFFERENT KIND OF ANSWER FROM ONE
    # THAT MOVES THE SPLIT, and the archive should hold the best of each. The
    # cycle spread is in seconds over a 100 s range, so it is divided into the
    # same units as the split before the two are added.
    cycle_spread = float(getattr(report, "cycle_spread", 0.0)) / 100.0
    moved = spread + cycle_spread
    for index, edge in enumerate((0.02, 0.1, 0.3, 0.6)):
        if moved < edge:
            return index
    return 4


def _worst_case_band(candidate) -> int:
    """How badly the controller does on the junction it does worst on.

    THE SECOND AXIS, AND IT IS NOT REDUNDANT WITH THE SCORE. A controller that
    saves two seconds on average by saving six on the main-road cases and
    losing two on the symmetric ones is a different object from one that saves
    two everywhere, and only the second is a controller anybody would install.
    On a single-axis archive the first deletes the second on arrival.
    """
    detail = str(getattr(candidate, "note", "") or "")
    marker = "worst "
    if marker not in detail:
        return 2
    try:
        worst = float(detail.split(marker, 1)[1].split()[0])
    except (ValueError, IndexError):
        return 2
    for index, edge in enumerate((-1.0, -0.2, 0.2, 1.0)):
        if worst < edge:
            return index
    return 4


__all__ = ["DIRECTIONS", "IMPROVEMENT_FLOOR_S", "KEYWORDS", "OBJECTIVE",
           "SCENARIO_ROOT", "SCREEN_CASE", "SCREEN_SEED", "SEEDS",
           "Controller", "SignalDomain"]
