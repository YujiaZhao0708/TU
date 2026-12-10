# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""A network re-timing ALGORITHM as a search candidate, scored on the incident.

WHAT MOVES HERE. `simctl/optimize.py` searches the plan itself - a lattice
over (cycle, split), then coordinate descent over per-junction splits. This
searches the **program that produces the plan**: a model-written `retime(net)`
that reads the network's structure and the incident's position and returns a
complete re-timing. The difference is generalisation pressure in the design
even when the score is one scenario: a lookup table and a rule both fit, and
`improve` can only edit a rule.

THE SCORE IS THE PAIRED DIFFERENCE AGAINST KEEPING THE PRE-INCIDENT PLAN,
seconds of mean delay saved, positive better, MAXIMISED. Keeping the old plan
through the incident is what an unmanaged network does, so it is the null
this capability exists to beat - the same role `no_control` plays for
`closed_loop` and the tuned fixed plan plays for `adapters/signal.py`.

THE REFERENCE IS THE NUMERIC OPTIMIZER, AND THAT CHOICE IS THE POINT. The
kernel's `beat_the_reference` line answers the only question worth asking of
a model-written planner: did the language model's *algorithm* find a plan the
framework's own lattice-plus-coordinate-descent did not? The reference is
computed once per scenario by the starter (it costs hundreds of simulations),
cached under `.TU/engine/`, keyed on the scenario digest and the generator
version - `floor.py`'s discipline, same reason.

ONE SCENARIO, NO HOLDOUT, SAID OUT LOUD. v1 scores on the flagship incident
scenario alone, so the honest claim is "a better response for THIS network
and THIS event", not "a transfer-tested law". `holdout()` returns the empty
string and the brief says so; a suite of incident scenarios is the upgrade
path and it changes the claim, not this file's bookkeeping.

EVERYTHING IS C3. A timing plan nobody installed, on a generated network.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree as ET

from TU.agent import board_network as slot
from TU.search.cascade import Cascade, Stage, StageResult
from TU.search.database import Axis, FeatureAxes, score_axis
from TU.search.domain import Parsed

OBJECTIVE = "delay_saved_vs_keep_old_plan"

#: Where the flagship scenario and the cached reference live.
ROOT = Path(".TU") / "engine" / "network_search"

#: The tuning seeds, the one the screening rung uses, and the held-out ones.
#:
#: FIVE AND FIVE, MEASURED INTO EXISTENCE. Three tuning seeds crowned a CEM
#: plan at +26.6 s saved that scored -7.3 on two seeds it had never met -
#: 33.9 s of optimism, a lookup table wearing an optimum's label. The
#: instrument itself was also part of that (pre-/3 scenarios could gridlock
#: on a coin flip); with the physics fixed the seed spread is ~16 s, so five
#: tuning seeds put the noise on a mean near 7 s, and the five held-out
#: seeds are what a robustness claim is made on. Nothing on the search path
#: reaches HOLDOUT_SEEDS - no argument, no flag.
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
SCREEN_SEED = 0
HOLDOUT_SEEDS: tuple[int, ...] = (5, 6, 7, 8, 9)

#: The flagship incident scenario. One dict, because the starter and the
#: tests must build the identical bytes; the numbers are the selection
#: record's: the seed-0 irregular topology is the one whose incident bites
#: (normal 48.6 s/veh, incident 121.3 at the same plan) while the drawn
#: alternatives were congested with or without the event.
FLAGSHIP_SPEC: dict[str, Any] = {
    "task": "simulate", "simulator": "sumo", "objective": "mean_delay",
    "scenario": {"kind": "random_network", "junction_target": 15,
                 "net_seed": 0, "lanes_per_approach": 3,
                 "demand": {"total_veh_per_h": 1800.0,
                            "profile": [0.8, 1.0, 1.3, 1.1]},
                 "incident": {"start_s": 900.0, "duration_s": 1500.0,
                              "lanes_blocked": 2, "slow_speed_ms": 1.5}},
    "sim": {"duration_s": 3600.0, "warmup_s": 300.0},
    "seeds": list(SEEDS),
}


def network_info(bundle: Any) -> dict[str, Any]:
    """The dict a planner is shown, from the built scenario's own files.

    Degrees and hop counts come from the network file rather than from any
    generator parameter, so the same function serves the grid, the irregular
    draw and (later) an acquired real network. Hops are graph distance over
    signalised junctions from the blocked edge's endpoints.
    """
    net_path = Path(bundle.directory) / "net.net.xml"
    root = ET.parse(net_path).getroot()
    lights = set(bundle.tls_programs)
    adjacency: dict[str, set[str]] = {j: set() for j in lights}
    edge_ends: dict[str, tuple[str, str]] = {}
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        frm, to = str(edge.get("from") or ""), str(edge.get("to") or "")
        edge_ends[str(edge.get("id") or "")] = (frm, to)
        if frm in lights and to in lights:
            adjacency[frm].add(to)
            adjacency[to].add(frm)
    incident = dict(bundle.manifest.get("incident") or {})
    blocked = str(incident.get("edge_chosen") or "")
    ends = edge_ends.get(blocked, ("", ""))
    hops: dict[str, int] = {}
    frontier = [j for j in ends if j in lights]
    for j in frontier:
        hops[j] = 0
    while frontier:
        nxt: list[str] = []
        for j in frontier:
            for other in adjacency.get(j, ()):
                if other not in hops:
                    hops[other] = hops[j] + 1
                    nxt.append(other)
        frontier = nxt
    scenario = dict(bundle.manifest.get("scenario") or {})
    base_cycle = 60.0
    base_split = 0.5
    base_yellow = 3.0
    junctions = [{"id": j, "degree": len(adjacency.get(j, ())),
                  "hops_to_incident": int(hops.get(j, 99))}
                 for j in sorted(lights)]
    return {"junctions": junctions,
            "incident": {"edge": blocked,
                         "from": ends[0] if ends[0] in lights else "",
                         "to": ends[1] if ends[1] in lights else "",
                         "start_s": float(incident.get("start_s") or 0.0),
                         "duration_s": float(incident.get("duration_s")
                                             or 0.0),
                         "lanes_blocked": int(incident.get("lanes_blocked")
                                              or 1),
                         "edge_lanes": int(incident.get("edge_lanes") or 2)},
            "base": {"cycle_s": base_cycle, "green_split": base_split,
                     "yellow_s": base_yellow},
            "demand_veh_per_h": float(((scenario.get("demand") or {})
                                       .get("total_veh_per_h")) or 0.0)}


#: The declared starting point: a readable heuristic that raises the cycle a
#: little and shifts green toward the junctions nearest the blockage, decaying
#: by hops. Measured through the same cascade before round 0 (`initial()`'s
#: contract), so `improve` can take it as a parent and "beat the start" means
#: something.
INITIAL_SOURCE = '''\
def retime(net):
    # Hold the shared cycle slightly above the base: a blockage removes
    # capacity, and a longer cycle spends a smaller share on lost time.
    base = net["base"]
    cycle = min(90.0, base["cycle_s"] * 1.1)
    splits = {}
    for junction in net["junctions"]:
        hops = junction["hops_to_incident"]
        if hops == 0:
            splits[junction["id"]] = 0.62
        elif hops == 1:
            splits[junction["id"]] = 0.56
    return {"cycle_s": cycle, "green_split": base["green_split"],
            "junction_splits": splits}
'''

#: The deterministic neighbourhood for a run with no provider: the same
#: heuristic family with its constants moved. Parameterised over (cycle
#: factor, hop-0 split, hop-1 split); `enumerate` regenerates sources from
#: the family rather than editing the parent's text, and says so - an
#: offline round explores this family and nothing else, which the journal's
#: `proposer.source = enumeration` already reports.
_FAMILY = '''\
def retime(net):
    base = net["base"]
    cycle = min(90.0, max(40.0, base["cycle_s"] * {factor}))
    splits = {{}}
    for junction in net["junctions"]:
        hops = junction["hops_to_incident"]
        if hops == 0:
            splits[junction["id"]] = {near}
        elif hops == 1:
            splits[junction["id"]] = {next_ring}
    return {{"cycle_s": cycle, "green_split": base["green_split"],
            "junction_splits": splits}}
'''


@dataclass(frozen=True)
class Planner:
    """One candidate: its source, its verification, and its resolved plan."""

    source: str
    report: Any
    #: The plan this planner produced on the real network, as the evaluator
    #: consumes it: (cycle_s, green_split, sorted (id, split) overrides).
    cycle_s: float = 0.0
    green_split: float = 0.5
    junction_splits: tuple[tuple[str, float], ...] = ()
    note: str = ""

    @property
    def size(self) -> int:
        return len(self.source)


class NetworkDomain:
    """The search-kernel adapter for the network incident re-timing slot."""

    name = "network"

    def __init__(self, *, scenario_dir: str | Path, spec: Any,
                 net: Mapping[str, Any],
                 baseline: Mapping[int, float],
                 reference: Mapping[str, Any] | None = None,
                 seeds: Sequence[int] = SEEDS,
                 workers: int = 0) -> None:
        self.scenario_dir = str(scenario_dir)
        self.spec = spec
        self.net = dict(net)
        #: seed -> the mean delay of KEEPING the pre-incident plan, measured
        #: once by the starter. The paired score reads these.
        self.baseline = {int(k): float(v) for k, v in baseline.items()}
        self.reference = dict(reference or {})
        self.seeds = tuple(int(s) for s in seeds)
        self.workers = int(workers)
        self._junction_ids = [str(j["id"]) for j in self.net["junctions"]]
        #: Where `TU reflect` files its findings for this scenario - the
        #: corpus root, beside `candidates.jsonl`. `_run_and_report` reads
        #: the attribute and carries the last reflection's measured
        #: findings into the proposer brief; a domain without one opts out
        #: by not declaring it.
        self.reflection_root = str(Path(self.scenario_dir).parent)

    # ------------------------------------------------------------- protocol

    def brief(self) -> str:
        base = self.net["base"]
        incident = self.net["incident"]
        rows = [f'{j["id"]} (degree {j["degree"]}, '
                f'{j["hops_to_incident"]} hop(s) from the incident)'
                for j in self.net["junctions"]]
        reference_line = ""
        if self.reference.get("saved") is not None:
            reference_line = (
                f"The numeric optimizer (lattice + per-junction coordinate "
                f"descent) saved {float(self.reference['saved']):.2f} s/veh "
                f"on the same seeds; that is the reference to beat.\n")
        baseline_mean = (sum(self.baseline.values())
                         / max(1, len(self.baseline)))
        first = self.net["junctions"][0]
        skeleton = (
            "def retime(net):\n"
            "    splits = {}\n"
            "    for junction in net[\"junctions\"]:   # a LIST of dicts\n"
            "        jid = junction[\"id\"]            # a string - use it "
            "verbatim as the key\n"
            "        hops = junction[\"hops_to_incident\"]\n"
            "        degree = junction[\"degree\"]\n"
            "        # ... decide splits[jid] for the junctions you move\n"
            "    return {\"cycle_s\": 66.0, \"green_split\": 0.5,\n"
            "            \"junction_splits\": splits}\n")
        return (
            "Write a Python module defining `retime(net) -> plan` for a "
            "signalised road network with a mid-episode incident (a stopped "
            "vehicle blocks lanes on one edge; adjacent lanes slow down).\n"
            "THE EXACT INPUT SHAPE - read it, do not guess field names: "
            "`net[\"junctions\"]` is a LIST of dicts, each exactly "
            f"{json.dumps(first)}-shaped; junction ids are opaque strings "
            "and must be used verbatim as `junction_splits` keys (never an "
            "index). A skeleton that parses:\n" + skeleton +
            f"`net[\"junctions\"]`: {len(rows)} junctions - "
            + "; ".join(rows) + ".\n"
            f"`net[\"incident\"]`: edge {incident['edge']} between "
            f"{incident['from'] or '?'} and {incident['to'] or '?'}, "
            f"{incident['lanes_blocked']} of {incident['edge_lanes']} lanes "
            f"blocked from {incident['start_s']:g}s for "
            f"{incident['duration_s']:g}s.\n"
            f"Base plan: cycle {base['cycle_s']:g}s, split "
            f"{base['green_split']:g}. Keeping it through the incident "
            f"measures {baseline_mean:.2f} s/veh mean delay; your plan's "
            f"score is the seconds saved against that, paired seeds.\n"
            + reference_line +
            "Return {\"cycle_s\": one shared cycle in [30, 120], "
            "\"green_split\": network default in [0.2, 0.8], "
            "\"junction_splits\": {junction id: split} for any subset}. "
            "Only `math` and `statistics` may be imported; out-of-range "
            "values are refused, not clamped. The plan is installed for the "
            "whole hour - there is no per-step feedback in this contract, "
            "so respond to the STRUCTURE: which junctions feed the blocked "
            "edge, which carry the detours.\n"
            "Score: one scenario, three seeds, C3; no holdout exists in "
            "this slot yet, so do not claim transfer.")

    def axes(self) -> FeatureAxes:
        return FeatureAxes(
            # Bands of seconds saved. The negative bands are load-bearing:
            # a plan that loses to the old timing but does so with an
            # unusual structure stays reachable as a parent.
            axes=(score_axis(OBJECTIVE,
                             edges=(-20.0, -5.0, 0.0, 5.0, 15.0, 30.0)),
                  Axis("overrides", _overrides_band)),
            # Seconds SAVED: up is better, and the first run of this domain
            # is why the flag is spelled here - the dataclass default is
            # minimise, and under it the archive crowned the worst plan it
            # had ever measured and reported it "beats the reference by
            # +123.7".
            objective=OBJECTIVE, minimise=False)

    def parse(self, proposal_text: str) -> Parsed:
        source = _extract_source(proposal_text)
        report = slot.verify(source)
        if not report.ok:
            raise slot.SlotError(report.reason)
        planner = self._resolve(source, report)
        return Parsed(payload=planner, key=_key(source),
                      size=planner.size, note=planner.note)

    def render(self, payload: Planner) -> str:
        return payload.source

    def payload_text(self, payload: Planner) -> str:
        return payload.source

    def signature(self, payload: Planner) -> tuple:
        """The resolved plan itself - the finest signature there is here.

        Two planners that emit the same plan on this network ARE the same
        experiment, whatever their prose; the archive keeping the shorter is
        then correct rather than lossy.
        """
        return (round(payload.cycle_s, 1), round(payload.green_split, 3),
                payload.junction_splits)

    def enumerate(self, parent: Planner) -> list[Planner]:
        out: list[Planner] = []
        for factor in (1.0, 1.1, 1.25):
            for near in (0.55, 0.62, 0.7):
                for next_ring in (0.5, 0.56):
                    source = _FAMILY.format(factor=factor, near=near,
                                            next_ring=next_ring)
                    try:
                        out.append(self.parse(source).payload)
                    except Exception:                       # noqa: BLE001
                        continue
        return out

    def ablate(self, payload: Planner) -> dict[str, float] | None:
        return None

    def directions(self) -> Sequence[str]:
        return (
            "upstream gating: junctions within one hop of the blockage cut "
            "the share feeding it, so the queue forms where storage exists "
            "instead of spilling back through the junction",
            "detour widening: raise the share of junctions two hops out "
            "that carry the natural rerouting paths",
            "hop-decay profile: a smooth split profile decaying with "
            "distance from the incident, tuned by one or two constants",
            "cycle escalation: spend most of the response in one longer "
            "shared cycle, splits nearly untouched",
            "two-zone plan: one split for the incident's upstream feeders, "
            "another for everything else, chosen from degree and hops",
            "asymmetric protection: high-degree junctions stay near the "
            "base split (they serve crossing flows), only degree-3 "
            "junctions move",
        )

    def keywords(self) -> Sequence[str]:
        return ("incident traffic signal control", "non-recurrent congestion",
                "signal retiming incident response",
                "network signal coordination incident",
                "traffic incident management signal timing")

    def improvement_floor(self) -> float:
        #: Below the seed-to-seed spread of the baseline itself, a "win" is
        #: noise wearing a number. Half the observed per-seed spread.
        values = list(self.baseline.values())
        if len(values) < 2:
            return 1.0
        return max(1.0, (max(values) - min(values)) / 2.0)

    def initial(self) -> Sequence[Planner]:
        """The heuristic start, then the numeric optimizer's plan.

        ORDER IS MEANING: the loop takes the LAST successfully measured
        initial as `initial_score`, so the run's `beat_the_reference` line
        reads "the model-written algorithm found a plan the lattice search
        plus coordinate descent did not" - the only question worth asking of
        this slot. The numeric plan is wrapped as a constant planner; its
        `reads_incident: false` verdict is correct and recorded (it is a
        plan, not a response), and it enters the archive like everything
        else, so `improve` may take it as a parent.
        """
        out = [self.parse(INITIAL_SOURCE).payload]
        plan = dict(self.reference.get("plan") or {})
        if plan.get("cycle_s"):
            overrides = dict(plan.get("junction_splits") or {})
            source = (
                "def retime(net):\n"
                "    # The numeric optimizer's own answer, frozen. The\n"
                "    # reference a searched algorithm has to beat.\n"
                f"    return {{\"cycle_s\": {float(plan['cycle_s'])!r},\n"
                f"            \"green_split\": "
                f"{float(plan.get('green_split', 0.5))!r},\n"
                f"            \"junction_splits\": "
                f"{json.dumps(overrides)}}}\n")
            try:
                out.append(self.parse(source).payload)
            except Exception:                               # noqa: BLE001
                pass
        return out

    def holdout(self) -> str:
        return (f"seeds {', '.join(str(s) for s in HOLDOUT_SEEDS)} of the "
                f"same scenario: every score on the search path is computed "
                f"on the tuning seeds, and the held-out ones exist because "
                f"a 13-override plan tuned on three seeds once carried 33.9 "
                f"s of optimism. One scenario is still one scenario - no "
                f"transfer claim across networks lives here either way")

    def cascade(self) -> Cascade:
        return Cascade([
            Stage("verify", self._verify, nominal_seconds=0.5),
            Stage("screen", self._screen, nominal_seconds=3.0),
            Stage("paired", self._paired, nominal_seconds=9.0),
        ], minimise=False)

    # --------------------------------------------------------------- stages

    def _verify(self, planner: Planner) -> StageResult:
        report = planner.report
        if not getattr(report, "ok", False):
            return StageResult(False, detail=str(
                getattr(report, "reason", "refused")))
        if not report.reads_incident:
            # A constant plan is legitimate and can still beat the baseline
            # (the baseline is not tuned); it just cannot claim to respond
            # to the event. Recorded, not refused.
            return StageResult(True, detail="the plan ignores the incident's "
                                            "position: a fixed re-timing, "
                                            "not a response")
        return StageResult(True, detail="reads the incident")

    def _screen(self, planner: Planner) -> StageResult:
        try:
            values = self._measure(planner, (SCREEN_SEED,))
        except Exception as exc:                             # noqa: BLE001
            return StageResult(False, detail=f"{type(exc).__name__}: {exc}")
        saved = self.baseline[SCREEN_SEED] - values[0]
        return StageResult(True, score=saved,
                           detail=f"seed {SCREEN_SEED}: {values[0]:.2f} "
                                  f"against {self.baseline[SCREEN_SEED]:.2f} "
                                  f"keeping the old plan")

    def _paired(self, planner: Planner) -> StageResult:
        try:
            values = self._measure(planner, self.seeds)
        except Exception as exc:                             # noqa: BLE001
            return StageResult(False, detail=f"{type(exc).__name__}: {exc}")
        saved = [self.baseline[seed] - value
                 for seed, value in zip(self.seeds, values)]
        mean = sum(saved) / len(saved)
        self._record(planner, mean, saved)
        return StageResult(True, score=mean,
                           detail=("per-seed saved: "
                                   + ", ".join(f"{s:+.2f}" for s in saved)))

    def _record(self, planner: Planner, mean: float,
                saved: Sequence[float]) -> None:
        """Every fully measured candidate, appended beside the scenario.

        The kernel persists only the incumbent's text (`best.txt`), which
        was enough until the question became "do the model's algorithms
        generalise to the held-out seeds better than the numeric point
        plan" - unanswerable when the twelve measured candidates of a run
        exist nowhere after it. Append-only, one JSON per line, plans and
        sources both, so the adjudication script can re-evaluate them
        without re-running the search. Never raises: losing a log line is
        not worth losing the round.
        """
        try:
            path = Path(self.scenario_dir).parent / "candidates.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "key": _key(planner.source),
                    "cycle_s": planner.cycle_s,
                    "green_split": planner.green_split,
                    "junction_splits": dict(planner.junction_splits),
                    "tune_saved_mean": mean,
                    "tune_saved": list(saved),
                    "note": planner.note,
                    "source": planner.source,
                }, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # -------------------------------------------------------------- helpers

    def _resolve(self, source: str, report: Any) -> Planner:
        """Run the planner once on the real network and keep its plan."""
        fn = slot.load_planner(source)
        plan = fn(json.loads(json.dumps(self.net)))
        why = slot.check_plan(plan, self._junction_ids)
        if why:
            raise slot.SlotError(f"on the real network: {why}")
        overrides = tuple(sorted(
            (str(k), round(float(v), 4))
            for k, v in (plan.get("junction_splits") or {}).items()))
        return Planner(source=source, report=report,
                       cycle_s=float(plan["cycle_s"]),
                       green_split=float(plan.get("green_split", 0.5)),
                       junction_splits=overrides,
                       note=("fixed re-timing (ignores incident position)"
                             if not report.reads_incident else ""))

    def _measure(self, planner: Planner, seeds: Sequence[int]) -> list[float]:
        from TU.simctl import evaluator                    # noqa: PLC0415
        from TU.simctl.drivers.base import SignalPlan      # noqa: PLC0415

        plan = SignalPlan(planner.cycle_s, planner.green_split,
                          float(self.spec.signal.yellow_s),
                          junction_splits=planner.junction_splits)
        jobs = evaluator.jobs_for(self.scenario_dir, self.spec, [plan], seeds)
        batch = evaluator.evaluate_many(jobs, workers=self.workers)
        out: list[float] = []
        for metrics in batch.metrics:
            value = float(metrics.objective(self.spec.objective))
            out.append(value)
        return out


#: The fast profile: the same scenario shape at a third of the episode and
#: two tuning seeds, for running the WHOLE chain quickly - route, build,
#: incident, reference, rounds, holdout - before any number is trusted.
#: Selected by TU_NETWORK_FAST=1; it lives in its own root so it can never
#: overwrite the full-scale scenario or its caches, and every consumer of
#: the results can see which profile produced them in the manifest's own
#: sim block. Numbers from this profile are for plumbing, not for a film.
FAST_ENV = "TU_NETWORK_FAST"
FAST_ROOT = Path(".TU") / "engine" / "network_search_fast"
FAST_SEEDS: tuple[int, ...] = (0, 1)
FAST_HOLDOUT_SEEDS: tuple[int, ...] = (2, 3)
FAST_SIM = {"duration_s": 1200.0, "warmup_s": 120.0}
FAST_INCIDENT = {"start_s": 300.0, "duration_s": 500.0,
                 "lanes_blocked": 2, "slow_speed_ms": 1.5}
FAST_REFERENCE_BUDGET = 200


def fast_active() -> bool:
    import os                                               # noqa: PLC0415

    return os.environ.get(FAST_ENV, "").strip() in ("1", "true", "yes")


def prepare_flagship(root: str | Path = ROOT, *,
                     seeds: Sequence[int] = SEEDS, workers: int = 0,
                     reference_budget: int = 1200, spend: bool = True,
                     log=print) -> tuple[Any, Any, dict[int, float],
                                         dict[str, Any]]:
    """The scenario, the baseline, and the numeric reference - paid once.

    The starter's job, `_search_signal`'s pattern: everything here costs SUMO
    (the reference alone is hundreds of simulations), so it is computed
    outside the domain object and cached under `.TU/engine/`, keyed on the
    scenario's own file digests plus the seeds and the reference budget - a
    generator bump changes the digests and invalidates the cache by itself.
    """
    from TU.simctl import evaluator, optimize                # noqa: PLC0415
    from TU.simctl import report as report_mod              # noqa: PLC0415
    from TU.simctl import scenario as scenario_mod          # noqa: PLC0415
    from TU.simctl.drivers.base import SignalPlan           # noqa: PLC0415
    from TU.simctl.spec import SimTaskSpec                  # noqa: PLC0415

    fast = fast_active()
    if fast:
        root = FAST_ROOT if Path(root) == ROOT else Path(root)
        if tuple(seeds) == SEEDS:
            seeds = FAST_SEEDS
        if int(reference_budget) == 1200:
            reference_budget = FAST_REFERENCE_BUDGET
        log(f"  {FAST_ENV}=1: the fast profile - plumbing numbers, "
            f"not reportable ones")
    root = Path(root)
    seeds = tuple(int(s) for s in seeds)
    raw = json.loads(json.dumps(FLAGSHIP_SPEC))
    raw["seeds"] = list(seeds)
    if fast:
        raw["sim"] = dict(FAST_SIM)
        raw["scenario"]["incident"] = dict(FAST_INCIDENT)
    spec = SimTaskSpec.build(raw)
    scenario_dir = root / "scenario"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    bundle = scenario_mod.ensure(spec, scenario_dir)

    key = hashlib.sha256(json.dumps(
        {"files": bundle.files, "seeds": list(seeds),
         "budget": int(reference_budget)},
        sort_keys=True).encode("utf-8")).hexdigest()[:16]
    cache_path = root / "prepared.json"
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cached = {}
    if cached.get("key") == key:
        baseline = {int(k): float(v)
                    for k, v in dict(cached.get("baseline") or {}).items()}
        return spec, bundle, baseline, dict(cached.get("reference") or {})
    if not spend:
        # `TU reflect` reads the corpus a search wrote; a cache miss there
        # means the current scenario bytes are NOT the ones the corpus was
        # measured against, and silently recomputing the baseline plus a
        # 1200-simulation reference from a diagnostic command is a research
        # budget spent by a reader.
        raise RuntimeError(
            "the prepared cache does not match the current scenario "
            f"(key {key} vs {cached.get('key')!r}); run `TU search "
            "network` first, which pays for the baseline and reference "
            "deliberately")

    log("  measuring the baseline (keeping the pre-incident plan)...")
    base_plan = SignalPlan(60.0, 0.5, float(spec.signal.yellow_s))

    def evaluate_batch(plans):
        jobs = evaluator.jobs_for(str(scenario_dir), spec, plans, seeds)
        batch = evaluator.evaluate_many(jobs, workers=workers)
        grouped = evaluator.group_by_plan(jobs, batch.metrics, len(seeds))
        return [report_mod._cell(plan, rows, spec.objective)
                for plan, rows in zip(plans, grouped)]

    baseline_cell = evaluate_batch([base_plan])[0]
    baseline = {seed: float(value)
                for seed, value in zip(seeds, baseline_cell["per_seed"])}

    log(f"  computing the numeric reference "
        f"({int(reference_budget)} simulations, cached after this)...")
    opt_raw = json.loads(json.dumps(FLAGSHIP_SPEC))
    opt_raw.update({
        "task": "optimize_signal", "seeds": list(seeds),
        "signal": {"cycle_s": 60.0, "green_split": 0.5, "yellow_s": 3.0,
                   "optimize_ranges": {"cycle_s": [30.0, 100.0],
                                       "green_split": [0.3, 0.7]}},
        "budget": {"max_sim_runs": int(reference_budget),
                   "max_wall_sec": 5400.0}})
    opt_spec = SimTaskSpec.build(opt_raw)
    import time as time_mod                                  # noqa: PLC0415

    outcome = optimize.optimise(
        opt_spec, lambda plan: evaluate_batch([plan])[0],
        baseline_cell=baseline_cell,
        runs_already_used=len(seeds),
        started=time_mod.time(),
        evaluate_batch=evaluate_batch,
        batch_size=max(1, int(workers or 8) // len(seeds)))
    best_plan, best_cell = outcome.best_plan, outcome.best_cell
    runs_left = int(reference_budget) - outcome.runs_used
    method = "lattice"
    if runs_left >= 2 * len(seeds) and bundle.tls_programs:
        refined_plan, refined_cell, _cells, used = \
            optimize.refine_junction_splits(
                opt_spec, sorted(bundle.tls_programs), best_plan, best_cell,
                evaluate_batch, runs_left)
        runs_left -= used
        if refined_plan.junction_splits:
            best_plan, best_cell = refined_plan, refined_cell
            method = "lattice+descent"
        # CEM OVER THE WHOLE SPLIT VECTOR, FROM THE DESCENT'S ANSWER. The
        # first head-to-head is why this stage exists: coordinate descent
        # stopped at +11.94 s saved (a local optimum, two overrides) while
        # CEM's joint moves reached +27.27 on the same seeds and knobs. A
        # reference that stops at the weaker method calls a model-written
        # planner "as good as the optimizer" while a stronger optimizer
        # exists in this repository - which is the strawman `tsc_board`'s
        # six-baseline rule forbids, one lane over.
        if runs_left >= 2 * len(seeds):
            log(f"  CEM over the joint split vector "
                f"({runs_left} simulations remain)...")
            cem_plan, cem_cell, _cells2, used2 = optimize.cem_splits(
                opt_spec, sorted(bundle.tls_programs), best_plan, best_cell,
                evaluate_batch, runs_left)
            runs_left -= used2
            better = (float(cem_cell["value"]) < float(best_cell["value"])
                      if opt_spec.minimise
                      else float(cem_cell["value"])
                      > float(best_cell["value"]))
            if better:
                best_plan, best_cell = cem_plan, cem_cell
                method = "lattice+descent+cem"
    per_seed_saved = [baseline[seed] - float(value)
                      for seed, value in zip(seeds, best_cell["per_seed"])]
    reference = {
        "saved": sum(per_seed_saved) / len(per_seed_saved),
        "per_seed_saved": per_seed_saved,
        "plan": best_plan.as_dict(),
        "method": method,
        "note": ("the strongest numeric method available here: lattice over "
                 "the shared (cycle, split), per-junction coordinate "
                 "descent, then cross-entropy over the joint split vector - "
                 "same knobs, same seeds, same clamp as the searched "
                 "planners"),
    }
    cache_path.write_text(json.dumps(
        {"key": key, "baseline": {str(k): v for k, v in baseline.items()},
         "reference": reference}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    return spec, bundle, baseline, reference


# ------------------------------------------------------------------ helpers


def _extract_source(text: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if fenced:
        return max(fenced, key=len).strip() + "\n"
    return str(text).strip() + "\n"


def _key(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def _overrides_band(candidate: Any) -> int:
    payload = getattr(candidate, "payload", candidate)
    count = len(getattr(payload, "junction_splits", ()) or ())
    return min(5, (count + 2) // 3)


__all__ = ["FLAGSHIP_SPEC", "INITIAL_SOURCE", "NetworkDomain", "OBJECTIVE",
           "ROOT", "SCREEN_SEED", "SEEDS", "network_info"]
