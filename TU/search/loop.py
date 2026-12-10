# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""The loop itself: propose, screen, evaluate, file, and occasionally reset.

WHAT ONE ROUND DOES, AND WHY IN THAT ORDER.

1. **Choose an operator.** Something broken and not yet given up on gets
   debugged first - AIDE's rule, and the reason is that a branch left broken
   is budget already spent that has produced nothing. Otherwise the loop
   drafts with a small fixed probability and improves the rest of the time.
2. **Build the context** the operator is allowed to see: the parent, its
   siblings, its ancestor chain, inspirations from the *other* islands, the
   literature brief, and the ablation if the domain provides one.
3. **Screen for novelty** before paying for anything. On this repository's
   domains one evaluation is a fit over millions of rows; a string comparison
   that avoids one is the best trade in the package.
4. **Evaluate through the cascade**, which kills a bad candidate on a cheap
   rung and only lets a survivor buy the expensive one.
5. **File it in the archive**, where it competes for its own cell rather than
   against the incumbent.
6. **Migrate every N rounds**: empty the worst half of the islands and reseed
   them from the best. Catastrophic, on purpose.

THE JOURNAL RECORDS THE REFUSALS TOO. One line per round in
`runs/search_<domain>_<ts>/journal.jsonl`, and a round in which every proposal
was screened out or died on the first rung is *the* diagnostic - a search that
looks slow because the model keeps re-proposing the same thing and a search
that looks slow because the evaluator is expensive are different problems, and
without the refusals on disk they read identically.

BUDGET IS A WALL CLOCK, CHECKED BETWEEN ROUNDS. Not inside a round: a round
that is abandoned halfway has paid for an evaluation whose result is nowhere,
and an overnight run assembled from those would report a smaller archive than
it bought.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from TU.search import novelty as novelty_mod
from TU.search import operators as operators_mod
from TU.search.cascade import CascadeResult
from TU.search.database import Candidate, Database
from TU.search import domain as domain_mod
from TU.search.domain import Parsed, SearchDomain
from TU.search.novelty import NoveltyLedger
from TU.search.operators import (Context, DebugOp, DraftOp, ImproveOp,
                                  Proposal, drop_unattributable,
                                  summarize_node)
from TU.search.router import Router

#: How often the islands are culled and reseeded. Every eight rounds at the
#: batch sizes here is a few dozen candidates per island - enough for them to
#: have diverged, few enough that a dead island is not dead for long.
MIGRATE_EVERY = 8

#: How often the loop drafts instead of improving, once the archive has
#: something in it. Small: a draft is a fresh start and most rounds should be
#: building on what already scored.
DRAFT_RATE = 0.2

#: Proposals asked for per round.
BATCH = 4

#: How many consecutive rounds may measure nothing before the search stops and
#: says so. Every proposal screened as already-measured means the proposer had
#: nothing new; with no provider the fallback enumerates the same neighbourhood
#: of the same incumbent forever, and on the NGSIM board that ran thirteen of
#: seventeen rounds at zero evaluations with the clock still running.
#:
#: FOUR RATHER THAN ONE. A single round where four proposals happened to
#: collide is normal and stopping on it would end an overnight search in a
#: minute. Reset by any evaluation rather than by an improvement: a candidate
#: that was measured and lost is still new information.
DRY_ROUNDS = 4

#: The install's own archive of runs. Not a place to write - `journal_root` is
#: the parameter - but the one root that identifies a run as *this install's*
#: rather than a caller's scratch directory. See `belongs_in_the_library`.
DEFAULT_RUNS = "runs"

#: How many rounds in a row may be spent repairing before the loop is made to
#: explore instead.
#:
#: DEBUGGING STARVED EXPLORATION AND THE ARITHMETIC MADE IT CERTAIN. The rule
#: was "anything broken and not given up on gets debugged first", with no
#: bound but `MAX_DEBUG_DEPTH` - which limits how deep one *lineage* may be
#: repaired and says nothing about the queue. Each round proposes `BATCH`
#: candidates and drains exactly one broken entry, so on a domain where
#: candidates routinely fail the queue grows by three every round and can
#: never empty. Measured on the learned slot: one draft round followed by
#: seven consecutive debug rounds, and it would have been ninety-nine
#: consecutive debug rounds given a hundred.
#:
#: Three, to mirror `MAX_DEBUG_DEPTH`: a lineage gets three repairs, and so
#: does the search before it has to go and look somewhere else.
MAX_CONSECUTIVE_DEBUG = 3

#: How many broken candidates to keep. Past this the oldest are dropped: a
#: failure from forty rounds ago is a failure of a candidate nothing in the
#: archive descends from, and repairing it is archaeology.
MAX_BROKEN_QUEUE = 24


@dataclass
class Broken:
    """A proposal that failed, and everything the debug operator needs."""

    payload_text: str
    failure: str
    depth: int = 0
    ancestors: list[str] = field(default_factory=list)
    parent_key: str = ""


@dataclass
class RoundReport:
    """One round, as it goes into the journal."""

    index: int
    operator: str
    island: int
    parent: str = ""
    proposed: int = 0
    screened: int = 0
    evaluated: int = 0
    accepted: int = 0
    best: float = float("nan")
    seconds: float = 0.0
    refusals: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    migration: dict[str, Any] | None = None
    #: What the proposer actually did this round: whether a model was asked,
    #: whether it answered, and what went wrong if it did not.
    #:
    #: THE JOURNAL USED TO BE UNABLE TO SAY. Every operator falls back to the
    #: domain's enumeration when the model returns nothing, and nothing
    #: recorded that it had happened - so a round in which 21 truncated
    #: replies produced four constant-rewrites was written down exactly like a
    #: round in which a model proposed four architectures. Those are two
    #: different claims about the same score.
    proposer: dict[str, Any] = field(default_factory=dict)
    #: The two halves of a paired round, and which half this is.
    #:
    #: WHY A JOURNAL NEEDS THIS AT ALL. `memory/replay.py` can re-decide a
    #: recorded choice only where the alternative has a *measured* outcome,
    #: and an ordinary search never runs two operators on one state - it picks
    #: one and moves on. So on this machine's 183 recorded rounds a policy
    #: naming a different operator was decidable on 15% of them, and the
    #: missing 85% is not a defect in the replay: there is genuinely nothing
    #: to compare against. A paired round is the fix at the source. Two rounds
    #: share a `pair_id`, run the two exploring operators from the *same*
    #: parent on the same island, and both outcomes go on the record - so the
    #: pair is one decidable case rather than two undecidable ones.
    pair_id: str = ""
    #: `chosen` is the operator the loop would have run anyway; the
    #: `counterfactual` is the arm that exists only because pairing was on.
    #: Kept apart because a replay must know which one was the incumbent - a
    #: policy that agrees with the loop is not evidence of anything.
    pair_role: str = ""

    def as_dict(self) -> dict[str, Any]:
        out = {"round": self.index, "operator": self.operator,
               "island": self.island, "parent": self.parent[:80],
               "proposed": self.proposed, "screened": self.screened,
               "evaluated": self.evaluated, "accepted": self.accepted,
               "seconds": round(self.seconds, 2),
               "refusals": self.refusals[:6], "failures": self.failures[:6],
               "proposer": self.proposer}
        if not np.isnan(self.best):
            out["best"] = self.best
        if self.migration:
            out["migration"] = self.migration
        if self.pair_id:
            out["pair_id"] = self.pair_id
            out["pair_role"] = self.pair_role
        return out


@dataclass
class SearchRun:
    """Everything one search produced."""

    domain: str
    database: Database
    rounds: list[RoundReport] = field(default_factory=list)
    novelty: NoveltyLedger = field(default_factory=NoveltyLedger)
    cascade_stats: dict[str, Any] = field(default_factory=dict)
    router: dict[str, Any] = field(default_factory=dict)
    directory: str = ""
    seconds: float = 0.0
    #: Empty when the search ran every round it was asked for. A truncated run
    #: and a finished one are otherwise the same kind of object, and reading
    #: "nothing beat the incumbent" out of a search that stopped early is how
    #: a null result gets invented.
    stopped_early: str = ""
    #: What the domain's declared starting point scored, and why it did not.
    #:
    #: REPORTED SEPARATELY FROM `best` BECAUSE THE COMPARISON IS THE RESULT.
    #: "The search found 0.19" means nothing until it is read against what the
    #: file it was handed already did; without this the two numbers lived in
    #: different places - one in the archive, one in somebody's head - and on
    #: the lane-change board the search's best lost to its own reference for a
    #: whole round without anything saying so.
    initial_score: float | None = None
    initial_note: str = ""
    #: The margin the domain requires before it will call a move an
    #: improvement. Zero for a domain with no noise scale.
    initial_floor: float = 0.0

    @property
    def margin(self) -> float | None:
        """How far the best is past the starting point, in the good direction."""
        best = self.best
        if self.initial_score is None or best is None:
            return None
        found = best.scores.get(self.database.axes.objective)
        if found is None:
            return None
        return (self.initial_score - float(found) if self.database.axes.minimise
                else float(found) - self.initial_score)

    @property
    def beat_the_reference(self) -> bool | None:
        """Whether the best improved on the starting point BY MORE THAN NOISE.

        `None` when there was no reference, or it failed its own contract, or
        nothing was scored - three situations that are not "no" and must not
        be rendered as one.

        THE FLOOR IS THE WHOLE POINT AND THE FIRST VERSION DID NOT HAVE ONE.
        `Database` keeps the better of two candidates by a raw comparison,
        which is correct for an archive: it records what scored what. A claim
        is a different object. On the lane-change board's first complete run
        the reference scored 0.21134 over three seeds (0.21675, 0.20861,
        0.20868; sd 0.00468) and the best was 0.21690 - a margin of 0.00556
        against the board's own floor of 0.00936, and smaller than the
        reference's own best seed. This property said `True` and the line it
        printed announced a re-roll as a discovery, which is the exact failure
        `SeedEnsemble.floor` was written to prevent and which nothing on the
        reporting path was consulting.
        """
        found = self.margin
        if found is None:
            return None
        return found > float(self.initial_floor)

    @property
    def best(self) -> Candidate | None:
        return self.database.best()

    def as_dict(self) -> dict[str, Any]:
        best = self.best
        # WHICH WAY THE OBJECTIVE POINTS, WRITTEN DOWN. `RoundReport.best` is
        # the archive's incumbent under `FeatureAxes.value`, which returns the
        # raw score with no sign applied - so a column of `best` values means
        # nothing without `minimise`, and nothing recorded it. Reading the
        # archive back (`TU/search/lessons.py`) that showed up immediately: on
        # `ngsim-nn`, whose objective is an error, the largest `best` in the
        # journals is 36.13 against a plateau at 3.4397, and a reader taking
        # the maximum crowns the worst run in the archive. Two keys, so a
        # journal can be read by something that was not there when it was
        # written.
        return {"domain": self.domain, "seconds": round(self.seconds, 1),
                "rounds": len(self.rounds), "archive": len(self.database),
                "objective": self.database.axes.objective,
                "minimise": bool(self.database.axes.minimise),
                "occupancy": self.database.occupancy(),
                "best": best.as_dict() if best else None,
                "reference": self.initial_score,
                "reference_note": self.initial_note,
                "reference_floor": self.initial_floor,
                "margin": self.margin,
                "beat_the_reference": self.beat_the_reference,
                "novelty": self.novelty.counts(),
                "stopped_early": self.stopped_early,
                "cascade": self.cascade_stats, "router": self.router}


def _journal_dir(domain: str, root: str | Path = "runs",
                 stamp: str | None = None) -> Path:
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    out = Path(root) / f"search_{domain}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _literature_directions(domain: SearchDomain, *, limit: int = 4,
                           store=None) -> tuple[str, ...]:
    """Design regions taken from method cards the watchlist read.

    `domain.directions()` was the fix for diversity arriving by accident:
    told only "be different", a model answers with its prior, and both of the
    only two improvements one search ever found came from the two drafts that
    were not a GRU. Those directions are hand-written and finite, and they
    describe what somebody thought of when the adapter was written.

    A method card is the same object arriving from outside: a named region of
    the design space, with an architecture concrete enough to draft from. The
    watchlist has been reading transformer car-following and deep
    trajectory-prediction papers the whole time and none of it reached the one
    operator that could have used it.

    EVERY ONE CARRIES `[UNVERIFIED]` AND ITS PAPER ID. A card is
    `external_unverified` and stays that way here: what changes is that a
    drafting model sees a region it would not have thought of, not that
    anything about the evidence rules moves. The candidate it writes goes
    through the identical cascade - `escalate.py`'s rule applies to this
    too: "being written by a more expensive process buys no evidentiary
    standing whatsoever."
    """
    try:
        from TU.core.capability import by_search_domain
        from TU.literature.methods import MethodCard
        from TU.literature.store import LitStore
    except Exception:                                      # pragma: no cover
        return ()
    capability = by_search_domain(getattr(domain, "name", ""))
    if capability is None:
        return ()
    try:
        store = store if store is not None else LitStore("lit")
        if not store.papers_dir.is_dir():
            return ()
        cards = [MethodCard.from_dict(c) for c in store.methods()]
    except Exception:                                      # pragma: no cover
        return ()

    out: list[str] = []
    for card in cards:
        # Only the families this board can actually express. A closed-form
        # card offered to a slot that must return an array is a direction the
        # model cannot follow, and a language-model card is one the contract
        # forbids outright.
        if card.family not in ("nn", "kernel", "tree", "hybrid"):
            continue
        if card.capability and card.capability != capability.name:
            continue
        out.append(f"[UNVERIFIED, from {card.paper_id}] {card.render()}")
        if len(out) >= limit:
            break
    return tuple(out)


def run_search(domain: SearchDomain, *, rounds: int = 20, seed: int = 0,
               budget_s: float | None = None, client: Any = None,
               batch: int = BATCH, islands: int = 4,
               migrate_every: int = MIGRATE_EVERY,
               draft_rate: float = DRAFT_RATE,
               dry_rounds: int = DRY_ROUNDS,
               paired_every: int = 0,
               literature: str = "",
               journal_root: str | Path | None = "runs",
               stamp: str | None = None,
               log: Callable[[str], None] | None = None) -> SearchRun:
    """Search one domain for `rounds` rounds or `budget_s` seconds."""
    rng = np.random.default_rng(int(seed))
    axes = domain.axes()
    db = Database(islands=islands, axes=axes)
    cascade = domain.cascade()
    ledger = NoveltyLedger()
    router = Router()
    brief = domain.brief()
    # WHAT ELSE THIS INSTALL CAN FIT, APPENDED TO THE BOARD'S OWN CONTRACT.
    # The domain brief says what the slot must satisfy; it says nothing about
    # what the rest of the repository holds, so a drafting model has no way to
    # know there is a conformal wrapper, a Gaussian process or a SINDy fit it
    # could borrow a component from. Context, not a menu: the slot's contract
    # still decides what a candidate may import, and the brief says so.
    try:
        from TU.science.repertoire import brief as _repertoire

        brief = (f"{brief}\n\n## What else this install holds, as context\n\n"
                 f"{_repertoire()}")
    except Exception:                                      # pragma: no cover
        pass
    # Read once: it is a constant of the domain, and `draft` needs it every
    # round. Empty for every domain that has not declared any, which is the
    # behaviour before this existed.
    directions = domain_mod.directions(domain) + _literature_directions(domain)
    # WHERE THE ROTATION STARTS IS PART OF THE SEED, OR A RERUN IS A REPLAY.
    # `drafted` began at 0 in every run, so round 0 always drew the first two
    # regions, always built the same prompt, and the response cache - keyed on
    # the serialised messages - returned the first run's replies. Measured:
    # three runs at seeds 606, 707 and 808; the last two scored 4.8373 in
    # round 0 to four decimal places and 3.8418 against 3.8398 in round 1,
    # because they were the same two candidates. Two hours of wall clock
    # bought one sample.
    #
    # Offsetting by the seed keeps a run reproducible - same seed, same start,
    # same rotation - while making a *different* seed begin somewhere else,
    # which is the only thing that makes rerunning the search worth the money.
    drafted = int(rng.integers(0, max(1, len(directions)))) if directions else 0

    # The renderer matters as much as the enumeration: a fallback proposal is
    # text that `domain.parse` has to read back, and a domain whose payloads
    # are not JSON would otherwise emit its own repr and fail to parse its own
    # neighbourhood.
    render = getattr(domain, "render", None)
    enumerate_fn = getattr(domain, "enumerate", None)
    # The loop's own rng, so the provider-less fallback draws from the
    # neighbourhood instead of taking its first four. Without this the seed
    # changes which operator runs and nothing else, and a comparison run on
    # three seeds is one experiment run three times.
    draft = DraftOp(enumerate_fn=enumerate_fn, render_fn=render, rng=rng)
    improve = ImproveOp(enumerate_fn=enumerate_fn, render_fn=render, rng=rng)
    debug = DebugOp()
    ops = {op.name: op for op in (draft, improve, debug)}

    directory = (_journal_dir(domain.name, journal_root, stamp)
                 if journal_root else None)
    journal = (directory / "journal.jsonl") if directory else None
    if directory is not None:
        # WRITTEN AT THE START, NOT AT THE END. `summary.json` carries the
        # same two keys, and a run killed by a timeout or an operator has a
        # journal and no summary - which is the run whose column of `best`
        # values most needs a direction attached to it. One file, four bytes
        # of meaning, and no change to the shape of `journal.jsonl`, which
        # every other consumer reads as one round per line.
        (directory / "axes.json").write_text(
            json.dumps({"domain": domain.name,
                        "objective": db.axes.objective,
                        "minimise": bool(db.axes.minimise)}, indent=2),
            encoding="utf-8")

    broken: list[Broken] = []
    consecutive_debug = 0
    children: dict[str, list[str]] = {}
    dry = 0
    #: The counterfactual arm the next round must run: (move, parent, island,
    #: pair_id). Held across one round rather than executed inline, because
    #: the arm is a *round* - it draws a batch, screens it, spends the
    #: cascade - and a round run inside a round would be missing from every
    #: count the journal keeps.
    forced: tuple[str, Any, int, str] | None = None
    run = SearchRun(domain=domain.name, database=db, novelty=ledger,
                    directory=str(directory) if directory else "")
    started = time.time()

    # THE DECLARED STARTING POINT, MEASURED BEFORE ANYTHING IS COMPARED TO IT.
    # Both learned domains take a reference file, put its source in the brief
    # and tell the model what to beat, and nothing had ever scored it: the
    # archive started empty, so the incumbent was whichever drafted candidate
    # happened to be best, `improve` could never take the reference as a
    # parent, and a run could report a "best" worse than the file it started
    # from without the journal being able to say so. See `domain.initial`.
    #
    # THROUGH THE SAME CASCADE, or the number would not be comparable with the
    # ones it is about to be compared with. A reference that fails its own
    # contract is recorded as a failure and the search continues: that is a
    # finding about the reference, not a reason to refuse to run.
    for payload in domain_mod.initial(domain):
        try:
            parsed = domain.parse(domain_mod.payload_text(domain, payload))
            outcome = cascade.run(parsed.payload)
        except Exception as exc:                                # noqa: BLE001
            run.initial_note = f"reference: {type(exc).__name__}: {exc}"[:300]
            continue
        if not outcome.passed:
            run.initial_note = (f"reference failed at {outcome.stopped_at}: "
                                f"{outcome.reason}")[:300]
            continue
        db.add(Candidate(
            key=parsed.key, payload=parsed.payload,
            scores={axes.objective: outcome.score},
            signature=_signature(domain, parsed.payload),
            island=0, parent="", operator="reference",
            cost_s=outcome.seconds, size=parsed.size,
            note="the declared starting point"))
        run.initial_score = float(outcome.score)
        # AFTER THE REFERENCE HAS BEEN MEASURED, NOT BEFORE. A learned
        # domain's floor is two standard deviations of its own seed spread,
        # which does not exist until something has been fitted three times.
        run.initial_floor = domain_mod.improvement_floor(domain)
        if log:
            floor = (f" (floor {run.initial_floor:.4f})"
                     if run.initial_floor else "")
            log(f"  reference {axes.objective} {outcome.score:.4f}{floor}")

    #: The key of the incumbent whose text is on disk; see the best.txt write.
    best_written_key = ""
    for index in range(int(rounds)):
        if budget_s is not None and time.time() - started >= float(budget_s):
            if log:
                log(f"  budget of {budget_s:.0f}s reached after "
                    f"{index} rounds")
            break
        t0 = time.time()
        island = index % db.islands
        parent = db.sample_parent(island, rng)

        # --- which operator, and on what -------------------------------
        pending = [b for b in broken if b.depth < debug.max_depth]
        if pending and consecutive_debug >= MAX_CONSECUTIVE_DEBUG:
            # The queue is not empty and will not be emptied by continuing to
            # drain it one at a time while every round refills it. Explore.
            pending = []
        # DECIDING THE MOVE AND BUILDING ITS CONTEXT ARE TWO STEPS, and they
        # used to be one `if/elif/else`. Splitting them is what lets the
        # counterfactual arm below run the *other* operator through the
        # identical context builder: a pairing that constructed its own
        # context would be comparing two operators and one prompt difference,
        # and nothing on the record would say which produced the gap.
        pair_id, pair_role = "", ""
        if forced is not None:
            move, parent, island, pair_id = forced
            pair_role = "counterfactual"
            forced = None
            # The counterfactual arm is a pinned re-run of one state, not a
            # slot in the debug queue. Draining a repair here would give the
            # pair two different moves for a reason unrelated to the choice.
            pending = []
        elif pending:
            move = "debug"
        elif parent is None or rng.random() < float(draft_rate):
            move = "draft"
        else:
            move = "improve"

        # ONLY BETWEEN `draft` AND `improve`, and only with a real parent.
        # `debug` is queue-driven: it runs because something broke, not
        # because a policy preferred it, so "what if we had debugged instead"
        # is not a choice anybody makes. And a pair pins a *state* - with no
        # parent there is no state to pin, and the two arms would be
        # comparable only by accident. The arm costs a round out of the
        # budget, which is the honest price and is visible in the journal.
        if (paired_every and not pair_role and move != "debug"
                and parent is not None and index + 1 < int(rounds)):
            if index % int(paired_every) == 0:
                pair_id = f"pair_{index}"
                pair_role = "chosen"
                forced = ("improve" if move == "draft" else "draft",
                          parent, island, pair_id)

        if move == "debug":
            target = pending[-1]
            broken.remove(target)
            op = debug
            # `seed_text` IS THE FAILING CANDIDATE AND IT USED TO GO NOWHERE.
            # It was read once, to decide whether to blank the proposal list,
            # while the operator that had to repair the thing was shown
            # `parent` - which this branch sets to None. So the debug prompt
            # said "(none)" where the code belonged, and the model rewrote
            # from the brief instead of repairing. Passing it in is the whole
            # difference between debugging and redrafting.
            ctx = Context(parent=None, ancestors=list(target.ancestors),
                          domain_brief=brief, literature=literature,
                          failures=[target.failure],
                          debug_depth=target.depth,
                          seed_text=target.payload_text)
            seed_text = target.payload_text
            parent_key = target.parent_key
        elif move == "draft":
            op = draft
            # THE OFFSET COUNTS DRAFT ROUNDS, NOT ROUNDS. Offsetting by the
            # round index would advance the rotation during the debug rounds
            # that no draft saw, so with a queue that empties irregularly the
            # regions a run actually explores would be a function of how many
            # candidates happened to break. Counting drafts makes the batches
            # tile the list: with four directions and a batch of two, the
            # first draft round takes 0-1 and the second takes 2-3.
            ctx = Context(parent=parent, domain_brief=brief,
                          literature=literature,
                          inspirations=db.sample_inspirations(island, 3, rng),
                          directions=directions,
                          direction_offset=drafted)
            drafted += max(1, int(batch))
            seed_text = ""
            parent_key = ""
        else:
            op = improve
            # THE ABLATION IS PROMPT MATERIAL AND COSTS A FULL RE-FIT PER
            # FEATURE GROUP. With no provider every operator falls back to
            # `enumerate_fn` and no prompt is ever built, so computing it
            # would be pure waste - and it was: on the NGSIM board four of
            # five provider-less improve rounds spent 130 s each producing an
            # ablation nothing read, and in `--compare` that time was charged
            # to the kernel against the hill climb it is being judged against.
            # THE PARENT'S OWN TEXT, FOR THE SAME REASON `debug` NEEDS IT.
            # "Improve the candidate below by making exactly one change" was
            # printed above a two-hundred-character summary, which on a source
            # payload is the file's import block. Rendered through the domain
            # so it comes back exactly as `parse` would read it.
            ctx = Context(parent=parent,
                          siblings=list(children.get(parent.key, []))[-6:],
                          domain_brief=brief, literature=literature,
                          inspirations=db.sample_inspirations(island, 2, rng),
                          seed_text=(domain_mod.payload_text(domain,
                                                             parent.payload)
                                     if getattr(domain, "long_payload", False)
                                     else ""),
                          ablation=(_ablation(domain, parent)
                                    if client is not None else {}))
            seed_text = ""
            parent_key = parent.key

        consecutive_debug = consecutive_debug + 1 if op is debug else 0
        report = RoundReport(index=index, operator=op.name, island=island,
                             parent=parent_key, pair_id=pair_id,
                             pair_role=pair_role)

        tier = router.choose()
        # The domain says whether its candidate is a source file. `_ask` needs
        # it to choose between one segmented call per proposal and one JSON
        # call for all of them, and the domain is the only thing that knows.
        ctx.long_payload = bool(getattr(domain, "long_payload", False))
        proposals = op.propose(ctx, client, batch)
        report.proposer = dict(operators_mod.LAST_ASK)
        # WHICH OF THE TWO THINGS PRODUCED THESE. `propose` returns a list
        # either way, and until now the journal could not tell a model's four
        # architectures from the fallback's four constant-rewrites.
        report.proposer["source"] = (
            "model" if (report.proposer.get("ok") and proposals)
            else "enumeration" if proposals else "nothing")
        if report.proposer.get("error") and not report.proposer.get("ok"):
            report.refusals.append(
                f"proposer fell back to enumeration: "
                f"{report.proposer['error']}"[:300])
        if op is debug and seed_text and not proposals:
            # No provider, or the provider had nothing. A failed candidate
            # with no repair is dropped rather than retried: retrying the
            # identical text would fail identically and cost the same rung.
            proposals = []
        proposals, dropped = drop_unattributable(proposals)
        report.refusals.extend(dropped)
        report.proposed = len(proposals)

        kept = novelty_mod.screen(db, proposals, ledger=ledger, client=client,
                                  key_of=lambda p: _key_of(domain, p),
                                  objective=axes.objective)
        report.screened = len(proposals) - len(kept)
        report.refusals.extend(ledger.recent(4))

        any_kept = False
        for proposal in kept:
            # BETWEEN CANDIDATES, NOT ONLY BETWEEN ROUNDS. One round is a
            # batch of proposals and on the learned slot each is a training
            # budget, so a budget checked only at the round boundary can
            # overshoot by three full evaluations. Stopping *between*
            # candidates wastes nothing - every evaluation that started is
            # finished and filed - which is not true of stopping inside one.
            if budget_s is not None and time.time() - started >= float(budget_s):
                report.refusals.append(
                    f"the {budget_s:.0f}s budget ran out inside round {index}")
                break
            try:
                parsed = domain.parse(proposal.payload_text)
            except Exception as exc:                            # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                report.failures.append(message)
                broken.append(Broken(proposal.payload_text, message,
                                     depth=ctx.debug_depth + 1,
                                     ancestors=_ancestry(ctx, proposal),
                                     parent_key=parent_key))
                continue
            if db.knows(parsed.key):
                report.screened += 1
                continue
            result = cascade.run(parsed.payload)
            report.evaluated += 1
            if not result.passed:
                # MEASURED IS MEASURED, WHETHER OR NOT IT SURVIVED. `add`
                # writes the seen-set and a failure never reaches it, so the
                # same refused source could be evaluated again every round -
                # six times on the lane-change board, -0.9397 to four decimals
                # each time, while `debug` kept producing repairs that failed
                # identically and nothing recalled having paid for them.
                #
                # ONLY ON THIS BRANCH. The first version of this recorded
                # before the branch, "so both paths are covered by one line" -
                # and `add` refuses a key already in the seen-set, so every
                # surviving candidate was rejected as "already measured". The
                # success path records itself; this is the half that did not.
                db.note_measured(parsed.key)
                report.failures.append(f"{result.stopped_at}: {result.reason}")
                # A CANDIDATE THAT RAN AND SCORED BADLY IS NOT BROKEN, AND
                # SENDING IT TO THE DEBUGGER IS A CATEGORY ERROR. There is
                # nothing to repair: the program is correct and the model is
                # worse than the incumbent. What `debug` invents for it is a
                # redraft under a prompt that says "here is the failure",
                # which is both a worse draft and a wasted evaluation.
                #
                # This queued every failure, and the queue then grew faster
                # than it drained - each exploring round adds several broken
                # entries and `debug` clears at most one - so a long search
                # asymptotically becomes a debugger. Measured across every
                # recorded run of the two learned boards: `debug` took 61
                # rounds against `draft` and `improve`'s 44 combined, about
                # half of all wall clock, and was the least productive
                # operator per acceptance on both boards - 75 minutes per
                # acceptance against 7.6 on the lane-change one.
                if not result.underperformed:
                    broken.append(Broken(proposal.payload_text, result.reason,
                                         depth=ctx.debug_depth + 1,
                                         ancestors=_ancestry(ctx, proposal),
                                         parent_key=parent_key))
                continue
            candidate = Candidate(
                key=parsed.key, payload=parsed.payload,
                scores={axes.objective: result.score},
                signature=_signature(domain, parsed.payload),
                island=island, parent=parent_key, operator=op.name,
                cost_s=result.seconds, size=parsed.size,
                note=parsed.note or proposal.changed or proposal.rationale[:80])
            added = db.add(candidate)
            if added.accepted:
                report.accepted += 1
                any_kept = True
                children.setdefault(parent_key, []).append(
                    summarize_node(candidate, objective=axes.objective))
            else:
                report.refusals.append(added.reason)
        router.record(tier, any_kept)

        if migrate_every and index and index % int(migrate_every) == 0:
            report.migration = db.migrate().as_dict()

        best = db.best()
        if best is not None:
            report.best = axes.value(best)
            # THE INCUMBENT'S OWN TEXT, ON DISK WHILE THE RUN IS STILL
            # RUNNING. The journal carries the best *score* per round and
            # `summary.json` serialises the best payload through `default=
            # str` at the very end - so for the whole life of a run the one
            # artefact a watcher wants, the program currently winning, was
            # nowhere a page could read it. Written only when the incumbent
            # changes; a killed run keeps the last one it had.
            if directory is not None and best.key != best_written_key:
                best_written_key = best.key
                try:
                    (directory / "best.txt").write_text(
                        domain_mod.payload_text(domain, best.payload),
                        encoding="utf-8")
                    (directory / "best.json").write_text(json.dumps({
                        "key": best.key, "score": report.best,
                        "round": index, "operator": best.operator,
                        "island": best.island, "note": best.note,
                    }), encoding="utf-8")
                except Exception:                               # noqa: BLE001
                    # A best the disk would not take must not stop the search.
                    pass
        report.seconds = time.time() - t0
        run.rounds.append(report)
        # THE QUEUE IS BOUNDED AT THE END OF THE ROUND, NOT AT EACH APPEND.
        # Trimming inside the loop over proposals would drop a candidate this
        # very round had just filed, which is the one thing in the queue that
        # is certainly still relevant.
        if len(broken) > MAX_BROKEN_QUEUE:
            dropped = len(broken) - MAX_BROKEN_QUEUE
            broken[:] = broken[-MAX_BROKEN_QUEUE:]
            report.refusals.append(
                f"dropped {dropped} stale broken candidate(s); the repair "
                f"queue is capped at {MAX_BROKEN_QUEUE}")

        if journal is not None:
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(report.as_dict()) + "\n")
        if log:
            shown = ("-" if np.isnan(report.best) else f"{report.best:.4f}")
            log(f"  round {index:>3}  {op.name:<7} "
                f"proposed {report.proposed} kept {report.accepted}  "
                f"best {shown}")

        # --- has it gone dry? ------------------------------------------
        # A ROUND THAT MEASURED NOTHING IS NOT A ROUND THAT FOUND NOTHING.
        # Every proposal screened as already-measured means the proposer had
        # nothing new to say, and with no provider the fallback enumerates the
        # same neighbourhood of the same incumbent forever. On the NGSIM board
        # that showed up as thirteen of seventeen rounds evaluating zero
        # candidates while the run kept its clock ticking - and in `--compare`
        # those dead rounds are charged to the kernel against the rival it is
        # being judged against, which is the wrong way to lose an experiment.
        #
        # `dry_rounds` CONSECUTIVE, NOT ONE: a single round where four
        # proposals happened to collide is normal, and stopping on it would
        # end an overnight search in a minute. This is the loop-until-dry rule
        # the rest of the repository uses, with the counter reset by any
        # evaluation at all rather than by an improvement - a candidate that
        # was measured and lost is still new information.
        dry = 0 if report.evaluated else dry + 1
        if dry_rounds and dry >= int(dry_rounds):
            run.stopped_early = (
                f"nothing new to propose: {dry} consecutive round(s) in which "
                f"every proposal had already been measured")
            if log:
                log(f"  {run.stopped_early}")
            break

    run.seconds = time.time() - started
    run.cascade_stats = cascade.statistics()
    run.router = router.as_dict()
    if directory is not None:
        (directory / "summary.json").write_text(
            json.dumps(run.as_dict(), indent=2, default=str),
            encoding="utf-8")
        ledger.write(directory / "refused.json")
    _remember(run, directory, log=log,
              library=belongs_in_the_library(journal_root))
    return run


def belongs_in_the_library(journal_root: str | Path | None) -> bool:
    """Whether a run written to this root should teach the *install*.

    THE LIBRARY IS THE OPERATOR'S AND NOT ANY RUN'S, and `EpisodeStore()`
    could not tell the difference: it resolves to `.TU/engine/memory/
    episodes` under the working directory whatever root the run itself was
    handed. So a search writing its journal into a scratch directory still
    filed an episode in the install's permanent experience library. Measured
    on this machine before the rule existed: **101 of 119 episodes came from
    temporary directories**, i.e. the experience `TU memory search` retrieves
    from - the experience a research task is supposed to learn from - was five
    sixths test residue, and nothing on the record said so. Same family as the
    budget meter that took the process-wide ledger and rewrote its limit.

    `None` is not the library either, and that half is the stronger one. A run
    with no journal has no source record, and `from_search_run` was
    manufacturing one (`search:<domain>`) to get past the check that
    `episodes.py` opens with - an episode with no source record is refused at
    construction. Synthesising a source to satisfy that rule is precisely what
    the rule forbids.
    """
    if journal_root is None:
        return False
    try:
        return Path(journal_root).resolve() == Path(DEFAULT_RUNS).resolve()
    except OSError:
        return False


def _remember(run: SearchRun, directory: Path | None, *,
              library: bool = True,
              log: Callable[[str], None] | None = None) -> None:
    """Write one episode about this run, sourced to its own journal.

    `memory/episodes.from_search_run` existed with **no production caller**,
    so the experience library held coding jobs and nothing else: nineteen
    hours of searching on this machine taught the next run nothing. This is
    the call site.

    `library=False` and nothing is written at all - see
    `belongs_in_the_library` for the run that is not the install's.

    Never raises. A search that completed and then failed to write a note
    about itself has still done the research, and losing the run over the
    note would be the wrong trade in the wrong direction. An episode with no
    source is refused at construction, so the journal directory is passed as
    the source.
    """
    if not library:
        return
    try:
        from ..memory.episodes import EpisodeStore, from_search_run

        summary = run.as_dict()
        best = summary.get("best") or {}
        payload = {
            "domain": run.domain,
            "iterations": len(run.rounds),
            "accepted": sum(1 for r in run.rounds
                            if getattr(r, "accepted", 0)),
            "beat_the_reference": run.beat_the_reference,
            "best": best.get("score") if isinstance(best, dict) else None,
            "minimise": bool(run.database.axes.minimise),
            "hours": round(run.seconds / 3600.0, 3),
            "journal": str(directory) if directory else f"search:{run.domain}",
            "sources": (str(directory / "summary.json"),) if directory else (),
        }
        episode = from_search_run(payload)
        if episode is not None:
            EpisodeStore().put(episode)
    except Exception as exc:                                    # noqa: BLE001
        if log:
            log(f"  (the run finished; its episode was not written: {exc})")


def _ancestry(ctx: Context, proposal: Proposal) -> list[str]:
    out = list(ctx.ancestors)
    out.append(proposal.payload_text[:160])
    return out[-6:]


def _key_of(domain: SearchDomain, proposal: Proposal) -> str:
    """The domain's identity for a proposal, or "" when it needs parsing.

    Returning empty rather than raising: a proposal the domain cannot key
    without parsing is not a repeat that was missed, it is a proposal whose
    turn to be rejected comes at the cascade's first rung, with a message the
    debug operator can use.
    """
    try:
        return domain.parse(proposal.payload_text).key
    except Exception:                                           # noqa: BLE001
        return ""


def _signature(domain: SearchDomain, payload: Any) -> tuple:
    fn = getattr(domain, "signature", None)
    if fn is None:
        return ()
    try:
        return tuple(fn(payload))
    except Exception:                                           # noqa: BLE001
        # A signature that cannot be computed disables deduplication for one
        # candidate. It must not end its evaluation: the signature is an
        # optimisation, and treating its failure as the candidate's would
        # discard a result already paid for.
        return ()


def _ablation(domain: SearchDomain, parent: Candidate) -> dict[str, float]:
    fn = getattr(domain, "ablate", None)
    if fn is None:
        return {}
    try:
        out = fn(parent.payload)
    except Exception:                                           # noqa: BLE001
        return {}
    return {str(k): float(v) for k, v in (out or {}).items()}


__all__ = ["BATCH", "Broken", "DRAFT_RATE", "MIGRATE_EVERY", "RoundReport",
           "SearchRun", "run_search"]
