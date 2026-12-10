# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""What a pillar has to provide to be searched, and nothing more.

THE CONTRACT IS SMALL ON PURPOSE. The kernel does not know what a candidate
is. It does not know whether the payload is a configuration, a source file or
an expression tree; whether the objective is metres of error or a Brier skill;
or how many probe points a behavioural signature needs. Everything domain-
specific is behind these methods, which is what lets one loop serve the board,
the car-following search, imputation and state estimation without any of them
learning about the others.

WHAT IS DELIBERATELY ABSENT FROM THIS PROTOCOL. There is no `confirm`, no
`test`, no path of any kind to a held-out split. An adapter that wanted to
open test would have to do it outside this interface, in code a person calls,
which is exactly where it already lives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

from TU.search.cascade import Cascade
from TU.search.database import Candidate, FeatureAxes


@dataclass(frozen=True)
class Parsed:
    """A proposal turned into something the cascade can evaluate.

    `key` and `signature` are what the novelty screen needs before anything
    expensive happens; `size` is what breaks a tie between two candidates that
    behave identically.
    """

    payload: Any
    key: str
    size: int = 0
    note: str = ""


@runtime_checkable
class SearchDomain(Protocol):
    name: str

    def brief(self) -> str:
        """What the proposer is told about the problem and its constants."""

    def axes(self) -> FeatureAxes:
        """The archive's coordinate system for this domain."""

    def parse(self, proposal_text: str) -> Parsed:
        """Text to payload. Raising is not a bug: it is debug material."""

    def cascade(self) -> Cascade:
        """The evaluation ladder, cheapest rung first."""

    def signature(self, payload: Any) -> tuple:
        """The candidate's behaviour at fixed probe points.

        FINE ENOUGH TO MEAN WHAT IT SAYS, OR EMPTY. The archive treats two
        candidates with one signature as one candidate and keeps the *shorter*
        - score-blind, on the premise that things which compute the same
        function score the same, so the difference between them is noise.
        Return a handful of coarse bands and that premise is false: a worse
        candidate evicts a better one for being shorter, and nothing says so.

        Measured, and it cost the lane-change board a round. Its first
        signature was two banded numbers (an AUC band and a calibration band).
        The reference scored +0.2113, an `improve` on it scored +0.1933, both
        landed in the same two bands, the shorter one deleted the better one,
        and the archive reported a best that contradicted the reference line
        printed at the top of the same run.

        `()` is a real answer and the trajectory slot gives it: a signature
        there would cost a training budget, and saying so beats inventing one.
        Key-level deduplication still applies, and the novelty screen covers
        the rest.
        """

    def enumerate(self, parent: Any) -> list[Any]:
        """The deterministic neighbourhood, for running without a provider."""

    def ablate(self, payload: Any) -> dict[str, float] | None:
        """What each component of this candidate is worth. Optional."""

    def directions(self) -> Sequence[str]:
        """Named regions of the design space, for `draft` to rotate through.

        Optional. See `directions()` below for why it exists.
        """

    def keywords(self) -> Sequence[str]:
        """What to look for in the literature for this domain. Optional."""

    def improvement_floor(self) -> float:
        """The smallest margin worth calling an improvement. Optional.

        See `improvement_floor()` below for the run that paid for it.
        """

    def initial(self) -> Sequence[Any]:
        """Payloads to measure before the first round. Optional.

        The declared starting point, for a domain that has one. See
        `initial()` below for what its absence cost.
        """

    def holdout(self) -> str:
        """What this domain holds out and nothing on the search path opens.

        Optional. Empty means there is none. See `holdout()` below for the
        line it was being decided by.
        """


def directions(domain: SearchDomain) -> tuple[str, ...]:
    """The design directions this domain declares, or none.

    WHY A DOMAIN HAS TO NAME THESE. `draft` is the only operator that can
    reach a different *kind* of candidate - `improve` makes one change to
    something that works and `debug` changes only what broke - so the search
    can cross an architecture boundary in exactly one place. Told nothing but
    "each must be different in kind", a model answers with its prior: on the
    NGSIM slot DeepSeek wrote a GRU encoder-decoder in about ninety per cent
    of ~40 drafts, and both of the run's two score improvements came from the
    two drafts that were not one (Conv1D+attention, 3.2486; a Transformer
    encoder, 3.2753). Ten consecutive `improve` rounds moved the score by
    nothing at all. The diversity was doing all the work and it was arriving
    by accident.

    A direction is a sentence naming one region and what makes it different,
    not a specification: the model still writes the file. `draft` rotates
    through them so a region that lost one round is tried again from a
    different starting point rather than dropped, and the rotation is offset
    by the round so the first two are not the only two that are ever seen.

    Declaring none is not a failure - it is every domain whose candidate is a
    configuration, where the neighbourhood is already enumerable and the
    proposer has nowhere else to go.
    """
    return _declared(domain, "directions")


def keywords(domain: SearchDomain) -> tuple[str, ...]:
    """What this domain wants read from the literature, or none.

    WHY THE DOMAIN AND NOT THE CALLER. `TU search` asked for "car following",
    "trajectory prediction" and "lane change" whatever domain it was running,
    because when it was written both adapters were about NGSIM. A domain the
    terms do not describe - a signal controller, a demand model - then gets
    another board's reading list, and the failure is silent: the brief comes
    back empty and the prompt says "no literature available", which is what it
    also says when there is no store at all.

    See `TU.search.knowledge.literature_gap` for the other half of this: an
    empty brief has three causes and they were rendered as one sentence.
    """
    return _declared(domain, "keywords")


def improvement_floor(domain: SearchDomain) -> float:
    """The smallest margin this domain will call an improvement, or zero.

    WHY A COMPARISON NEEDS ONE AND THE ARCHIVE DOES NOT HAVE ONE. `Database`
    keeps the better of two candidates by a raw comparison, which is right: an
    archive is a record of what scored what. A *claim* is a different object,
    and on a learned board the seed variance is routinely larger than the
    margin being claimed.

    Measured, on the lane-change board's first complete run. The reference
    scored 0.21134 over three seeds - 0.21675, 0.20861, 0.20868, a standard
    deviation of 0.00468 - and the search's best was 0.21690. A margin of
    0.00556 against a floor of 0.00936, and the reference's own best seed was
    0.21675. The run reported "beats the reference" and what it had found was
    a re-roll.

    `SeedEnsemble.floor` has existed the whole time and says
    `max(0.01, 2 * std)`; nothing on the reporting path consulted it.

    Zero is the honest default for a domain that has no noise scale - a
    declarative search whose evaluation is deterministic - and it makes the
    comparison exactly the raw one it was before.
    """
    fn = getattr(domain, "improvement_floor", None)
    if not callable(fn):
        return 0.0
    try:
        value = float(fn())
    except Exception:                                           # noqa: BLE001
        return 0.0
    return value if value > 0.0 else 0.0


def initial(domain: SearchDomain) -> tuple[Any, ...]:
    """The payloads to measure before round 0, or none.

    WHAT ITS ABSENCE COST, AND IT WAS NOT SMALL. Both learned domains take a
    `--slot` reference file, put its source in the brief, and tell the model
    what to beat. Nothing ever measured it. `Database` starts empty, round 0
    has no parent and therefore drafts, and the archive's incumbent from then
    on is whichever model-written candidate happened to score best - so
    `improve` could never take the reference as a parent, and the run's
    reported "best" was not comparable with the file the run started from.

    Seen on the lane-change board's first round: four drafts, best -0.041,
    against a reference the same harness measures at +0.211. The search
    reported a best that loses to a constant while the file it was handed
    beats one, and nothing in the journal said so, because the reference was
    never a row in it.

    The comparison had been made by hand, outside the loop, on the trajectory
    board - which is exactly why this went unnoticed there for its whole life.

    Optional: a domain whose starting point is an empty configuration returns
    nothing and the loop behaves as it always did.
    """
    fn = getattr(domain, "initial", None)
    if not callable(fn):
        return ()
    try:
        found = fn()
    except Exception:                                           # noqa: BLE001
        return ()
    return tuple(found or ())


def holdout(domain: SearchDomain) -> str:
    """What this domain withholds from its own search, or "".

    WHY THIS IS A DECLARATION AND WAS A NAME PREFIX. The end-of-search report
    says one of two things, and they are opposites. Either there is a split
    the search never opened, in which case a reader has to be told it is still
    closed and who may open it; or there is none, the whole result is a paired
    difference inside a simulator, and the evidence ceiling is C3 whatever
    anybody searches.

    Which one was decided by `domain.name.startswith("ngsim")`, written when
    the only two domains were the trajectory board and a control law. It was
    wrong for the third: `lanechange-nn` declares I-80 as its test site,
    `load_test_site` sits unused beside `load_fit_site` in its board module,
    and every run of it printed the counterfactual paragraph - telling a
    reader the ceiling was C3 for a board whose whole design is a held-out
    road. The name of a domain is not evidence about its data.

    A domain that holds nothing out returns "" and the caller says so. That is
    the honest answer for `control`, and it is the default, so a domain that
    never thought about the question cannot accidentally claim a split.
    """
    fn = getattr(domain, "holdout", None)
    if not callable(fn):
        return ""
    try:
        return str(fn() or "").strip()
    except Exception:                                           # noqa: BLE001
        return ""


def evidence_note(domain: SearchDomain) -> str:
    """What kind of evidence this domain's numbers are, or "".

    THE REPORT HAD TWO BRANCHES AND THERE ARE THREE CASES. Either a domain
    withholds a split, and the reader is told it is still closed; or it does
    not, and the report says the whole result is a paired difference inside a
    simulator with a C3 ceiling. That second sentence is true of `control` and
    was written for it, and it is false of a declared task, whose numbers come
    from arrays somebody prepared and may well be a recording — printing "a
    statement about the simulator" over a measured road misdescribes the
    evidence in the direction that flatters it.

    Optional, and empty by default, so a domain that never thought about the
    question keeps the behaviour it had rather than having a claim made on its
    behalf. That is the same rule `holdout` follows and for the same reason.
    """
    fn = getattr(domain, "evidence_note", None)
    if not callable(fn):
        return ""
    try:
        return str(fn() or "").strip()
    except Exception:                                           # noqa: BLE001
        return ""


def _declared(domain: SearchDomain, hook: str) -> tuple[str, ...]:
    """A domain's optional list-of-strings hook, cleaned, or ()."""
    fn = getattr(domain, hook, None)
    if not callable(fn):
        return ()
    try:
        found = fn()
    except Exception:                                           # noqa: BLE001
        # An optional hook that raises must not end a search that was going to
        # run without it anyway.
        return ()
    if not found:
        return ()
    return tuple(str(d).strip() for d in found if str(d).strip())


def payload_text(domain: SearchDomain, payload: Any) -> str:
    """A payload rendered the way `parse` would read it back.

    Adapters that can round-trip declare `render`; the rest fall back to
    `str`, which is enough for the enumeration path where the payload never
    leaves the process.
    """
    render = getattr(domain, "render", None)
    if callable(render):
        return str(render(payload))
    return str(payload)


__all__ = ["Parsed", "SearchDomain", "directions", "evidence_note",
           "holdout", "improvement_floor", "initial", "keywords",
           "payload_text"]
