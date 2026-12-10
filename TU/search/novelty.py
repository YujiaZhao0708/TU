# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""Refusing to pay for an idea that has already been tried.

WHY THIS EARNS ITS PLACE. ShinkaEvolve's headline is not a better search
strategy, it is a budget: results that took other systems thousands of
evaluations, reached in about 150. The mechanism is that a mutation which is a
trivial re-parameterisation of something already measured is thrown away
*before* it is evaluated. On the NGSIM board one evaluation is a fit over six
million samples; on the nn slot it is half an hour. Refusing one of those for
the cost of a string comparison is the highest-leverage check in the package.

THREE CHECKS, CHEAPEST FIRST.

1. **Same key.** The domain's own identity. Free.
2. **Same behavioural signature.** The candidate's outputs at the domain's
   fixed probe points. Two expressions that agree at a hundred probe points
   are the same function whatever their source says, and the shorter one is
   kept - FunSearch's parsimony pressure. This costs a probe, not a fit.
3. **The model's own judgement**, only when a provider is configured: given
   the proposal's rationale and summaries of what has already been tried, is
   this a trivial variant? Costs one cheap call against an evaluation.

EVERY REFUSAL IS RECORDED, INCLUDING THE ONES NOBODY WILL LOOK AT. The
refusals are what the next round's proposer is shown. A model that is never
told which of its ideas were dropped as repeats will keep producing them, and
the ledger of refusals is the only channel through which "stop proposing
another penalty value" is learnable rather than something a person re-explains.

NO EMBEDDINGS. There is no embedding infrastructure in this repository and
introducing one to detect near-duplicates would be a dependency, a cache and a
model version to pin, in exchange for what a behavioural signature already
decides exactly rather than approximately.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from TU.search.database import Candidate, Database
from TU.search.operators import Proposal, summarize_node

#: How many already-tried summaries the discriminator is shown. Twenty is
#: enough to recognise a repeat and short enough that the check stays cheap
#: relative to what it is protecting.
RECENT = 20

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["trivial", "reason"],
    "properties": {"trivial": {"type": "boolean"},
                   "reason": {"type": "string"}},
}


@dataclass(frozen=True)
class Rejection:
    """One refused proposal, and which check refused it."""

    check: str
    reason: str
    rationale: str = ""
    payload_text: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"check": self.check, "reason": self.reason,
                "rationale": self.rationale,
                "payload": self.payload_text[:400]}


@dataclass
class NoveltyLedger:
    """Everything refused, in order, so the next prompt can carry it."""

    entries: list[Rejection] = field(default_factory=list)

    def record(self, r: Rejection) -> None:
        self.entries.append(r)

    def recent(self, limit: int = 8) -> list[str]:
        return [f"{r.reason}" for r in self.entries[-limit:]]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.entries:
            out[r.check] = out.get(r.check, 0) + 1
        return out

    def as_dict(self) -> dict[str, Any]:
        return {"counts": self.counts(),
                "entries": [r.as_dict() for r in self.entries]}

    def write(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2),
                          encoding="utf-8")


def already_known(db: Database, key: str, signature: Sequence[Any] = (),
                  size: int = 0) -> Rejection | None:
    """The two free checks, run against the archive as it stands.

    Returns the refusal or `None`. Kept separate from `screen` so a domain
    that computes a signature during its own cheap stage can reuse it without
    holding a proposal object.
    """
    if db.knows(key):
        return Rejection("key", f"already measured as {key[:60]}")
    if signature:
        incumbent = db.holder_of(signature)
        if incumbent is not None:
            incumbent_size = incumbent.size or len(str(incumbent.payload))
            offered = size or 0
            if offered and incumbent_size <= offered:
                return Rejection(
                    "signature",
                    f"behaves exactly like {incumbent.key[:40]} and is not "
                    f"shorter ({offered} against {incumbent_size})")
            if not offered:
                return Rejection(
                    "signature",
                    f"behaves exactly like {incumbent.key[:40]}")
    return None


def judged_trivial(client: Any, proposal: Proposal, tried: Sequence[str], *,
                   role: str = "search_novelty") -> Rejection | None:
    """Ask a cheap model whether this is a re-run of something above.

    Returns `None` when there is no provider, when the call fails, or when the
    model says it is new. A discriminator that refused on error would turn a
    provider outage into a search that proposes nothing.
    """
    if client is None or not tried:
        return None
    listing = "\n".join(f"  - {t}" for t in tried[:RECENT])
    prompt = f"""\
Here is a proposal for a search, and a list of things the search has already
measured.

## The proposal

  rationale: {proposal.rationale}
  changed:   {proposal.changed or '(not stated)'}
  payload:   {proposal.payload_text[:600]}

## Already measured

{listing}

Is this proposal a trivial variant of something already measured - the same
idea with a different constant, a renamed component, or a reordering that
cannot change what it computes? Answer `trivial: true` only if measuring it
would tell the search nothing it already knows.
"""
    try:
        payload = client.complete_json(role, prompt, VERDICT_SCHEMA)
    except Exception:                                           # noqa: BLE001
        return None
    if not isinstance(payload, Mapping) or not payload.get("trivial"):
        return None
    return Rejection("judged", str(payload.get("reason") or
                                   "judged a trivial variant"),
                     rationale=proposal.rationale,
                     payload_text=proposal.payload_text)


def screen(db: Database, proposals: Sequence[Proposal], *,
           ledger: NoveltyLedger | None = None, client: Any = None,
           key_of=None, objective: str = "score") -> list[Proposal]:
    """Filter a batch, recording every refusal.

    `key_of` maps a proposal to the domain's identity when the domain can
    compute one without evaluating - it is optional because several domains
    cannot: a slot's key is the hash of source that has not been parsed yet.
    When it is absent only the model's judgement can refuse, which is the
    correct degradation rather than a silent pass.

    Debug proposals are screened on the key but not on the judgement; see the
    comment at that branch for the round it cost.
    """
    ledger = ledger if ledger is not None else NoveltyLedger()
    tried = [summarize_node(c, objective=objective) for c in db.elites()]
    kept: list[Proposal] = []
    for proposal in proposals:
        refusal = None
        if key_of is not None:
            try:
                key = key_of(proposal)
            except Exception as exc:                            # noqa: BLE001
                # A proposal whose key cannot be computed has not been
                # refused for repetition - it is malformed, and the cascade's
                # first rung is where that gets said.
                key = ""
                refusal = None
                del exc
            if key:
                refusal = already_known(db, key)
        if refusal is None and proposal.operator != "debug":
            # A DEBUG FIX IS SUPPOSED TO LOOK TRIVIAL, AND ASKING OTHERWISE
            # THREW ONE AWAY. `judged_trivial` asks "is this a small variant of
            # something already measured". For a debug proposal the premise is
            # false in the only way that matters: its parent was never
            # measured, because it failed verification. The repair is the first
            # measurable version of an unmeasured thing, and minimality is the
            # operator's whole contract - it must change only what broke.
            #
            # Measured: a candidate died on `ReduceLROnPlateau.__init__() got
            # an unexpected keyword argument 'verbose'`; debug removed the
            # argument, which is the correct and complete fix; the screen
            # refused it as "a cosmetic change that does not affect
            # computation", and the round produced nothing. Judged on that
            # standard a debug fix can only survive by doing something beyond
            # its remit.
            #
            # `already_known` above still applies, and it is the check that
            # actually protects the budget here: a repair that reproduces
            # source already in the archive is refused on the key, without a
            # provider call and without an opinion.
            refusal = judged_trivial(client, proposal, tried)
        if refusal is None:
            kept.append(proposal)
            continue
        ledger.record(Rejection(refusal.check, refusal.reason,
                                rationale=proposal.rationale,
                                payload_text=proposal.payload_text))
    return kept


__all__ = ["NoveltyLedger", "RECENT", "Rejection", "VERDICT_SCHEMA",
           "already_known", "judged_trivial", "screen"]
