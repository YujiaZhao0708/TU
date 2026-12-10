# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""Three operators, and the memory each one is allowed to see.

WHY THREE AND NOT ONE. `board_propose` asks one question - "here is the whole
ledger, what next" - and that question conflates three jobs with different
prompts and different failure modes. AIDE separates them and the separation is
most of what its scores are made of:

* **draft** starts from nothing and is supposed to be diverse. Showing it the
  incumbent makes it produce a variation on the incumbent, which is the one
  thing a draft is not for.
* **debug** fixes a candidate that failed and is supposed to change *only* the
  thing that broke. It gets the failure verbatim and its own ancestor chain,
  and nothing else; it has a depth limit, because a branch that has been
  debugged four times is not one fix away from working.
* **improve** takes something that ran and makes it better by exactly one
  change. One, so the score difference is attributable.

SCOPED MEMORY, WHICH IS WHERE AIRA'S GAIN CAME FROM. Improve sees its
*siblings* - the other children of the same parent - because the useful
instruction is "these have been tried on this parent, do something else".
Debug sees its *ancestors*, because the failure mode it must not repeat is
oscillating between two broken versions. Neither sees the whole ledger: past a
few dozen entries that prompt is mostly noise, and the summariser compresses
each node to a line rather than sending its configuration verbatim.

ONE CHANGE, DECLARED. An improve proposal must name the single thing it
changed. This is checked, and a proposal that will not say is dropped rather
than measured, because an unattributable improvement teaches the search
nothing: the archive fills with candidates whose scores cannot be traced to a
decision, which is exactly the state `board_search` was in.

WITH NO PROVIDER THESE STILL SEARCH. Draft and improve fall back to the
domain's own deterministic neighbourhood - `enumerate_moves` on the NGSIM
board, a mutation table elsewhere - which is a real search over a declared
space and not a demonstration. The precedent is `board_propose`, and the
reason is the same: the capability must not depend on a key.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from TU.search.database import Candidate

#: How long a summarised node may be. Two hundred characters holds the score,
#: the one configuration difference that matters and a failure hint; it does
#: not hold a serialised move, and that is the point.
SUMMARY_CHARS = 200

#: How many times one branch may be debugged before the loop is told to draft
#: instead. Four consecutive fixes to the same lineage is not convergence.
MAX_DEBUG_DEPTH = 3

PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["proposals"],
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["payload", "rationale"],
                "properties": {
                    "payload": {"type": "string"},
                    "rationale": {"type": "string"},
                    # Only `improve` requires it, but the schema carries it
                    # everywhere: a per-operator schema would mean three
                    # schemas to keep in step with one parser.
                    "changed": {"type": "string"},
                },
            },
        },
    },
}


@dataclass(frozen=True)
class Proposal:
    """One thing a model or a fallback wants measured."""

    payload_text: str
    rationale: str = ""
    operator: str = ""
    changed: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"payload": self.payload_text, "rationale": self.rationale,
                "operator": self.operator, "changed": self.changed}


@dataclass
class Context:
    """Everything an operator is allowed to know.

    A dataclass rather than the spec's TypedDict, because the operators read
    it with attribute access in a dozen places and a typo on a TypedDict key
    is a silent empty string rather than an error.
    """

    parent: Candidate | None = None
    siblings: list[str] = field(default_factory=list)
    ancestors: list[str] = field(default_factory=list)
    inspirations: list[Candidate] = field(default_factory=list)
    domain_brief: str = ""
    literature: str = ""
    failures: list[str] = field(default_factory=list)
    ablation: dict[str, float] = field(default_factory=dict)
    #: How many times this lineage has already been debugged.
    debug_depth: int = 0
    #: True when a candidate for this domain is the complete source of a file
    #: rather than a configuration. Set by the loop from the domain, and it
    #: decides which of the two call shapes `_ask` uses: one segmented call
    #: per proposal, or one JSON call for all of them. The learned NGSIM slot
    #: is the case it was added for - its candidate is 5 to 11 kB of Python,
    #: and asking for four of those in one capped reply is what produced 21
    #: consecutive truncations.
    long_payload: bool = False
    #: The failing candidate's payload, verbatim, for `debug`.
    #:
    #: WITHOUT THIS THE DEBUG OPERATOR WAS NOT DEBUGGING. Its prompt showed
    #: `summarize_node(parent)` - two hundred characters - and the loop's
    #: debug branch does not even set `parent`, so what actually reached the
    #: model was the literal string "(none)" plus an error message. For a
    #: configuration domain that summary *is* the candidate and the operator
    #: worked. For a source domain the candidate is 5 to 11 kB of Python, and
    #: the operator was being told "change the thing that broke and nothing
    #: else" about code it had never seen. It could only write a fresh file
    #: from the brief, which is why `imports time` came back in rounds 2, 3,
    #: 4, 5 and 7 after round 1 had already fixed it: nothing was ever being
    #: repaired.
    seed_text: str = ""
    #: Named regions of the design space, from the domain. `draft` hands one
    #: to each call so the batch spreads over the space instead of over one
    #: model's prior; see `domain.directions` for what that prior cost.
    directions: tuple[str, ...] = ()
    #: Where in the rotation this round starts. Advanced by the loop, because
    #: a rotation that restarts at zero every round proposes the first `n`
    #: directions forever and the rest are decoration.
    direction_offset: int = 0


def direction_for(ctx: "Context", index: int) -> str:
    """The direction this call is to explore, or "" when none are declared."""
    if not ctx.directions:
        return ""
    return ctx.directions[(ctx.direction_offset + index) % len(ctx.directions)]


def summarize_node(c: Candidate, *, objective: str = "score",
                   limit: int = SUMMARY_CHARS) -> str:
    """One line for one candidate: what it scored and what it was.

    THE SUMMARISER IS THE WHOLE POINT OF THE SCOPED MEMORY. Sending twenty
    nodes verbatim is the prompt `board_propose` builds, and past a few dozen
    entries it is mostly serialised JSON the model has to re-read every round.
    Compressing each to a line is what makes "show it the siblings" cheap
    enough to do every round.
    """
    score = c.scores.get(objective)
    head = f"{score:.4f}" if isinstance(score, (int, float)) else "unscored"
    what = c.note or c.operator or ""
    body = f"{head}  {what}".strip()
    if len(body) < limit:
        extra = _payload_hint(c.payload, limit - len(body) - 3)
        if extra:
            body = f"{body}  [{extra}]"
    return body[:limit]


def _payload_hint(payload: Any, room: int) -> str:
    if room <= 0:
        return ""
    if isinstance(payload, str):
        text = " ".join(payload.split())
    else:
        try:
            text = json.dumps(payload, sort_keys=True, default=str)
        except (TypeError, ValueError):
            text = str(payload)
    return text[:room]


class Operator(Protocol):
    name: str

    def propose(self, ctx: Context, client: Any, n: int) -> list[Proposal]:
        ...


def _parse(payload: Any, operator: str) -> list[Proposal]:
    out: list[Proposal] = []
    for item in (payload or {}).get("proposals", []) or []:
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("payload") or "").strip()
        if not text:
            continue
        out.append(Proposal(payload_text=text,
                            rationale=str(item.get("rationale") or ""),
                            operator=operator,
                            changed=str(item.get("changed") or "").strip()))
    return out


#: What the last `_ask` did, for whoever writes the journal. A module-level
#: box rather than a return value because every operator's `propose` already
#: returns a bare list and threading a second value through three signatures
#: and their protocol would be a larger change than the thing being fixed.
#:
#: WHY THIS EXISTS AT ALL. `_ask` used to catch every exception and return an
#: empty list, and the loop's silent fallback to enumeration made that look
#: identical to "the model had no ideas". It was neither: 21 consecutive
#: `search_draft` calls were failing on a truncated reply, and the run journal
#: recorded rounds of enumeration as though a model had proposed them. "The
#: model proposed this architecture" and "the loop rewrote a constant" are two
#: different claims about the same number, and the archive could not tell them
#: apart.
LAST_ASK: dict[str, Any] = {"role": "", "ok": False, "error": "",
                            "proposals": 0, "calls": 0, "long": False}


def _record_ask(**fields: Any) -> None:
    LAST_ASK.update({"role": "", "ok": False, "error": "", "proposals": 0,
                     "calls": 0, "long": False})
    LAST_ASK.update(fields)


def _long_payload(ctx: "Context") -> bool:
    """Is this domain's candidate a source file rather than a configuration?

    Asked of the context rather than sniffed, because the difference decides
    which call is made and getting it wrong is expensive in both directions: a
    configuration asked for through the segmented path pays for a continuation
    prompt it never needs, and a source file asked for through the JSON path
    is the failure this whole mechanism was built for.
    """
    return bool(getattr(ctx, "long_payload", False))


def _ask(client: Any, role: str, prompt: str, operator: str, n: int,
         ctx: "Context | None" = None) -> list[Proposal]:
    """Ask for `n` proposals, and say afterwards what happened.

    ONE CALL PER PROPOSAL WHEN THE PAYLOAD IS SOURCE. Asking one reply to
    carry four complete files is all-or-nothing - one truncation loses all
    four - and it is not even cheaper, since the output tokens are the same
    either way. Four calls of one isolate the failure and are four genuinely
    independent samples rather than four things one sampling pass wrote in a
    row. For a configuration payload the old shape is kept: those fit in one
    reply many times over, and four calls would pay four prompts for nothing.
    """
    if client is None:
        # NAMES THE CAUSE IT ACTUALLY HAS. This used to read "no provider
        # configured", which is a sentence about `configs/llm.json` and sent
        # a reader to check an API key that was fine. `client` is None only
        # when the caller asked for no model - `TU search` without
        # `--propose`, which is every search a browser starts with the box
        # unticked - and the config is never consulted to get here.
        _record_ask(role=role,
                    error="started without --propose: no model was asked")
        return []
    if ctx is not None and _long_payload(ctx):
        return _ask_long(client, role, prompt, operator, n, ctx)
    try:
        payload = client.complete_json(role, prompt, PROPOSAL_SCHEMA)
    except Exception as exc:                                    # noqa: BLE001
        # A provider that times out at three in the morning is not a reason
        # to end an overnight search; the caller falls back to enumeration.
        # It IS a reason to say so, which is what `LAST_ASK` is for.
        _record_ask(role=role, error=f"{type(exc).__name__}: {exc}", calls=1)
        return []
    out = _parse(payload, operator)[:n]
    _record_ask(role=role, ok=bool(out), proposals=len(out), calls=1,
                error="" if out else "the reply carried no proposals")
    return out


def _escalate(prompt: str, operator: str, errors: list[str]) -> Proposal | None:
    """The third rung: an agent with a workspace, when writing straight
    through was not enough.

    OFF UNLESS ASKED FOR. A search that quietly escalated every truncated
    draft would multiply its own cost with nothing in the journal saying so,
    which is the same mistake as the silent fallback to enumeration. The
    switch is `TU_SEARCH_ESCALATE`; `TU.search.escalate` holds the argument
    for why the rung exists at all.
    """
    from TU.search import escalate as esc

    if not esc.enabled():
        return None
    result = esc.write_one(prompt, "the same contract stated above",
                           filename="candidate.py")
    errors.append(f"escalated to a workspace agent: {result.reason}")
    if not result.ok or not result.source.strip():
        return None
    return Proposal(payload_text=result.source, operator=operator,
                    rationale=f"written by {result.backend} in a workspace "
                              f"({result.path})")


def _ask_long(client: Any, role: str, prompt: str, operator: str, n: int,
              ctx: "Context | None" = None) -> list[Proposal]:
    """`n` separate segmented calls, each for one complete source file."""
    from TU.llm import deliverable as dv

    # `improve` drops any proposal that will not name its one change, so the
    # format has to offer somewhere to put it. Asked for only by the operator
    # that needs it: a draft has nothing to have changed *from*, and demanding
    # the field there would train the model to invent one.
    fmt = dv.instructions(files=["candidate.py"],
                          changed=(operator == "improve"),
                          note="what mechanism this captures - not that it "
                               "will score well")
    out: list[Proposal] = []
    errors: list[str] = []
    calls = 0

    def ask_for(index: int) -> str:
        # THE INDEX IN THE PROMPT IS THE DIFFERENCE BETWEEN FOUR INDEPENDENT
        # SAMPLES AND FOUR CACHE HITS. The prompt is otherwise identical
        # across the four calls — same brief, same format instructions — and
        # the cache key is a SHA-256 of the serialised messages, so four
        # calls with the same key return the first call's cached reply and
        # all four candidates are copies of one file.
        #
        # The variance instruction goes last, because a prefix match is where
        # the cache (and the vendor's prompt cache) gets its leverage: the
        # first 95% of every call is shared, and only the last sentence
        # differs. That is also why `temperature` is not used to diversify:
        # `temperature` is part of the cache key.
        #
        # AND WHY THE INDEX ALONE WAS NOT ENOUGH. It breaks the cache, so the
        # four replies are four samples rather than one reply copied four
        # times - but four independent samples from a model whose prior is a
        # GRU encoder-decoder are four GRU encoder-decoders. Naming the region
        # is what makes them different; the index only makes them distinct.
        heading = direction_for(ctx, index) if ctx is not None else ""
        if heading:
            vary = (f"\n\nThis is attempt {index + 1} of {n}, and it explores "
                    f"ONE named region of the design space:\n\n  {heading}\n\n"
                    f"Write the best candidate you can *within that region*. "
                    f"Do not fall back to a more familiar design because it "
                    f"would score better - the other attempts in this round "
                    f"cover the other regions, and a round in which every "
                    f"attempt converged on the same idea has measured one "
                    f"thing {n} times.")
        else:
            vary = (f"\n\nThis is attempt {index + 1} of {n}. Each must be a "
                    f"DIFFERENT architecture from the others — not a variation "
                    f"on one idea." if n > 1 else "")
        return f"{prompt}\n\nProduce ONE proposal, not {n}.\n\n{fmt}{vary}"

    def one(index: int) -> tuple[int, Proposal | None, str, int]:
        """(index, proposal-or-None, error, calls) for one attempt."""
        try:
            reply = client.complete_long(role, ask_for(index),
                                         is_complete=dv.is_whole)
            if reply.truncated:
                return index, None, f"#{index + 1} {reply.reason}", reply.calls
            parsed = dv.parse(reply.text, require_whole=True)
        except Exception as exc:                                # noqa: BLE001
            return index, None, f"#{index + 1} {type(exc).__name__}: {exc}", 1
        if not parsed.files:
            return (index, None,
                    f"#{index + 1} the deliverable declared no files",
                    reply.calls)
        return (index, Proposal(payload_text=parsed.files[0].body,
                                rationale=parsed.note, operator=operator,
                                changed=parsed.changed), "", reply.calls)

    # THE `n` ATTEMPTS RUN AT ONCE, AND THE ORDER OF THE RESULT IS THE ORDER
    # OF THE ASK. They are independent by construction - each is one complete
    # source file against its own named region, and none reads another's
    # reply - so running them one after another only added their latencies.
    # That latency was measured before this was written: `deepseek-v4-flash`
    # reasons for ~10-15k tokens before it writes a source file, about 100 s
    # a call at 170 tok/s, so a four-proposal round spent seven minutes at 0%
    # CPU on one ESTABLISHED socket, which from outside is what a hung
    # connection looks like and was diagnosed as one twice. Concurrent, the
    # round's proposal phase takes as long as its slowest call.
    #
    # WHY THIS IS SAFE WHERE `workers.panel()` IS NOT. That panel is
    # sequential because a shared *budget* spent concurrently blows through
    # its ceiling between the check and the call. Here the client's budget
    # meter, quota scheduler and HTTP connections are each behind their own
    # lock or thread-local, and the four calls together cost what one
    # sequential round already cost - the ceiling they could overshoot by is
    # one proposal, and the meter reports the overshoot rather than hiding it.
    # A single attempt (`n == 1`) never opens a pool.
    attempts = max(1, n)
    if attempts == 1:
        results = [one(0)]
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=attempts,
                                thread_name_prefix="TU-propose") as pool:
            results = list(pool.map(one, range(attempts)))
    for _index, proposal, error, made in results:
        calls += made
        if error:
            errors.append(error)
        if proposal is not None:
            out.append(proposal)
    # ESCALATE ONLY WHEN THE WHOLE ROUND CAME BACK EMPTY. One proposal out of
    # four is a working search; paying for a workspace agent to top it up
    # would spend the escalation on a round that did not need it.
    if not out and errors:
        rescued = _escalate(prompt, operator, errors)
        if rescued is not None:
            out.append(rescued)
            calls += 1

    _record_ask(role=role, ok=bool(out), proposals=len(out), calls=calls,
                long=True, error="; ".join(errors))
    return out


def _candidate_block(ctx: "Context") -> str:
    """The candidate an operator is being asked to change, as it really is.

    SHARED BY `debug` AND `improve` BECAUSE BOTH HAD THE SAME HOLE. Each said
    "the candidate below" and put `summarize_node` there - two hundred
    characters, which on a source payload is `_payload_hint` returning the
    file's import block. Both were then asked for a minimal attributable
    change to something they could not read, and both could only rewrite.

    The summary stays as the fallback: a domain whose payload does not
    round-trip through text has nothing else to offer, and a summary is
    better than an empty section.
    """
    if ctx.seed_text.strip():
        return "```\n" + ctx.seed_text.rstrip() + "\n```"
    if ctx.parent is not None:
        return "  " + summarize_node(ctx.parent)
    return "  (not recorded - work from the failure and the brief alone)"


def _block(title: str, lines: Sequence[str], empty: str) -> str:
    body = "\n".join(f"  {line}" for line in lines) if lines else f"  {empty}"
    return f"## {title}\n\n{body}\n"


class DraftOp:
    """From nothing, deliberately. The incumbent is not shown."""

    name = "draft"

    def __init__(self, *, enumerate_fn: Callable[[Any], list[Any]] | None = None,
                 render_fn: Callable[[Any], str] | None = None,
                 rng: Any = None,
                 role: str = "search_draft") -> None:
        self._enumerate = enumerate_fn
        self._render = render_fn or _as_text
        self._rng = rng
        self.role = role

    def prompt(self, ctx: Context, n: int) -> str:
        # THE SOURCE PATH NEVER READS THIS BLOCK - `_ask_long` gives each of
        # its `n` calls one direction, because one call writes one file. The
        # JSON path writes all `n` in a single reply, so the assignment has to
        # be in the prompt, and it is numbered to match the proposals asked
        # for: "proposal 1 explores X" is checkable by reading the reply, and
        # "be diverse" is not.
        assigned = [f"proposal {i + 1}: {direction_for(ctx, i)}"
                    for i in range(max(1, n))] if ctx.directions else []
        return f"""\
You are proposing {n} starting points for a search. They will be measured
against each other, so they must be *different in kind* rather than variations
on one idea.

{ctx.domain_brief}

{_block("One named region of the design space each - stay inside the one you "
        "were given, even if another looks more likely to score", assigned,
        "no regions declared; choose different kinds yourself")}
{_block("Ideas already in the archive, for contrast - do not repeat these",
        [summarize_node(c) for c in ctx.inspirations], "none yet")}
{_block("Published mechanisms, quoted and unverified here",
        [ctx.literature] if ctx.literature else [], "no literature available")}
Return {n} proposals. In each rationale, say what mechanism you think it
captures - not that it will score well.
"""

    def propose(self, ctx: Context, client: Any, n: int) -> list[Proposal]:
        out = _ask(client, self.role, self.prompt(ctx, n), self.name, n,
                   ctx)
        if out:
            return out
        return self._fallback(ctx, n)

    def _fallback(self, ctx: Context, n: int) -> list[Proposal]:
        if self._enumerate is None:
            return []
        seed = ctx.parent.payload if ctx.parent is not None else None
        return _sample(self._enumerate(seed), n, self._rng, self._render,
                       self.name)


class DebugOp:
    """Fix what broke, change nothing else, and stop after a few tries."""

    name = "debug"

    def __init__(self, *, role: str = "search_debug",
                 max_depth: int = MAX_DEBUG_DEPTH) -> None:
        self.role = role
        self.max_depth = int(max_depth)

    def exhausted(self, ctx: Context) -> bool:
        return ctx.debug_depth >= self.max_depth

    def prompt(self, ctx: Context, n: int) -> str:
        # THE FAILING CANDIDATE ITSELF, WHEN THERE IS ONE. The summary is a
        # fallback for a domain whose payload does not round-trip; asking for
        # a repair against a two-hundred-character description of the thing is
        # asking for a rewrite, and a rewrite is what came back.
        what = _candidate_block(ctx)
        return f"""\
A candidate failed. Repair it. Do not redesign it: change the thing that
broke and nothing else, because a rewrite makes the failure unattributable
and this branch has already been repaired {ctx.debug_depth} time(s).

Return the COMPLETE repaired candidate, not a diff and not the changed lines
alone. Every line you do not need to touch must come back unchanged.

{ctx.domain_brief}

## The candidate that failed, verbatim

{what}

{_block("What it failed with, verbatim", ctx.failures, "no message recorded")}
{_block("Earlier versions of this same lineage - do not go back to one",
        ctx.ancestors, "this is the first attempt")}
Return {n} repaired versions.
"""

    def propose(self, ctx: Context, client: Any, n: int) -> list[Proposal]:
        if self.exhausted(ctx):
            return []
        return _ask(client, self.role, self.prompt(ctx, n), self.name, n,
                    ctx)


class ImproveOp:
    """One atomic change to something that already ran."""

    name = "improve"

    def __init__(self, *, enumerate_fn: Callable[[Any], list[Any]] | None = None,
                 render_fn: Callable[[Any], str] | None = None,
                 rng: Any = None,
                 role: str = "search_improve") -> None:
        self._enumerate = enumerate_fn
        self._render = render_fn or _as_text
        self._rng = rng
        self.role = role

    def prompt(self, ctx: Context, n: int) -> str:
        # THE SAME OMISSION AS `DebugOp`, AND WORSE HERE. This operator's
        # first line is "improve the candidate below", and below it put
        # `summarize_node` - which for a source payload is `_payload_hint`
        # returning the first two hundred characters of the file, i.e. the
        # imports. Asking for exactly one attributable change to a file whose
        # first three lines are all the model can see is asking for a rewrite
        # with a `changed` field attached.
        parent = _candidate_block(ctx)
        ablation = [f"{k}: removing it costs {v:+.4f}"
                    for k, v in sorted(ctx.ablation.items(),
                                       key=lambda kv: -abs(kv[1]))]
        return f"""\
Improve the candidate below by making **exactly one** change. Name that change
in the `changed` field. A proposal that changes several things at once is
discarded without being measured, because the score difference it produces
cannot be attributed to any of them.

Return the COMPLETE improved candidate, not a diff and not the changed lines
alone. Every line you do not need to touch must come back unchanged.

{ctx.domain_brief}

## The candidate to improve, verbatim

{parent}

{_block("Its siblings - already tried on this same parent, so do something else",
        ctx.siblings, "no siblings yet")}
{_block("Which of its components the score actually depends on",
        ablation, "no ablation was run")}
{_block("Elsewhere in the archive, for ideas",
        [summarize_node(c) for c in ctx.inspirations], "nothing else yet")}
{_block("Published mechanisms, quoted and unverified here",
        [ctx.literature] if ctx.literature else [], "no literature available")}
Return {n} proposals, each one change.
"""

    def propose(self, ctx: Context, client: Any, n: int) -> list[Proposal]:
        out = [p for p in _ask(client, self.role, self.prompt(ctx, n),
                               self.name, n, ctx) if p.changed]
        if out:
            return out
        return self._fallback(ctx, n)

    def _fallback(self, ctx: Context, n: int) -> list[Proposal]:
        if self._enumerate is None or ctx.parent is None:
            return []
        return _sample(self._enumerate(ctx.parent.payload), n, self._rng,
                       self._render, self.name)


def _sample(candidates: list[Any], n: int, rng: Any,
            render: Callable[[Any], str], operator: str) -> list[Proposal]:
    """`n` of the enumerated neighbourhood, drawn rather than sliced.

    WHY THIS IS NOT `[:n]`, WHICH IS WHAT IT WAS. The fallback is what runs
    when there is no provider, and a fixed prefix makes the whole search
    deterministic: the seed then chooses which operator runs and which island
    is sampled, but every round proposes the same first four neighbours of the
    same incumbent. Measured on the real NGSIM board, three seeds of
    `TU search ngsim --compare` agreed to sixteen significant figures on the
    objective and agreed exactly on evaluations, acceptances, archive size and
    cell occupancy - three runs of one experiment, at three times the cost,
    buying no variance estimate for the comparison they exist to make.

    Drawing instead also *widens* the provider-less search rather than only
    varying it: a neighbourhood larger than the batch was previously explored
    only at its head, and its tail was unreachable however many rounds ran.

    With no rng the old behaviour is kept exactly, because a caller that did
    not ask for randomness must not silently acquire it.
    """
    if not candidates:
        return []
    picked = list(candidates)
    if rng is not None and len(picked) > int(n):
        index = rng.choice(len(picked), size=int(n), replace=False)
        picked = [picked[int(i)] for i in sorted(index)]
    return [Proposal(payload_text=render(p), rationale="enumerated",
                     operator=operator, changed="enumerated neighbour")
            for p in picked][:int(n)]


def _as_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    try:
        return json.dumps(payload, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(payload)


def drop_unattributable(proposals: Sequence[Proposal]) -> tuple[list[Proposal],
                                                               list[str]]:
    """Keep improve proposals that named their one change; report the rest.

    Applied by the loop rather than inside `ImproveOp`, so a domain that wants
    the refused ones for its journal can see them. The complaint text goes
    into the next round's failure block: a proposer that is never told why a
    proposal was dropped will keep producing them.
    """
    kept: list[Proposal] = []
    dropped: list[str] = []
    for p in proposals:
        if p.operator == ImproveOp.name and not p.changed:
            dropped.append(f"{p.rationale[:60] or 'unnamed'}: an improve "
                           f"proposal that does not say what it changed")
            continue
        kept.append(p)
    return kept, dropped


__all__ = ["Context", "DebugOp", "DraftOp", "ImproveOp", "MAX_DEBUG_DEPTH",
           "Operator", "PROPOSAL_SCHEMA", "Proposal", "SUMMARY_CHARS",
           "direction_for", "drop_unattributable", "summarize_node"]
