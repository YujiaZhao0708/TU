# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""A persistent hypothesis tree: the shape a search needs and a line does not.

WHY THIS EXISTS. Measured on 2026-07-26, `TU autorun` tests exactly one
hypothesis per question. `deepen` (prop_0030) can refine that hypothesis's
*design*, and `new_question` can replace the question outright, but neither
branches: there is never more than one live hypothesis, so there is nothing to
choose between, and a lesson paid for on one line of enquiry cannot reach
another. `science.evidence.reward()` was written as the signal a search would
consume, and until this module nothing called it.

This file is the data structure only. It holds no policy - which node to run
next is `TU.science.frontier` - and it performs no analysis. What it does
hold is the set of invariants that make a tree safe to search, each of which
exists because the alternative is a specific way of cheating:

**A rung is never written here.** `record_outcome` takes an assessment
produced by `science.evidence.assess` and reads `.rung` off it. A tree that
could set its own rung would be a tree that could promote itself, and the
whole point of the ladder is that the rung is a computed function of files on
disk.

**A refuted node is terminal.** `close` refuses to move a node out of
`refuted`, and `add` refuses to attach a `refine` child to one. Iron Rule 3
says a refutation may never be silently retried; a tree makes retrying easy
enough that "silently" would be the default rather than an accident. What is
permitted is a *sibling*, and a sibling of a refuted node must carry a
`delta` - a written statement of how this differs from the thing that died.
Retrying under a new name is then not forbidden by policy but impossible by
construction: it would require writing the delta that says there is none.

**A claim hash is unique across the tree.** Two nodes cannot carry the same
typed claim. This is the machine-checkable half of the rule above: statements
are prose and can be reworded, but `ClaimSpec.digest` is over the typed
target, relation, protocol and falsifier. If a reworded sibling would test the
identical claim, attaching its hash raises.

**Nothing is deleted.** A node that turns out to be a dead end is
`abandoned`, with a reason. An append-only archive whose search tree gets
pruned to look tidy is not an archive of what was searched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from .evidence import reward as _reward_of

#: How a node came to exist. The kind is not decoration: `frontier` gives
#: `literature` a standing bonus (a documented contradiction with the field is
#: the one gap that arrives with an argument for why the answer is not already
#: known), and `add` reads the kind to decide what a refuted parent may have.
NODE_KINDS = ("root", "refine", "sibling", "generalize", "literature",
              "residual")

#: `open` is the only selectable state. `running` exists so that a crash
#: between selection and outcome leaves a node that is visibly mid-flight
#: rather than silently back on the frontier.
STATUSES = ("open", "running", "supported", "refuted", "inconclusive",
            "abandoned")

#: Reached an outcome. Not the same as "may have children": an inconclusive
#: node is exactly the one most worth refining.
CLOSED = frozenset({"supported", "refuted", "inconclusive", "abandoned"})

#: Never reopened, never refined. Only ever a parent of a `sibling` carrying a
#: delta.
TERMINAL = frozenset({"refuted", "abandoned"})


@dataclass(frozen=True)
class Node:
    """One hypothesis in the search, and everything known about it."""

    id: str
    statement: str
    kind: str = "root"
    parent: str | None = None
    status: str = "open"
    #: Set once, when the iteration that runs this node types its claim.
    claim_hash: str = ""
    #: Written only from an `Assessment`. Empty until an outcome is recorded.
    rung: str = ""
    reward: float = 0.0
    #: How many times this node has been selected. A node is normally run
    #: once; a second visit means a refinement re-ran the same statement.
    visits: int = 0
    run_dirs: tuple[str, ...] = ()
    #: Mandatory on a sibling of a refuted node: how this differs from the
    #: statement that was killed.
    delta: str = ""
    note: str = ""
    created_iter: int = 0
    closed_iter: int = 0
    #: A prescription attached to this node before it runs: the keys the
    #: driver reads are `design` (a sweep), `hypothesis` (the payload a
    #: refinement re-runs unchanged), `from_points` and `reason`. A `refine`
    #: node carries a denser sweep computed by `science.design`; a
    #: `literature` node carries the decisive test a certificate specified.
    #: Carried, never trusted - the driver validates it against the live
    #: registry before it becomes a run.
    design: Mapping[str, Any] | None = None

    def is_open(self) -> bool:
        return self.status == "open"

    def as_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id, "statement": self.statement, "kind": self.kind,
            "parent": self.parent, "status": self.status,
            "claim_hash": self.claim_hash, "rung": self.rung,
            "reward": round(float(self.reward), 6), "visits": self.visits,
            "run_dirs": list(self.run_dirs), "delta": self.delta,
            "note": self.note, "created_iter": self.created_iter,
            "closed_iter": self.closed_iter,
        }
        if self.design is not None:
            out["design"] = dict(self.design)
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Node":
        return cls(
            id=str(payload["id"]), statement=str(payload.get("statement", "")),
            kind=str(payload.get("kind", "root")),
            parent=payload.get("parent") or None,
            status=str(payload.get("status", "open")),
            claim_hash=str(payload.get("claim_hash", "")),
            rung=str(payload.get("rung", "")),
            reward=float(payload.get("reward", 0.0)),
            visits=int(payload.get("visits", 0)),
            run_dirs=tuple(payload.get("run_dirs") or ()),
            delta=str(payload.get("delta", "")),
            note=str(payload.get("note", "")),
            created_iter=int(payload.get("created_iter", 0)),
            closed_iter=int(payload.get("closed_iter", 0)),
            design=payload.get("design"))


class TreeError(RuntimeError):
    """An operation the tree's invariants forbid."""


@dataclass
class Tree:
    """The search state for one question. Ordered, append-only, serialisable."""

    question: str = ""
    domain: str = ""
    session: str = ""
    nodes: dict[str, Node] = field(default_factory=dict)

    # ------------------------------------------------------------ building
    def _next_id(self) -> str:
        return f"n{len(self.nodes) + 1:04d}"

    def root(self, statement: str, *, iteration: int = 0, **kwargs) -> Node:
        """The question itself, as the node everything descends from."""
        if any(n.kind == "root" for n in self.nodes.values()):
            raise TreeError("this tree already has a root; a second one would "
                            "be a second search sharing one budget")
        return self._insert(Node(id=self._next_id(), statement=statement,
                                 kind="root", parent=None,
                                 created_iter=iteration, **kwargs))

    def add(self, parent: str, kind: str, statement: str, *,
            iteration: int = 0, delta: str = "", **kwargs) -> Node:
        """Attach a child, refusing the attachments the invariants forbid."""
        if kind not in NODE_KINDS or kind == "root":
            raise TreeError(f"bad node kind {kind!r}")
        if not statement.strip():
            raise TreeError("a node without a statement cannot be falsified, "
                            "so it cannot be a hypothesis")
        mother = self.get(parent)
        if mother.status in TERMINAL and kind != "sibling":
            raise TreeError(
                f"{parent} is {mother.status}; the only child a "
                f"{mother.status} node may have is a 'sibling' carrying a "
                f"delta - Iron Rule 3 forbids retrying a refutation, and a "
                f"'{kind}' child of a dead node is how that happens quietly")
        if mother.status == "refuted" and not delta.strip():
            raise TreeError(
                f"a sibling of refuted {parent} must record how it differs "
                f"from the statement that was killed; without a delta this is "
                f"a retry with a new id")
        return self._insert(Node(id=self._next_id(), statement=statement,
                                 kind=kind, parent=parent,
                                 created_iter=iteration, delta=delta.strip(),
                                 **kwargs))

    def _insert(self, node: Node) -> Node:
        self.nodes[node.id] = node
        return node

    # ------------------------------------------------------------ mutation
    def get(self, node_id: str) -> Node:
        try:
            return self.nodes[node_id]
        except KeyError:
            raise TreeError(f"no node {node_id!r} in this tree") from None

    def _replace(self, node_id: str, **changes) -> Node:
        node = replace(self.get(node_id), **changes)
        self.nodes[node_id] = node
        return node

    def start(self, node_id: str) -> Node:
        """Mark a node as being run. Refuses anything not on the frontier."""
        node = self.get(node_id)
        if not node.is_open():
            raise TreeError(f"{node_id} is {node.status}, not open; the "
                            f"frontier is the set of open nodes and running "
                            f"anything else re-tests a settled question")
        return self._replace(node_id, status="running", visits=node.visits + 1)

    def set_claim_hash(self, node_id: str, claim_hash: str) -> Node:
        """Bind a claim identity to a node, once, and only if it is new here.

        The one permitted collision is a `refine` child re-testing an
        *ancestor's* claim. A refinement is by definition the same claim
        measured at better resolution - `science.design.refined_values`
        computes a superset of the points already taken - so demanding a new
        identity for it would forbid the only kind of repetition that is
        scientifically required. Every other collision raises, including a
        refinement of something that is not on this node's own line.

        What is bound is `ClaimSpec.identity`, not `.digest`. The digest
        includes each protocol's `split_id`, which the driver stamps with the
        iteration number, so two iterations stating one claim have different
        digests and this rule would never once have fired on it.
        """
        if not claim_hash:
            return self.get(node_id)
        owner = self.by_claim_hash(claim_hash)
        if owner is not None and owner.id != node_id:
            node = self.get(node_id)
            lineage = {n.id for n in self.ancestors(node_id)}
            if not (node.kind == "refine" and owner.id in lineage):
                raise TreeError(
                    f"claim {claim_hash[:16]} is already node {owner.id} "
                    f"({owner.status}); two nodes carrying one claim identity "
                    f"means the tree is re-testing a settled claim under a "
                    f"new name")
        return self._replace(node_id, claim_hash=claim_hash)

    def set_statement(self, node_id: str, statement: str) -> Node:
        """Replace a node's brief with the hypothesis that was actually run.

        A node is created carrying a *brief* - "a neighbouring mechanism for
        a statement that did not settle: {parent}" - because the direction of
        the search has to be replayable from the tree without a model. The
        brief is an instruction, and `child_brief` wraps whatever the parent
        node carries, so leaving the brief in place made every generation
        wrap the previous generation's instruction. By depth eight a node's
        statement was four nested copies of "Propose a DIFFERENT observable"
        around the original question, and that text is what the hypothesis
        slot was handed as the thing to investigate. The search drifted
        sideways for eight iterations and never converged, which is exactly
        what asking a compounding instruction would produce.

        So once the slot has answered, the node carries the answer. The brief
        did its job at creation and the science is what the children should
        be neighbours of.
        """
        statement = (statement or "").strip()
        if not statement:
            return self.get(node_id)
        return self._replace(node_id, statement=statement)

    def record_outcome(self, node_id: str, status: str, *,
                       assessment: Any = None, run_dir: str = "",
                       iteration: int = 0, note: str = "") -> Node:
        """Close a node with an outcome.

        ``assessment`` is whatever ``science.evidence.assess`` returned. Its
        ``.rung`` is copied and its reward is computed by
        ``science.evidence.reward`` - this module deliberately owns no formula
        for either, so a tree cannot promote itself.
        """
        if status not in STATUSES or status in ("open", "running"):
            raise TreeError(f"{status!r} is not an outcome")
        node = self.get(node_id)
        if node.status in TERMINAL:
            raise TreeError(
                f"{node_id} is {node.status}, which is terminal; a refutation "
                f"that can be overwritten is a refutation that can be "
                f"retried (Iron Rule 3)")
        rung, value = node.rung, node.reward
        if assessment is not None:
            rung = str(getattr(assessment, "rung", "") or "")
            value = float(_reward_of(assessment))
        runs = node.run_dirs + ((run_dir,) if run_dir else ())
        return self._replace(node_id, status=status, rung=rung, reward=value,
                             run_dirs=runs, closed_iter=iteration,
                             note=note or node.note)

    def abandon(self, node_id: str, reason: str, *, iteration: int = 0) -> Node:
        """Take a node off the frontier without claiming a scientific outcome."""
        if not reason.strip():
            raise TreeError("abandoning a node without a reason loses the "
                            "only thing the abandonment was worth")
        return self.record_outcome(node_id, "abandoned", iteration=iteration,
                                   note=reason.strip())

    # ------------------------------------------------------------ views
    def frontier(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.is_open()]

    def closed(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.status in CLOSED]

    def children(self, node_id: str) -> list[Node]:
        return [n for n in self.nodes.values() if n.parent == node_id]

    def ancestors(self, node_id: str) -> list[Node]:
        """Root first, the node itself last."""
        chain: list[Node] = []
        seen: set[str] = set()
        cursor: str | None = node_id
        while cursor and cursor not in seen:
            seen.add(cursor)
            node = self.get(cursor)
            chain.append(node)
            cursor = node.parent
        chain.reverse()
        return chain

    def by_claim_hash(self, claim_hash: str) -> Node | None:
        for node in self.nodes.values():
            if node.claim_hash and node.claim_hash == claim_hash:
                return node
        return None

    def best(self) -> Node | None:
        """The closed node with the highest reward; ties break on tree order."""
        settled = [n for n in self.closed() if n.status == "supported"] \
            or self.closed()
        if not settled:
            return None
        return max(settled, key=lambda n: (n.reward, -_ordinal(n.id)))

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for node in self.nodes.values():
            counts[node.status] = counts.get(node.status, 0) + 1
        hashes = {n.claim_hash for n in self.nodes.values() if n.claim_hash}
        return {"nodes": len(self.nodes), "by_status": counts,
                "distinct_claims": len(hashes),
                "frontier": len(self.frontier()),
                "depth": max((len(self.ancestors(n.id))
                              for n in self.nodes.values()), default=0)}

    def render(self, *, width: int = 68) -> str:
        """The tree as text, for `TU tree show` and for a failing anchor."""
        lines: list[str] = []
        roots = [n for n in self.nodes.values() if n.parent is None]

        def walk(node: Node, depth: int) -> None:
            mark = {"open": "?", "running": ">", "supported": "+",
                    "refuted": "x", "inconclusive": "~", "abandoned": "-"}
            head = f"{'  ' * depth}{mark.get(node.status, '?')} {node.id}"
            tail = node.statement.strip().replace("\n", " ")
            room = max(10, width - len(head))
            if len(tail) > room:
                tail = tail[:room - 1] + "…"
            extra = f"  [{node.rung} r={node.reward:.2f}]" if node.rung else ""
            lines.append(f"{head} {tail}{extra}")
            for child in sorted(self.children(node.id),
                                key=lambda c: _ordinal(c.id)):
                walk(child, depth + 1)

        for root in sorted(roots, key=lambda n: _ordinal(n.id)):
            walk(root, 0)
        return "\n".join(lines)

    # ------------------------------------------------------------ storage
    def as_dict(self) -> dict[str, Any]:
        return {"question": self.question, "domain": self.domain,
                "session": self.session,
                "nodes": [n.as_dict() for n in self.nodes.values()]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Tree":
        tree = cls(question=str(payload.get("question", "")),
                   domain=str(payload.get("domain", "")),
                   session=str(payload.get("session", "")))
        for record in payload.get("nodes") or ():
            node = Node.from_dict(record)
            tree.nodes[node.id] = node
        return tree

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False),
                     encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Tree":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _ordinal(node_id: str) -> int:
    """Insertion order from an id, so rendering and ties are stable."""
    digits = "".join(c for c in node_id if c.isdigit())
    return int(digits) if digits else 0


def expansion_kinds(status: str, *, resolved: bool = True,
                    residual: bool = False) -> tuple[str, ...]:
    """Which children an outcome earns. The policy of *what to try next*.

    Separated from the driver so the mapping is testable without a model, a
    simulator or a budget - and so that changing it is a visible change to a
    named function rather than a rearranged `if` in a 250-line loop.
    """
    if status == "supported":
        # A sibling on success, and it is the entry that keeps this a search.
        #
        # A refutation earns a sibling. An inconclusive result earns a
        # sibling. Success earned only a widening of the regime the result
        # already held in - so after a hypothesis was supported, the loop
        # could ask the same question of a bigger box and nothing else, ever.
        #
        # That was survivable while most first iterations came back
        # inconclusive, because the veto gates made them so and the sibling
        # arrived by the back door. When those gates were demoted to advisory
        # the first iteration started coming back supported, the back door
        # closed, and distinct claims per question fell from 2 to 1 on the
        # offline transcript: the loop stopped asking a different question the
        # moment it stopped failing.
        #
        # A result that held is the best moment to open a neighbouring
        # mechanism, not the worst. `generalize` stays first because widening
        # a result that held is the cheaper move and reuses the design.
        kinds = ["generalize", "sibling"] if resolved else ["refine"]
    elif status == "refuted":
        kinds = ["sibling"]
    elif status == "inconclusive":
        # Both, and the order matters. A refinement is the cheaper move and is
        # tried first when the design can carry one, but it is not always
        # available - `science.design` returns no denser sweep once the
        # claimed feature is resolved. The first offline run of the wired loop
        # ended there: the root came back inconclusive on a resolved design,
        # earned only a refinement that did not exist, and the search stopped
        # at depth two with "the frontier is empty". An inconclusive result
        # with nothing left to resolve is exactly when a neighbouring
        # mechanism is worth opening.
        kinds = ["refine", "sibling"]
    else:
        kinds = []
    if residual and status == "supported":
        kinds.append("residual")
    return tuple(kinds)


#: What a child of each kind is *for*, as a brief the hypothesis slot answers.
#:
#: A node's statement is written when the node is created, which is before the
#: iteration that runs it has asked a model anything. For a `refine` child the
#: statement is simply the parent's - the point of refining is that the
#: question did not change. For the others the statement is a brief: a
#: deterministic instruction naming what must differ from the parent. The
#: model still writes the hypothesis, in the slot where it always did; what it
#: may not do is choose *which* direction the search takes, because that choice
#: has to be replayable from the tree alone.
BRIEFS: Mapping[str, str] = {
    "refine": "{statement}",
    "generalize": ("Widen the scope of a result that held: {statement}. "
                   "State it for a regime it was not fitted in."),
    "sibling": ("A neighbouring mechanism for a statement that did not "
                "settle: {statement}. Propose a DIFFERENT observable or a "
                "different mechanism - not the same claim reworded. If the "
                "parent was refuted, that refutation stands."),
    "residual": ("Explain the residual left by: {statement}. The systematic "
                 "part of what the fit did not capture is the target."),
    "literature": ("A published claim disagrees with this graph: {statement}"),
}


def child_brief(kind: str, parent_statement: str) -> str:
    """The statement a new child carries. Deterministic; no model involved."""
    template = BRIEFS.get(kind)
    if template is None:
        raise TreeError(f"no brief for node kind {kind!r}")
    return template.format(statement=parent_statement.strip())


def statements(nodes: Iterable[Node]) -> tuple[str, ...]:
    return tuple(n.statement for n in nodes)


def distinct_claims(tree: Tree) -> int:
    """The headline search number: how many different claims were tested."""
    return len({n.claim_hash for n in tree.nodes.values() if n.claim_hash})


__all__ = ["BRIEFS", "CLOSED", "NODE_KINDS", "STATUSES", "TERMINAL", "Node",
           "Tree", "TreeError", "child_brief", "distinct_claims",
           "expansion_kinds", "statements"]
