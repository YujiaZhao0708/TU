# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""Which model to ask, decided by which one has been paying.

TWO TIERS, BECAUSE THE TWO JOBS ARE NOT THE SAME JOB. AlphaEvolve splits its
calls between a fast model doing high-throughput mutation and a strong one
doing a few strategic proposals, and the split is worth making because most
proposals in an evolutionary search are cheap variations that a small model
produces as well as a large one. The strong tier earns its cost on drafts and
on the improve steps that follow an ablation, where the question is which
component to attack rather than what value to try next.

UCB1 RATHER THAN A FIXED RATIO. A fixed 80/20 split is a guess about a
particular domain at a particular point in its search, and it is wrong at both
ends: early on, when nothing works, the strong tier is worth more than 20%;
late, when the search is polishing constants, it is worth less. The bandit
reads the answer off the last W proposals - what fraction of each tier's
proposals the archive actually kept - and reallocates. ShinkaEvolve reports
this as one of its named components.

TIES BREAK BY NAME. Deterministic, following `portfolio.choose`, because a
search that took a different path on a coin flip would not be reproducible
from its seed and every anchor in this package depends on that.

BUDGET IS SOMEONE ELSE'S JOB. `TU/llm/budget.py` is a protected file and this
module only ever calls it. A router that could raise its own ceiling is a
router that will.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

#: How many recent proposals per tier the reward is read from. Twenty is about
#: five rounds at the batch sizes here: long enough to be a rate, short enough
#: that the bandit follows a search whose character changes.
WINDOW = 20


@dataclass
class Tier:
    """One arm of the bandit: a name, a role, and its recent record."""

    name: str
    #: The `role` string passed to `LLMClient.complete`, which is how
    #: `TU/llm/` resolves which provider and model actually answers. The
    #: router never names a model itself; a single-provider installation maps
    #: both tiers onto the same one and the structure is unchanged.
    role: str
    outcomes: list[bool] = field(default_factory=list)

    def record(self, kept: bool) -> None:
        self.outcomes.append(bool(kept))
        del self.outcomes[:-WINDOW]

    @property
    def plays(self) -> int:
        return len(self.outcomes)

    @property
    def reward(self) -> float:
        return (sum(1 for k in self.outcomes if k) / self.plays
                if self.plays else 0.0)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "role": self.role, "plays": self.plays,
                "reward": round(self.reward, 4)}


class Router:
    """UCB1 over the tiers, with an unplayed tier always tried first."""

    def __init__(self, tiers: Sequence[Tier] | None = None, *,
                 exploration: float = 1.4) -> None:
        self.tiers = list(tiers) if tiers else [
            Tier("cheap", "search_cheap"), Tier("strong", "search_strong")]
        self.exploration = float(exploration)
        self._total = 0

    def choose(self) -> Tier:
        # An arm nobody has played has no reward estimate, and UCB1's usual
        # infinite bonus for it is here written out as a separate branch so
        # the tie-break by name is visible rather than an artefact of how
        # infinities compare.
        unplayed = [t for t in self.tiers if t.plays == 0]
        if unplayed:
            return min(unplayed, key=lambda t: t.name)
        total = max(self._total, 1)

        def score(t: Tier) -> tuple[float, str]:
            bonus = self.exploration * math.sqrt(math.log(total) / t.plays)
            return (-(t.reward + bonus), t.name)

        return min(self.tiers, key=score)

    def record(self, tier: Tier | str, kept: bool) -> None:
        name = tier.name if isinstance(tier, Tier) else str(tier)
        for t in self.tiers:
            if t.name == name:
                t.record(kept)
                self._total += 1
                return
        raise KeyError(f"no tier named {name!r}")

    def as_dict(self) -> dict[str, Any]:
        return {"exploration": self.exploration, "plays": self._total,
                "tiers": [t.as_dict() for t in self.tiers]}


def spend_so_far(client: Any) -> float:
    """What the search has cost, read from the client rather than counted here.

    Returns 0.0 when the client does not report one. A search that tracked its
    own spend would be a second ledger disagreeing with `TU cost`.
    """
    for attr in ("spent_usd", "total_cost_usd", "spend"):
        value = getattr(client, attr, None)
        if callable(value):
            try:
                value = value()
            except Exception:                                   # noqa: BLE001
                continue
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


__all__ = ["Router", "Tier", "WINDOW", "spend_so_far"]
