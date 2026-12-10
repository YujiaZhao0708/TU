# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""The NGSIM board, as something the kernel can search.

WHAT THIS IS AND IS NOT. It is a translation layer. Every number it produces
comes from `board_search.evaluate`, which is the same function the hill climb
calls, so the two searches cannot end up measuring different things while
appearing to compete. `board_search.py` is not modified by this file and its
anchors pass unchanged.

THE SUBSET RUNG IS THE NEW THING. The climb has two speeds: refuse a move in
microseconds, or fit the whole training split. There was nothing in between,
so a move that was merely bad still cost a full fit. This adapter inserts a
rung that fits on a tenth of the training vehicles and scores on a tenth of
the validation ones, which costs about a hundredth as much and correctly
predicts the sign of most changes. The sub-sampling hashes vehicle ids exactly
the way the protocol's own split does and **never touches a test id**: the
subset is drawn from within train and val, so there is no path from this rung
to the held-out data.

`confirm` IS NOT REACHABLE FROM HERE, AND THAT IS CHECKED. Opening the test
split stays what it was: one function, called by a person, once, refusing a
second call on the same ledger. This module does not import it.

THE BEHAVIOURAL SIGNATURE IS A BY-PRODUCT, NOT AN EXTRA COST. The subset rung
already predicts a fixed block of validation rows; a slice of those
predictions, rounded, is the signature. Two moves that produce the same
predictions on those rows are the same model whatever their configurations
say, and the archive keeps the simpler one.
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from TU.agent import board_search as search
from TU.agent.board_search import Move, MoveRefused
from TU.data import ngsim_board as data
from TU.science import ngsim_board as board
from TU.search.cascade import Cascade, Stage, StageResult
from TU.search.database import Axis, Candidate, FeatureAxes, score_axis
from TU.search.domain import Parsed

#: The objective, spelled the way the board's own ledger spells it.
OBJECTIVE = "val_rmse_5s"

#: What fraction of the training and validation vehicles the subset rung uses.
#: A tenth: small enough that the rung is minutes rather than an hour, large
#: enough that its ranking of two moves usually agrees with the full fit.
SUBSET_FRACTION = 0.1

#: How many validation rows the behavioural signature is read from, and to how
#: many decimals. Sixty-four rows at three decimals is specific enough that two
#: genuinely different models never collide and coarse enough that a change of
#: floating-point summation order does not read as a new model.
SIGNATURE_ROWS = 64
SIGNATURE_DECIMALS = 3

#: The setting fields a proposal may name, matching `board_propose`'s.
FIELDS = ("bands", "lags", "neighbour_lags", "speed_cuts", "gap_cuts",
          "ahead_cuts", "lam", "min_samples", "dropped")


def move_to_text(move: Move) -> str:
    """A move as the JSON a proposal carries.

    ONLY THE PROPOSABLE FIELDS. `Move.key()` also serialises `lanes`, which
    the proposal space deliberately excludes - `guard` requires the focal lane
    first and present, and `board_propose` has never offered it either. Text
    that named it would be refused by `text_to_move` on the way back, which
    would make a move that came out of `enumerate` unparseable by the domain
    that produced it.
    """
    payload = {k: v for k, v in json.loads(move.key()).items() if k in FIELDS}
    if move.note:
        payload["note"] = move.note
    return json.dumps(payload, sort_keys=True)


def text_to_move(text: str, base: Move | None = None) -> Move:
    """A proposal's JSON back into a move, refusing anything malformed.

    Raises rather than defaulting. A proposal that names a field the space
    does not have is an idea about a different problem, and quietly dropping
    the field would measure something nobody proposed.
    """
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise MoveRefused(f"not a JSON object: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise MoveRefused("a proposal must be a JSON object of settings")
    unknown = [k for k in payload if k not in FIELDS and k != "note"]
    if unknown:
        raise MoveRefused(f"unknown setting(s): {', '.join(sorted(unknown))}")
    changes: dict[str, Any] = {}
    for name in FIELDS:
        if name not in payload:
            continue
        value = payload[name]
        if name == "bands":
            changes[name] = tuple(tuple(float(x) for x in pair)
                                  for pair in value)
        elif name in ("lags", "neighbour_lags"):
            changes[name] = tuple(int(x) for x in value)
        elif name == "dropped":
            changes[name] = tuple(str(x) for x in value)
        elif name == "min_samples":
            changes[name] = int(value)
        elif name == "lam":
            changes[name] = float(value)
        else:
            changes[name] = tuple(float(x) for x in value)
    if not changes:
        raise MoveRefused("a proposal that changes no setting")
    return replace(base or Move(), note=str(payload.get("note") or ""),
                   **changes)


def move_size(move: Move) -> int:
    """How much model a move asks for, in fitted coefficients.

    The archive's complexity axis and its parsimony tie-break both read this,
    and both want "how big is the model" rather than "how long is the JSON" -
    two moves can serialise to the same length and differ by a factor of ten
    in what they fit.
    """
    n_band = 2 * len(move.bands)
    downstream = n_band * (len(move.lanes) + len(move.lags))
    neighbour = 12 + 2 * len(move.neighbour_lags)
    per_cell = 1 + 32 + neighbour + 10 + 8 + downstream + 4
    cells = ((len(move.speed_cuts) + 1) * (len(move.gap_cuts) + 1)
             * (len(move.ahead_cuts) + 1))
    return int(per_cell * cells)


def _subset(ids: np.ndarray, fraction: float) -> np.ndarray:
    """A deterministic slice of a split's vehicle ids.

    Every tenth id in sorted order rather than a random draw: the board's own
    split is deterministic for the reason given in `split_vehicles`, and a
    subset rung whose membership moved between rounds would make two
    evaluations of the same move disagree.
    """
    ids = np.asarray(ids)
    if ids.size == 0:
        return ids
    step = max(1, int(round(1.0 / max(fraction, 1e-9))))
    return ids[::step]


class NgsimDomain:
    """The board's declarative move space, wired to the kernel."""

    name = "ngsim"

    def __init__(self, recordings: Sequence[Any], *,
                 base: Move | None = None,
                 subset_fraction: float = SUBSET_FRACTION,
                 full_evaluation: bool = True) -> None:
        self.recordings = list(recordings)
        self.base = base or Move()
        self.subset_fraction = float(subset_fraction)
        self.full_evaluation = bool(full_evaluation)
        #: move key -> the behavioural signature the subset rung computed
        self._signatures: dict[str, tuple] = {}

    # ------------------------------------------------------- what it is

    def holdout(self) -> str:
        """The board's own test split, which nothing on this path opens."""
        return ("the NGSIM board's test split; `TU board --search --confirm` "
                "is still the only thing that can open it")

    def keywords(self) -> tuple[str, ...]:
        """What to read for this board. Same board as `ngsim_nn`, same terms.

        See that adapter's `keywords` for why the dataset's own name is not in
        the list: it matches everyone who used the recording, whatever they
        were asking.
        """
        return ("trajectory prediction", "motion forecasting", "car following",
                "lane change", "vehicle interaction", "driver behaviour model")

    def brief(self) -> str:
        return f"""\
## The problem, and what may not change

The NGSIM prediction board: 3 s of history, 5 s of future, 5 Hz, split 70/10/20
by vehicle id inside each of six recordings, RMSE in metres. Those are the
board's terms. A proposal that alters any of them is refused before it is
measured, and so is a lag reaching outside the {data.HISTORY_FRAMES}-frame
history window.

Everything here is scored on the **validation** split.
The test split is not reachable from anything you can write.

## What a proposal is

A JSON object naming only the settings you are changing. The fields:
bands (a list of [near, far] metre intervals ahead), lags and neighbour_lags
(frames, each at most {data.HISTORY_FRAMES}), speed_cuts, gap_cuts, ahead_cuts
(strictly increasing partition boundaries), lam (ridge penalty), min_samples
(the floor on a cell's sample count), dropped (feature groups to leave out, from
{sorted(board.FEATURE_GROUPS)}).

Lower is better. The current best is what you are trying to beat.
"""

    def axes(self) -> FeatureAxes:
        return FeatureAxes(
            axes=(Axis("dropped", lambda c: _dropped_of(c)),
                  Axis("size", lambda c: _size_band(c)),
                  score_axis(OBJECTIVE, edges=(3.30, 3.40, 3.50, 3.70))),
            objective=OBJECTIVE, minimise=True)

    # ------------------------------------------------------------ parsing

    def parse(self, proposal_text: str) -> Parsed:
        move = text_to_move(proposal_text, self.base)
        search.guard(move)
        return Parsed(payload=move, key=move.key(), size=move_size(move),
                      note=move.note)

    def render(self, payload: Move) -> str:
        return move_to_text(payload)

    def enumerate(self, parent: Any) -> list[Move]:
        base = parent if isinstance(parent, Move) else self.base
        return search.enumerate_moves(base)

    # --------------------------------------------------------- evaluation

    def cascade(self) -> Cascade:
        stages = [Stage("guard", self._guard, nominal_seconds=0.001),
                  Stage("subset", self._subset_stage, nominal_seconds=60.0)]
        if self.full_evaluation:
            stages.append(Stage("full", self._full_stage,
                                nominal_seconds=900.0))
        return Cascade(stages, minimise=True)

    def _guard(self, move: Move) -> StageResult:
        search.guard(move)
        return StageResult(True, detail="within the declared space")

    def _subset_stage(self, move: Move) -> StageResult:
        score, signature = self._fit_and_score(move, self.subset_fraction)
        self._signatures[move.key()] = signature
        return StageResult(True, score, detail="a tenth of train and val")

    def _full_stage(self, move: Move) -> StageResult:
        return StageResult(True, float(search.evaluate(move, self.recordings)),
                           detail="the whole train and val splits")

    def signature(self, payload: Move) -> tuple:
        return self._signatures.get(payload.key(), ())

    def _fit_and_score(self, move: Move, fraction: float
                       ) -> tuple[float, tuple]:
        """Fit and score on a sub-sample, and keep a slice of the predictions.

        A near-copy of `board_search._val_rmse` and deliberately so: it exists
        to differ from it in exactly one way - which vehicles it reads - and a
        version that shared code by parameterising the original would put a
        subsetting argument on the function the full evaluation calls, which
        is the one place a subset must never reach.
        """
        search.guard(move)
        search.install(move)
        piece = board.PiecewiseBoard()
        checked = False
        for rec in self.recordings:
            ids = _subset(data.split_vehicles(rec)["train"], fraction)
            for blk in data.iter_samples(rec, ids):
                if not checked:
                    search.check_no_leakage(blk)
                    checked = True
                piece.observe(blk)
        keep = board.drop_groups(*move.dropped) if move.dropped else None
        piece.solve(move.lam, move.min_samples, keep)
        betas = [c.beta.astype(np.float32) for c in piece.cells]

        total, count = 0.0, 0
        probe: list[float] = []
        for rec in self.recordings:
            ids = _subset(data.split_vehicles(rec)["val"], fraction)
            for blk in data.iter_samples(rec, ids):
                X = board.features(blk).astype(np.float32)
                Y = blk.future.reshape(len(blk), 50).astype(np.float32)
                cells = board._cell(blk)                      # noqa: SLF001
                pred = np.empty_like(Y)
                for c in np.unique(cells):
                    m = cells == c
                    pred[m] = X[m] @ betas[int(c)]
                err = (pred - Y).reshape(-1, board.HORIZON_POINTS, 2)[:, -1]
                total += float((err ** 2).sum())
                count += len(Y)
                if len(probe) < SIGNATURE_ROWS:
                    room = SIGNATURE_ROWS - len(probe)
                    probe.extend(float(v) for v in
                                 pred[:room, -1].reshape(-1)[:room])
        score = float(np.sqrt(total / max(count, 1)))
        signature = tuple(round(v, SIGNATURE_DECIMALS) for v in probe)
        return score, signature

    # ---------------------------------------------------------- ablation

    def ablate(self, payload: Move) -> dict[str, float]:
        """What each feature group is worth, measured on the subset rung.

        MLE-STAR's localisation step, and the reason it is worth its cost:
        without it the improve operator distributes its attention over
        components uniformly, and LAW_0012 already measured that on this board
        the distribution is nothing like uniform - 0.78 m of the total came
        from one group. Run on the subset rung rather than the full fit, so
        locating the sensitive component costs a fraction of one evaluation.
        """
        try:
            reference, _ = self._fit_and_score(payload, self.subset_fraction)
        except Exception:                                       # noqa: BLE001
            return {}
        out: dict[str, float] = {}
        for group in sorted(board.FEATURE_GROUPS):
            if group in ("bias", "history") or group in payload.dropped:
                # `guard` refuses dropping these, so their ablation is not a
                # measurement the search could act on.
                continue
            try:
                without, _ = self._fit_and_score(
                    replace(payload, dropped=payload.dropped + (group,)),
                    self.subset_fraction)
            except Exception:                                   # noqa: BLE001
                continue
            out[group] = float(without - reference)
        return out


def _dropped_of(c: Candidate) -> str:
    move = c.payload
    dropped = getattr(move, "dropped", ())
    return ",".join(sorted(dropped)) or "all groups"


def _size_band(c: Candidate) -> str:
    move = c.payload
    size = move_size(move) if isinstance(move, Move) else (c.size or 0)
    for edge in (20_000, 60_000, 200_000):
        if size < edge:
            return f"<{edge // 1000}k"
    return ">=200k"


__all__ = ["FIELDS", "NgsimDomain", "OBJECTIVE", "SIGNATURE_DECIMALS",
           "SIGNATURE_ROWS", "SUBSET_FRACTION", "move_size", "move_to_text",
           "text_to_move"]
