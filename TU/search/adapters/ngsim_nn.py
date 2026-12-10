# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""The learned slot as a search domain: source is the candidate.

WHAT MOVES HERE THAT DOES NOT MOVE IN `ngsim.py`. The declarative adapter
searches a `Move` - band edges, lags, cut points - and the space is closed and
enumerable. This one's candidate *is the slot's source file*, which is open,
so the operators do the work and the domain's job is only to say what a
candidate is, what it costs and what refuses it.

THE CASCADE IS WHERE THIS EARNS ITS PLACE. A learned slot's full evaluation is
a thirty-minute training budget times three seeds. Paying that for a proposal
that imports something the sandbox forbids is most of an overnight run. So:
verification in a separate process first (seconds, and it is where the
majority of proposals die), then a fit at a small fraction of the budget on a
subset of the vehicles, then the full budget, then the seed ensemble. The
subset rung is the one that did not exist.

THE ENUMERATION IS OVER DECLARED CONSTANTS, NOT OVER ARBITRARY EDITS. Without
a provider there is no way to write new source, but the reference slots expose
their choices as module constants with declared names - the pre-training
fraction, the mask rate, the EMA decay - and rewriting one of those is a real,
attributable, one-line change. That is a smaller neighbourhood than a model
would propose and it is a genuine search rather than a demonstration, which is
the same bargain `board_propose` struck.

AND OVER THE ARCHITECTURE, WHEN THE SLOT DECLARES ONE. Every knob above
changes how a fixed shape is *trained*; `BLOCKS` changes the shape.
`block_stack_predictor.py` declares its body as a tuple drawn from a small
vocabulary - attention, temporal convolution, GRU, social pooling, identity -
each a different answer to "how does a token learn about the tokens it is
not". A stack is swapped, extended or shortened one block at a time, and the
archive's coordinates become cost and reach rather than source size, because
those are the two on which two architectures are genuinely incomparable: four
attention blocks and four convolutions differ enormously in reach at similar
cost, and one attention block padded with identities matches the first's reach
at a quarter of it.

NOTHING HERE OPENS TEST. `run_slot_nn` is called with `open_test=False` and
this module has no path that sets it otherwise.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from TU.search.cascade import Cascade, Stage, StageResult
from TU.search.database import Axis, Candidate, FeatureAxes, score_axis
from TU.search.domain import Parsed

OBJECTIVE = "val_rmse_5s"

#: The constants a source-level enumeration may rewrite, and the values it may
#: try. Declared here rather than discovered by parsing, because a search that
#: rewrote any assignment it found would happily set `d_model = 0`.
#:
#: THE SET IS THE SURVEY'S ANSWER, NOT A GUESS. What reliably moves a
#: trajectory-prediction number, in order of measured value per unit of
#: effort: ensembling several *sources* (5-10%, and it is not a knob - see
#: `board_ensemble`), same-dataset masked pre-training, agent dropout at about
#: 0.1, EMA weights, and then capacity. The first is elsewhere; the other four
#: are here, and each is a module constant in the reference slot so that
#: rewriting one is a real, attributable, one-line change.
#:
#: WHAT IS DELIBERATELY ABSENT. A mixture head with K hypotheses and a
#: winner-takes-all loss is the standard fifth item and it is not here,
#: because this board scores one trajectory by RMSE - a conditional mean - so
#: a mixture collapses to its mean and pays for modes it cannot use. The
#: adapter's own brief says so, and adding a knob that contradicts a
#: documented finding would spend the budget disproving it again.
#:
#: `LEARNING_RATE` and the two shape knobs go together: a search that could
#: change the width but not the step size would be measuring the step size.
#: The first value of each family is the ablation - what the model scores
#: without the component - which is what `ablate` compares against.
KNOBS: dict[str, tuple[float, ...]] = {
    "PRETRAIN_FRACTION": (0.0, 0.3, 0.6, 0.8),
    "MASK_RATE": (0.15, 0.3, 0.5),
    "EMA_DECAY": (0.99, 0.999, 0.9999),
    "AGENT_DROPOUT": (0.0, 0.05, 0.1, 0.2),
    # Every value here stays divisible by the slot's `HEADS`, which is not
    # searched: a search moving both independently would spend most of its
    # proposals on shapes that do not construct.
    "D_MODEL": (32, 64, 96, 128),
    "LAYERS": (2, 3, 4, 6),
    "LEARNING_RATE": (0.0001, 0.0003, 0.001),
}

#: Heads the slot uses, so the enumeration can refuse a width that does not
#: divide by it before a training budget is spent on a model that cannot be
#: constructed.
SLOT_HEADS = 4

#: THE ARCHITECTURE'S OWN VOCABULARY, AND WHAT SEARCHING IT ADDS. Turning a
#: constant changes how a fixed shape is trained; changing this list changes
#: the shape. Each entry is a different answer to one question - how does a
#: token learn about the tokens it is not - and `block_stack_predictor.py`
#: declares its body as a tuple of these so an AST can rewrite it.
#:
#: Nothing outside this set may be written into a slot: a search that could
#: name an arbitrary block would produce a candidate whose failure is a
#: `KeyError` in the slot rather than a proposal the operators can learn from.
BLOCK_VOCABULARY = ("attention", "tconv", "gru", "social", "identity")

#: The name of the constant that holds the stack.
BLOCKS_NAME = "BLOCKS"

#: How many blocks a stack may have. Six is twice the reference and about
#: where a 64-wide model stops paying for depth on a board this size; the cap
#: exists so the neighbourhood is finite rather than to express a belief.
MAX_BLOCKS = 6

#: Roughly how many parameters each block costs, as a multiple of `d_model^2`.
#: Used only for the archive's cost axis, so an approximation is the right
#: kind of number: what the axis has to separate is "cheap" from "expensive",
#: not 412,000 from 418,000.
BLOCK_COST = {"attention": 12.0, "tconv": 1.2, "gru": 6.0, "social": 2.0,
              "identity": 0.0}

#: How far information travels through one block, in tokens. Attention and the
#: GRU reach the whole seventeen-token sequence; a temporal convolution reaches
#: its kernel; social pooling reaches the context token from anywhere, which is
#: a reach across *agents* rather than across time and is counted as one.
BLOCK_REACH = {"attention": 17.0, "gru": 17.0, "tconv": 5.0, "social": 1.0,
               "identity": 1.0}


def read_blocks(source: str) -> tuple[str, ...] | None:
    """The declared stack, or None if this slot does not declare one."""
    match = re.search(rf"^{BLOCKS_NAME}\s*=\s*\(([^)]*)\)\s*$", source,
                      re.MULTILINE)
    if not match:
        return None
    found = re.findall(r"[\"']([A-Za-z_]+)[\"']", match.group(1))
    return tuple(found)


def rewrite_blocks(source: str, blocks: Sequence[str]) -> str:
    """Set the declared stack, refusing a block the vocabulary does not have.

    Refusing rather than passing it through: an unknown name reaches the slot
    as a `KeyError` inside `build`, which the verifier reports as this
    candidate's failure when it is really the search's, and the operators
    would then spend a debug round on a message about a dictionary.
    """
    unknown = sorted(set(blocks) - set(BLOCK_VOCABULARY))
    if unknown:
        raise ValueError(f"no such block(s): {', '.join(unknown)}; have "
                         f"{', '.join(BLOCK_VOCABULARY)}")
    if not blocks:
        raise ValueError("a stack with no blocks is the input layer wired to "
                         "the head; write `identity` if that is the proposal")
    if len(blocks) > MAX_BLOCKS:
        raise ValueError(f"{len(blocks)} blocks, and the cap is {MAX_BLOCKS}")
    pattern = re.compile(rf"^{BLOCKS_NAME}\s*=\s*\([^)]*\)\s*$", re.MULTILINE)
    if not pattern.search(source):
        raise ValueError(f"this slot does not declare {BLOCKS_NAME}, so its "
                         f"architecture is not searchable")
    rendered = ", ".join(f'"{b}"' for b in blocks)
    return pattern.sub(f"{BLOCKS_NAME} = ({rendered},)", source, count=1)


def block_neighbours(blocks: Sequence[str]) -> list[tuple[str, ...]]:
    """One block swapped, one inserted, or one removed. Nothing further.

    Deterministic and small on purpose: the neighbourhood is what a run
    without a provider walks, and a neighbourhood that regenerated the whole
    stack would be sampling rather than searching.
    """
    current = tuple(blocks)
    out: list[tuple[str, ...]] = []
    for index in range(len(current)):
        for name in BLOCK_VOCABULARY:
            if name == current[index]:
                continue
            out.append(current[:index] + (name,) + current[index + 1:])
    if len(current) < MAX_BLOCKS:
        for index in range(len(current) + 1):
            for name in BLOCK_VOCABULARY:
                out.append(current[:index] + (name,) + current[index:])
    if len(current) > 1:
        for index in range(len(current)):
            out.append(current[:index] + current[index + 1:])
    seen: set[tuple[str, ...]] = {current}
    unique: list[tuple[str, ...]] = []
    for candidate in out:
        if candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique

#: What fraction of the full budget the subset rung gets. A twentieth: long
#: enough that a model has begun to fit, short enough that twenty proposals
#: cost one full evaluation.
SUBSET_BUDGET_FRACTION = 0.05

#: How many characters of source a candidate may have. A slot far larger than
#: the reference files is usually a proposal that pasted a library in.
MAX_SOURCE_CHARS = 40_000


@dataclass(frozen=True)
class SlotSource:
    """A candidate: the source text and where it came from."""

    source: str
    note: str = ""

    def sha(self) -> str:
        from TU.agent.board_predictor_nn import source_sha
        return source_sha(self.source)


def rewrite_constant(source: str, name: str, value: float) -> str:
    """Set a declared module constant, or raise if it is not there.

    Raising rather than appending: a slot that does not define the constant
    does not read it either, so an appended assignment would produce a
    candidate whose declared change has no effect and whose score difference
    is therefore noise being attributed to a decision.
    """
    pattern = re.compile(rf"^{re.escape(name)}\s*=\s*[^\n]+$", re.MULTILINE)
    if not pattern.search(source):
        raise ValueError(f"this slot does not define {name}, so setting it "
                         f"would change nothing it reads")
    return pattern.sub(f"{name} = {value!r}", source, count=1)


def read_constant(source: str, name: str) -> float | None:
    match = re.search(rf"^{re.escape(name)}\s*=\s*([0-9.eE+-]+)\s*$", source,
                      re.MULTILINE)
    return float(match.group(1)) if match else None


#: The constant every learned slot declares to bound its own training.
EPOCHS_NAME = "MAX_EPOCHS"

#: How many passes every candidate gets, whatever it asked for.
#:
#: WHY THE FRAMEWORK SETS THIS AND THE CANDIDATE MAY NOT. A candidate ran
#: whatever `MAX_EPOCHS` it declared, so the search compared *architecture plus
#: however many epochs its author happened to write*.
#:
#: AN EARLIER VERSION OF THIS NOTE SAID "NOTHING ENFORCED THE TRAINING BUDGET:
#: `TrainBudget.exhausted()` IS NEVER CONSULTED BY ANYTHING THAT COULD STOP A
#: LOOP". THAT IS FALSE AND THE TRUTH IS WORSE. Every one of the four
#: hand-written torch slots in `examples/predictors/` calls
#: `checkpoint.budget.exhausted()` and breaks on it; not one of the dozens of
#: model-written candidates in `.TU-nn-search/` does, the crowned
#: Conv1D+attention one included. So the reference is bounded by **time** and
#: the candidates by **passes**, which are not the same kind of quantity, and
#: a score compared one against the other.
#:
#: Measured the moment the reference started being scored inside the loop: at
#: `--slot-budget-s 600` the reference stopped early and scored **36.20 m**
#: where the same file at the historical default of 1800 s scores 3.4. Nothing
#: about the model changed; it was given a third of the clock, and the
#: candidates it was being compared with ignored the clock entirely.
#:
#: AND THE REFERENCES ARE BREAKING THE CONTRACT'S OWN RULE TO DO IT. "DO NOT
#: READ A CLOCK ... a loop that stops when a clock says so stops after a
#: different number of optimiser steps on every run, so two builds from one
#: seed disagree and the determinism invariant fails." `budget.exhausted()` is
#: a clock behind a handle. The scan does not refuse it and the probe cannot
#: catch it, because at probe scale the budget never runs out - so the
#: violation is invisible to the verifier and appears only at full scale,
#: which is the most expensive place to find anything.
#:
#: Measured, one architecture, epochs the only variable, 50k rows:
#:
#:      16 epochs   7.5299
#:      64 epochs   3.7293
#:     128 epochs   3.2442
#:     256 epochs   2.9835   <- still falling
#:
#: Against a largest-ever *architectural* gain on this board of 0.19 m (a GRU
#: encoder-decoder at 3.4397 against Conv1D+attention at 3.2486). Doubling the
#: epochs from 128 to 256 is worth 0.26 m - more than every architecture the
#: search found in forty-odd drafts. So "A beat B" mostly meant "A's author
#: wrote a bigger number", and MAP-Elites recorded the architecture as the
#: cause.
#:
#: AND WHY THIS IS AN EPOCH COUNT AND NOT A CLOCK. Stopping on elapsed time
#: would stop after a different number of optimiser steps on every run, so two
#: builds from one seed would disagree and the determinism invariant would
#: fail - which is exactly why the contract forbids reading a clock. A fixed
#: pass count is the only budget that is both fair and reproducible.
#:
#: 256 because the curve above is still falling there and it is what a search
#: comparing architectures needs; `TU_NN_EPOCHS` overrides it for a quick
#: pass where the ranking matters more than the level.
#: THE NUMBER IS THIS BOARD'S AND THE RULE IS THE FRAMEWORK'S. Fixing the
#: epoch count is a property of comparing learned models; *which* count is a
#: property of the data. On the lane-change board - 78k rows from 222 drivers,
#: against 200k+ rows here - the same sweep runs the other way: 4 epochs
#: +0.191, 12 epochs +0.196, 30 epochs +0.061, with AUC falling from 0.81 to
#: 0.76 as it overfits. Running that board at 256 would score every candidate
#: deep inside its overfitting regime and rank them on how fast they get
#: there. So `epoch_allowance` takes a default and each adapter supplies its
#: own, measured; only the discipline is shared.
#: THREE, AND IT IS WHAT THE HISTORICAL BUDGET ACTUALLY BOUGHT. One pass over
#: the pooled train split of the six NGSIM recordings takes **594 s**, measured.
#: So the default `--slot-budget-s 1800` bought exactly 3 passes and the 600 s
#: I first ran the rebaseline at bought 1 - the whole difference between the
#: reference scoring 3.4 m and the same file scoring 36.20 m. The 128 it
#: declared was never once reached and never could be: 21 hours per seed.
#:
#: 256 stood here until that was measured, carried over from a sweep run on a
#: 50k-row slice where one "epoch" is a hundred and seventieth of one here. An
#: epoch is not a unit that travels between data sizes, and treating it as one
#: is what made 128 look affordable.
DEFAULT_EPOCHS = 3


def epoch_allowance(default: int = DEFAULT_EPOCHS) -> int:
    """How many passes a candidate gets on this run.

    `default` is the calling board's measured constant. The environment
    override applies to whichever board is running, which is what a quick
    ranking pass wants; there is deliberately no per-board variable, because
    two of them is how a run ends up with one board overridden and the other
    not while the log says the pass was reduced.
    """
    import os

    raw = os.environ.get("TU_NN_EPOCHS")
    try:
        want = int(raw) if raw else int(default)
    except ValueError:
        want = int(default)
    return max(1, want)


def normalise_epochs(source: str, epochs: int | None = None, *,
                     default: int = DEFAULT_EPOCHS) -> tuple[str, str]:
    """Set the candidate's epoch count to the framework's.

    Returns `(source, note)`, where `note` is empty when nothing was changed
    and otherwise says what was overridden - the journal needs to be able to
    say that a score is not the number the author's own file would produce.

    A candidate that declares no `MAX_EPOCHS` is left alone and said so about,
    rather than having one appended: `rewrite_constant` raises for the same
    reason, since a constant nothing reads changes nothing and the search
    would attribute the resulting score to a decision that was never made.
    """
    want = int(epochs if epochs is not None else epoch_allowance(default))
    had = read_constant(source, EPOCHS_NAME)
    if had is None:
        return source, (f"declares no {EPOCHS_NAME}; its training length is "
                        f"whatever its own loop does and is not comparable")
    if int(had) == want:
        return source, ""
    return (rewrite_constant(source, EPOCHS_NAME, want),
            f"{EPOCHS_NAME} {int(had)} -> {want} (set by the harness)")


class NgsimNnDomain:
    """A search over the learned slot's own source."""

    name = "ngsim-nn"

    #: A candidate here is 5 to 11 kB of Python, not a configuration. The
    #: proposer reads this to decide how to ask: one segmented call per
    #: proposal against the sentinel format, rather than four complete source
    #: files inside one JSON reply. The second shape is what this domain ran
    #: under for its whole life, and it produced 21 truncated replies and zero
    #: model-written candidates - every number the learned board ever recorded
    #: came from the enumeration fallback instead.
    long_payload = True

    def __init__(self, recordings: Sequence[Any], *,
                 reference: str | Path,
                 budget_s: float = 1800.0,
                 seeds: Sequence[int] = (0, 1, 2),
                 ledger_path: str | Path = "runs/nn_predictor_slot.json",
                 workspace: str = ".TU-nn-search",
                 full_evaluation: bool = True) -> None:
        self.recordings = list(recordings)
        self.reference = Path(reference)
        self.budget_s = float(budget_s)
        self.seeds = tuple(int(s) for s in seeds)
        self.ledger_path = str(ledger_path)
        self.workspace = str(workspace)
        self.full_evaluation = bool(full_evaluation)
        #: sha -> what the harness had to override to make this candidate
        #: comparable. Kept so a score can say it is not the number the
        #: author's own file would have produced.
        self._epoch_notes: dict[str, str] = {}

    # ------------------------------------------------------------ what it is

    def reference_source(self) -> str:
        return self.reference.read_text(encoding="utf-8")

    def brief(self) -> str:
        from TU.agent import board_predictor_nn as nn

        return f"""\
## The problem, and what may not change

The NGSIM prediction board: 3 s of history, 5 s of future, 5 Hz, split
70/10/20 by vehicle id. RMSE in metres, lower is better.
Everything is scored on the **validation** split.
The test split is not reachable from anything you can write.

## What a proposal is

The complete source of one slot file, defining exactly:

{nn.CONTRACT}

It is verified in a separate process before anything is measured: it must be
deterministic given its seed, stateless between predict calls, row-local, and
finite. A proposal that fails any of those is not scored - it is returned to
you with the verifier's own words.

## What has been shown to matter on this board

LAW_0012's ablation says all 0.78 m of the closed-form model's margin comes
from the downstream bands, so a model that cannot see them starts 0.78 m
behind whatever its architecture is. The metric scores a conditional mean, so
a mixture head collapses to its mean and pays for modes it cannot use.
"""

    def holdout(self) -> str:
        """The board's own test split, which nothing on this path opens."""
        return ("the NGSIM board's test split; `TU board --search --confirm` "
                "is still the only thing that can open it")

    def keywords(self) -> tuple[str, ...]:
        """What to read for this board, in the literature's own words.

        Terms a paper's title or abstract would actually use, not the terms
        this repository uses internally: the match is a substring search over
        summaries somebody else wrote.

        NAME THE QUESTION, NEVER THE DATASET. `NGSIM` was in this list for one
        revision and it matched - a paper on capacity drop in a stochastic
        mesoscopic model, which uses the recording as a data source and asks
        nothing about predicting a trajectory. A dataset name finds everyone
        who touched the data whatever they were asking, so it turns an empty
        brief into a confidently irrelevant one and silences `literature_gap`
        at the same time, because a match did occur. Empty and honest beats
        full and off-topic: the first is fixable in one command and the second
        looks like it worked.
        """
        return ("trajectory prediction", "motion forecasting", "car following",
                "lane change", "vehicle interaction", "driver behaviour model")

    def directions(self) -> tuple[str, ...]:
        """Eight regions of the architecture space, for `draft` to tile.

        WHAT THESE COST TO LEARN. Across ~40 drafts on this board DeepSeek
        wrote a GRU encoder-decoder about ninety per cent of the time - it is
        the field's default answer to "predict a trajectory" and so it is the
        model's prior. Every GRU variant measured within noise of 3.4397, and
        both improvements the search ever found came from the two drafts that
        were something else: Conv1D + self-attention (3.2486) and a
        Transformer encoder (3.2753). Ten `improve` rounds on a GRU moved
        nothing, which is the expected result rather than a failure of that
        operator - one change to a working candidate cannot replace its
        encoder.

        So the list leads with GRU rather than omitting it. It is a real
        region and it holds the incumbent; what it must not be is the answer
        to all four calls in a round. The other seven are the ones the model
        does not reach on its own, and each names what makes it structurally
        different rather than prescribing layer counts - the model still
        writes the file, and a direction that specified the architecture would
        be the enumeration wearing a prompt.
        """
        return (
            "A recurrent encoder-decoder (GRU or LSTM) over the 15 history "
            "steps. The field's standard answer and the current incumbent at "
            "3.4397; propose it to hold the region, not to win it.",

            "A Transformer encoder over the history steps, with learned or "
            "sinusoidal positional encoding. Every step attends to every "
            "other in one layer instead of propagating through 15 of them.",

            "Temporal convolution only - a dilated or multi-scale 1D CNN, no "
            "recurrence and no attention. The receptive field is a design "
            "choice you make explicitly rather than a consequence of depth.",

            "A hybrid: convolution for local dynamics, attention over the "
            "convolved sequence for long-range shape. The two known winners "
            "on this board are in this region, so beat 3.2486 or say why the "
            "variant you chose cannot.",

            "Predict the *residual* from a constant-velocity or "
            "constant-acceleration extrapolation rather than the trajectory. "
            "The physics carries the trend and the network only has to learn "
            "the correction, which is a different learning problem.",

            "Predict in a decomposed basis - polynomial coefficients, a "
            "Frenet/curvilinear frame, or per-step deltas - instead of 25 "
            "absolute (x, y) pairs. What the output head parameterises "
            "changes what the loss can express.",

            "Treat the ego, its neighbours and the downstream bands as a set "
            "and pool over them: attention across agents, or a permutation-"
            "invariant encoder. The 24 neighbour and 72 downstream features "
            "are structured, and flattening them into one MLP discards that.",

            "An autoregressive or recurrent decoder that emits the 25 future "
            "steps one at a time, conditioned on what it has already emitted, "
            "rather than one linear layer producing all 50 numbers at once.",
        )

    def axes(self) -> FeatureAxes:
        """The archive's coordinates, which depend on what is being searched.

        A slot that declares its architecture gets *cost* and *reach* instead
        of source size and pre-training fraction, because those are the two
        that make architectures incomparable on score alone: four attention
        blocks and four temporal convolutions have very different reach at
        similar cost, and one attention block with three identities has the
        same reach at a quarter of the cost. Keeping the small strange one
        alive while the large ordinary one wins is what MAP-Elites is for, and
        it can only do it on axes that separate them.
        """
        if read_blocks(self.reference_source()) is not None:
            return FeatureAxes(
                axes=(Axis("cost", _cost_band),
                      Axis("reach", _reach_band),
                      score_axis(OBJECTIVE, edges=(3.20, 3.30, 3.45, 3.70))),
                objective=OBJECTIVE, minimise=True)
        return FeatureAxes(
            axes=(Axis("size", lambda c: _size_band(c)),
                  Axis("pretrain", lambda c: _knob_band(c,
                                                        "PRETRAIN_FRACTION")),
                  score_axis(OBJECTIVE, edges=(3.20, 3.30, 3.45, 3.70))),
            objective=OBJECTIVE, minimise=True)

    # ------------------------------------------------------------- parsing

    def parse(self, proposal_text: str) -> Parsed:
        text = str(proposal_text)
        if len(text) > MAX_SOURCE_CHARS:
            raise ValueError(f"the source is {len(text)} characters, over the "
                             f"{MAX_SOURCE_CHARS} a slot may be; a proposal "
                             f"this large has usually pasted a library in")
        if "def build(" not in text:
            raise ValueError("a slot must define `build(blocks, seed, "
                             "budget_s, checkpoint)`")
        payload = SlotSource(source=text)
        return Parsed(payload=payload, key=payload.sha(), size=len(text))

    def render(self, payload: SlotSource) -> str:
        return payload.source

    def enumerate(self, parent: Any) -> list[SlotSource]:
        """One declared constant moved, one candidate each."""
        source = (parent.source if isinstance(parent, SlotSource)
                  else self.reference_source())
        out: list[SlotSource] = []
        heads = read_constant(source, "HEADS") or SLOT_HEADS
        for name, values in KNOBS.items():
            current = read_constant(source, name)
            for value in values:
                if current is not None and abs(current - value) < 1e-12:
                    continue
                if name == "D_MODEL" and int(value) % int(heads):
                    # Refused here rather than in the verifier: a width that
                    # does not divide by the head count cannot construct, and
                    # finding that out costs a subprocess.
                    continue
                try:
                    out.append(SlotSource(rewrite_constant(source, name,
                                                           value),
                                          note=f"{name} = {value}"))
                except ValueError:
                    break        # this slot has no such knob; skip the family

        # AND THE ARCHITECTURE, WHEN THE SLOT DECLARES ONE. This is the move
        # the constant rewrites cannot make: every knob above changes how a
        # fixed shape is trained, and these change the shape.
        current = read_blocks(source)
        if current is not None:
            for stack in block_neighbours(current):
                try:
                    out.append(SlotSource(
                        rewrite_blocks(source, stack),
                        note=f"BLOCKS = {'+'.join(stack)}"))
                except ValueError:
                    continue
        return out


    def improvement_floor(self) -> float:
        """The board's own centimetre, or twice the seed spread if it is wider.

        `SeedEnsemble.floor` says `max(0.01, 2 * std)` and has said so the
        whole time; nothing on the reporting path consulted it, so a search
        could announce a margin smaller than the noise it was measured in.
        """
        from TU.agent.board_predictor_nn import MIN_IMPROVEMENT_M

        return float(MIN_IMPROVEMENT_M)

    def initial(self) -> list[SlotSource]:
        """The reference slot, measured before anything is compared with it.

        WHY THE DOMAIN AND NOT THE LOOP. Only the adapter knows that `--slot`
        names a candidate rather than a configuration; the kernel would have
        to guess. See `TU.search.domain.initial` for the failure this closes -
        a run whose reported best lost to the file it started from, with
        nothing in the journal able to say so.
        """
        try:
            return [SlotSource(source=self.reference_source(),
                               note="the declared starting point")]
        except OSError:
            # A missing reference is the CLI's error to report, not a reason
            # for the loop to end before it has drafted anything.
            return []

    # ---------------------------------------------------------- evaluation

    def cascade(self) -> Cascade:
        stages = [Stage("verify", self._verify, nominal_seconds=20.0),
                  Stage("subset", self._subset, nominal_seconds=120.0)]
        if self.full_evaluation:
            stages.append(Stage("full", self._full, nominal_seconds=1800.0))
        return Cascade(stages, minimise=True)

    def _write(self, payload: SlotSource, suffix: str) -> Path:
        # EVERY CANDIDATE TRAINS FOR THE SAME NUMBER OF PASSES, AND THIS IS THE
        # ONLY PLACE ONE REACHES DISK. Before this, each ran whatever
        # `MAX_EPOCHS` its author wrote, nothing enforced `budget_s`, and the
        # comparison was architecture-plus-epochs against architecture-plus-
        # epochs. See `DEFAULT_EPOCHS` for the sweep: on one architecture,
        # 128 to 256 epochs is worth 0.26 m, and the largest architectural
        # difference this board has ever shown is 0.19 m.
        #
        # The *key* is still the author's own source, so the archive and the
        # novelty ledger identify the candidate by what was proposed rather
        # than by what was run. Only the file that trains is normalised.
        source, note = normalise_epochs(payload.source)
        if note:
            self._epoch_notes[payload.sha()] = note
        directory = Path(self.workspace)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"candidate_{payload.sha()}_{suffix}.py"
        path.write_text(source, encoding="utf-8")
        return path

    def _verify(self, payload: SlotSource) -> StageResult:
        from TU.agent import board_predictor_nn as nn
        from TU.agent.slots import SlotProposal

        verdict = nn.verify(SlotProposal(name=payload.sha(),
                                         source=payload.source),
                            workspace=self.workspace)
        if not verdict.ok:
            # Verbatim: it is what the debug operator is given, and a
            # paraphrase is a second chance to be wrong.
            return StageResult(False, detail="; ".join(verdict.objections))
        return StageResult(True, detail="verified in a separate process")

    def _score(self, payload: SlotSource, *, budget_s: float,
               seeds: Sequence[int], suffix: str,
               screening: bool = False) -> StageResult:
        from TU.agent import board_predictor_nn as nn

        path = self._write(payload, suffix)
        run = nn.run_slot_nn(path, self.recordings, open_test=False,
                             ledger_path=self.ledger_path, seeds=tuple(seeds),
                             budget_s=float(budget_s), transfer=False,
                             screening=screening,
                             workspace=self.workspace)
        value = _pooled_five_second(run)
        if value is None or not np.isfinite(value):
            return StageResult(False, detail="the run produced no 5 s score")
        return StageResult(True, float(value),
                           detail=f"{len(seeds)} seed(s) at "
                                  f"{budget_s:.0f}s each")

    def _subset(self, payload: SlotSource) -> StageResult:
        """One seed at a twentieth of the budget, and it decides nothing.

        `screening=True` is what lets it run at all. `require_seeds` refuses
        fewer than three because "A beats B" from one draw is a claim about
        one draw; this rung claims only "not worth the full budget", which one
        draw supports and which is the whole reason a cascade is cheap.
        Before the flag existed this raised on every candidate and the search
        evaluated nothing.
        """
        return self._score(payload,
                           budget_s=self.budget_s * SUBSET_BUDGET_FRACTION,
                           seeds=self.seeds[:1], suffix="subset",
                           screening=True)

    def _full(self, payload: SlotSource) -> StageResult:
        return self._score(payload, budget_s=self.budget_s, seeds=self.seeds,
                           suffix="full")

    def signature(self, payload: SlotSource) -> tuple:
        """No behavioural signature, and saying so beats inventing one.

        A signature would have to come from running the model, and the
        cheapest run here is a training budget. The archive's key-level
        deduplication still applies - two byte-identical sources are one
        candidate - and the model's own novelty judgement covers the rest.
        """
        return ()

    def ablate(self, payload: SlotSource) -> dict[str, float]:
        """What each declared knob is worth, measured on the subset rung.

        MLE-STAR's localisation step. It costs one subset fit per knob, which
        is a twentieth of a full evaluation each, and it is what turns "make
        it better" into "the pre-training fraction is worth 0.31 m and the EMA
        decay is worth 0.004, so attack the first".
        """
        try:
            reference = self._subset(payload)
        except Exception:                                       # noqa: BLE001
            return {}
        if not reference.passed:
            return {}
        out: dict[str, float] = {}
        for name, values in KNOBS.items():
            current = read_constant(payload.source, name)
            if current is None:
                continue
            # Replaced with the *plainest* value in the declared list, which
            # is the ablation's meaning: what does this component buy over
            # not having it.
            plain = values[0]
            if abs(plain - current) < 1e-12:
                continue
            try:
                stripped = SlotSource(rewrite_constant(payload.source, name,
                                                       plain))
                without = self._subset(stripped)
            except Exception:                                   # noqa: BLE001
                continue
            if without.passed and np.isfinite(without.score):
                out[name] = float(without.score - reference.score)
        return out


def _pooled_five_second(run: Mapping[str, Any]) -> float | None:
    """The 5 s pooled validation RMSE out of whatever `run_slot_nn` returned.

    Defensive on purpose: the run payload is a report meant for a person and
    its shape has changed before. A search that read the wrong key would rank
    candidates by something plausible and wrong, so the keys it will accept
    are named and anything else is a refusal rather than a guess.

    `val_mean` IS THE KEY `run_slot_nn` ACTUALLY WRITES, and it was not in
    this list. The function returns `**SeedEnsemble.as_dict()`, whose values
    are the pooled 5 s RMSE per seed and whose mean is named `val_mean`; none
    of the other names below has ever appeared in it. So every candidate that
    reached this function scored None and was refused for "the run produced no
    5 s score" - the third defect in a chain where each one was hidden by the
    one before it, and the reason this adapter had never completed a single
    evaluation. The others stay: being defensive is what let this be found by
    reading rather than by guessing.
    """
    if "val_mean" in run:
        return float(run["val_mean"])
    for key in ("val_rmse_5s", "pooled_val_rmse_5s"):
        if key in run:
            return float(run[key])
    scores = run.get("scores") or run.get("pooled") or {}
    if isinstance(scores, Mapping):
        for key in ("5", "5.0", 5, 5.0):
            if key in scores:
                return float(scores[key])
        rmse = scores.get("rmse")
        if isinstance(rmse, Mapping):
            for key in ("5", "5.0", 5, 5.0):
                if key in rmse:
                    return float(rmse[key])
    return None


def _size_band(c: Candidate) -> str:
    size = c.size or len(str(getattr(c.payload, "source", "")))
    for edge in (4000, 8000, 16000):
        if size < edge:
            return f"<{edge // 1000}k"
    return ">=16k"


def _knob_band(c: Candidate, name: str) -> str:
    source = getattr(c.payload, "source", "")
    value = read_constant(str(source), name)
    return "absent" if value is None else f"{value:g}"


def stack_cost(source: str) -> float:
    """Roughly how many parameters the declared stack costs, in units of d^2.

    An approximation on purpose: what the archive's axis has to separate is
    cheap from expensive, not 412,000 from 418,000, and a number computed by
    constructing the model would cost a torch import per candidate.
    """
    blocks = read_blocks(source) or ()
    return float(sum(BLOCK_COST.get(name, 0.0) for name in blocks))


def stack_reach(source: str) -> float:
    """How far information travels through the whole stack, in tokens.

    Saturating at the sequence length, because a second global block does not
    widen a receptive field that already covers everything - which is exactly
    the distinction the axis exists to draw between a stack that repeats
    attention and one that repeats a five-token convolution.
    """
    blocks = read_blocks(source) or ()
    reach = 1.0
    for name in blocks:
        step = BLOCK_REACH.get(name, 1.0)
        reach = 17.0 if step >= 17.0 else min(17.0, reach + step - 1.0)
    return float(reach)


def _cost_band(c: Candidate) -> str:
    cost = stack_cost(str(getattr(c.payload, "source", "")))
    for edge in (6.0, 15.0, 30.0):
        if cost < edge:
            return f"<{edge:g}d2"
    return ">=30d2"


def _reach_band(c: Candidate) -> str:
    reach = stack_reach(str(getattr(c.payload, "source", "")))
    if reach >= 17.0:
        return "global"
    for edge in (5.0, 9.0, 13.0):
        if reach < edge:
            return f"<{edge:g}"
    return "<17"


__all__ = ["BLOCKS_NAME", "BLOCK_COST", "BLOCK_REACH", "BLOCK_VOCABULARY",
           "KNOBS", "MAX_BLOCKS", "MAX_SOURCE_CHARS", "NgsimNnDomain",
           "OBJECTIVE", "SLOT_HEADS", "SUBSET_BUDGET_FRACTION", "SlotSource",
           "block_neighbours", "read_blocks", "read_constant",
           "rewrite_blocks", "rewrite_constant", "stack_cost", "stack_reach"]
