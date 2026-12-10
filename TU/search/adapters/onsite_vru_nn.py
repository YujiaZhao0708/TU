# TU selected source release. See RELEASE_SCOPE.md and NOTICE.md.
"""TU source and architecture search for multi-modal OnSiteVRU forecasting."""
from __future__ import annotations

import ast
import importlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from TU.agent import slot_clauses
from TU.agent.slots import (Invariant, SlotContract, SlotProposal, scan,
                             verify as verify_slot)
from TU.code.base import run_subprocess
from TU.core.registry import load_local_pack, local_pack_module_name
from TU.search.cascade import Cascade, Stage, StageResult
from TU.search.database import Axis, Candidate, FeatureAxes, score_axis
from TU.search.domain import Parsed

OBJECTIVE = "objective"
MAX_SOURCE_CHARS = 50_000
BLOCK_VOCABULARY = ("attention", "tconv", "gru", "social", "identity")
MAX_BLOCKS = 6
MIN_IMPROVEMENT = 0.01
WORKSPACE = ".TU-onsite-vru-search"
PACK_DIR = Path(__file__).resolve().parents[3] / "domains" / "onsite_vru_prediction"

LITERAL_KNOBS: dict[str, tuple[Any, ...]] = {
    "D_MODEL": (32, 64, 96),
    "N_MODES": (6, 10),
    "DROPOUT": (0.0, 0.1, 0.2),
    "LEARNING_RATE": (0.0001, 0.0003, 0.001),
    "ANCHOR_SCALE": (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    "RESIDUAL_SCALE": (0.0, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5,
                       1.0, 2.0, 4.0),
    "LOSS_KIND": ("best_of_k", "mixture_nll", "hybrid_mixture_nll",
                  "gaussian_mixture_nll", "laplace_mixture_nll", "ade_fde",
                  "classification_regression", "miss_aware"),
    "DECODER_KIND": ("direct", "residual_anchors", "kinematic_residual",
                     "ats_kinematic_residual"),
    "CONFIDENCE_KIND": ("learned", "class_frequency", "class_hit_rate",
                        "class_motion_hit_rate", "knn_motion_hit_rate",
                        "ats_class_calibrated", "uniform"),
    "RESIDUAL_GATE_KIND": ("none", "class_calibrated"),
    "MOTION_BINS": (2, 3, 4, 5),
    "CONFIDENCE_SMOOTHING": (0.0, 2.0, 4.0, 8.0, 16.0, 32.0,
                             64.0, 128.0),
    "KNN_NEIGHBORS": (4, 8, 12, 16, 24, 32, 64, 128, 256),
    "RESIDUAL_GATE_MISS_PENALTY": (0.3, 0.5, 0.75, 1.0),
    "CLASS_CONDITIONING": (True, False),
    "USE_NEIGHBORS": (True, False),
}

# New direct-distribution candidates expose these architecture decisions.
# They remain optional so archived NeuralSceneV2/V3 sources are still valid
# starting points and can be reproduced without rewriting their source.
OPTIONAL_LITERAL_KNOBS: dict[str, tuple[Any, ...]] = {
    "MODE_DECODER_KIND": ("mlp", "integrated", "gru"),
    "CONTEXT_FUSION_KIND": ("none", "add", "gated"),
    "TEMPORAL_POOLING": ("last", "attention"),
    "CLASS_PRIOR_KIND": ("none", "learned"),
    "DIVERSITY_WEIGHT": (0.0, 0.05, 0.1, 0.2),
}

CONTEXT_CONSTANTS = {"USE_MAP": "map", "USE_LANES": "lanes",
                     "USE_SIGNALS": "signals"}

_PROBE = r'''
import time
import torch

torch.set_num_threads(1)
batch, people, steps = 4, 5, 4
history_dim = {history_dim}
context_dim = {context_dim}
class_count = {class_count}
modes = int(N_MODES)
generator = torch.Generator().manual_seed(913)
history = torch.randn(batch, people, steps, history_dim, generator=generator)
context = torch.randn(batch, context_dim, generator=generator)
context_mask = torch.ones(batch, 1)
actor_class = torch.tensor([[1, 2, 3, 4, 0]] * batch, dtype=torch.long)
actor_mask = actor_class != 0
objections = []
columns = modes
_build_seconds = []

def _build(seed):
    torch.manual_seed(seed)
    started = time.monotonic()
    model = build_model(history_dim, context_dim, class_count)
    _build_seconds.append(time.monotonic() - started)
    model.eval()
    return model

def _answer(model, h, c, cm, ac, am):
    with torch.no_grad():
        output = model(h, c, cm, ac, am)
    if not isinstance(output, (tuple, list)) or len(output) not in (2, 3):
        raise TypeError("forward must return two or three tensors")
    trajectory, logits = output[:2]
    scale = output[2] if len(output) == 3 else None
    arrays = [trajectory.detach().cpu().numpy(), logits.detach().cpu().numpy()]
    if scale is not None:
        arrays.append(scale.detach().cpu().numpy())
    flat = np.concatenate([value.reshape(len(h), -1) for value in arrays], axis=1)
    return trajectory, logits, scale, flat

model = _build(0)
trajectory, logits, log_scale, a = _answer(
    model, history, context, context_mask, actor_class, actor_mask)
_, _, _, b = _answer(
    model, history, context, context_mask, actor_class, actor_mask)
'''

CONTRACT_DOC = """\
build_model(history_dim, context_dim, class_count) returns a fresh torch
module. In eval/no_grad mode its forward(history, context, context_mask,
actor_class, actor_mask) returns trajectory (B,P,K,6,2), logits (B,P,K), and
optionally log_scale (B,P,K,6) or (B,P,K,6,2). TU owns all training epochs,
data splits and budgets; candidate code must not read data or train itself.

{clauses}
""".format(clauses=slot_clauses.compose(
    "ROW_LOCALITY", "DTYPE", "NO_CLOCK", "THREADS", indent=""))

CONTRACT = SlotContract(
    name="onsite_vru_multimodal",
    entry="build_model",
    signature=("history_dim", "context_dim", "class_count"),
    signature_note="the contract's history, context and class dimensions",
    allowed_imports=frozenset({"__future__", "math", "numpy", "torch"}),
    dunder_allowed=frozenset({"__init__", "__call__"}),
    forbidden_arguments=frozenset({"future", "target", "labels", "test"}),
    forbidden_paths=frozenset({
        "torch.load", "torch.hub", "torch.jit", "torch.package",
        "torch.serialization", "load_state_dict_from_url",
    }),
    timeout_sec=30,
    doc=CONTRACT_DOC,
    probe=_PROBE,
    invariants=(
        Invariant("shape", """
            expected = (batch, people, modes, 6, 2)
            if tuple(trajectory.shape) != expected:
                objections.append("trajectory shape " + str(tuple(trajectory.shape))
                                  + ", expected " + str(expected))
            elif tuple(logits.shape) != expected[:3]:
                objections.append("confidence logits have shape "
                                  + str(tuple(logits.shape)) + ", expected "
                                  + str(expected[:3]))
            elif log_scale is not None and tuple(log_scale.shape) not in (
                    expected[:-1], expected):
                objections.append("log_scale has unsupported shape "
                                  + str(tuple(log_scale.shape)))
        """),
        Invariant("finite", """
            if not np.isfinite(a).all():
                objections.append("forward returned non-finite values")
        """),
        Invariant("stateless_prediction", """
            if not np.array_equal(a, b, equal_nan=True):
                objections.append("is not stateless: identical forward calls differed; "
                                  "dropout or batch statistics may still be active")
        """),
        Invariant("determinism", """
            again = _build(0)
            _, _, _, c = _answer(again, history, context, context_mask,
                                 actor_class, actor_mask)
            if not np.array_equal(a, c, equal_nan=True):
                objections.append("is not deterministic for one fixed seed")
        """),
        Invariant("row_locality", """
            subset = np.arange(0, batch, 2)
            _, _, _, part = _answer(
                model, history[subset], context[subset], context_mask[subset],
                actor_class[subset], actor_mask[subset])
            # CPU attention kernels can reorder reductions when the batch
            # shrinks; allow that small floating-point noise, while still
            # rejecting genuine cross-scene coupling.
            if not np.allclose(part, a[subset], atol=1e-5, rtol=1e-5):
                objections.append("depends on other scenes in the batch; "
                                  "prediction must be scene-row-local")
        """),
        Invariant("budget_respected", """
            if _build_seconds and max(_build_seconds) > 10.0:
                objections.append("model construction exceeded the 10 s probe budget")
        """),
    ),
)


def _pack_module(name: str):
    """Load the local pack through the registry's synthetic package."""
    package = local_pack_module_name(PACK_DIR)
    if package not in sys.modules:
        load_local_pack(PACK_DIR)
    return importlib.import_module(f"{package}.{name}")


def _probe_source(source: str) -> str:
    """Remove future imports before embedding source below probe imports.

    ``TU.agent.slots`` builds a standalone harness with NumPy imports before
    the submitted source.  A candidate's otherwise valid future import would
    therefore cease to be at the beginning of that generated file.  The
    annotation future is unnecessary on the Python versions supported by TU;
    static scanning still runs against the original, unmodified source.
    """
    return re.sub(
        r"^from __future__ import annotations\s*$\r?\n?", "", source,
        flags=re.MULTILINE,
    )


@dataclass(frozen=True)
class SlotSource:
    source: str
    note: str = ""

    def sha(self) -> str:
        import hashlib
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:16]


def read_literal(source: str, name: str) -> Any | None:
    match = re.search(rf"^{re.escape(name)}\s*=\s*([^\n#]+)", source,
                      re.MULTILINE)
    if not match:
        return None
    try:
        return ast.literal_eval(match.group(1).strip())
    except (SyntaxError, ValueError):
        return None


def rewrite_literal(source: str, name: str, value: Any) -> str:
    pattern = re.compile(rf"^{re.escape(name)}\s*=\s*[^\n]+$", re.MULTILINE)
    if not pattern.search(source):
        raise ValueError(f"candidate declares no {name}")
    return pattern.sub(f"{name} = {value!r}", source, count=1)


def read_blocks(source: str) -> tuple[str, ...] | None:
    value = read_literal(source, "BLOCKS")
    if not isinstance(value, tuple) or not all(isinstance(v, str) for v in value):
        return None
    return value


def rewrite_blocks(source: str, blocks: Sequence[str]) -> str:
    values = tuple(str(v) for v in blocks)
    if not values or len(values) > MAX_BLOCKS:
        raise ValueError(f"BLOCKS must contain 1..{MAX_BLOCKS} entries")
    unknown = sorted(set(values) - set(BLOCK_VOCABULARY))
    if unknown:
        raise ValueError("unknown blocks: " + ", ".join(unknown))
    return rewrite_literal(source, "BLOCKS", values)


def block_neighbours(blocks: Sequence[str]) -> list[tuple[str, ...]]:
    current = tuple(blocks)
    out: list[tuple[str, ...]] = []
    for index in range(len(current)):
        for block in BLOCK_VOCABULARY:
            if block != current[index]:
                out.append(current[:index] + (block,) + current[index + 1:])
    if len(current) < MAX_BLOCKS:
        for block in BLOCK_VOCABULARY:
            out.append(current + (block,))
    if len(current) > 1:
        for index in range(len(current)):
            out.append(current[:index] + current[index + 1:])
    return list(dict.fromkeys(out))


def _source(candidate: Candidate) -> str:
    payload = candidate.payload
    return payload.source if isinstance(payload, SlotSource) else str(payload)


def _cost_band(candidate: Candidate) -> str:
    source = _source(candidate)
    width = int(read_literal(source, "D_MODEL") or 64)
    blocks = read_blocks(source) or ()
    factor = sum({"attention": 4, "gru": 3, "tconv": 1, "social": 4,
                  "identity": 0}.get(block, 1) for block in blocks)
    estimate = width * width * max(1, factor)
    return "small" if estimate < 30_000 else "medium" if estimate < 100_000 else "large"


def _reach_band(candidate: Candidate) -> str:
    blocks = read_blocks(_source(candidate)) or ()
    if "social" in blocks and "attention" in blocks:
        return "temporal+social"
    if "social" in blocks:
        return "social"
    if "attention" in blocks or "gru" in blocks:
        return "long-temporal"
    return "local-temporal"


def _mode_band(candidate: Candidate) -> str:
    return str(int(read_literal(_source(candidate), "N_MODES") or 1))


def _context_band(candidate: Candidate) -> str:
    source = _source(candidate)
    enabled = [kind for constant, kind in CONTEXT_CONSTANTS.items()
               if bool(read_literal(source, constant))]
    return "+".join(enabled) if enabled else "trajectory-only"


class OnsiteVruNnDomain:
    """Search candidate source while keeping data access and scoring fixed."""

    name = "onsite-vru-nn"
    long_payload = True

    def __init__(self, *, reference: str | Path,
                 data_root: str | Path | None = None,
                 budget_s: float = 600.0,
                 seeds: Sequence[int] = (0, 1, 2),
                 full_evaluation: bool = True,
                 workspace: str | Path = WORKSPACE) -> None:
        predictor = _pack_module("predictor")
        self.reference = Path(reference)
        self.data_root = Path(data_root) if data_root else predictor._data_dir()
        self.budget_s = float(budget_s)
        self.seeds = tuple(int(seed) for seed in seeds) or (0,)
        self.full_evaluation = bool(full_evaluation)
        self.workspace = Path(workspace)
        self._last_metrics: dict[str, dict[str, float]] = {}
        self._signatures: dict[str, tuple] = {}

    def reference_source(self) -> str:
        return self.reference.read_text(encoding="utf-8")

    def brief(self) -> str:
        # THE WHOLE CONTRACT, IN THE BRIEF, BECAUSE `draft` HAS NOTHING ELSE.
        # The first version named six declarations while `parse` requires
        # eleven and said nothing about `build_model`'s signature, so a
        # filmed run's draft round drafted four candidates that all failed
        # `missing searchable declaration(s)`, and its two debug rounds then
        # repaired `build_model(device)` into `build_model(history, context,
        # classes, device)` - three rounds, twelve model calls, zero
        # candidates measured. `improve` never met the defect because it is
        # handed the reference file and copies its declaration block; a
        # draft is asked to write from scratch and can only satisfy a rule it
        # was told. Every name below is one `parse` or the trainer reads.
        return """\
OnSiteVRU scene forecasting: four observed steps, six predicted steps and up
to five participants.  Maximise objective = w-mAP - 0.05 minADE - 0.02 minFDE
- 0.30 miss-rate on the fixed validation tail.  Test data is inaccessible.

The candidate is ONE complete Python file (imports: math, numpy, torch only).
It MUST define, at module level, exactly this entry point:

    def build_model(history_dim, context_dim, class_count):
        # returns a fresh torch.nn.Module

whose forward(history, context, context_mask, actor_class, actor_mask)
returns trajectory (B,P,K,6,2), logits (B,P,K) and optionally log_scale
(B,P,K,6) or (B,P,K,6,2). history is (B,P,4,history_dim); context is
(B,P,context_dim) or empty when context_dim == 0; actor_class is (B,P) long;
actor_mask is (B,P) bool. TU owns all training epochs, data splits and
budgets; candidate code must not read data or train itself.

It MUST also declare, at module level, ALL of these searchable constants
(the trainer reads them; a file missing any one is refused before it runs):

    BLOCKS = ("tconv", "attention", "social")   # tuple of block names
    D_MODEL = 64
    N_MODES = 10                                 # K, the number of modes
    LOSS_KIND = "hybrid_mixture_nll"   # best_of_k | mixture_nll |
                                       # gaussian_mixture_nll |
                                       # laplace_mixture_nll | hybrid_mixture_nll
                                       # (the *_nll kinds require log_scale)
    DECODER_KIND = "direct"
    CONFIDENCE_KIND = "knn_motion_hit_rate"   # class_frequency |
                                       # class_hit_rate | class_motion_hit_rate |
                                       # knn_motion_hit_rate | ats_class_calibrated
    RESIDUAL_GATE_KIND = "none"        # none | ats_kinematic_residual
    RESIDUAL_GATE_MISS_PENALTY = 0.3
    MOTION_BINS = 5
    CONFIDENCE_SMOOTHING = 16.0
    KNN_NEIGHBORS = 24

Change their VALUES and the architecture freely; do not rename or omit them.
A candidate may use participant class and same-scene neighbour history.  Map,
lane or signal features may only be requested when a corresponding context
array is installed; missing context is never passed off as observed zeros.
"""

    def holdout(self) -> str:
        return ("the OnSiteVRU test tensor and official leaderboard labels; "
                "search fits/calibrates inside the first 80% and scores one "
                "fixed schedule-sized prefix of the final 20% validation tail")

    def keywords(self) -> tuple[str, ...]:
        return ("multimodal trajectory prediction", "motion forecasting",
                "social interaction trajectory", "map based trajectory prediction",
                "trajectory mixture likelihood")

    def directions(self) -> tuple[str, ...]:
        return (
            "A recurrent temporal encoder with social attention across participants.",
            "A temporal convolution stack with explicit finite receptive field.",
            "A Transformer history encoder followed by agent-level attention.",
            "A class-conditioned mixture decoder trained with mixture likelihood.",
            "A direct multi-hypothesis decoder without a kinematic anchor.",
            "A direct Gaussian or Laplace trajectory mixture with learned uncertainty.",
            "An integrated-increment or autoregressive recurrent mode decoder.",
            "A residual decoder around velocity or acceleration anchors.",
            "A context-fusion network, but only for road arrays reported available.",
        )

    def axes(self) -> FeatureAxes:
        return FeatureAxes(
            axes=(Axis("cost", _cost_band), Axis("reach", _reach_band),
                  Axis("modes", _mode_band), Axis("context", _context_band),
                  score_axis(OBJECTIVE, edges=(0.0, 0.3, 0.5, 0.7))),
            objective=OBJECTIVE, minimise=False,
        )

    def parse(self, proposal_text: str) -> Parsed:
        source = str(proposal_text)
        if len(source) > MAX_SOURCE_CHARS:
            raise ValueError(f"candidate source exceeds {MAX_SOURCE_CHARS} characters")
        required = ("BLOCKS", "D_MODEL", "N_MODES", "LOSS_KIND",
                    "DECODER_KIND", "CONFIDENCE_KIND",
                    "RESIDUAL_GATE_KIND", "MOTION_BINS",
                    "CONFIDENCE_SMOOTHING", "KNN_NEIGHBORS",
                    "RESIDUAL_GATE_MISS_PENALTY")
        missing = [name for name in required if read_literal(source, name) is None]
        if missing:
            raise ValueError("candidate is missing searchable declaration(s): "
                             + ", ".join(missing))
        if "def build_model(" not in source:
            raise ValueError("candidate defines no build_model")
        payload = SlotSource(source)
        return Parsed(payload=payload, key=payload.sha(), size=len(source),
                      note=payload.note)

    def render(self, payload: SlotSource) -> str:
        return payload.source

    def initial(self) -> list[SlotSource]:
        try:
            return [SlotSource(self.reference_source(), "declared starting point")]
        except OSError:
            return []

    def enumerate(self, parent: Any) -> list[SlotSource]:
        context_availability = _pack_module("neural").context_availability

        source = parent.source if isinstance(parent, SlotSource) else self.reference_source()
        out: list[SlotSource] = []
        heads = int(read_literal(source, "HEADS") or 1)
        for name, values in {**LITERAL_KNOBS,
                             **OPTIONAL_LITERAL_KNOBS}.items():
            current = read_literal(source, name)
            if current is None:
                continue
            for value in values:
                if value == current:
                    continue
                if name == "D_MODEL" and int(value) % heads:
                    continue
                try:
                    out.append(SlotSource(rewrite_literal(source, name, value),
                                          f"{name} = {value!r}"))
                except ValueError:
                    break
        available = context_availability(self.data_root)
        for constant, kind in CONTEXT_CONSTANTS.items():
            current = bool(read_literal(source, constant))
            values = (False, True) if available[kind] else (False,)
            for value in values:
                if value != current:
                    out.append(SlotSource(rewrite_literal(source, constant, value),
                                          f"{constant} = {value}"))
        blocks = read_blocks(source)
        if blocks:
            out.extend(SlotSource(rewrite_blocks(source, candidate),
                                  "BLOCKS = " + "+".join(candidate))
                       for candidate in block_neighbours(blocks))
        return out

    def cascade(self) -> Cascade:
        stages = [Stage("verify", self._verify, nominal_seconds=5.0),
                  Stage("subset", self._subset, nominal_seconds=30.0)]
        if self.full_evaluation:
            stages.append(Stage("full", self._full,
                                nominal_seconds=self.budget_s))
        return Cascade(stages, minimise=False)

    def _verify(self, payload: SlotSource) -> StageResult:
        started = time.monotonic()
        neural = _pack_module("neural")
        objections = scan(payload.source, CONTRACT)
        if objections:
            return StageResult(False, detail="; ".join(dict.fromkeys(objections)))
        for name, choices in {**LITERAL_KNOBS,
                              **OPTIONAL_LITERAL_KNOBS}.items():
            if name in ("D_MODEL", "DROPOUT", "LEARNING_RATE"):
                continue
            value = read_literal(payload.source, name)
            if value is None:
                continue
            if value not in choices:
                return StageResult(False, detail=f"unsupported {name}={value!r}")
        available = neural.context_availability(self.data_root)
        for constant, kind in CONTEXT_CONSTANTS.items():
            if bool(read_literal(payload.source, constant)) and not available[kind]:
                return StageResult(False, detail=(
                    f"{constant}=True but {kind} context is unavailable"))
        if (read_literal(payload.source, "DECODER_KIND")
                == "ats_kinematic_residual"
                and read_literal(payload.source, "N_MODES") != 10):
            return StageResult(False, detail=(
                "ats_kinematic_residual requires N_MODES=10; its measured "
                "velocity/acceleration anchor family has ten distinct modes"))
        context_dim = 0
        for constant, kind in CONTEXT_CONSTANTS.items():
            if not bool(read_literal(payload.source, constant)):
                continue
            # A REFUSAL AND NOT AN ASSERT. `context_availability` above said
            # this kind is there; `_load_context` can still come back None or
            # raise on a row-count mismatch, and the two disagree exactly when
            # somebody half-installed a context array. An AssertionError here
            # leaves the cascade entirely and kills an unattended search, so
            # the disagreement is scored as this candidate failing to verify -
            # which is what it is - and `python -O` cannot delete it.
            try:
                raw = neural._load_context(
                    self.data_root, kind,
                    len(neural._training_arrays(self.data_root)[0]))
            except ValueError as exc:
                return StageResult(False, detail=(
                    f"{kind} context is declared available but unreadable: "
                    f"{exc}"), seconds=time.monotonic() - started)
            if raw is None:
                return StageResult(False, detail=(
                    f"{kind} context was reported available and then did not "
                    f"load"), seconds=time.monotonic() - started)
            context_dim += min(64, int(np.asarray(raw).reshape(len(raw), -1).shape[1])) + 1
        verdict = verify_slot(
            SlotProposal(name=payload.sha(), source=_probe_source(payload.source)),
            CONTRACT,
            workspace=self.workspace / "probe",
            substitutions={
                "history_dim": neural.HISTORY_DIM,
                "context_dim": context_dim,
                "class_count": neural.CLASS_COUNT,
            },
        )
        if not verdict.ok:
            return StageResult(False, detail="; ".join(verdict.objections),
                               seconds=time.monotonic() - started)
        return StageResult(True, detail=(
            f"source contract, invariants and context_dim={context_dim} verified"),
            seconds=time.monotonic() - started)

    def _score(self, payload: SlotSource, *, screening: bool,
               seeds: Sequence[int]) -> StageResult:
        neural = _pack_module("neural")
        schedule = neural.schedule_for_budget(self.budget_s,
                                              screening=screening)
        metrics: list[dict[str, float]] = []
        signatures: list[tuple] = []
        work = (self.workspace / "runs" / payload.sha()
                / ("subset" if screening else "full"))
        work.mkdir(parents=True, exist_ok=True)
        source_path = (work / "candidate.py").resolve()
        source_path.write_text(payload.source, encoding="utf-8")
        worker = Path(__file__).with_name("onsite_vru_nn_worker.py").resolve()
        for seed in seeds:
            request_path = (work / f"request_seed_{int(seed)}.json").resolve()
            request_path.write_text(json.dumps({
                "source_path": str(source_path),
                "data_root": str(self.data_root.resolve()),
                "seed": int(seed),
                "schedule": {
                    "train_scenes": schedule.train_scenes,
                    "validation_scenes": schedule.validation_scenes,
                    "epochs": schedule.epochs,
                    "batch_size": schedule.batch_size,
                    "calibration_scenes": schedule.calibration_scenes,
                },
            }), encoding="utf-8")
            timeout = max(120, int(self.budget_s * 2 + 60))
            # -P KEEPS THE WORKER'S OWN DIRECTORY OFF sys.path, AND THAT IS
            # NOT HOUSEKEEPING. Python puts a script's directory at
            # sys.path[0], and this worker lives in `TU/search/adapters/`
            # beside `signal.py` - so the stdlib `signal` module resolves to a
            # search adapter, `torch.multiprocessing` fails on
            # `signal.SIGINT`, and every candidate exits 1 with a traceback
            # about a module nobody here imported. The worker inserts the
            # repository root itself, so it never wanted the implicit entry.
            rc, out, err, elapsed, timed_out = run_subprocess(
                [sys.executable, "-P", str(worker), str(request_path)],
                cwd=work, timeout_sec=timeout,
            )
            if timed_out:
                return StageResult(False, detail=(
                    f"candidate seed {seed} exceeded {timeout}s"), seconds=elapsed)
            if rc != 0:
                return StageResult(False, detail=(
                    f"candidate seed {seed} exited {rc}: {err.strip()[:300]}"),
                    seconds=elapsed)
            try:
                response = json.loads(out.strip().splitlines()[-1])
                metrics.append({key: float(value)
                                for key, value in response["metrics"].items()})
                signatures.append(tuple(response.get("signature", ())))
            except (ValueError, KeyError, IndexError) as exc:
                return StageResult(False, detail=(
                    f"candidate seed {seed} returned no readable result: {exc}"))
        values = np.asarray([row[OBJECTIVE] for row in metrics], dtype=float)
        if not len(values) or not np.isfinite(values).all():
            return StageResult(False, detail="candidate produced no finite objective")
        aggregate = {key: float(np.mean([row[key] for row in metrics if key in row]))
                     for key in set.intersection(*(set(row) for row in metrics))}
        aggregate["seed_std"] = float(np.std(values))
        self._last_metrics[payload.sha()] = aggregate
        if signatures:
            self._signatures[payload.sha()] = signatures[0]
        return StageResult(True, float(values.mean()), detail=(
            f"{len(values)} seed(s), {schedule.train_scenes} train scenes, "
            f"{schedule.calibration_scenes or 'auto'} calibration scenes, "
            f"{schedule.validation_scenes} validation scenes, "
            f"{schedule.epochs} fixed epoch(s)"))

    def _subset(self, payload: SlotSource) -> StageResult:
        return self._score(payload, screening=True, seeds=self.seeds[:1])

    def _full(self, payload: SlotSource) -> StageResult:
        return self._score(payload, screening=False, seeds=self.seeds)

    def signature(self, payload: SlotSource) -> tuple:
        return self._signatures.get(payload.sha(), ())

    def improvement_floor(self) -> float:
        try:
            key = self.parse(self.reference_source()).key
            std = self._last_metrics[key]["seed_std"]
        except (KeyError, OSError, ValueError):
            return MIN_IMPROVEMENT
        return max(MIN_IMPROVEMENT, 2.0 * float(std))

    def ablate(self, payload: SlotSource) -> dict[str, float]:
        return {}


__all__ = ["CONTEXT_CONSTANTS", "LITERAL_KNOBS", "MAX_SOURCE_CHARS",
           "OPTIONAL_LITERAL_KNOBS",
           "OBJECTIVE", "OnsiteVruNnDomain", "SlotSource", "block_neighbours",
           "read_blocks", "read_literal", "rewrite_blocks", "rewrite_literal"]
