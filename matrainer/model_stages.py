"""Model stages — the named points of a package's graph an analysis may read.

A package's graph already holds everything between a record and a prediction as named steps and record
entries. A *stage* names one of those entries and says what is there: the picture the network is given
(``model_input``), a feature vector inside it (``latent``), what it answers before it is turned into the
caller's terms (``model_output``), the prediction (``output``). Reading a stage is running the package's own
graph up to that step — the same steps inference runs, so an analysis looks at exactly what the model sees.

* :class:`Stage` and :func:`package_stages` — the stages a package declares (``stages:`` of its package file,
  written by :class:`~matrainer.model_package.PackageModel`);
* :func:`standard_stages` and :func:`complete_stages` — the three standard stages read off the graph's predict
  step, so a config writes only what the graph cannot say;
* :class:`ModelStage` — the op that takes a record to a stage, one step in any graph or stream. A stage that
  gives several samples for one record (``per: detection``, ``per: window``) is also read at another level
  (``per=``): as one RECORD per sample, each derived from the record it was read from, or as ONE sample per
  record, by the rule the stage itself names (``reduce: mean``, ``reduce: deciding``);
* :func:`stage_space_id` — a name for the *space* a stage's data is in: equal for two packages exactly when the
  steps up to the stage, their settings and their weights are equal, so their data may be compared;
* :class:`AnalysisModel` — the same, for a notebook;
* :class:`PoolBoxes` — one feature vector per box, pooled from a feature-map stage: the box level of a detector.

A stage's entry inside the network (a latent, a feature map) is written by the predict step: recordstream's
``ModelPredict`` takes ``taps`` (record entry -> module path) and ``raw`` (the entry of the raw output).
"""

import copy
import hashlib
import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union, cast, get_args

import confluid
import numpy as np
from confluid import configurable
from confluid.fluid import Fluid
from confluid.registry import resolve_class
from loggair import get_logger
from recordstream.flow import FlowStep, parse_flow
from recordstream.flow.subgraph import Subgraph
from recordstream.frames import RECORD_FRAME, frames_of, map_boxes
from recordstream.items import Boxes, Record
from recordstream.ops.structure import BoxesToRecords, box_rows
from recordstream.record_id import box_region, derive

from matrainer.model_package import load_package_graph, package_request, read_package

logger = get_logger(__name__)

#: The stage every package that declares stages must declare: the prediction itself.
OUTPUT_STAGE = "output"
#: The stage names with a fixed meaning. A package may declare others.
STANDARD_STAGES: Tuple[str, ...] = ("model_input", "latent", "feature_map", "model_output", OUTPUT_STAGE)

#: Settings that decide where and how fast a step runs, never what it computes. They are left out of a space id,
#: so the same model on another device is the same space.
SPACE_NEUTRAL_SETTINGS: Tuple[str, ...] = ("device", "batch_size", "num_workers", "workers")

#: The rules a stage may name (``reduce:``) to make ONE sample of the several a record gives there.
StageReduce = Literal["mean", "deciding"]

_STAGE_FIELDS = ("step", "entry", "type", "frame", "per", "reduce")

__all__ = [
    "ANSWER_TYPES",
    "OUTPUT_STAGE",
    "SPACE_NEUTRAL_SETTINGS",
    "STANDARD_STAGES",
    "AnalysisModel",
    "CompareStages",
    "ModelStage",
    "PoolBoxes",
    "Stage",
    "check_stages",
    "comparable",
    "complete_stages",
    "package_stages",
    "stage_space_id",
    "standard_stages",
]


@dataclass(frozen=True)
class Stage:
    """One named point of a package's graph.

    Attributes:
        name: The stage's name (``model_input``, ``latent``, ``output``, or the package's own).
        step: The top-level step of the package's graph whose record holds the stage's data.
        entry: The record entry the data is under.
        type: The item type there (``Image``, ``Embedding``, ``Boxes``), as the package declares it.
        frame: The coordinate frame the data is in (``record``, ``model``); blank when it has none.
        per: What one record gives at the stage: ``record`` (one value), or what there are several of
            (``window``, ``query``, ``detection``).
        reduce: For a stage that gives several: the rule that makes ONE sample of them for a reader that wants
            one per record (:data:`StageReduce`: ``mean``, ``deciding``). Blank when the stage names none.
        more: Whatever else the package wrote for the stage (a feature map's ``stride``).
    """

    name: str
    step: str
    entry: str
    type: str = ""
    frame: str = ""
    per: str = "record"
    reduce: str = ""
    more: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """The stage as its package file writes it (blank fields left out)."""
        written: Dict[str, Any] = {"step": self.step, "entry": self.entry}
        for name in ("type", "frame"):
            if getattr(self, name):
                written[name] = getattr(self, name)
        written["per"] = self.per
        if self.reduce:
            written["reduce"] = self.reduce
        written.update(self.more)
        return written


def check_stages(stages: Optional[Mapping[str, Any]], steps: Sequence[str], *, owner: str) -> Dict[str, Stage]:
    """``stages`` as written in a config or a package file, checked against the graph's ``steps``.

    Args:
        stages: Stage name -> ``{step, entry, type, frame, per, reduce, ...}``. ``None`` or empty = no stages.
        steps: The names of the graph's top-level steps.
        owner: Who asks, as a refusal names it.

    Raises:
        ValueError: a stage that is no mapping, names no step of the graph, names no entry, names a ``reduce``
            that is no rule or has nothing to reduce (``per: record``), or stages without :data:`OUTPUT_STAGE`.
    """
    found: Dict[str, Stage] = {}
    if not stages:
        return found
    for name, written in stages.items():
        if not isinstance(written, Mapping):
            raise ValueError(f"{owner}: stage {name!r} must be a mapping of step, entry, …; got {written!r}")
        step, entry = str(written.get("step") or ""), str(written.get("entry") or "")
        if step not in steps:
            raise ValueError(
                f"{owner}: stage {name!r} names the step {step!r}, which is not a top-level step of the graph "
                f"(the steps are: {list(steps)})"
            )
        if not entry:
            raise ValueError(f"{owner}: stage {name!r} names no `entry` — the record entry its data is under")
        per, reduce = str(written.get("per") or "record"), str(written.get("reduce") or "")
        if reduce and reduce not in get_args(StageReduce):
            raise ValueError(
                f"{owner}: stage {name!r} declares `reduce: {reduce}`, which is no rule — write `reduce: mean` "
                "(the mean of the stage's samples) or `reduce: deciding` (the sample that scores highest)"
            )
        if reduce and per == "record":
            raise ValueError(
                f"{owner}: stage {name!r} declares `reduce: {reduce}` and gives one value per record (`per: "
                "record`), so there is nothing to reduce — leave `reduce` out, or say what the stage gives several "
                "of (`per: window`, `per: detection`)"
            )
        found[str(name)] = Stage(
            name=str(name),
            step=step,
            entry=entry,
            type=str(written.get("type") or ""),
            frame=str(written.get("frame") or ""),
            per=per,
            reduce=reduce,
            more={key: value for key, value in written.items() if key not in _STAGE_FIELDS},
        )
    if OUTPUT_STAGE not in found:
        raise ValueError(f"{owner}: the stages {list(found)} lack {OUTPUT_STAGE!r} — every staged package has one")
    return found


class _Prediction(NamedTuple):
    """What a predict step of one kind writes: its prediction's item type, what the step appends to ``output`` for
    the prediction's entry, what one record gives there, and its raw output's item type where the kind fixes one."""

    type: str
    suffix: str
    per: str
    raw_type: str


#: Per ``kind`` of predict step (recordstream's ``ModelPredict``). A step of another kind says none of it.
_PREDICTIONS: Dict[str, _Prediction] = {
    "classification": _Prediction("Label", "", "record", ""),
    "detection": _Prediction("Boxes", "", "detection", "Boxes"),
    "segmentation": _Prediction("Mask", "_mask", "record", ""),
    "restoration": _Prediction("Image", "", "record", ""),
    "embedding": _Prediction("Embedding", "", "record", ""),
}


def _runs_a_model(op: Any) -> bool:
    """Whether ``op`` — a step's op, or its class — is a network step: one that gives its model (``loaded_model``)
    and runs it on a batch (``forward``), as recordstream's ``ModelPredict`` does."""
    return callable(getattr(op, "forward", None)) and callable(getattr(op, "loaded_model", None))


def _setting(marker: Fluid, cls: Any, name: str) -> str:
    """A text setting of a step's op as the graph writes it: the marker's value, else the constructor's default.
    Blank for a value that is no text there (a reference to another key, not yet read)."""
    parameter = inspect.signature(cls).parameters.get(name)
    value = marker.kwargs.get(name, parameter.default if parameter is not None else "")
    return value if isinstance(value, str) else ""


def _source_step(steps: Sequence[FlowStep], place: int) -> Optional[str]:
    """The step whose record step ``place`` is handed: its ``from:`` step, else the step before it; ``None`` for a
    first step, which is handed the record itself."""
    return steps[place].from_ or (steps[place - 1].name if place else None)


#: Where the step's name ends in a ``bind:`` reference (``step``, ``step.attr``, ``step[key]``).
_AFTER_THE_STEP = re.compile(r"[.\[]")


def _steps_needed(steps: Sequence[FlowStep], result: str, binds: bool = True) -> Set[str]:
    """The steps that decide the record step ``result`` gives, itself included.

    A step's record comes from its ``from:`` step, else the step before it, and every ``merge_from:`` step
    (recordstream's rule). With ``binds``, the steps a value is bound from count too (``bind: {param:
    step[key]}``): none of their entries is in the record, and each of them decides it.
    """
    places = {step.name: place for place, step in enumerate(steps)}
    needed: Set[str] = set()
    pending = [result]
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        needed.add(name)
        step = steps[places[name]]
        source = _source_step(steps, places[name])
        pending += ([source] if source else []) + list(step.merge_from)
        if binds:
            pending += [_AFTER_THE_STEP.split(reference, maxsplit=1)[0] for reference in step.bind.values()]
    return needed


def standard_stages(flow: Any, outputs: Any = "") -> Dict[str, Dict[str, Any]]:
    """The standard stages a graph's predict step gives, read off the graph as written.

    A step's role is its op: the step whose op runs a model (it has ``forward`` and ``loaded_model``, as
    recordstream's ``ModelPredict`` does) is the network step, the steps before it prepare its input and the
    steps after it finish its answer. From that one step:

    * ``model_input`` — the entry it reads (``key``), at the step it reads it from;
    * ``model_output`` — the entry of its raw output (``raw``), at the step itself, when it writes one;
    * ``output`` — the entry of its prediction (``output``), at the step the graph returns.

    ``type`` and ``per`` are given where the step's ``kind`` fixes them (a detection's ``Boxes``, one row per
    ``detection``). The graph does not say a stage's ``frame``, nor what the network's input is.

    Nothing is built and no weights are read: the ops are the document's markers, their classes looked up. A
    graph whose returned step has no network step on its lineage, or several, gives no stages; so does a graph
    that cannot be parsed, which the package's first run refuses in its own words.

    Args:
        flow: The graph's ``flow:`` mapping, its ops unbuilt (``confluid.load(..., until="document")``).
        outputs: The graph's ``outputs:`` — the step it returns; blank = its last step.

    Example::

        document = confluid.load("config/model.yaml", until="document")
        standard_stages(document["flow"], document["outputs"])["model_input"]    # {'step': 'prepare', 'entry': …}
    """
    if isinstance(outputs, (list, tuple)):
        if len(outputs) != 1:
            return {}
        outputs = outputs[0]
    try:
        steps, result = parse_flow(flow, str(outputs or ""), build=False)
    except (TypeError, ValueError) as refusal:
        logger.debug(f"standard_stages: the graph cannot be parsed, so no stage is read off it ({refusal})")
        return {}
    places = {step.name: place for place, step in enumerate(steps)}
    lineage = _steps_needed(steps, result, binds=False)  # the steps whose entries the returned record holds
    networks: List[Tuple[str, Fluid, Any]] = []  # the step, its op's marker, the op's class
    for step in steps:
        marker = step.op
        if step.name in lineage and isinstance(marker, Fluid):
            cls = resolve_class(marker.target)
            if _runs_a_model(cls):
                networks.append((step.name, marker, cls))
    if len(networks) != 1:
        return {}
    network, marker, cls = networks[0]
    prediction = _PREDICTIONS.get(_setting(marker, cls, "kind"), _Prediction("", "", "record", ""))
    found: Dict[str, Dict[str, Any]] = {}
    read, key = _source_step(steps, places[network]), _setting(marker, cls, "key")
    if read and key:
        found["model_input"] = {"step": read, "entry": key}
    raw = _setting(marker, cls, "raw")
    if raw:
        found["model_output"] = {"step": network, "entry": raw, "type": prediction.raw_type, "per": prediction.per}
    output = _setting(marker, cls, "output")
    if output:
        entry = output + prediction.suffix
        found[OUTPUT_STAGE] = {"step": result, "entry": entry, "type": prediction.type, "per": prediction.per}
    return found


def complete_stages(stages: Optional[Mapping[str, Any]], flow: Any, outputs: Any = "") -> Dict[str, Any]:
    """``stages`` as a config writes them, completed from the graph it is written for.

    Each standard stage the graph's predict step gives (:func:`standard_stages`) with the written fields laid over
    it — what is written wins, field by field — and every other written stage as it is. They come in the order a
    record meets them: the standard names first (:data:`STANDARD_STAGES`), the package's own after, as written.

    Args:
        stages: Stage name -> the fields the config writes; ``None`` or empty = none written.
        flow: The graph's ``flow:`` mapping, its ops unbuilt.
        outputs: The graph's ``outputs:``.

    Example::

        complete_stages({"model_input": {"type": "Image"}}, document["flow"], document["outputs"])
        # {'model_input': {'step': 'prepare', 'entry': 'model_input', 'type': 'Image'}, 'output': {…}}
    """
    found: Dict[str, Any] = dict(standard_stages(flow, outputs))
    for name, written in (stages or {}).items():
        read = found.get(str(name))
        if isinstance(read, dict) and isinstance(written, Mapping):
            written = {**read, **written}
        found[str(name)] = written
    order = {name: place for place, name in enumerate(STANDARD_STAGES)}
    return dict(sorted(found.items(), key=lambda stage: order.get(stage[0], len(order))))


def package_stages(path: str) -> Dict[str, Stage]:
    """The stages the package at ``path`` declares, by name; empty for a package that declares none.

    Example::

        package_stages("runs/a/package")["latent"].entry     # 'latent'
    """
    info = read_package(path)
    written = info.get("stages") or {}
    steps = sorted({str(stage.get("step")) for stage in written.values() if isinstance(stage, Mapping)})
    return check_stages(written, steps, owner="package_stages")


def _stage(path: str, name: str, owner: str) -> Stage:
    stages = package_stages(path)
    if name not in stages:
        declared = list(stages) or "none"
        raise ValueError(f"{owner}: the package {path} declares no stage {name!r} (its stages: {declared})")
    return stages[name]


def _plain(node: Any) -> Any:
    """A document's markers as plain data, for hashing: each marker its target and its settings, the settings
    that never change what is computed (:data:`SPACE_NEUTRAL_SETTINGS`) left out."""
    if isinstance(node, Fluid):
        target = node.target if isinstance(node.target, str) else getattr(node.target, "__qualname__", str(node.target))
        kwargs = {key: _plain(value) for key, value in node.kwargs.items() if key not in SPACE_NEUTRAL_SETTINGS}
        return {"!class": target, **kwargs}
    if isinstance(node, Mapping):
        return {str(key): _plain(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [_plain(value) for value in node]
    return node


def stage_space_id(path: str, stage: str, overrides: Optional[Mapping[str, Any]] = None) -> str:
    """A name for the space the data of ``stage`` is in.

    Two packages give the same id exactly when the steps that decide the stage's record — the steps it comes
    from and the steps a value is bound from — their settings and the weights they load are the same,
    whatever comes AFTER the stage's step, and wherever the packages are. Data of two stages may be compared,
    and kept under one name, only when their ids are equal.

    The id is read off the graph as written: nothing is built and no weights are read, whatever the stage.

    Args:
        path: The package folder.
        stage: The stage's name.
        overrides: The overrides the package is run with; they are part of the id.
    """
    found = _stage(path, stage, "stage_space_id")
    _, info, request = package_request(path, overrides, owner="stage_space_id")
    for slot, entry in (info.get("weights") or {}).items():
        request[slot] = f"sha256:{entry.get('sha256')}"  # the file's content, not where this machine keeps it
    flow = confluid.load(request, until="document")["flow"]
    steps, _ = parse_flow(flow, found.step, build=False)
    hashed = {name: _plain(flow[name]) for name in _steps_needed(steps, found.step)}
    text = json.dumps({"steps": hashed, "entry": found.entry}, sort_keys=True, default=str)
    return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


def _as_written(path: str, overrides: Optional[Mapping[str, Any]], owner: str) -> Dict[str, Any]:
    """The package's graph as written — its weights in their slots, ``overrides`` last, every marker carrying its
    final settings — with nothing built and no weights read (confluid's ``settled`` stage of the one request
    :func:`~matrainer.model_package.package_request` makes)."""
    _, _, request = package_request(path, overrides, owner=owner)
    settled: Dict[str, Any] = confluid.load(request, until="settled")
    return settled


def _up_to(flow: Mapping[str, Any], step: str) -> Subgraph:
    """The steps of ``flow`` that step ``step`` needs (:func:`_steps_needed`), as a subgraph returning its record.

    A subgraph runs every step it holds, so the steps after ``step`` and the branches beside it are left out:
    they would run for every record and their result be thrown away."""
    steps, _ = parse_flow(flow, step, build=False)
    needed = _steps_needed(steps, step)
    return Subgraph(steps={name: value for name, value in flow.items() if name in needed}, result=step)


def _row_count(value: Any) -> Optional[int]:
    """How many rows ``value`` holds — its length — or ``None`` for a value that has none (a number, a text, a
    label)."""
    if isinstance(value, (str, bytes)):
        return None
    try:
        return len(value)
    except TypeError:
        return None


def _samples(value: Any, stage: Stage, path: str) -> List[Any]:
    """The samples one record gives at a stage of several, one per row of the stage's value.

    A ``Boxes`` gives each box as a one-row ``Boxes`` (recordstream's ``box_rows``, what a box's record holds
    there); an array or a list gives its rows; a mapping of arrays — a model's own answer — gives a mapping of
    each array's row, so every value of it must hold one row per sample.
    """
    said = f"ModelStage: stage {stage.name!r} of {path} is declared `per: {stage.per}`, and its entry {stage.entry!r}"
    if isinstance(value, Boxes):
        return list(box_rows(value))
    if isinstance(value, Mapping):
        counts = {str(name): _row_count(one) for name, one in value.items()}
        count = next(iter(counts.values()), None)
        if count is None or any(held != count for held in counts.values()):
            raise ValueError(
                f"{said} is a mapping whose values hold {counts} row(s) — every value of a mapping holds one row "
                f"per {stage.per}"
            )
        return [{name: one[place] for name, one in value.items()} for place in range(count)]
    count = _row_count(value)
    if count is None:
        raise ValueError(
            f"{said} holds a {type(value).__name__}, which has no rows — one row per {stage.per} is read from a "
            "Boxes, an array, a list, or a mapping of arrays. A stage that gives one value declares `per: record`"
        )
    return [value[place] for place in range(count)]


def _sample_records(result: Record, stage: Stage, path: str) -> List[Record]:
    """A record per sample of the stage, each derived from ``result`` (recordstream's ``derive``): the sample under
    the stage's entry, the id ``<record id>@<entry>.<place>`` (``box_region``) and ``result``'s id as ``parent_id``.

    A set of boxes is made records by recordstream's ``BoxesToRecords``, the one step that makes a record per box.
    """
    value = result[stage.entry]
    if isinstance(value, Boxes):
        made: List[Record] = BoxesToRecords(boxes=stage.entry, output=stage.entry)(result)
        return made
    rows = _samples(value, stage, path)
    return [derive(result, box_region(stage.entry, place), {stage.entry: row}) for place, row in enumerate(rows)]


def _reduced(value: Any, stage: Stage, path: str) -> Any:
    """The ONE sample the stage's rule (``reduce:``) makes of the several a record gives; ``None`` when it gives none.

    * ``mean`` — the mean of the samples: of an array's rows, or of each array of a mapping. Boxes have no mean.
    * ``deciding`` — the sample the model's answer was decided on: the one that scores highest, the first of
      several that tie (a detector's best detection, a voting classifier's winning window). The scores are the
      value's own: a ``Boxes``' ``scores``, or the ``scores`` of a mapping of arrays. A value without scores is
      refused.
    """
    samples = _samples(value, stage, path)
    if not samples:
        return None
    said = (
        f"ModelStage: stage {stage.name!r} of {path} declares `reduce: {stage.reduce}`, and its entry {stage.entry!r}"
    )
    if stage.reduce == "mean":
        if isinstance(value, Boxes):
            raise ValueError(
                f"{said} holds a Boxes — the mean of several boxes is no box of the picture. Declare `reduce: "
                "deciding` (the box that scores highest)"
            )
        if isinstance(value, Mapping):
            return {name: _as_array(one).mean(axis=0) for name, one in value.items()}
        return _as_array(value).mean(axis=0)
    scores = value.scores if isinstance(value, Boxes) else value.get("scores") if isinstance(value, Mapping) else None
    if scores is None:
        raise ValueError(
            f"{said} ({_a(type(value).__name__)}) carries no scores to decide by — the deciding sample is the one "
            "that scores highest, read from a Boxes' `scores` or from the `scores` of a mapping of arrays. Declare "
            "`reduce: mean` for a stage of plain rows"
        )
    return samples[int(np.argmax(_as_array(scores).reshape(-1)))]


@configurable(category="op", group="model")
def _a(name: str) -> str:
    """``name`` with its article: ``an Embedding``, ``a ndarray``."""
    return f"{'an' if name[:1] in 'AEIOU' else 'a'} {name}"


def _typed(value: Any, stage: Stage) -> Any:
    """``value`` as the item type ``stage`` names: a plain array a step wrote, given the type the stage says it is
    (``type: FeatureMap``, with the stage's ``stride``) — recordstream's array items only. A value that already is
    an item, a tensor, and a type that is no array item (``Label``, ``Boxes``) are left as they are."""
    if not stage.type or type(value) is not np.ndarray:
        return value
    from recordstream.items import NDArrayItem, get_item_type

    try:
        cls = get_item_type(stage.type)
    except KeyError:
        return value
    if not (isinstance(cls, type) and issubclass(cls, NDArrayItem)):
        return value
    return cls(value, **{name: stage.more[name] for name in cls._item_attrs if name in stage.more})


class ModelStage:
    """Take a record to a stage of a model package: the package's graph, run up to the stage's step.

    The record that comes back is the package's own record at that step, so it holds the stage's entry and
    everything the earlier steps wrote. The entry is what the stage says it is: an array a step wrote plainly comes
    back as the recordstream item the stage's ``type`` names (an ``Embedding``, a ``FeatureMap`` with its stride).
    Only the steps the stage needs are built and run — the steps its record comes from and the steps a value is
    bound from — so a stage before the network neither reads the weights nor runs the model. The package is read
    on first use and again when a setting changes.

    A stage that gives several samples for one record (its ``per``: a detector's detections, a windowing model's
    windows) is read at one of three levels (``per``):

    * as its step wrote it (blank) — one record, the several in one entry;
    * one RECORD per sample (the stage's own ``per``) — each derived from the record it was read from
      (recordstream's ``derive``; for a set of boxes, its ``BoxesToRecords``): it holds the sample under the stage's
      entry, the id ``<record id>@<entry>.<place>`` and that record's id as ``parent_id``, and nothing else of it.
      The op then makes several records of one, so the steps after it run once per sample and the record must
      carry its id;
    * ONE sample per record (``record``) — by the rule the STAGE names (``reduce: mean``, ``reduce: deciding``),
      never one the reader picks, so every reader gets the same sample. The record keeps its id and its other
      entries; a record that gives no sample is dropped.

    Args:
        path: The package folder (``$VAR`` and ``~`` expanded).
        to: The stage to stop at (``model_input``, ``latent``, ``output``, or one of the package's own).
        overrides: Dotted keys into the package's graph and their values, as ``ModelPackage`` takes them.
        output: The entry the stage's data is ALSO written under; blank keeps the package's own entry only.
        per: The level the stage is read at: blank (default) = as its step wrote it; ``record`` = one sample per
            record, by the stage's ``reduce`` rule where it gives several; the stage's own ``per`` (``detection``,
            ``window``) = one record per sample. Anything the stage does not give is refused, naming what it gives.

    Example::

        - !class:matrainer.model_stages.ModelStage
          path: $PROJECT_ROOT/runs/a/package
          to: latent
          output: embedding
    """

    def __init__(
        self,
        path: str = "",
        to: str = OUTPUT_STAGE,
        overrides: Optional[Dict[str, Any]] = None,
        output: str = "",
        per: str = "",
    ) -> None:
        self.path = path
        self.to = to
        self.overrides: Dict[str, Any] = dict(overrides) if overrides else {}
        self.output = output
        self.per = per
        self._inner: Optional[Subgraph] = None
        self._stage: Optional[Stage] = None
        self._loaded_with: Optional[Tuple[str, str, Dict[str, Any]]] = None
        # The package's flow already built, handed in by an AnalysisModel that reads several stages of it.
        self._shared: Optional[Mapping[str, Any]] = None

    def _ready(self) -> Tuple[Subgraph, Stage]:
        wanted = (self.path, self.to, self.overrides)
        if self._inner is None or self._stage is None or self._loaded_with != wanted:
            stage = _stage(self.path, self.to, "ModelStage")
            flow = self._shared
            if flow is None:
                # Built here, and only the steps the stage needs: a step that is left out reads no weights.
                written = _as_written(self.path, self.overrides, "ModelStage")
                steps, _ = parse_flow(written["flow"], stage.step, build=False)
                needed = _steps_needed(steps, stage.step)
                kept = {name: value for name, value in written["flow"].items() if name in needed}
                flow = confluid.load({**written, "flow": kept})["flow"]
            self._inner = _up_to(flow, stage.step)
            self._stage = stage
            self._loaded_with = (self.path, self.to, copy.deepcopy(self.overrides))
            logger.debug(f"ModelStage: loaded {self.path} up to {stage.step!r} ({self.to})")
        return self._inner, self._stage

    @property
    def stage(self) -> Stage:
        """The stage this op stops at, as the package declares it."""
        return self._ready()[1]

    @property
    def space_id(self) -> str:
        """The space the stage's data is in (:func:`stage_space_id`)."""
        return stage_space_id(self.path, self.to, self.overrides)

    @property
    def EXPANDS(self) -> bool:
        """Whether this op makes several records of one (recordstream's one-to-many ops): it does exactly when it
        is asked for a stage's several, one record per sample."""
        return self.per not in ("", "record")

    def _refuse_what_the_stage_does_not_give(self, stage: Stage) -> None:
        """``per`` asks for a level the stage has not: another kind of several than its own, or one sample of its
        several when it names no rule that makes one."""
        if self.per in ("", stage.per):
            return
        said = f"ModelStage: stage {self.to!r} of {self.path} gives one sample per {stage.per}"
        if stage.per == "record":
            raise ValueError(f"{said}, not per {self.per} — leave `per` out, or write `per: record`")
        if self.per != "record":
            raise ValueError(
                f"{said}, not per {self.per} — read it with `per: {stage.per}` (a record per {stage.per}), `per: "
                "record` (one sample per record, by the stage's `reduce:` rule), or leave `per` out (the stage as "
                "its step wrote it)"
            )
        if not stage.reduce:
            raise ValueError(
                f"{said} and names no rule that makes one of them — declare `reduce: mean` or `reduce: deciding` "
                "for the stage where the package is written (PackageModel's `stages:`), or read it with `per: "
                f"{stage.per}` (a record per {stage.per})"
            )

    def __call__(self, record: Record) -> Any:  # a record or None; a list of records when `per` asks for several
        """The package's record at the stage's step; ``None`` = a step before it dropped the record, or the record
        gives no sample where one per record was asked. Asked for a stage's several (``per``), the list of their
        records instead — empty for a record that gives none."""
        inner, stage = self._ready()
        self._refuse_what_the_stage_does_not_give(stage)
        result = inner(record)
        if result is None:
            return None
        if stage.entry not in result:
            raise KeyError(
                f"ModelStage: stage {self.to!r} of {self.path} says its data is under {stage.entry!r}, and step "
                f"{stage.step!r} wrote no such entry (it holds: {sorted(result)})"
            )
        typed = _typed(result[stage.entry], stage)
        if typed is not result[stage.entry]:
            result = {**result, stage.entry: typed}
        names = [stage.entry] + ([self.output] if self.output and self.output != stage.entry else [])
        if stage.per != "record" and self.per == stage.per:
            made = _sample_records(result, stage, self.path)
            return [{**one, **dict.fromkeys(names, one[stage.entry])} for one in made]
        if stage.per != "record" and self.per == "record":
            sample = _reduced(result[stage.entry], stage, self.path)
            if sample is None:
                logger.debug(f"ModelStage: a record gives no {stage.per} at stage {self.to!r}, so it has no sample")
                return None
            return {**result, **dict.fromkeys(names, sample)}
        if self.output and self.output != stage.entry:
            result = {**result, self.output: result[stage.entry]}
        return result

    def __getstate__(self) -> Dict[str, Any]:
        """Pickled (a worker process) without the loaded graph: the worker reads the package itself."""
        state = dict(self.__dict__)
        state["_inner"] = None
        state["_stage"] = None
        state["_loaded_with"] = None
        state["_shared"] = None
        return state


class AnalysisModel:
    """A model package read by its stages — :class:`ModelStage` for a notebook.

    Args:
        path: The package folder.
        overrides: Dotted keys into the package's graph and their values.

    Example::

        model = AnalysisModel("runs/a/package")
        model.stages()["latent"].type
        vectors = model.transform(records, to="latent")
    """

    def __init__(self, path: str, overrides: Optional[Dict[str, Any]] = None) -> None:
        self.path = path
        self.overrides: Dict[str, Any] = dict(overrides) if overrides else {}
        self._ops: Dict[Tuple[str, str], ModelStage] = {}  # by the stage and the level it is read at
        self._settled: Optional[Dict[str, Any]] = None
        self._built: Optional[Mapping[str, Any]] = None

    def _written(self) -> Dict[str, Any]:
        """The package's graph as written, read once: every marker with its final settings, nothing built."""
        if self._settled is None:
            self._settled = _as_written(self.path, self.overrides, "AnalysisModel")
        return self._settled

    def _flow(self) -> Mapping[str, Any]:
        """The package's graph built ONCE for every stage this model reads, so its weights are read once."""
        if self._built is None:
            self._built = load_package_graph(self.path, self.overrides, owner="AnalysisModel").document["flow"]
        return self._built

    def stages(self) -> Dict[str, Stage]:
        """The stages the package declares, by name."""
        return package_stages(self.path)

    def space_id(self, to: str) -> str:
        """The space the data of stage ``to`` is in."""
        return stage_space_id(self.path, to, self.overrides)

    def _op(self, to: str, per: str = "") -> ModelStage:
        if (to, per) not in self._ops:
            op = ModelStage(path=self.path, to=to, overrides=self.overrides, per=per)
            op._shared = self._flow()
            self._ops[to, per] = op
        return self._ops[to, per]

    def transform(self, records: Union[Record, Sequence[Record]], to: str = OUTPUT_STAGE, per: str = "") -> Any:
        """The data of stage ``to`` for one record, or for each of several (a dropped record gives ``None``).

        Args:
            records: One record, or a sequence of records.
            to: The stage to read.
            per: The level it is read at, as :class:`ModelStage` takes it: blank = the stage's data as its step
                wrote it; ``record`` = ONE sample per record, by the stage's ``reduce`` rule where it gives
                several (``None`` for a record that gives none); the stage's own ``per`` = the list of a record's
                samples, what the records :class:`ModelStage` makes of them hold.
        """
        op = self._op(to, per)
        entry = op.stage.entry

        def one(record: Record) -> Any:
            result = op(record)
            if isinstance(result, list):
                return [made[entry] for made in result]
            return None if result is None else result[entry]

        if isinstance(records, Mapping):
            return one(dict(records))
        return [one(record) for record in records]

    def _network(self, to: str, owner: str) -> Tuple[Any, Stage]:
        """The op of the step that writes stage ``to``, when it is a network step: one that gives its model
        (``loaded_model``) and runs it on a batch (``forward``), as recordstream's ``ModelPredict`` does."""
        inner, stage = self._op(to)._ready()
        op = next((step.op for step in inner.flow_steps if step.name == stage.step), None)
        if not _runs_a_model(op):
            raise ValueError(
                f"{owner}: stage {to!r} of {self.path} is written by step {stage.step!r}, a "
                f"{type(op).__name__}, which holds no network — only a network step (ModelPredict) has one. "
                f"The network's stages here: {self._network_stages() or 'none'}"
            )
        return op, stage

    def _network_stages(self) -> List[str]:
        """The stages a network step writes from inside its model: its raw output and its taps."""
        return sorted({to for _, to in self.gradient_paths()})

    def gradient_paths(self) -> List[Tuple[str, str]]:
        """Every ``(from, to)`` pair of stages :meth:`forward` runs: ``from`` is what a network step reads,
        ``to`` what that step's model gives — its raw output or a tapped module's.

        The pairs are read off the graph as written — each step's ``key``, ``raw`` and ``taps`` settings: nothing
        is built and no weights are read. Whether the network itself keeps gradients (a compiled one does not)
        shows when :meth:`forward` runs it, which refuses if it kept none.
        """
        stages = self.stages()
        if not stages:
            return []
        paths: List[Tuple[str, str]] = []
        steps, _ = parse_flow(self._written()["flow"], build=False)
        markers = {step.name: step.op for step in steps}
        for to, stage in stages.items():
            marker = markers.get(stage.step)
            cls = resolve_class(marker.target) if isinstance(marker, Fluid) else None
            if not isinstance(marker, Fluid) or not callable(getattr(cls, "forward", None)):
                continue
            taps = marker.kwargs.get("taps")
            if stage.entry != _setting(marker, cls, "raw") and stage.entry not in (taps or {}):
                continue
            key = _setting(marker, cls, "key")
            paths.extend((start, to) for start, read in stages.items() if read.entry == key)
        return paths

    def internal_model(self, stage: str = "") -> Any:
        """The model of the package's network step, as inference runs it: built, its weights loaded, in eval mode,
        on the step's device. For a torch package it is the ``nn.Module`` — what an attribution library asks for.
        It is the object :meth:`forward` and :meth:`transform` run, never a copy.

        Args:
            stage: Blank (default) = the network step on the way to the package's output, wherever the output
                itself is written (a step after the network may hold it). A stage's name = the model of the step
                that writes that stage (``model_output``, ``latent``, …): the way to say which, for a package
                with several network steps.
        """
        owner = "AnalysisModel.internal_model"
        if stage:
            return self._network(stage, owner)[0].loaded_model()
        steps = self._op(OUTPUT_STAGE)._ready()[0].flow_steps
        networks = [step for step in steps if _runs_a_model(step.op)]
        if len(networks) != 1:
            names = [step.name for step in networks]
            found = (
                f"has {len(networks)} network steps on the way to its output ({names})"
                if networks
                else f"has no network step on the way to its output (its steps there: {[step.name for step in steps]})"
            )
            raise ValueError(
                f"{owner}: the package {self.path} {found} — a network step is one whose op gives its model and "
                f"runs it (ModelPredict). Name a stage the step you mean writes: {self._network_stages() or 'none'}"
            )
        return cast(Any, networks[0].op).loaded_model()

    def forward(self, x: Any, from_: str = "model_input", to: str = "model_output", gradients: bool = True) -> Any:
        """The network step alone: a batch at stage ``from_`` in, the model's tensors at stage ``to`` out.

        Nothing is converted on the way in or out, so with ``gradients`` the result may be differentiated with
        respect to ``x`` — what a saliency map or Integrated Gradients needs. The batch is what the model
        itself takes: the stage's value for several records stacked (a list of tensors for a detector).

        Args:
            x: The batch at ``from_``, in the model's own form.
            from_: The stage the network step reads.
            to: A stage the step's model gives: its raw output (``model_output``) or a tapped module's
                (``latent``, ``feature_map``). The prediction (``output``) is made from the raw output by a
                conversion that keeps no gradients, and is refused.
            gradients: Keep the forward's graph. Off runs it as a prediction does.

        Example::

            x = torch.stack([model.transform(r, to="model_input") for r in records]).requires_grad_()
            logits = model.forward(x)
            logits[:, 1].sum().backward()       # x.grad: what moved class 1
        """
        owner = "AnalysisModel.forward"
        op, stage = self._network(to, owner)
        read = _stage(self.path, from_, owner)
        if read.entry != getattr(op, "key", None):
            raise ValueError(
                f"{owner}: step {stage.step!r} reads its batch from the entry {getattr(op, 'key', None)!r}, and "
                f"stage {from_!r} is the entry {read.entry!r} — there is more than the network between "
                f"them. The paths this package has: {self.gradient_paths() or 'none'}"
            )
        taps = getattr(op, "taps", None) or {}
        if stage.entry != getattr(op, "raw", "") and stage.entry not in taps:
            raise ValueError(
                f"{owner}: stage {to!r} is the entry {stage.entry!r}, which step {stage.step!r} makes from its "
                f"model's output by a conversion that keeps no gradients. The paths this package has: "
                f"{self.gradient_paths() or 'none'}"
            )
        out, tapped = op.forward(x, gradients=gradients)
        result = tapped[stage.entry] if stage.entry in taps else out
        if gradients and not _keeps_gradients(result):
            raise ValueError(
                f"{owner}: the network of step {stage.step!r} ({type(op.loaded_model()).__name__}) gave stage "
                f"{to!r} without a gradient graph — it is not a torch network that can be differentiated. Pass "
                "gradients=False to run it as a prediction does."
            )
        return result


def _keeps_gradients(value: Any) -> bool:
    """Whether ``value`` — a tensor, or a mapping or sequence of them — came with a gradient graph."""
    if isinstance(value, Mapping):
        return any(_keeps_gradients(one) for one in value.values())
    if isinstance(value, (list, tuple)):
        return any(_keeps_gradients(one) for one in value)
    return getattr(value, "grad_fn", None) is not None


#: How the cells a box covers become one vector.
BoxPool = Literal["mean", "max"]


def _as_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


@configurable(category="op", group="model")
class PoolBoxes:
    """One feature vector per box: a feature map pooled over each box's cells.

    A detector's features belong to the whole picture. This op gives a box its own vector by pooling the
    map over the cells the box covers — for ANY boxes: the labelled ones (every labelled object gets a
    vector, also one the detector missed) or the detector's own.

    The boxes are taken from the frame they are stated in to the frame the network was given by the
    mappings the record carries (``recordstream.frames``), then divided by ``stride``. When the record
    carries no mapping into ``frame``, the two frames are taken to be the same one only if the boxes'
    ``canvas`` fits the map; otherwise the op refuses, since a guess would pool the wrong cells.

    A box covers every cell it overlaps, and at least the cell under its centre. A box wholly outside the
    map gets a row of ``nan``.

    Args:
        features: The record entry holding the feature map, ``[C, H, W]``.
        boxes: The record entry holding the boxes: a ``Boxes``, or an ``[N, 4]`` array of ``[x0, y0, x1, y1]``.
        output: The record entry the ``[N, C]`` vectors are written under, row ``i`` for box ``i``.
        stride: How many pixels of the network's input one cell of the map covers.
        frame: The frame the network's input is in (the frame name the resizing step wrote).
        boxes_frame: The frame the boxes are stated in.
        pool: How a box's cells become one vector: ``mean`` or ``max``.

    Example::

        - !class:matrainer.model_stages.ModelStage {path: runs/a/package, to: feature_map}
        - !class:matrainer.model_stages.PoolBoxes {features: feature_map, boxes: target, stride: 32}
    """

    def __init__(
        self,
        features: str = "feature_map",
        boxes: str = "target",
        output: str = "box_latent",
        stride: int = 0,
        frame: str = "model",
        boxes_frame: str = RECORD_FRAME,
        pool: BoxPool = "mean",
    ) -> None:
        self.features = features
        self.boxes = boxes
        self.output = output
        self.stride = int(stride)
        self.frame = frame
        self.boxes_frame = boxes_frame
        self.pool = pool

    def _in_model_frame(self, record: Record, value: Any, height: int, width: int) -> np.ndarray:
        """The boxes in the network input's pixels."""
        raw = _as_array(value.boxes if isinstance(value, Boxes) else value).astype(np.float64).reshape(-1, 4)
        held = frames_of(record)
        if self.frame in held.maps or self.frame == RECORD_FRAME:
            return map_boxes(raw, held.between(self.boxes_frame, self.frame))
        if self.boxes_frame != RECORD_FRAME:
            return map_boxes(raw, held.between(self.boxes_frame, self.frame))  # refuses, naming the frames
        canvas = value.canvas if isinstance(value, Boxes) else None
        if canvas is None or (-(-int(canvas[0]) // self.stride), -(-int(canvas[1]) // self.stride)) != (height, width):
            raise ValueError(
                f"PoolBoxes: the record carries no mapping into the frame {self.frame!r}, and the boxes' canvas "
                f"{canvas} does not fit a {height}x{width} map of stride {self.stride} — so the picture was "
                "resized on its way to the network. Have the resizing step write its frame "
                f"(ResizeDetection frame: {self.frame}), or state the boxes in the network's frame (boxes_frame)."
            )
        return raw

    def __call__(self, record: Record) -> Record:
        if self.stride < 1:
            raise ValueError("PoolBoxes: `stride` is unset — say how many input pixels one cell of the map covers.")
        if self.pool not in get_args(BoxPool):
            raise ValueError(f"PoolBoxes: pool {self.pool!r} is not one of {get_args(BoxPool)}")
        for entry in (self.features, self.boxes):
            if entry not in record:
                raise KeyError(f"PoolBoxes: the record has no {entry!r} entry (it holds: {sorted(record)})")
        features = _as_array(record[self.features])
        if features.ndim != 3:
            raise ValueError(
                f"PoolBoxes: {self.features!r} is not a [C, H, W] feature map (its shape is {features.shape})"
            )
        channels, height, width = features.shape
        boxes = self._in_model_frame(record, record[self.boxes], height, width) / float(self.stride)
        vectors = np.full((len(boxes), channels), np.nan, dtype=np.result_type(features.dtype, np.float32))
        for row, (x0, y0, x1, y1) in enumerate(boxes):
            if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
                continue
            centre_x = min(max(int((x0 + x1) / 2), 0), width - 1)
            centre_y = min(max(int((y0 + y1) / 2), 0), height - 1)
            left, right = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), width)
            top, bottom = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), height)
            if right <= left:
                left, right = centre_x, centre_x + 1
            if bottom <= top:
                top, bottom = centre_y, centre_y + 1
            cells = features[:, top:bottom, left:right]
            vectors[row] = cells.mean(axis=(1, 2)) if self.pool == "mean" else cells.max(axis=(1, 2))
        return {**record, self.output: vectors}


#: The answers two models may be compared by though each made its own: an answer of one of these types over the same
#: class names means the same thing whichever model gave it. Any other stage is compared within one space alone.
ANSWER_TYPES = ("Label", "Probabilities")


def _classes(path: str, stage: Stage) -> Optional[List[Any]]:
    """The class names an answer of ``stage`` is over: the stage's own ``classes``, else its package's."""
    named = stage.more.get("classes") or read_package(path).get("class_names")
    return list(named) if named else None


def comparable(
    a: str,
    b: str,
    to: str = OUTPUT_STAGE,
    overrides_a: Optional[Mapping[str, Any]] = None,
    overrides_b: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """Whether stage ``to`` of package ``a`` and of package ``b`` may be compared: ``None`` when they may, else why
    not, in words.

    They may when they are in one space (equal :func:`stage_space_id`), or when both are an ANSWER of one type of
    :data:`ANSWER_TYPES`, one per record, over the same class names. The space ids themselves are never relaxed: two
    models' latent vectors stay two spaces. Nothing is built and no weights are read.

    Args:
        a: The first package folder.
        b: The second package folder.
        to: The stage of each.
        overrides_a: The overrides package ``a`` is run with.
        overrides_b: The overrides package ``b`` is run with.
    """
    first, second = _stage(a, to, "comparable"), _stage(b, to, "comparable")
    one, other = stage_space_id(a, to, overrides_a), stage_space_id(b, to, overrides_b)
    if one == other:
        return None
    answers = ", ".join(ANSWER_TYPES)
    if first.type != second.type or first.type not in ANSWER_TYPES:
        return (
            f"stage {to!r} of {a} ({first.type or 'no type'}, space {one}) and of {b} ({second.type or 'no type'}, "
            f"space {other}) are two spaces — two models are compared in one space, or by an answer ({answers}) "
            "given once per record over the same classes"
        )
    if first.per != "record" or second.per != "record":
        return f"stage {to!r} gives several answers per record — an answer is compared one per record"
    named = [_classes(a, first), _classes(b, second)]
    for path, classes in zip((a, b), named):
        if classes is None:
            return f"stage {to!r} of {path} is a {first.type} whose package names no classes — write its class_names"
    if named[0] != named[1]:
        return f"stage {to!r}: {a} answers over {named[0]}, {b} over {named[1]} — the same classes are compared"
    return None


def _answer(value: Any) -> Any:
    """What a ``Label`` holds (its value), or the value itself."""
    return getattr(value, "value", value)


@configurable(category="op", group="model")
class CompareStages:
    """Two models' answers to each record, compared: stage ``to`` of package ``a`` and of package ``b``, each read by
    running its own graph (:class:`ModelStage`).

    The two must be comparable (:func:`comparable`): one space, or an answer — a ``Label`` or ``Probabilities`` — over
    the same classes; anything else is refused before the first record is read. The record gets ``agree``: whether the
    two answer the same (two labels equal; two sets of probabilities with the same top class), and for probabilities
    ``distance``: how far apart they lie — half the summed differences, 0 for the same and 1 for answers sharing
    nothing. The record keeps everything it carried.

    Args:
        a: The first package folder.
        b: The second package folder.
        to: The stage read of each (``output`` by default).
        overrides_a: The overrides package ``a`` is run with.
        overrides_b: The overrides package ``b`` is run with.
        agree: The entry whether the two agree is written under.
        distance: The entry how far apart two sets of probabilities lie is written under.
    """

    def __init__(
        self,
        a: str = "",
        b: str = "",
        to: str = OUTPUT_STAGE,
        overrides_a: Optional[Dict[str, Any]] = None,
        overrides_b: Optional[Dict[str, Any]] = None,
        agree: str = "agree",
        distance: str = "output_distance",
    ) -> None:
        self.a = a
        self.b = b
        self.to = to
        self.overrides_a: Dict[str, Any] = dict(overrides_a) if overrides_a else {}
        self.overrides_b: Dict[str, Any] = dict(overrides_b) if overrides_b else {}
        self.agree = agree
        self.distance = distance
        self._read: Optional[Tuple[ModelStage, ModelStage, Stage]] = None
        self._checked: Optional[Tuple[str, str, str, str, str]] = None

    def _ready(self) -> Tuple[ModelStage, ModelStage, Stage]:
        settings = (json.dumps(self.overrides_a, default=str), json.dumps(self.overrides_b, default=str))
        asked = (self.a, self.b, self.to, *settings)
        if self._read is None or self._checked != asked:
            if not self.a or not self.b:
                raise ValueError("CompareStages: name the two packages it compares (a, b)")
            refused = comparable(self.a, self.b, self.to, self.overrides_a, self.overrides_b)
            if refused is not None:
                raise ValueError(f"CompareStages: {refused}")
            self._read = (
                ModelStage(path=self.a, to=self.to, overrides=self.overrides_a),
                ModelStage(path=self.b, to=self.to, overrides=self.overrides_b),
                _stage(self.a, self.to, "CompareStages"),
            )
            self._checked = asked
        return self._read

    def __call__(self, record: Record) -> Optional[Record]:
        first, second, stage = self._ready()
        said = [op(dict(record)) for op in (first, second)]
        if said[0] is None or said[1] is None:
            return None
        one, other = (_answer(result[stage.entry]) for result in said)
        if stage.type == "Probabilities":
            p, q = (np.asarray(value, dtype=np.float64).reshape(-1) for value in (one, other))
            apart = float(0.5 * np.abs(p - q).sum())
            return {**record, self.agree: bool(int(p.argmax()) == int(q.argmax())), self.distance: apart}
        return {**record, self.agree: bool(np.array_equal(np.asarray(one), np.asarray(other)))}

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_read"] = None
        state["_checked"] = None
        return state
