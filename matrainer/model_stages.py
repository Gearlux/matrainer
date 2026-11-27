"""Model stages — the named points of a package's graph an analysis may read.

A package's graph already holds everything between a record and a prediction as named steps and record
entries. A *stage* names one of those entries and says what is there: the picture the network is given
(``model_input``), a feature vector inside it (``latent``), what it answers before it is turned into the
caller's terms (``model_output``), the prediction (``output``). Reading a stage is running the package's own
graph up to that step — the same steps inference runs, so an analysis looks at exactly what the model sees.

* :class:`Stage` and :func:`package_stages` — the stages a package declares (``stages:`` of its package file,
  written by :class:`~matrainer.model_package.PackageModel`);
* :class:`ModelStage` — the op that takes a record to a stage, one step in any graph or stream;
* :func:`stage_space_id` — a name for the *space* a stage's data is in: equal for two packages exactly when the
  steps up to the stage, their settings and their weights are equal, so their data may be compared;
* :class:`AnalysisModel` — the same, for a notebook;
* :class:`PoolBoxes` — one feature vector per box, pooled from a feature-map stage: the box level of a detector.

A stage's entry inside the network (a latent, a feature map) is written by the predict step: recordstream's
``ModelPredict`` takes ``taps`` (record entry -> module path) and ``raw`` (the entry of the raw output).
"""

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union, get_args

import confluid
import numpy as np
from confluid import configurable
from confluid.fluid import Fluid
from loggair import get_logger
from recordstream.flow.subgraph import Subgraph
from recordstream.frames import RECORD_FRAME, frames_of, map_boxes
from recordstream.items import Boxes, Record

from matrainer.model_package import load_package_graph, read_package

logger = get_logger(__name__)

#: The stage every package that declares stages must declare: the prediction itself.
OUTPUT_STAGE = "output"
#: The stage names with a fixed meaning. A package may declare others.
STANDARD_STAGES: Tuple[str, ...] = ("model_input", "latent", "feature_map", "model_output", OUTPUT_STAGE)

#: Settings that decide where and how fast a step runs, never what it computes. They are left out of a space id,
#: so the same model on another device is the same space.
SPACE_NEUTRAL_SETTINGS: Tuple[str, ...] = ("device", "batch_size", "num_workers", "workers")

_STAGE_FIELDS = ("step", "entry", "type", "frame", "per")

__all__ = [
    "OUTPUT_STAGE",
    "SPACE_NEUTRAL_SETTINGS",
    "STANDARD_STAGES",
    "AnalysisModel",
    "ModelStage",
    "PoolBoxes",
    "Stage",
    "check_stages",
    "package_stages",
    "stage_space_id",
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
        more: Whatever else the package wrote for the stage (a feature map's ``stride``).
    """

    name: str
    step: str
    entry: str
    type: str = ""
    frame: str = ""
    per: str = "record"
    more: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """The stage as its package file writes it (blank fields left out)."""
        written: Dict[str, Any] = {"step": self.step, "entry": self.entry}
        for name in ("type", "frame"):
            if getattr(self, name):
                written[name] = getattr(self, name)
        written["per"] = self.per
        written.update(self.more)
        return written


def check_stages(stages: Optional[Mapping[str, Any]], steps: Sequence[str], *, owner: str) -> Dict[str, Stage]:
    """``stages`` as written in a config or a package file, checked against the graph's ``steps``.

    Args:
        stages: Stage name -> ``{step, entry, type, frame, per, ...}``. ``None`` or empty = no stages.
        steps: The names of the graph's top-level steps.
        owner: Who asks, as a refusal names it.

    Raises:
        ValueError: a stage that is no mapping, names no step of the graph, names no entry, or stages
            without :data:`OUTPUT_STAGE`.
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
        found[str(name)] = Stage(
            name=str(name),
            step=step,
            entry=entry,
            type=str(written.get("type") or ""),
            frame=str(written.get("frame") or ""),
            per=str(written.get("per") or "record"),
            more={key: value for key, value in written.items() if key not in _STAGE_FIELDS},
        )
    if OUTPUT_STAGE not in found:
        raise ValueError(f"{owner}: the stages {list(found)} lack {OUTPUT_STAGE!r} — every staged package has one")
    return found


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

    Two packages give the same id exactly when the steps on the stage's lineage, their settings and the
    weights they load are the same — whatever comes AFTER the stage's step, and wherever the packages are.
    Data of two stages may be compared, and kept under one name, only when their ids are equal.

    Args:
        path: The package folder.
        stage: The stage's name.
        overrides: The overrides the package is run with; they are part of the id.
    """
    found = _stage(path, stage, "stage_space_id")
    loaded = load_package_graph(path, overrides, owner="stage_space_id")
    request = copy.deepcopy(loaded.request)
    for slot, entry in (loaded.info.get("weights") or {}).items():
        request[slot] = f"sha256:{entry.get('sha256')}"  # the file's content, not where this machine keeps it
    document = confluid.load(request, until="document")
    lineage = Subgraph(steps=loaded.document["flow"], result=found.step).lineage
    steps = {name: _plain(document["flow"][name]) for name in lineage}
    text = json.dumps({"steps": steps, "entry": found.entry}, sort_keys=True, default=str)
    return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


@configurable(category="op", group="model")
class ModelStage:
    """Take a record to a stage of a model package: the package's graph, run up to the stage's step.

    The record that comes back is the package's own record at that step, so it holds the stage's entry and
    everything the earlier steps wrote. The package is read on first use and again when a setting changes.

    Args:
        path: The package folder (``$VAR`` and ``~`` expanded).
        to: The stage to stop at (``model_input``, ``latent``, ``output``, or one of the package's own).
        overrides: Dotted keys into the package's graph and their values, as ``ModelPackage`` takes them.
        output: The entry the stage's data is ALSO written under; blank keeps the package's own entry only.

    Example::

        - !class:matrainer.model_stages.ModelStage
          path: $PROJECT_ROOT/runs/a/package
          to: latent
          output: embedding
    """

    def __init__(
        self, path: str = "", to: str = OUTPUT_STAGE, overrides: Optional[Dict[str, Any]] = None, output: str = ""
    ) -> None:
        self.path = path
        self.to = to
        self.overrides: Dict[str, Any] = dict(overrides) if overrides else {}
        self.output = output
        self._inner: Optional[Subgraph] = None
        self._stage: Optional[Stage] = None
        self._loaded_with: Optional[Tuple[str, str, Dict[str, Any]]] = None

    def _ready(self) -> Tuple[Subgraph, Stage]:
        wanted = (self.path, self.to, self.overrides)
        if self._inner is None or self._stage is None or self._loaded_with != wanted:
            stage = _stage(self.path, self.to, "ModelStage")
            loaded = load_package_graph(self.path, self.overrides, owner="ModelStage")
            self._inner = Subgraph(steps=loaded.document["flow"], result=stage.step)
            self._stage = stage
            self._loaded_with = (self.path, self.to, copy.deepcopy(self.overrides))
            logger.debug(f"ModelStage: loaded {loaded.root} up to {stage.step!r} ({self.to})")
        return self._inner, self._stage

    @property
    def stage(self) -> Stage:
        """The stage this op stops at, as the package declares it."""
        return self._ready()[1]

    @property
    def space_id(self) -> str:
        """The space the stage's data is in (:func:`stage_space_id`)."""
        return stage_space_id(self.path, self.to, self.overrides)

    def __call__(self, record: Record) -> Optional[Record]:
        """The package's record at the stage's step; ``None`` = a step before it dropped the record."""
        inner, stage = self._ready()
        result = inner(record)
        if result is None:
            return None
        if stage.entry not in result:
            raise KeyError(
                f"ModelStage: stage {self.to!r} of {self.path} says its data is under {stage.entry!r}, and step "
                f"{stage.step!r} wrote no such entry (it holds: {sorted(result)})"
            )
        if self.output and self.output != stage.entry:
            result = {**result, self.output: result[stage.entry]}
        return result

    def __getstate__(self) -> Dict[str, Any]:
        """Pickled (a worker process) without the loaded graph: the worker reads the package itself."""
        state = dict(self.__dict__)
        state["_inner"] = None
        state["_stage"] = None
        state["_loaded_with"] = None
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
        self._ops: Dict[str, ModelStage] = {}

    def stages(self) -> Dict[str, Stage]:
        """The stages the package declares, by name."""
        return package_stages(self.path)

    def space_id(self, to: str) -> str:
        """The space the data of stage ``to`` is in."""
        return stage_space_id(self.path, to, self.overrides)

    def _op(self, to: str) -> ModelStage:
        if to not in self._ops:
            self._ops[to] = ModelStage(path=self.path, to=to, overrides=self.overrides)
        return self._ops[to]

    def transform(self, records: Union[Record, Sequence[Record]], to: str = OUTPUT_STAGE) -> Any:
        """The data of stage ``to`` for one record, or for each of several (a dropped record gives ``None``).

        Args:
            records: One record, or a sequence of records.
            to: The stage to read.
        """
        op = self._op(to)
        entry = op.stage.entry

        def one(record: Record) -> Any:
            result = op(record)
            return None if result is None else result[entry]

        if isinstance(records, Mapping):
            return one(dict(records))
        return [one(record) for record in records]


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
