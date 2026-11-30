"""Record metrics — a metric a project or a workspace defines itself, as a row per record and a fold.

A metric over records has two halves:

* **per record** — the model's predictions and the truth give a few plain numbers, the record's *row*
  (how many small objects it holds, how many of them were found);
* **over any set of rows** — the rows give the metric's value, the *fold* (the recall on small objects).

The split is what makes one definition serve everywhere. The rows are computed once per record and kept
(:class:`recordstream.ops.derive.Derive`, by record id), so the value over a slice of a dataset is the fold of
that slice's rows and no model runs for it; an app sorts its records by a row's column; and a training loop
keeps the rows of an epoch and folds them at its end (:class:`matrainer.torch.TorchRecordMetric`, and one adapter
per other framework, each splitting a batch with :func:`batch_rows`).

The value is a FOLD and never a mean of per-record values: three records with 2 of 2, 0 of 1 and 1 of 2 small
objects found have a recall of 3 / 5 = 0.6, while their own recalls average 0.5.

A metric is a :class:`RecordMetric`: recordstream's :class:`~recordstream.algorithm.Algorithm` — the settings,
the entries read and the entries written, declared once as slots — plus :meth:`RecordMetric.fold`::

    @configurable(task="detection", role="metric")
    class SmallObjectRecall(RecordMetric):
        max_side: float = Param(default=32.0, doc="A box is small when its longer side is under this.")
        predictions: Boxes = Input(doc="The detections.")
        target: Boxes = Input(doc="The annotated boxes.")
        small_objects: int = Output(doc="Annotated small objects.")
        small_found: int = Output(doc="Those the detector found.")

        def compute(self):                     # one record
            ...
            return {"small_objects": objects, "small_found": found}

        def fold(self, rows):                  # any set of rows
            found = sum(row["small_found"] for row in rows)
            return {"small_object_recall": found / sum(row["small_objects"] for row in rows)}

**Why an Algorithm and not a base class of its own.** The per-record half is "read named record entries,
write named record entries", which is what an ``Algorithm`` already is: the op, the type check on the way
in, the ``keys`` that name another entry and the chain checker's ``consumes`` / ``produces`` exist once
there. What a metric reads is then READ OFF its inputs (:func:`metric_needs`) rather than written a second
time beside the code that reads them, where nothing would hold the two together.

**Two names carry the meaning.** The input ``predictions`` is the model's output and the input ``target``
the truth it is compared with (a metric that reads no truth declares none) — the entries a model package and
a dataset write, and the two values a training loop hands a metric.

**Each output is a plain number and a column of its own.** It is one record entry, so it is one table of a
derived store: what an app filters and sorts on.

**A row per box is a row of a box's record.** recordstream's ``BoxesToRecords`` makes a record per box, named
``<picture>@<entry>.<place>``, holding one box of one set and the other set whole; a metric scores it, a ``Derive``
keeps its row under the box's id, and :func:`kept_rows`, :func:`folded` and ``fold`` read it as any row. Its value
is the pictures' value only where the picture's row is the SUM of its boxes' rows: a metric that matches the boxes
with each other is not (one detection over two annotated boxes finds both per box and one per picture, measured
2026-11-30). So a metric is read on a box's record only when it says so — :attr:`RecordMetric.per_box`, the input
whose boxes it adds up over — and refused there in words otherwise.

**Why matrainer.** The same argument as :mod:`matrainer.metric_slots` beside it: this is the metrics
vocabulary. The module imports confluid and recordstream's algorithm only — no ML framework — so a
framework-free loop and an app use it as they are; the torchmetrics side lives in :mod:`matrainer.torch`.
It is not re-exported from the package root, which is the tracking surface.
"""

import dataclasses
import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Sequence, Union, get_args

from confluid import flow
from confluid.fluid import Fluid
from confluid.registry import get_registry, marks
from loggair import get_logger
from recordstream.algorithm import Algorithm, AlgorithmSlot, algorithm_spec
from recordstream.items import Record, item_types
from recordstream.ops.contract import ANY_TYPE
from recordstream.record_id import RECORD_ID, box_of

if TYPE_CHECKING:  # annotation only: the store is handed in, never built here
    from recordstream.storage.derived import DerivedStore

logger = get_logger(__name__)

__all__ = [
    "PREDICTIONS",
    "TARGET",
    "MetricNeeds",
    "RecordMetric",
    "as_record_metric",
    "batch_rows",
    "declared_item",
    "folded",
    "kept_rows",
    "kept_truth_metrics",
    "list_metrics",
    "metric_needs",
    "offered_metrics",
    "why_not",
]

#: The input a metric reads the model's output from.
PREDICTIONS = "predictions"
#: The input a metric reads the truth from. A metric that compares with no truth declares no such input.
TARGET = "target"

#: Names a slot of a metric may not take, beyond the ones an ``Algorithm`` already reserves.
_OWN_NAMES = frozenset({"fold", "per_box"})


class RecordMetric(Algorithm):
    """Base class of a record metric: an ``Algorithm`` whose outputs are a record's row, plus :meth:`fold`.

    Declare the settings as ``Param`` slots, the model's output as the input ``predictions``, the truth as the
    input ``target`` (leave it out when the metric compares with none), and each number of the row as an
    ``Output``. ``compute(self)`` gives one record's row; :meth:`fold` gives the value over any set of rows.

    As an op a metric reads its inputs from the record entries of the same names and adds its outputs
    (``keys`` names other entries). ``run(predictions=..., target=...)`` gives the row without a record. On a
    record per box (recordstream's ``BoxesToRecords``) it runs only when :attr:`per_box` names the input that box
    is of.
    """

    #: The input whose boxes the row adds up over (``"target"``, ``"predictions"``); blank for none. Naming one says:
    #: a picture's row is the sum of its rows for that input's boxes, each read alone with the other input whole,
    #: and :meth:`fold` reads rows only through such sums — so folding the rows of a record per box of that input
    #: gives what folding the pictures' rows gives. As an op the metric then reads a record per box of that input
    #: and refuses any other box's record; blank refuses every box's record.
    per_box: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        taken = sorted(
            name for name, value in vars(cls).items() if isinstance(value, AlgorithmSlot) and name in _OWN_NAMES
        )
        if taken:
            raise TypeError(
                f"{cls.__name__}: the slot name {taken[0]!r} is taken by RecordMetric itself; rename the slot"
            )
        super().__init_subclass__(**kwargs)
        inputs = sorted(slot.name for slot in algorithm_spec(cls).inputs)
        if cls.per_box and cls.per_box not in inputs:
            raise TypeError(
                f"{cls.__name__}: per_box names {cls.per_box!r}, which is not an input; the inputs are {inputs}"
            )

    def __call__(self, record: Record) -> Record:
        """As recordstream's op — refused, in words, on a box's record it is not read per box of (:attr:`per_box`)."""
        refusal = _per_box_refusal(self, record)
        if refusal:
            raise ValueError(refusal)
        return super().__call__(record)

    def fold(self, rows: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
        """The metric's value over ``rows``, by name.

        Args:
            rows: One mapping per record, each holding every output of :meth:`compute` by name. Any set of
                rows is a valid argument: a whole dataset's, one class's, the ones a filter keeps.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement fold(rows) — the value over any set of rows, each row "
            "holding the outputs of compute() by name"
        )


def _per_box_refusal(metric: RecordMetric, record: Record) -> str:
    """Why ``metric`` may not score ``record``, a box's record of a set it is not read per box of; ``""`` when it may.

    The box is the one recordstream names (``box_of``: the entry its set was under in the picture). A metric that
    reads it must read its :attr:`RecordMetric.per_box` input from that same entry: a box's record then holds the
    box where its set was, and the metric's other input is the picture's whole set.
    """
    found = box_of(record)
    if found is None:
        return ""
    entry, place = found
    name, record_id, per_box = type(metric).__name__, record.get(RECORD_ID), type(metric).per_box
    if not per_box:
        return (
            f"{name} is not read per box: the record {record_id!r} is box {place} of {entry!r}, and {name} declares "
            "no `per_box`. Read alone, a box loses what the other boxes of its picture take: one detection over two "
            "annotated boxes finds both per box and one per picture. Score the pictures' records, before "
            "BoxesToRecords. A metric whose row for a picture is the sum of its rows for that picture's boxes of one "
            "input declares that input as `per_box`."
        )
    own = str((metric.keys or {}).get(per_box, per_box))
    if own == entry:
        return ""
    return (
        f"{name} is read per box of its {per_box!r} input, which it reads from the entry {own!r}, and the record "
        f"{record_id!r} is a box of the entry {entry!r}. Read it on a record per box of {own!r} that holds its box "
        f"under that same entry: BoxesToRecords(boxes: {own}, output: {own})."
    )


@dataclass(frozen=True)
class MetricNeeds:
    """What a record metric must be given, read off its inputs.

    Attributes:
        output: The item type its ``predictions`` input is declared as (``Boxes``), as a model package's
            ``output`` stage names its type; ``*`` for an input that is no item type (a plain array).
        target: The item type of its ``target`` input, ``*`` likewise; blank when it reads no truth.
    """

    output: str
    target: str = ""


def declared_item(annotation: Any) -> Optional[type]:
    """The registered item class a slot is declared as (also inside ``Optional`` / ``Annotated``), else ``None``."""
    registered = item_types()
    for candidate in (annotation, *get_args(annotation)):
        if isinstance(candidate, type) and issubclass(candidate, registered):
            return candidate
    return None


def _type_name(annotation: Any) -> str:
    """The registered item type's name, as the chain checker and a package's stages spell it; else ``*``."""
    found = declared_item(annotation)
    if found is None:
        return ANY_TYPE
    registered = item_types()
    return next(klass.__name__ for klass in found.__mro__ if klass in registered)


def _name_of(metric: Union[type, RecordMetric]) -> str:
    return metric.__name__ if isinstance(metric, type) else type(metric).__name__


def metric_needs(metric: Union[type, RecordMetric]) -> MetricNeeds:
    """What ``metric`` (a class or an instance) reads: the item types of its ``predictions`` and ``target`` inputs.

    Raises:
        TypeError: the metric declares no ``predictions`` input.

    Example::

        metric_needs(SmallObjectRecall)        # MetricNeeds(output='Boxes', target='Boxes')
    """
    inputs = {slot.name: slot for slot in algorithm_spec(metric).inputs}
    if PREDICTIONS not in inputs:
        raise TypeError(
            f"{_name_of(metric)} declares no input named {PREDICTIONS!r}: a record metric reads the model's "
            f"output under that name (its inputs: {sorted(inputs) or 'none'})"
        )
    target = _type_name(inputs[TARGET].annotation) if TARGET in inputs else ""
    return MetricNeeds(output=_type_name(inputs[PREDICTIONS].annotation), target=target)


def why_not(needs: MetricNeeds, output: str, target: str = "") -> str:
    """Why a metric that needs ``needs`` cannot score a model giving ``output`` on records carrying ``target``.

    Args:
        needs: What the metric reads (:func:`metric_needs`).
        output: The item type of the model's output (its package's ``output`` stage).
        target: The item type of the records' truth; blank when they carry none.

    Returns:
        The reason in words; ``""`` when the metric can run.
    """
    if needs.output != ANY_TYPE and needs.output != output:
        return f"it reads {needs.output} predictions, and the model gives {output or 'no output it names'}"
    if needs.target and not target:
        kind = "" if needs.target == ANY_TYPE else f"{needs.target} "
        return f"it compares with each record's {kind}truth, and the records carry none"
    if needs.target not in ("", ANY_TYPE) and needs.target != target:
        return f"it compares with a {needs.target} truth, and the records carry a {target}"
    return ""


def list_metrics(task: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every registered record metric with what it reads and gives.

    Lists what the confluid registry holds: a metric is found once its module was imported. A caller that
    wants every installed package's metrics loads their entry points first
    (``confluid.registry.load_configurables()``), as a discovery service does for its other classes.

    Args:
        task: Keep only the metrics registered for this task (``detection``, ``classification``, …).

    Returns:
        One ``{"metric", "class", "task", "output", "target", "gives"}`` dict per metric, by name: the
        registry key, the importable path, the task it was registered for (blank for none), the two item
        types of :class:`MetricNeeds`, and the names of the numbers a row holds.
    """
    registry = get_registry()
    rows: List[Dict[str, Any]] = []
    for key in sorted(registry.list_classes(task=task)):
        found = registry.get_class(key)
        if not (isinstance(found, type) and issubclass(found, RecordMetric)):
            continue
        try:
            needs = metric_needs(found)
        except TypeError as exc:  # one metric that reads no predictions must not blank the list
            logger.debug(f"list_metrics: {key} left out — {exc}")
            continue
        rows.append(
            {
                "metric": key,
                "class": f"{found.__module__}.{found.__qualname__}",
                "task": marks(found).task or "",
                "output": needs.output,
                "target": needs.target,
                "gives": [slot.name for slot in algorithm_spec(found).outputs],
            }
        )
    return rows


def offered_metrics(output: str, target: str = "", task: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every registered record metric with whether a model and a dataset allow it, and in words why not.

    Args:
        output: The item type of the model's output — the ``type`` of its package's ``output`` stage.
        target: The item type of the records' truth, as the dataset declares it; blank for none.
        task: Keep only the metrics registered for this task.

    Returns:
        :func:`list_metrics`' rows, each with ``offered`` and ``why`` (blank when offered).

    Example::

        offered_metrics(output="Boxes", target="Boxes")
    """
    rows = list_metrics(task=task)
    for row in rows:
        row["why"] = why_not(MetricNeeds(output=row["output"], target=row["target"]), output, target)
        row["offered"] = not row["why"]
    return rows


def as_record_metric(value: Any, owner: str) -> RecordMetric:
    """The record metric a training loop's slot holds: a marker a config wrote is built, anything else refused.

    Args:
        value: The slot's ``metric``: an instance, or the marker a config wrote for one.
        owner: The class holding the slot, named in the refusal.
    """
    metric = flow(value) if isinstance(value, Fluid) else value
    if not isinstance(metric, RecordMetric):
        raise TypeError(
            f"{owner}: `metric` must be a RecordMetric, got {type(metric).__name__}. "
            "Wire one into the slot: `metric: !class:<your metric class>`."
        )
    return metric


def _as_input(slot: Any, value: Any, owner: str) -> Any:
    """What a loop handed for one record, as the metric's input ``slot`` declares it.

    Where the input is declared as an item type and the loop handed something else, the item is built from it: a
    mapping gives the item's fields of the same names (a detector's ``{boxes, scores, labels}`` is a ``Boxes``; a
    key the item has no field for is left out), any other value is the item's one value (a class id is a
    ``Label``). An input that is no item type gets the value as it is.
    """
    wanted = declared_item(slot.annotation)
    if wanted is None or isinstance(value, wanted):
        return value
    if isinstance(value, Mapping):
        if not dataclasses.is_dataclass(wanted):
            raise TypeError(
                f"{owner}: the loop handed a mapping ({', '.join(sorted(map(str, value)))}) for the input "
                f"{slot.name!r}, which is declared as {wanted.__name__} — an item with no fields to take them"
            )
        names = {field.name for field in dataclasses.fields(wanted)}
        return wanted(**{key: item for key, item in value.items() if key in names})
    return wanted(value)


def batch_rows(metric: RecordMetric, predictions: Any, target: Any, owner: str) -> List[Dict[str, Any]]:
    """The rows of one batch a training loop hands a metric: record ``i`` is ``predictions[i]`` and ``target[i]``.

    The one per-record split every framework's adapter shares; the adapter hands over plain values (numpy arrays,
    lists, mappings of them), never its framework's tensors.

    Args:
        metric: The record metric (:func:`as_record_metric`).
        predictions: The batch's model output, indexable by record: a stacked array, a list of per-record values.
        target: The batch's truth, the same way; never read when the metric declares no ``target``.
        owner: The adapter, named in a refusal.

    Raises:
        TypeError: the metric reads an input a loop does not hand over, or a mapping cannot become its item.
        ValueError: predictions and targets of different lengths.
    """
    metric_needs(metric)  # refuses a metric that reads no predictions, in its own words
    slots = {slot.name: slot for slot in algorithm_spec(metric).inputs}
    beyond = sorted(name for name, slot in slots.items() if slot.required and name not in (PREDICTIONS, TARGET))
    if beyond:
        raise TypeError(
            f"{type(metric).__name__} also reads {beyond[0]!r}, which a training loop does not hand a metric; "
            "run it over records instead (it is an op)"
        )
    compares = TARGET in slots
    if compares and len(predictions) != len(target):
        raise ValueError(
            f"{owner}: {len(predictions)} predictions and {len(target)} targets — a batch holds one of each per record"
        )
    rows: List[Dict[str, Any]] = []
    for index, one in enumerate(predictions):
        inputs = {PREDICTIONS: _as_input(slots[PREDICTIONS], one, owner)}
        if compares:
            inputs[TARGET] = _as_input(slots[TARGET], target[index], owner)
        rows.append(dict(metric.run(**inputs)))
    return rows


def kept_rows(
    store: "DerivedStore", producer: str, metric: RecordMetric, record_ids: Sequence[str]
) -> List[Dict[str, Any]]:
    """The rows a ``Derive`` kept for ``record_ids``, ready for ``metric.fold`` — no model runs.

    Each output of the metric is a table of the store under ``producer``; a row is read back by the metric's
    own output names, whatever entry ``keys`` had each written under.

    Args:
        store: The derived store the rows were kept in.
        producer: What they were kept under: the ``producer`` of the ``Derive`` that wraps the metric.
        metric: The metric, with the ``keys`` it was run with.
        record_ids: The records to read, in the order their rows come back.

    Raises:
        KeyError: a record has no kept row; the message names it.

    Example::

        metric.fold(kept_rows(store, rows.producer, metric, ids_the_filter_keeps))
    """
    names = [slot.name for slot in algorithm_spec(metric).outputs]
    tables = {name: store.table(producer, entry) for name, entry in zip(names, metric.produces)}
    rows: List[Dict[str, Any]] = []
    for record_id in record_ids:
        row: Dict[str, Any] = {}
        for name, table in tables.items():
            if record_id not in table:
                raise KeyError(
                    f"kept_rows: no {name!r} of {type(metric).__name__} is kept for the record {record_id!r} "
                    f"under producer {producer}; run the records through the Derive that keeps it first"
                )
            row[name] = table.get(record_id)
        rows.append(row)
    return rows


def _metrics_in(ops: Any) -> List[RecordMetric]:
    """The record metrics among ``ops``, in order — also those inside an op's own ``ops`` list (a ``Derive``)."""
    if isinstance(ops, RecordMetric):
        return [ops]
    inner = ops if isinstance(ops, (list, tuple)) else getattr(ops, "ops", None)
    if not isinstance(inner, (list, tuple)):
        return []
    return [metric for op in inner for metric in _metrics_in(op)]


def folded(ops: Any, records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The value of every record metric among ``ops`` over ``records`` — what an app shows for the records its
    filter keeps.

    An app that ran a graph keeps each record's numbers in a cache of its own (the numbers its filter and its
    sort read). Handed that graph's ops and those kept records, this reads each metric's numbers back by the
    metric's own output names — whatever entry ``keys`` had each written under — and folds them. No record is
    read and no model runs.

    Args:
        ops: The ops of the graph the app ran, or one metric. Ops that are no record metric are passed over; a
            metric inside another op's ``ops`` list is found.
        records: One mapping per kept record: entry name -> the value kept. A record that lacks one of a
            metric's numbers (the model has not run on it) is left out for that metric.

    Returns:
        One ``{"metric", "name", "value", "records"}`` dict per number a metric's fold gives, in the graph's
        order: the metric's class name, the number's name, the number (``None`` when it is not finite, so the
        answer stays JSON) and how many records it was folded over. A metric none of whose numbers any record
        holds gives nothing; neither does a value of a fold that is no number.

    Example::

        folded(graph_ops, [kept[record_id] for record_id in ids_the_filter_keeps])
        # [{'metric': 'SmallObjectRecall', 'name': 'small_object_recall', 'value': 0.75, 'records': 4}]
    """
    metrics = _metrics_in(ops)
    if not metrics:
        return []  # before a record is looked at: a graph without a metric costs its caller nothing
    kept = list(records)
    answers: List[Dict[str, Any]] = []
    for metric in metrics:
        names = [slot.name for slot in algorithm_spec(metric).outputs]
        entries = list(metric.produces)
        rows: List[Dict[str, Any]] = []
        for record in kept:
            values = [record.get(entry) for entry in entries]
            if all(value is not None for value in values):
                rows.append(dict(zip(names, values)))
        if not rows:
            continue
        for name, value in metric.fold(rows).items():
            if isinstance(value, bool) or not isinstance(value, Real):
                continue
            number = float(value)
            answers.append(
                {
                    "metric": type(metric).__name__,
                    "name": str(name),
                    "value": number if math.isfinite(number) else None,
                    "records": len(rows),
                }
            )
    return answers


def _kept_in(ops: Any, keeper: str) -> List[Dict[str, str]]:
    """:func:`kept_truth_metrics` below ``ops``; ``keeper`` is the class of the nearest keeping op around it."""
    if isinstance(ops, RecordMetric):
        if not keeper or TARGET not in {slot.name for slot in algorithm_spec(ops).inputs}:
            return []
        metric, entry = type(ops).__name__, str((ops.keys or {}).get(TARGET, TARGET))
        why = (
            f"{metric} reads the annotations ({entry}) and sits inside a {keeper}, which would keep its numbers "
            f"past an annotation edit. Keep the model's answer in the {keeper} and put {metric} after it."
        )
        return [{"metric": metric, "target": entry, "keeper": keeper, "why": why}]
    if isinstance(ops, (list, tuple)):
        inner: Any = ops
    else:
        inner = getattr(ops, "ops", None)
        if hasattr(ops, "store"):
            keeper = type(ops).__name__
    if not isinstance(inner, (list, tuple)):
        return []
    return [found for op in inner for found in _kept_in(op, keeper)]


def kept_truth_metrics(ops: Any) -> List[Dict[str, str]]:
    """The record metrics among ``ops`` that read a truth from INSIDE an op that keeps what its ops computed.

    A keeping op (recordstream's ``Derive``) runs its ops once per record and reads their answers from a store
    from then on, found by the record's id. A metric that reads the truth inside one is therefore not run again
    when the truth changes: with one record's annotation corrected, three kept rows still folded to 0.6 where
    the annotations gave 0.8 (measured 2026-11-28). The model's answer depends on the record alone, so it is
    what belongs in the keeping op; the metric is computed from it, after.

    An app whose annotations can be edited asks this of the graph it is about to run, and refuses the graph
    with ``why``. A run over a dataset whose truth does not change (an evaluation) has no reason to ask.

    Args:
        ops: The ops of a graph, as built. A keeping op is known by shape — it holds an ``ops`` list and a
            ``store`` — and a metric inside it is found at any depth of other ops' ``ops`` lists.

    Returns:
        One ``{"metric", "target", "keeper", "why"}`` dict per such metric, in the graph's order: the metric's
        class name, the record entry it reads the truth from (through its ``keys``), the keeping op's class
        name, and the refusal in words. A metric that declares no ``target``, and one after the keeping op,
        are not listed.

    Example::

        kept_truth_metrics([Derive(store=store, outputs=["small_found"], ops=[model, SmallObjectRecall()])])
        # [{'metric': 'SmallObjectRecall', 'target': 'target', 'keeper': 'Derive', 'why': 'SmallObjectRecall reads …'}]
    """
    return _kept_in(ops, "")
