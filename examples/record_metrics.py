"""A project's own metric: a row per record, a fold over any rows, kept by record id, scored in a trainer.

Asserts what `docs/record-metrics.md` claims, on three records small enough to score by eye. The metric is
"of the annotated objects under 32 pixels, how many did the detector find":

    record  small objects  found
    a       2              2      both found; a 100-pixel object is not counted
    b       1              0      the one detection overlaps the object by 3 %
    c       2              1      the other object is detected as the wrong class

* every record's row is the one counted by hand, and the fold over all three is 3 / 5 = 0.6;
* a slice is the fold of its rows (a and c: 0.75) — and NOT the mean of per-record values (0.5);
* what the metric reads is read off its inputs, and it is offered only where a model and a dataset fit;
* the rows are kept in a derived store by record id: a second run and a slice run no model, another
  setting of the metric runs no model, another model gets rows of its own;
* a kept row does not follow an edited annotation (0.6 where the annotations give 0.8), so there the model's
  answer is kept and the metric computed from it — and `kept_truth_metrics` names the layout an app refuses;
* an app that keeps each record's numbers in a cache of its own gets the value over the records its filter
  keeps from `folded`;
* in a torchmetrics collection it reports beside the other metrics, whatever the batches.

The "model" is a stand-in that writes each record's known detections and counts its runs, so the example
needs no weights. A real chain names a model package there; nothing else differs.

Run:  python examples/record_metrics.py   (the last part needs `matrainer[torch]`)
"""

import tempfile
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch
from confluid import configurable
from recordstream.algorithm import Input, Output, Param
from recordstream.items import Boxes
from recordstream.ops.derive import Derive
from recordstream.storage.derived import DerivedStore
from torchmetrics import MetricCollection

from matrainer.record_metrics import (
    MetricNeeds,
    RecordMetric,
    folded,
    kept_rows,
    kept_truth_metrics,
    metric_needs,
    offered_metrics,
)
from matrainer.torch import TorchRecordMetric


def overlap(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Intersection over union of every `found` box with every `truth` box (half-open pixel boxes)."""
    left = np.maximum(found[:, None, 0], truth[None, :, 0])
    top = np.maximum(found[:, None, 1], truth[None, :, 1])
    right = np.minimum(found[:, None, 2], truth[None, :, 2])
    bottom = np.minimum(found[:, None, 3], truth[None, :, 3])
    shared = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    found_area = (found[:, 2] - found[:, 0]) * (found[:, 3] - found[:, 1])
    truth_area = (truth[:, 2] - truth[:, 0]) * (truth[:, 3] - truth[:, 1])
    return np.asarray(shared / (found_area[:, None] + truth_area[None, :] - shared))


@configurable(task="detection", role="metric")
class SmallObjectRecall(RecordMetric):
    """Of the annotated objects whose longer side is under `max_side` pixels, how many were found."""

    max_side: float = Param(default=32.0, doc="A box is small when its longer side is under this many pixels.")
    iou: float = Param(default=0.5, doc="The overlap a detection of the same class needs to find an object.")
    predictions: Boxes = Input(doc="The detections.")
    target: Boxes = Input(doc="The annotated boxes.")
    small_objects: int = Output(doc="Annotated small objects.")
    small_found: int = Output(doc="Those the detector found.")
    small_missed: int = Output(doc="Those it missed.")

    def compute(self) -> Dict[str, Any]:
        """One record's row."""
        truth = np.asarray(self.target.boxes, dtype=float).reshape(-1, 4)
        truth_labels = np.asarray(self.target.labels, dtype=int).reshape(-1)
        found = np.asarray(self.predictions.boxes, dtype=float).reshape(-1, 4)
        found_labels = np.asarray(self.predictions.labels, dtype=int).reshape(-1)
        scores = np.asarray(self.predictions.scores, dtype=float).reshape(-1)
        matched = np.zeros(len(truth), dtype=bool)
        if len(truth) and len(found):
            shared = overlap(found, truth)
            for detection in np.argsort(-scores, kind="stable"):  # the surest detection chooses first
                free = (truth_labels == found_labels[detection]) & ~matched
                candidates = np.where(free, shared[detection], -1.0)
                best = int(np.argmax(candidates))
                if candidates[best] >= self.iou:
                    matched[best] = True
        small = np.maximum(truth[:, 2] - truth[:, 0], truth[:, 3] - truth[:, 1]) < self.max_side
        objects, hits = int(small.sum()), int((small & matched).sum())
        return {"small_objects": objects, "small_found": hits, "small_missed": objects - hits}

    def fold(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        """The value over any set of rows."""
        objects = sum(row["small_objects"] for row in rows)
        found = sum(row["small_found"] for row in rows)
        return {"small_object_recall": found / objects if objects else float("nan")}


RECORDS: Dict[str, Dict[str, Boxes]] = {
    "a": {
        "target": Boxes(boxes=[[10, 10, 30, 30], [50, 50, 70, 74], [100, 100, 200, 200]], labels=[0, 1, 0]),
        "predictions": Boxes(
            boxes=[[10, 10, 30, 30], [50, 52, 70, 74], [100, 100, 200, 200]], labels=[0, 1, 0], scores=[0.9, 0.8, 0.7]
        ),
    },
    "b": {
        "target": Boxes(boxes=[[10, 10, 30, 30]], labels=[0]),
        "predictions": Boxes(boxes=[[25, 25, 45, 45]], labels=[0], scores=[0.9]),
    },
    "c": {
        "target": Boxes(boxes=[[10, 10, 30, 30], [60, 60, 80, 80]], labels=[0, 1]),
        "predictions": Boxes(boxes=[[10, 10, 30, 30], [60, 60, 80, 80]], labels=[0, 0], scores=[0.9, 0.6]),
    },
}

MODEL_RUNS = {"count": 0}


@configurable
class CannedDetector:
    """Stands in for a model: writes the record's known detections, and counts every run.

    Args:
        version: A setting of the model; another value is another model.
    """

    def __init__(self, version: int = 1) -> None:
        self.version = version

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        MODEL_RUNS["count"] += 1
        return {**record, "predictions": RECORDS[record["record_id"]]["predictions"]}


def a_row_per_record_and_a_fold() -> None:
    """The metric is an op: it reads `predictions` and `target` from a record and adds its numbers."""
    metric = SmallObjectRecall()
    rows = {record_id: metric(dict(entries)) for record_id, entries in RECORDS.items()}
    counted = {record_id: (row["small_objects"], row["small_found"]) for record_id, row in rows.items()}
    assert counted == {"a": (2, 2), "b": (1, 0), "c": (2, 1)}

    assert metric.fold(list(rows.values())) == {"small_object_recall": 3 / 5}
    assert metric.fold([rows["a"], rows["c"]]) == {"small_object_recall": 3 / 4}
    # The value is a fold over counts. Averaging each record's own recall gives another number.
    assert sum(row["small_found"] / row["small_objects"] for row in rows.values()) / 3 == 0.5
    print("rows: a 2 of 2, b 0 of 1, c 1 of 2 — recall 0.6 over all, 0.75 over a and c (the mean of recalls: 0.5)")


def what_it_reads_decides_where_it_is_offered() -> None:
    """Nothing is declared twice: the two item types are read off the `predictions` and `target` inputs."""
    assert metric_needs(SmallObjectRecall) == MetricNeeds(output="Boxes", target="Boxes")

    offered = {row["metric"]: row for row in offered_metrics(output="Boxes", target="Boxes")}
    assert offered["SmallObjectRecall"]["offered"] is True
    assert offered["SmallObjectRecall"]["gives"] == ["small_objects", "small_found", "small_missed"]

    unlabelled = {row["metric"]: row for row in offered_metrics(output="Boxes")}
    assert unlabelled["SmallObjectRecall"]["offered"] is False
    assert unlabelled["SmallObjectRecall"]["why"] == (
        "it compares with each record's Boxes truth, and the records carry none"
    )
    print("offered for a model that gives Boxes on records that carry Boxes; refused in words without a truth")


def score_into(store: DerivedStore, metric: SmallObjectRecall, version: int = 1) -> str:
    """Score the three records, their predictions and their rows kept in `store`; the rows' producer."""
    model = Derive(ops=[CannedDetector(version=version)], outputs=["predictions"], store=store)
    rows = Derive(ops=[model, metric], outputs=list(metric.produces), store=store)
    for record_id, entries in RECORDS.items():
        rows({"record_id": record_id, "target": entries["target"]})
    rows.close()
    return rows.producer


def the_rows_are_kept_by_record_id() -> None:
    """Two `Derive` ops: the inner keeps the model's predictions, the outer the metric's numbers."""
    with tempfile.TemporaryDirectory() as root:
        store = DerivedStore(root=root)
        metric = SmallObjectRecall()

        producer = score_into(store, metric)
        assert MODEL_RUNS["count"] == 3
        assert score_into(store, metric) == producer and MODEL_RUNS["count"] == 3  # a second run: nothing runs

        # A slice is the fold of the rows of the records it keeps — read from the store, no model.
        assert metric.fold(kept_rows(store, producer, metric, ["a", "c"])) == {"small_object_recall": 3 / 4}
        # Each output is a table of its own: what an app sorts its records on.
        missed = store.table(producer, "small_missed")
        assert sorted(missed.ids(), key=missed.get, reverse=True)[:2] == ["b", "c"]
        assert MODEL_RUNS["count"] == 3

        # Another setting of the metric: new rows beside the old, the predictions read from the store.
        stricter = SmallObjectRecall(iou=0.95)
        assert score_into(store, stricter) != producer and MODEL_RUNS["count"] == 3
        assert kept_rows(store, score_into(store, stricter), stricter, ["a"])[0]["small_found"] == 1

        # Another model: its predictions and its rows are computed, beside the first model's.
        assert score_into(store, metric, version=2) != producer and MODEL_RUNS["count"] == 6
        store.close()
    print("kept: 3 model runs for the first pass, 0 for a second pass, a slice and another metric setting")


def where_the_annotations_change() -> None:
    """A kept row is found by the record's id, so it does not follow an edited annotation: there the model's
    answer is kept and the metric computed from it, and an app refuses the layout that keeps the metric's rows."""
    with tempfile.TemporaryDirectory() as root:
        store = DerivedStore(root=root)
        metric = SmallObjectRecall()
        truth = {record_id: entries["target"] for record_id, entries in RECORDS.items()}
        model = Derive(ops=[CannedDetector()], outputs=["predictions"], store=store)
        rows_kept = Derive(ops=[model, metric], outputs=list(metric.produces), store=store)
        ran = MODEL_RUNS["count"]

        def recall(graph: List[Any]) -> float:
            scored: List[Dict[str, Any]] = []
            for record_id in RECORDS:
                record: Any = {"record_id": record_id, "target": truth[record_id]}
                for op in graph:
                    record = op(record)
                scored.append(record)
            return metric.fold(scored)["small_object_recall"]

        assert recall([rows_kept]) == recall([model, metric]) == 3 / 5
        # The annotator moves record b's box onto the object the detector found.
        truth["b"] = Boxes(boxes=[[25, 25, 45, 45]], labels=[0])
        assert recall([rows_kept]) == 3 / 5  # the kept rows: read again as they were
        assert recall([model, metric]) == 4 / 5  # computed from the kept predictions: it follows the edit
        assert MODEL_RUNS["count"] == ran + 3  # the model ran for the first pass only

        # What an app whose annotations can be edited asks of the graph it is about to run, and refuses with.
        (found,) = kept_truth_metrics([rows_kept])
        assert (found["metric"], found["target"], found["keeper"]) == ("SmallObjectRecall", "target", "Derive")
        assert found["why"].endswith("Keep the model's answer in the Derive and put SmallObjectRecall after it.")
        assert kept_truth_metrics([model, metric]) == []
        store.close()
    print("an edited annotation: the kept rows still say 0.6; computed after the kept predictions, 0.8")


def the_value_over_the_records_an_app_keeps() -> None:
    """An app keeps each record's numbers in a cache of its own; `folded` gives the value over any of them."""
    metric = SmallObjectRecall()
    graph = [CannedDetector(), metric]  # the ops of the graph the app ran
    # Six records as the app keeps them: a, b, c twice over, each the metric's numbers beside the app's own entries.
    kept = [{"known": key, **metric.run(**RECORDS[key])} for _turn in range(2) for key in "abc"]

    over_all = folded(graph, kept)
    assert over_all == [{"metric": "SmallObjectRecall", "name": "small_object_recall", "value": 0.6, "records": 6}]
    # What a filter keeps: the records where an object was missed, then every record but the two b's.
    assert folded(graph, [record for record in kept if record["small_missed"] > 0])[0]["value"] == 2 / 6
    assert folded(graph, [record for record in kept if record["known"] != "b"])[0]["value"] == 0.75
    # A record the model has not run on holds no numbers: it is left out, and the count says so.
    assert folded(graph, kept + [{"known": "d"}])[0]["records"] == 6
    print("over an app's kept records: 0.6 over all six, 0.33 where an object was missed, 0.75 without the b's")


def as_a_loop_hands_it(boxes: Boxes) -> Dict[str, torch.Tensor]:
    """One picture's boxes as a detection loop hands them to a metric: a dict of tensors."""
    handed = {
        "boxes": torch.tensor(boxes.boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(boxes.labels, dtype=torch.long),
    }
    if boxes.scores is not None:
        handed["scores"] = torch.tensor(boxes.scores, dtype=torch.float32)
    return handed


def in_a_trainers_metrics_slot() -> None:
    """`TorchRecordMetric` is a torchmetrics metric: it goes wherever one goes, and folds an epoch's rows."""
    predictions: List[Dict[str, torch.Tensor]] = [as_a_loop_hands_it(RECORDS[key]["predictions"]) for key in "abc"]
    targets: List[Dict[str, torch.Tensor]] = [as_a_loop_hands_it(RECORDS[key]["target"]) for key in "abc"]

    validation = MetricCollection({"small": TorchRecordMetric(metric=SmallObjectRecall())}).clone(prefix="val/")
    validation.update(predictions[:2], targets[:2])  # two batches: two records, then one
    validation.update(predictions[2:], targets[2:])
    values = {name: round(float(value), 4) for name, value in validation.compute().items()}
    assert values == {"val/small_object_recall": 0.6}
    print(f"in a collection, over two batches: {values}")


if __name__ == "__main__":
    a_row_per_record_and_a_fold()
    what_it_reads_decides_where_it_is_offered()
    the_rows_are_kept_by_record_id()
    where_the_annotations_change()
    the_value_over_the_records_an_app_keeps()
    in_a_trainers_metrics_slot()
