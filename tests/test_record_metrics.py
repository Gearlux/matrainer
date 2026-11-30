"""Record metrics — a project's own metric, as a row per record and a fold over rows.

The metric under test is the kind a project writes for itself: *of the annotated objects smaller than
``max_side`` pixels, how many did the detector find*. Its known answer is three records small enough to
score by eye (:data:`RECORDS`):

====== ============= ===== ==================================================
record small objects found why
====== ============= ===== ==================================================
a      2             2     both found; a 100-pixel object is not counted
b      1             0     the one detection overlaps the object by 3 %
c      2             1     the other object is detected as the wrong class
====== ============= ===== ==================================================

All three: 3 of 5 found, a recall of 0.6. Records a and c alone: 3 of 4, 0.75. The mean of the three
per-record recalls is 0.5 — not the answer, which is why a metric's value is a fold over its rows and never
an average of per-record values.
"""

import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence

import numpy as np
import pytest
from confluid import PartialClass, configurable
from recordstream.algorithm import Input, Output, Param
from recordstream.items import Boxes, Image
from recordstream.ops.derive import Derive
from recordstream.storage.derived import DerivedStore

from matrainer.record_metrics import (
    MetricNeeds,
    RecordMetric,
    as_record_metric,
    batch_rows,
    folded,
    kept_rows,
    kept_truth_metrics,
    list_metrics,
    metric_needs,
    offered_metrics,
)


def _overlap(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Intersection over union of every ``found`` box with every ``truth`` box (half-open pixel boxes)."""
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
    """Of the annotated objects whose longer side is under ``max_side`` pixels, how many were found."""

    max_side: float = Param(default=32.0, doc="A box is small when its longer side is under this many pixels.")
    iou: float = Param(default=0.5, doc="The overlap a detection of the same class needs to find an object.")
    predictions: Boxes = Input(doc="The detections.")
    target: Boxes = Input(doc="The annotated boxes.")
    small_objects: int = Output(doc="Annotated small objects.")
    small_found: int = Output(doc="Those the detector found.")
    small_missed: int = Output(doc="Those it missed.")

    def compute(self) -> Dict[str, Any]:
        truth = np.asarray(self.target.boxes, dtype=float).reshape(-1, 4)
        truth_labels = np.asarray(self.target.labels, dtype=int).reshape(-1)
        found = np.asarray(self.predictions.boxes, dtype=float).reshape(-1, 4)
        found_labels = np.asarray(self.predictions.labels, dtype=int).reshape(-1)
        scores = np.asarray(self.predictions.scores, dtype=float).reshape(-1)
        matched = np.zeros(len(truth), dtype=bool)
        if len(truth) and len(found):
            overlap = _overlap(found, truth)
            for detection in np.argsort(-scores, kind="stable"):  # the surest detection chooses first
                free = (truth_labels == found_labels[detection]) & ~matched
                candidates = np.where(free, overlap[detection], -1.0)
                best = int(np.argmax(candidates))
                if candidates[best] >= self.iou:
                    matched[best] = True
        small = np.maximum(truth[:, 2] - truth[:, 0], truth[:, 3] - truth[:, 1]) < self.max_side
        objects, hits = int(small.sum()), int((small & matched).sum())
        return {"small_objects": objects, "small_found": hits, "small_missed": objects - hits}

    def fold(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        objects = sum(row["small_objects"] for row in rows)
        found = sum(row["small_found"] for row in rows)
        return {"small_object_recall": found / objects if objects else float("nan")}


#: The three records of the known answer, by record id.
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

#: Each record's row, counted by hand: ``(small_objects, small_found, small_missed)``.
ROWS_BY_HAND = {"a": (2, 2, 0), "b": (1, 0, 1), "c": (2, 1, 1)}


def _row(metric: SmallObjectRecall, record_id: str) -> Dict[str, Any]:
    scored = metric(dict(RECORDS[record_id]))
    return {name: scored[name] for name in ("small_objects", "small_found", "small_missed")}


def _rows(metric: SmallObjectRecall, record_ids: Sequence[str] = ("a", "b", "c")) -> List[Dict[str, Any]]:
    return [_row(metric, record_id) for record_id in record_ids]


# ---------------------------------------------------------------------------
# The known answer
# ---------------------------------------------------------------------------
class TestTheKnownAnswer:
    @pytest.mark.parametrize("record_id", sorted(RECORDS))
    def test_a_record_gives_the_row_counted_by_hand(self, record_id: str) -> None:
        row = _row(SmallObjectRecall(), record_id)
        assert (row["small_objects"], row["small_found"], row["small_missed"]) == ROWS_BY_HAND[record_id]

    def test_the_fold_of_every_row_is_the_recall_counted_by_hand(self) -> None:
        metric = SmallObjectRecall()
        assert metric.fold(_rows(metric)) == {"small_object_recall": pytest.approx(3 / 5)}

    def test_a_slice_is_the_fold_of_its_rows(self) -> None:
        metric = SmallObjectRecall()
        assert metric.fold(_rows(metric, ["a", "c"])) == {"small_object_recall": pytest.approx(3 / 4)}
        assert metric.fold(_rows(metric, ["b"])) == {"small_object_recall": 0.0}

    def test_the_value_is_not_the_mean_of_the_per_record_values(self) -> None:
        """Why the second half is a fold: averaging each record's own recall gives another number."""
        metric = SmallObjectRecall()
        rows = _rows(metric)
        mean_of_recalls = sum(row["small_found"] / row["small_objects"] for row in rows) / len(rows)
        assert mean_of_recalls == pytest.approx(0.5)
        assert metric.fold(rows)["small_object_recall"] == pytest.approx(0.6)

    def test_a_setting_changes_what_is_counted(self) -> None:
        """Under 16 pixels nothing is small, so nothing was measured: the recall is not a number."""
        metric = SmallObjectRecall(max_side=16)
        rows = _rows(metric)
        assert [row["small_objects"] for row in rows] == [0, 0, 0]
        assert math.isnan(metric.fold(rows)["small_object_recall"])

    def test_a_looser_overlap_finds_the_object_a_stricter_one_misses(self) -> None:
        """Record a's second detection overlaps its object by 440 / 480 pixels."""
        assert _row(SmallObjectRecall(iou=0.95), "a")["small_found"] == 1
        assert _row(SmallObjectRecall(iou=0.9), "a")["small_found"] == 2


# ---------------------------------------------------------------------------
# The known answer as a training loop holds it: one array per record
# ---------------------------------------------------------------------------
class ObjectRecall(RecordMetric):
    """The known answer for a model that gives arrays: two places per record, ``target`` 1 where an object is
    annotated, ``predictions`` the score at each place; a score of 0.5 or more finds the object."""

    predictions: np.ndarray = Input(doc="The score at each place.")
    target: np.ndarray = Input(doc="1 where an object is annotated.")
    objects: int = Output(doc="Annotated objects.")
    found: int = Output(doc="Those found.")

    def compute(self) -> Dict[str, Any]:
        objects = np.asarray(self.target).reshape(-1) > 0.5
        found = objects & (np.asarray(self.predictions).reshape(-1) >= 0.5)
        return {"objects": int(objects.sum()), "found": int(found.sum())}

    def fold(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        objects = sum(row["objects"] for row in rows)
        return {"object_recall": sum(row["found"] for row in rows) / objects if objects else float("nan")}


#: Records a, b and c as arrays — the scores a model gives and the annotated places: 2 of 2 objects found, 0 of 1,
#: 1 of 2.
SCORES = np.array([[0.9, 0.8], [0.1, 0.0], [0.7, 0.2]], dtype="float32")
OBJECTS = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype="float32")


def object_rows() -> List[Dict[str, Any]]:
    """Each record's row of :class:`ObjectRecall`, computed directly."""
    metric = ObjectRecall()
    return [dict(metric.run(predictions=scores, target=objects)) for scores, objects in zip(SCORES, OBJECTS)]


class TestTheKnownAnswerAsArrays:
    def test_the_fold_is_neither_the_mean_of_the_records_nor_the_mean_of_two_batches(self) -> None:
        """Three records in batches of two: what a loop that averages would report instead."""
        rows = object_rows()
        assert [(row["objects"], row["found"]) for row in rows] == [(2, 2), (1, 0), (2, 1)]
        assert ObjectRecall().fold(rows) == {"object_recall": pytest.approx(0.6)}
        assert sum(row["found"] / row["objects"] for row in rows) / 3 == pytest.approx(0.5)
        by_batch = [ObjectRecall().fold(batch)["object_recall"] for batch in (rows[:2], rows[2:])]
        assert sum(by_batch) / 2 == pytest.approx(7 / 12)

    @pytest.mark.parametrize("sizes", [(3,), (2, 1), (1, 1, 1)], ids=["one batch", "2 + 1", "one by one"])
    def test_batch_rows_gives_each_records_row_whatever_the_batches(self, sizes: Sequence[int]) -> None:
        metric, rows, start = ObjectRecall(), [], 0
        for size in sizes:
            rows += batch_rows(metric, SCORES[start : start + size], OBJECTS[start : start + size], "AnyLoop")
            start += size
        assert rows == object_rows()

    def test_a_marker_a_config_wrote_is_built_and_anything_else_refused(self) -> None:
        assert isinstance(as_record_metric(PartialClass(ObjectRecall), "AnyLoop"), ObjectRecall)
        with pytest.raises(TypeError, match="AnyLoop: `metric` must be a RecordMetric, got NoneType"):
            as_record_metric(None, "AnyLoop")


# ---------------------------------------------------------------------------
# The per-record half is an op
# ---------------------------------------------------------------------------
class TestThePerRecordHalfIsAnOp:
    def test_it_adds_its_outputs_to_the_record_and_keeps_the_rest(self) -> None:
        record = {**RECORDS["c"], "record_id": "c", "file": "c.png"}
        scored = SmallObjectRecall()(record)
        assert scored["small_objects"] == 2 and scored["small_found"] == 1 and scored["small_missed"] == 1
        assert scored["record_id"] == "c" and scored["file"] == "c.png"
        assert scored["predictions"] is record["predictions"]
        assert "small_objects" not in record, "the record handed in is left as it was"

    def test_a_record_without_predictions_is_refused_naming_the_entry(self) -> None:
        with pytest.raises(ValueError, match="needs the input 'predictions'.*keys: {predictions: <entry>}"):
            SmallObjectRecall()({"target": RECORDS["a"]["target"]})

    def test_predictions_of_another_type_are_refused(self) -> None:
        with pytest.raises(ValueError, match="'predictions' must be of type Boxes.*is of type list"):
            SmallObjectRecall()({"predictions": [[10, 10, 30, 30]], "target": RECORDS["a"]["target"]})

    def test_entries_under_other_names_are_read_and_written_through_keys(self) -> None:
        metric = SmallObjectRecall(keys={"predictions": "detections", "small_missed": "missed"})
        record = {"detections": RECORDS["b"]["predictions"], "target": RECORDS["b"]["target"]}
        scored = metric(record)
        assert scored["missed"] == 1 and "small_missed" not in scored

    def test_a_metric_that_writes_no_fold_says_so(self) -> None:
        class RowsOnly(RecordMetric):
            predictions: Boxes = Input(doc="The detections.")
            boxes: int = Output(doc="How many there are.")

            def compute(self) -> Dict[str, Any]:
                return {"boxes": len(self.predictions.boxes)}

        with pytest.raises(NotImplementedError, match="RowsOnly must implement fold"):
            RowsOnly().fold([{"boxes": 3}])

    def test_a_slot_may_not_be_named_fold(self) -> None:
        """A setting or an entry of that name would hide the metric's second half."""
        with pytest.raises(TypeError, match="Clashing: the slot name 'fold' is taken by RecordMetric"):

            class Clashing(RecordMetric):
                predictions: Boxes = Input(doc="The detections.")
                fold: float = Output(doc="Not a name a slot may take.")  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# What a metric reads and gives
# ---------------------------------------------------------------------------
class OnlyPredictions(RecordMetric):
    """Reads no truth: how many detections a record got."""

    predictions: Boxes = Input(doc="The detections.")
    detections: int = Output(doc="How many there are.")

    def compute(self) -> Dict[str, Any]:
        return {"detections": len(self.predictions.boxes)}

    def fold(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        return {"detections_per_record": sum(row["detections"] for row in rows) / len(rows)}


class TestWhatAMetricReads:
    def test_it_is_read_off_the_inputs_of_the_class(self) -> None:
        assert metric_needs(SmallObjectRecall) == MetricNeeds(output="Boxes", target="Boxes")

    def test_an_instance_answers_as_its_class_does(self) -> None:
        assert metric_needs(SmallObjectRecall(max_side=8)) == MetricNeeds(output="Boxes", target="Boxes")

    def test_a_metric_that_reads_no_truth_declares_none(self) -> None:
        assert metric_needs(OnlyPredictions) == MetricNeeds(output="Boxes", target="")

    def test_an_input_that_is_no_item_type_reads_any(self) -> None:
        class OnArrays(RecordMetric):
            predictions: np.ndarray = Input(doc="The class scores.")
            target: int = Input(doc="The class id.")
            correct: int = Output(doc="1 when the top score is the class.")

        assert metric_needs(OnArrays) == MetricNeeds(output="*", target="*")

    def test_a_metric_without_a_predictions_input_is_refused(self) -> None:
        class NoPredictions(RecordMetric):
            image: Image = Input(doc="The picture.")
            mean: float = Output(doc="Its mean.")

        with pytest.raises(TypeError, match="NoPredictions declares no input named 'predictions'"):
            metric_needs(NoPredictions)


# ---------------------------------------------------------------------------
# The rows are kept in the derived store, by record id
# ---------------------------------------------------------------------------
_MODEL_RUNS = {"count": 0}


@configurable
class CannedDetector:
    """Stands in for a model: writes the record's known detections, and counts every run.

    Args:
        version: A setting of the model; another value is another model.
    """

    def __init__(self, version: int = 1) -> None:
        self.version = version

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        _MODEL_RUNS["count"] += 1
        return {**record, "predictions": RECORDS[record["record_id"]]["predictions"]}


@pytest.fixture
def model_runs() -> Iterator[Dict[str, int]]:
    _MODEL_RUNS["count"] = 0
    yield _MODEL_RUNS
    _MODEL_RUNS["count"] = 0


def _score_into(root: Path, metric: RecordMetric, version: int = 1) -> str:
    """Score the three records with their predictions and rows kept under ``root``; the rows' producer."""
    store = DerivedStore(root=str(root))
    model = Derive(ops=[CannedDetector(version=version)], outputs=["predictions"], store=store)
    rows = Derive(ops=[model, metric], outputs=list(metric.produces), store=store)
    for record_id, entries in RECORDS.items():
        rows({"record_id": record_id, "target": entries["target"]})
    rows.close()
    store.close()
    return rows.producer


class TestTheRowsAreKeptByRecordId:
    def test_a_second_run_reads_the_rows_and_runs_no_model(self, tmp_path: Path, model_runs: Dict[str, int]) -> None:
        first = _score_into(tmp_path, SmallObjectRecall())
        assert model_runs["count"] == 3
        second = _score_into(tmp_path, SmallObjectRecall())
        assert model_runs["count"] == 3 and second == first

    def test_a_slice_is_folded_from_the_store_without_the_model(
        self, tmp_path: Path, model_runs: Dict[str, int]
    ) -> None:
        metric = SmallObjectRecall()
        producer = _score_into(tmp_path, metric)
        ran = model_runs["count"]
        store = DerivedStore(root=str(tmp_path))
        rows = kept_rows(store, producer, metric, ["a", "c"])
        assert rows == [
            {"small_objects": 2, "small_found": 2, "small_missed": 0},
            {"small_objects": 2, "small_found": 1, "small_missed": 1},
        ]
        assert metric.fold(rows) == {"small_object_recall": pytest.approx(0.75)}
        assert metric.fold(kept_rows(store, producer, metric, ["a", "b", "c"])) == {
            "small_object_recall": pytest.approx(0.6)
        }
        assert model_runs["count"] == ran

    def test_each_output_is_a_column_of_its_own(self, tmp_path: Path, model_runs: Dict[str, int]) -> None:
        """What an app sorts on: the records with the most missed objects first."""
        producer = _score_into(tmp_path, SmallObjectRecall())
        missed = DerivedStore(root=str(tmp_path)).table(producer, "small_missed")
        assert {record_id: missed.get(record_id) for record_id in missed.ids()} == {"a": 0, "b": 1, "c": 1}

    def test_another_setting_of_the_metric_keeps_new_rows_and_runs_no_model(
        self, tmp_path: Path, model_runs: Dict[str, int]
    ) -> None:
        first = _score_into(tmp_path, SmallObjectRecall())
        stricter = SmallObjectRecall(iou=0.95)
        second = _score_into(tmp_path, stricter)
        assert second != first
        assert model_runs["count"] == 3, "the predictions were read from the store"
        store = DerivedStore(root=str(tmp_path))
        assert kept_rows(store, second, stricter, ["a"]) == [{"small_objects": 2, "small_found": 1, "small_missed": 1}]
        assert kept_rows(store, first, SmallObjectRecall(), ["a"]) == [
            {"small_objects": 2, "small_found": 2, "small_missed": 0}
        ], "the first setting's rows stay as they were"

    def test_another_model_gets_rows_of_its_own(self, tmp_path: Path, model_runs: Dict[str, int]) -> None:
        """A row is kept under the model that gave the predictions: one model's rows are never read for another."""
        first = _score_into(tmp_path, SmallObjectRecall(), version=1)
        second = _score_into(tmp_path, SmallObjectRecall(), version=2)
        assert second != first
        assert model_runs["count"] == 6

    def test_rows_kept_under_other_entries_come_back_by_output_name(
        self, tmp_path: Path, model_runs: Dict[str, int]
    ) -> None:
        """``fold`` reads a row by the metric's own output names, whatever entry each was written under."""
        metric = SmallObjectRecall(keys={"small_objects": "tiny", "small_found": "tiny_found"})
        producer = _score_into(tmp_path, metric)
        store = DerivedStore(root=str(tmp_path))
        assert store.table(producer, "tiny").get("c") == 2 and store.table(producer, "tiny_found").get("c") == 1
        rows = kept_rows(store, producer, metric, ["c"])
        assert rows == [{"small_objects": 2, "small_found": 1, "small_missed": 1}]

    def test_a_record_without_a_kept_row_is_named(self, tmp_path: Path, model_runs: Dict[str, int]) -> None:
        metric = SmallObjectRecall()
        producer = _score_into(tmp_path, metric)
        with pytest.raises(KeyError, match="never-scored"):
            kept_rows(DerivedStore(root=str(tmp_path)), producer, metric, ["a", "never-scored"])


# ---------------------------------------------------------------------------
# The value over the records an app keeps
# ---------------------------------------------------------------------------
def _kept_by_an_app() -> List[Dict[str, Any]]:
    """Six records as an app keeps them once its graph ran: the three known ones twice over (a, b, c, a, b, c),
    each the numbers the metric gave beside whatever else the app keeps of the record."""
    metric = SmallObjectRecall()
    return [{"known": key, "file": f"{key}{turn}.png", **_row(metric, key)} for turn in (0, 1) for key in "abc"]


class TestTheValueOverAnAppsKeptRecords:
    """An app keeps each record's numbers in a cache of its own and filters on them; the value over the records a
    filter keeps is the fold of those numbers — 6 of 10 found over all six, 2 of 6 where an object was missed,
    6 of 8 without the two records b."""

    def test_the_three_known_values(self) -> None:
        kept = _kept_by_an_app()
        ops = [CannedDetector(), SmallObjectRecall()]
        assert folded(ops, kept) == [
            {"metric": "SmallObjectRecall", "name": "small_object_recall", "value": pytest.approx(0.6), "records": 6}
        ]
        missed = folded(ops, [record for record in kept if record["small_missed"] > 0])
        assert (missed[0]["value"], missed[0]["records"]) == (pytest.approx(1 / 3), 4)
        without_b = folded(ops, [record for record in kept if record["known"] != "b"])
        assert (without_b[0]["value"], without_b[0]["records"]) == (pytest.approx(0.75), 4)

    def test_one_metric_is_a_graph_of_one(self) -> None:
        assert folded(SmallObjectRecall(), _kept_by_an_app())[0]["value"] == pytest.approx(0.6)

    def test_a_graph_without_a_metric_has_no_value(self) -> None:
        assert folded([CannedDetector(), "not an op", None], _kept_by_an_app()) == []

    def test_a_graph_without_a_metric_looks_at_no_record(self) -> None:
        """An app hands its records as it walks them: nothing is walked for a graph that holds no metric."""
        walked: List[int] = []

        def records() -> Iterator[Dict[str, Any]]:
            for number, record in enumerate(_kept_by_an_app()):
                walked.append(number)
                yield record

        assert folded([CannedDetector()], records()) == []
        assert walked == []

    def test_a_metric_inside_another_ops_own_list_is_found(self, tmp_path: Path) -> None:
        """A graph that keeps its rows wraps the metric in a ``Derive``."""
        wrapped = Derive(ops=[CannedDetector(), SmallObjectRecall()], outputs=["small_objects"], store=None)
        assert [entry["name"] for entry in folded([wrapped], _kept_by_an_app())] == ["small_object_recall"]

    def test_a_record_without_the_numbers_is_left_out_and_counted_out(self) -> None:
        """A record the model has not run on yet, and one whose number was kept as nothing."""
        kept = _kept_by_an_app()
        kept[1] = {"known": "b", "file": "b0.png"}
        kept[2] = {**kept[2], "small_found": None}
        (entry,) = folded(SmallObjectRecall(), kept)
        # left: a (2 of 2), a (2 of 2), b (0 of 1), c (1 of 2)
        assert (entry["value"], entry["records"]) == (pytest.approx(5 / 7), 4)

    def test_no_record_with_the_numbers_gives_no_value(self) -> None:
        assert folded(SmallObjectRecall(), []) == []
        assert folded(SmallObjectRecall(), [{"known": "a"}]) == []

    def test_numbers_kept_under_other_entries_are_read_through_keys(self) -> None:
        metric = SmallObjectRecall(keys={"small_objects": "tiny", "small_found": "tiny_found"})
        kept = [{"tiny": 2, "tiny_found": 1, "small_missed": 1}, {"tiny": 2, "tiny_found": 2, "small_missed": 0}]
        (entry,) = folded(metric, kept)
        assert (entry["value"], entry["records"]) == (pytest.approx(0.75), 2)

    def test_a_value_that_is_not_a_number_is_none(self) -> None:
        """Nothing under 16 pixels: the recall was not measured, and a list answer cannot carry a NaN."""
        metric = SmallObjectRecall(max_side=16)
        kept = [_row(metric, key) for key in "abc"]
        assert folded(metric, kept) == [
            {"metric": "SmallObjectRecall", "name": "small_object_recall", "value": None, "records": 3}
        ]

    def test_every_metric_of_a_graph_gives_its_values_in_the_graphs_order(self) -> None:
        kept = [{**record, "detections": 3} for record in _kept_by_an_app()]
        answers = folded([OnlyPredictions(), SmallObjectRecall()], kept)
        assert [(entry["metric"], entry["name"]) for entry in answers] == [
            ("OnlyPredictions", "detections_per_record"),
            ("SmallObjectRecall", "small_object_recall"),
        ]
        assert answers[0]["value"] == 3.0

    def test_only_the_numbers_of_a_fold_are_values(self) -> None:
        class WithAList(RecordMetric):
            predictions: Boxes = Input(doc="The detections.")
            detections: int = Output(doc="How many there are.")

            def fold(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
                counts = [row["detections"] for row in rows]
                return {"per_record": counts, "most": max(counts), "any": bool(counts)}

        assert folded(WithAList(), [{"detections": 3}, {"detections": 1}]) == [
            {"metric": "WithAList", "name": "most", "value": 3.0, "records": 2}
        ]


# ---------------------------------------------------------------------------
# A metric that reads the truth, inside an op that keeps what its ops computed
# ---------------------------------------------------------------------------
class Grouped:
    """An op that holds other ops and keeps nothing of what they compute."""

    def __init__(self, ops: List[Any]) -> None:
        self.ops = list(ops)


def _keeping(*ops: Any) -> Derive:
    """A ``Derive`` over ``ops``: it runs them once per record and reads their answers from its store after."""
    return Derive(ops=list(ops), outputs=["small_objects"], store=DerivedStore(root="never-opened"))


class TestATruthReadingMetricInsideAKeepingOp:
    """A ``Derive`` runs its ops once per record and reads what they wrote from its store from then on. A metric
    that reads the truth inside one is not run again when the truth changes: with record b's box moved onto its
    detection the kept rows still fold to 0.6 where the annotations give 0.8. An app whose annotations can be
    edited asks which metrics of a graph sit so, and refuses the graph."""

    def test_the_metric_the_entry_it_reads_the_truth_from_and_the_keeping_op_are_named(self) -> None:
        (found,) = kept_truth_metrics([_keeping(CannedDetector(), SmallObjectRecall())])
        assert (found["metric"], found["target"], found["keeper"]) == ("SmallObjectRecall", "target", "Derive")

    def test_the_reason_says_what_to_do(self) -> None:
        (found,) = kept_truth_metrics([_keeping(CannedDetector(), SmallObjectRecall())])
        assert found["why"] == (
            "SmallObjectRecall reads the annotations (target) and sits inside a Derive, which would keep its "
            "numbers past an annotation edit. Keep the model's answer in the Derive and put SmallObjectRecall "
            "after it."
        )

    def test_a_metric_after_the_keeping_op_is_not_named(self) -> None:
        """The layout that follows an edit: the model's answer is kept, the metric is computed from it."""
        model = Derive(ops=[CannedDetector()], outputs=["predictions"], store=DerivedStore(root="never-opened"))
        assert kept_truth_metrics([model, SmallObjectRecall()]) == []

    def test_the_model_kept_inside_the_metrics_own_keeping_op_names_the_metric(self) -> None:
        """Two of them nested: the inner keeps the predictions, the outer the metric's rows."""
        model = Derive(ops=[CannedDetector()], outputs=["predictions"], store=DerivedStore(root="never-opened"))
        assert [found["metric"] for found in kept_truth_metrics([_keeping(model, SmallObjectRecall())])] == [
            "SmallObjectRecall"
        ]

    def test_at_any_depth(self) -> None:
        inside_a_group = [_keeping(CannedDetector(), Grouped([SmallObjectRecall()]))]
        a_group_around = [Grouped([_keeping(CannedDetector(), SmallObjectRecall())])]
        for graph in (inside_a_group, a_group_around):
            assert [(found["metric"], found["keeper"]) for found in kept_truth_metrics(graph)] == [
                ("SmallObjectRecall", "Derive")
            ]

    def test_the_entry_is_the_one_the_metric_reads_through_keys(self) -> None:
        (found,) = kept_truth_metrics([_keeping(SmallObjectRecall(keys={"target": "annotated"}))])
        assert found["target"] == "annotated"
        assert "reads the annotations (annotated)" in found["why"]

    def test_a_metric_that_reads_no_truth_is_not_named(self) -> None:
        """How many detections a record got depends on the record alone: keeping it is right."""
        assert kept_truth_metrics([_keeping(CannedDetector(), OnlyPredictions())]) == []

    def test_an_op_that_holds_ops_and_keeps_nothing_names_none(self) -> None:
        assert kept_truth_metrics([Grouped([CannedDetector(), SmallObjectRecall()])]) == []

    def test_a_graph_without_a_metric_and_a_metric_alone_name_none(self) -> None:
        assert kept_truth_metrics([]) == []
        assert kept_truth_metrics([_keeping(CannedDetector()), "not an op", None]) == []
        assert kept_truth_metrics(SmallObjectRecall()) == []

    def test_every_metric_kept_is_named_in_the_graphs_order(self) -> None:
        stricter = SmallObjectRecall(iou=0.95, keys={"target": "annotated"})
        graph = [_keeping(CannedDetector(), SmallObjectRecall(), OnlyPredictions(), stricter)]
        assert [found["target"] for found in kept_truth_metrics(graph)] == ["target", "annotated"]


# ---------------------------------------------------------------------------
# Finding the metrics a model and a dataset allow
# ---------------------------------------------------------------------------
@configurable(task="detection", role="metric")
class NotARecordMetric:
    """A registered metric of another kind: it must not be listed."""


@configurable(task="detection", role="metric")
class ReadsNoPredictions(RecordMetric):
    """A registered record metric that names no model output: it cannot be offered, so it is not listed."""

    image: Image = Input(doc="The picture.")
    pixels: int = Output(doc="How many it holds.")


def _listed(rows: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
    found = [row for row in rows if row["metric"] == name]
    assert len(found) == 1, f"{name} is listed {len(found)} times in {[row['metric'] for row in rows]}"
    return found[0]


class TestFindingMetrics:
    def test_a_registered_metric_is_listed_with_what_it_reads_and_gives(self) -> None:
        row = _listed(list_metrics(), "SmallObjectRecall")
        assert row == {
            "metric": "SmallObjectRecall",
            "class": f"{__name__}.SmallObjectRecall",
            "task": "detection",
            "output": "Boxes",
            "target": "Boxes",
            "gives": ["small_objects", "small_found", "small_missed"],
        }

    def test_only_record_metrics_are_listed(self) -> None:
        assert "NotARecordMetric" not in [row["metric"] for row in list_metrics()]

    def test_a_metric_that_reads_no_predictions_is_left_out_and_the_others_stay(self) -> None:
        names = [row["metric"] for row in list_metrics()]
        assert "ReadsNoPredictions" not in names and "SmallObjectRecall" in names

    def test_the_list_is_narrowed_to_a_task(self) -> None:
        assert "SmallObjectRecall" in [row["metric"] for row in list_metrics(task="detection")]
        assert "SmallObjectRecall" not in [row["metric"] for row in list_metrics(task="classification")]

    def test_a_metric_is_offered_where_the_output_and_the_truth_fit(self) -> None:
        row = _listed(offered_metrics(output="Boxes", target="Boxes"), "SmallObjectRecall")
        assert row["offered"] is True and row["why"] == ""

    def test_a_model_that_gives_something_else_is_told_so(self) -> None:
        row = _listed(offered_metrics(output="Probabilities", target="Boxes"), "SmallObjectRecall")
        assert row["offered"] is False
        assert row["why"] == "it reads Boxes predictions, and the model gives Probabilities"

    def test_records_without_a_truth_are_told_so(self) -> None:
        row = _listed(offered_metrics(output="Boxes"), "SmallObjectRecall")
        assert row["offered"] is False
        assert row["why"] == "it compares with each record's Boxes truth, and the records carry none"

    def test_a_truth_of_another_type_is_told_so(self) -> None:
        row = _listed(offered_metrics(output="Boxes", target="Label"), "SmallObjectRecall")
        assert row["offered"] is False
        assert row["why"] == "it compares with a Boxes truth, and the records carry a Label"

    def test_the_offer_is_narrowed_to_a_task(self) -> None:
        names = [row["metric"] for row in offered_metrics(output="Boxes", target="Boxes", task="classification")]
        assert "SmallObjectRecall" not in names


# ---------------------------------------------------------------------------
# The module stays free of every ML framework
# ---------------------------------------------------------------------------
def test_the_module_loads_no_ml_framework() -> None:
    """A fresh interpreter: this suite's own process has torch loaded already."""
    script = (
        "import sys\n"
        "import matrainer.record_metrics\n"
        "heavy = ['torch', 'torchmetrics', 'pytorch_lightning', 'tensorflow', 'keras', 'jax', 'mlx']\n"
        "print('LOADED=' + ','.join(name for name in heavy if name in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "LOADED=\n" in result.stdout, result.stdout
