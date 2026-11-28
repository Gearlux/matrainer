"""A record metric in a torch trainer's ``metrics:`` slot (`matrainer.torch.TorchRecordMetric`).

The same metric the record-level suite scores by hand (``tests/test_record_metrics.py``: three records, a
recall of 0.6 on small objects) is fed here the way a detection loop feeds a metric — a list of per-picture
prediction dicts and a list of per-picture target dicts, tensors throughout — and must give the same answer,
whatever the batches. A restated accuracy is held to torchmetrics' own.
"""

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from confluid import configurable, dump, flow, load  # noqa: E402
from recordstream import Stream, batch_tensor  # noqa: E402
from recordstream.algorithm import Input, Output  # noqa: E402
from recordstream.items import Boxes, Image, Label  # noqa: E402
from torchmetrics import MetricCollection  # noqa: E402
from torchmetrics.classification import MulticlassAccuracy  # noqa: E402

from matrainer.record_metrics import RecordMetric  # noqa: E402
from matrainer.torch import TorchLoopRunnable, TorchRecordMetric, build_metric_collection  # noqa: E402
from matrainer.torch.metrics import MetricsSpec, scalar_metrics  # noqa: E402
from tests.test_record_metrics import RECORDS, OnlyPredictions, SmallObjectRecall  # noqa: E402


def _as_the_loop_hands_it(boxes: Boxes) -> Dict[str, torch.Tensor]:
    """One picture's boxes as a detection loop hands them to a metric: a dict of tensors."""
    handed = {
        "boxes": torch.tensor(boxes.boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(boxes.labels, dtype=torch.long),
    }
    if boxes.scores is not None:
        handed["scores"] = torch.tensor(boxes.scores, dtype=torch.float32)
    return handed


PREDICTIONS = [_as_the_loop_hands_it(RECORDS[record_id]["predictions"]) for record_id in ("a", "b", "c")]
TARGETS = [_as_the_loop_hands_it(RECORDS[record_id]["target"]) for record_id in ("a", "b", "c")]


@configurable(task="classification", role="metric")
class Correct(RecordMetric):
    """Accuracy restated as a record metric: plain arrays in, no item type."""

    predictions: np.ndarray = Input(doc="The class scores.")
    target: int = Input(doc="The class id.")
    correct: int = Output(doc="1 when the top score is the class.")

    def compute(self) -> Dict[str, Any]:
        return {"correct": int(int(np.argmax(self.predictions)) == int(self.target))}

    def fold(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        return {"own_accuracy": sum(row["correct"] for row in rows) / len(rows)}


def _scores(rows: int = 50, classes: int = 4, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    logits = torch.tensor(rng.normal(size=(rows, classes)), dtype=torch.float32)
    return logits, torch.tensor(rng.integers(0, classes, size=rows))


# ---------------------------------------------------------------------------
# The known answer, fed in batches
# ---------------------------------------------------------------------------
class TestTheKnownAnswerInBatches:
    @pytest.mark.parametrize("sizes", [(3,), (2, 1), (1, 1, 1)], ids=["one batch", "2 + 1", "one by one"])
    def test_the_recall_counted_by_hand_whatever_the_batches(self, sizes: tuple[int, ...]) -> None:
        metric = TorchRecordMetric(metric=SmallObjectRecall())
        start = 0
        for size in sizes:
            metric.update(PREDICTIONS[start : start + size], TARGETS[start : start + size])
            start += size
        value = metric.compute()
        assert set(value) == {"small_object_recall"}
        assert isinstance(value["small_object_recall"], torch.Tensor)
        assert float(value["small_object_recall"]) == pytest.approx(0.6)

    def test_reset_forgets_the_rows(self) -> None:
        metric = TorchRecordMetric(metric=SmallObjectRecall())
        metric.update(PREDICTIONS, TARGETS)
        metric.reset()
        metric.update(PREDICTIONS[:1], TARGETS[:1])
        assert float(metric.compute()["small_object_recall"]) == 1.0

    def test_called_on_a_batch_it_answers_for_that_batch_and_keeps_every_row(self) -> None:
        """A loop may call a metric instead of updating it: the batch's value comes back, the rows stay."""
        metric = TorchRecordMetric(metric=SmallObjectRecall())
        assert float(metric(PREDICTIONS[:1], TARGETS[:1])["small_object_recall"]) == 1.0  # record a
        assert float(metric(PREDICTIONS[1:], TARGETS[1:])["small_object_recall"]) == pytest.approx(1 / 3)  # b and c
        assert float(metric.compute()["small_object_recall"]) == pytest.approx(0.6)

    def test_a_restated_accuracy_equals_torchmetrics_own_at_any_batch_size(self) -> None:
        logits, classes = _scores()
        for batch in (7, 50):
            own = TorchRecordMetric(metric=Correct())
            reference = MulticlassAccuracy(num_classes=4, average="micro")
            for start in range(0, len(logits), batch):
                own.update(logits[start : start + batch], classes[start : start + batch])
                reference.update(logits[start : start + batch], classes[start : start + batch])
            assert float(own.compute()["own_accuracy"]) == pytest.approx(float(reference.compute()))


# ---------------------------------------------------------------------------
# In a collection, beside the metrics a slot already holds
# ---------------------------------------------------------------------------
class TestInACollection:
    def test_it_reports_beside_a_torchmetrics_metric_under_the_splits_prefix(self) -> None:
        logits, classes = _scores()
        collection = build_metric_collection(
            {
                "accuracy": MulticlassAccuracy(num_classes=4, average="micro"),
                "own": TorchRecordMetric(metric=Correct()),
            }
        ).clone(prefix="val/")
        collection.update(logits, classes)
        values = scalar_metrics(collection.compute())
        assert set(values) == {"val/accuracy", "val/own_accuracy"}
        assert values["val/own_accuracy"] == pytest.approx(values["val/accuracy"])

    def test_the_metric_beside_it_gives_what_it_gives_alone(self) -> None:
        logits, classes = _scores()
        alone = MetricCollection({"accuracy": MulticlassAccuracy(num_classes=4, average="micro")})
        beside = MetricCollection(
            {
                "accuracy": MulticlassAccuracy(num_classes=4, average="micro"),
                "own": TorchRecordMetric(metric=Correct()),
            }
        )
        alone.update(logits, classes)
        beside.update(logits, classes)
        assert float(beside.compute()["accuracy"]) == float(alone.compute()["accuracy"])

    def test_each_splits_clone_folds_its_own_rows(self) -> None:
        collection = build_metric_collection({"small": TorchRecordMetric(metric=SmallObjectRecall())})
        val, test = collection.clone(prefix="val/"), collection.clone(prefix="test/")
        val.update(PREDICTIONS[:1], TARGETS[:1])  # record a: both found
        test.update(PREDICTIONS[1:2], TARGETS[1:2])  # record b: missed
        assert float(val.compute()["val/small_object_recall"]) == 1.0
        assert float(test.compute()["test/small_object_recall"]) == 0.0

    def test_two_settings_of_one_metric_keep_their_own_values(self) -> None:
        """Record a's second object is found at an overlap of 0.5 and missed at 0.95."""
        collection = MetricCollection(
            {
                "loose": TorchRecordMetric(metric=SmallObjectRecall(iou=0.5)),
                "strict": TorchRecordMetric(metric=SmallObjectRecall(iou=0.95)),
            }
        )
        collection.update(PREDICTIONS[:1], TARGETS[:1])
        values = {name: float(value) for name, value in collection.compute().items()}
        assert values == {"loose_small_object_recall": 1.0, "strict_small_object_recall": 0.5}

    def test_the_yaml_of_a_metrics_slot_builds_it(self) -> None:
        document = load(
            """
val_metrics:
  accuracy: !lazy:torchmetrics.classification.MulticlassAccuracy {num_classes: 4, average: micro}
  small: !lazy:matrainer.torch.TorchRecordMetric
    metric: !class:tests.test_record_metrics.SmallObjectRecall {iou: 0.95}
"""
        )
        collection = build_metric_collection(document["val_metrics"], num_classes=4)
        wrapped = dict(collection.items(keep_base=True, copy_state=False))["small"]
        assert isinstance(wrapped, TorchRecordMetric)
        wrapped.update(PREDICTIONS[:1], TARGETS[:1])
        assert float(wrapped.compute()["small_object_recall"]) == 0.5, "the YAML's own overlap setting reached it"

    def test_a_collection_round_trips_through_the_run_document(self) -> None:
        """A tracked run archives its resolved config: the wrapped metric must reload with its settings."""

        @configurable(name="RecordMetricHost")
        class Host:
            def __init__(self) -> None:
                self.payload: Any = None

        host = Host()
        host.payload = MetricCollection({"small": TorchRecordMetric(metric=SmallObjectRecall(iou=0.95))})
        reloaded = load(dump(host)).payload
        assert isinstance(reloaded, MetricCollection)
        reloaded.update(PREDICTIONS[:1], TARGETS[:1])
        assert float(reloaded.compute()["small_object_recall"]) == 0.5


# ---------------------------------------------------------------------------
# What the loop hands over becomes what the metric declared
# ---------------------------------------------------------------------------
class Seen(RecordMetric):
    """Keeps what it was handed, so a test can look at it."""

    predictions: Boxes = Input(doc="The detections.")
    target: Label = Input(doc="The class.")
    seen: int = Output(doc="Always 1.")

    handed: List[Any] = []

    def compute(self) -> Dict[str, Any]:
        type(self).handed.append((self.predictions, self.target))
        return {"seen": 1}

    def fold(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        return {"seen": float(len(rows))}


class TestWhatTheLoopHandsOver:
    def test_a_mapping_becomes_the_declared_item_and_a_value_its_one_value(self) -> None:
        Seen.handed.clear()
        metric = TorchRecordMetric(metric=Seen())
        handed = {**PREDICTIONS[0], "masks": torch.zeros(3, 4, 4)}  # a key the item has no place for
        metric.update([handed], torch.tensor([2]))
        predictions, target = Seen.handed[0]
        assert isinstance(predictions, Boxes) and isinstance(target, Label)
        assert isinstance(predictions.boxes, np.ndarray) and predictions.boxes.shape == (3, 4)
        assert np.asarray(predictions.scores).tolist() == pytest.approx([0.9, 0.8, 0.7])
        assert int(target.value) == 2

    def test_a_metric_that_reads_no_truth_is_handed_none(self) -> None:
        """Records a, b and c hold 3, 1 and 2 detections; what the loop passes as the target is never read."""
        metric = TorchRecordMetric(metric=OnlyPredictions())
        metric.update(PREDICTIONS, None)
        assert float(metric.compute()["detections_per_record"]) == 2.0

    def test_values_that_are_no_tensors_reach_the_metric_as_they_are(self) -> None:
        metric = TorchRecordMetric(metric=Correct())
        metric.update(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), [1, 2])
        assert float(metric.compute()["own_accuracy"]) == 0.5

    def test_a_tensor_with_a_gradient_graph_is_read_all_the_same(self) -> None:
        logits = torch.zeros(2, 3, requires_grad=True) + torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        metric = TorchRecordMetric(metric=Correct())
        metric.update(logits, torch.tensor([1, 2]))
        assert float(metric.compute()["own_accuracy"]) == 0.5


# ---------------------------------------------------------------------------
# What it refuses
# ---------------------------------------------------------------------------
class NeedsThePicture(RecordMetric):
    predictions: Boxes = Input(doc="The detections.")
    image: Image = Input(doc="The picture they were found on.")
    boxes: int = Output(doc="How many there are.")


class TestWhatItRefuses:
    def test_an_empty_slot(self) -> None:
        with pytest.raises(TypeError, match="TorchRecordMetric: `metric` must be a RecordMetric, got NoneType"):
            TorchRecordMetric().update(PREDICTIONS, TARGETS)

    def test_a_metric_that_reads_more_than_a_loop_hands_over(self) -> None:
        with pytest.raises(TypeError, match="NeedsThePicture also reads 'image'.*run it over records"):
            TorchRecordMetric(metric=NeedsThePicture()).update(PREDICTIONS, TARGETS)

    def test_a_mapping_handed_where_the_metric_reads_an_item_without_fields(self) -> None:
        class OnPictures(RecordMetric):
            predictions: Image = Input(doc="A restored picture.")
            mean: float = Output(doc="Its mean.")

        with pytest.raises(TypeError, match=r"handed a mapping \(boxes, labels, scores\).*declared as Image"):
            TorchRecordMetric(metric=OnPictures()).update(PREDICTIONS, None)

    def test_predictions_and_targets_of_different_lengths(self) -> None:
        with pytest.raises(ValueError, match="3 predictions and 2 targets"):
            TorchRecordMetric(metric=SmallObjectRecall()).update(PREDICTIONS, TARGETS[:2])

    def test_an_evaluation_spread_over_several_processes(self) -> None:
        metric = TorchRecordMetric(metric=SmallObjectRecall())
        metric.distributed_available_fn = lambda: True
        with pytest.raises(RuntimeError, match="folds its rows in one process"):
            metric.update(PREDICTIONS, TARGETS)


# ---------------------------------------------------------------------------
# A trainer's own slot, end to end
# ---------------------------------------------------------------------------
class _TinyClassifier(TorchLoopRunnable):
    """The smallest classification task on the bare-torch loop."""

    log_label = "tiny"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("device", "cpu")
        super().__init__(**kwargs)

    def initialize(self) -> None:
        self.model = flow(self.model)
        self._resolve_task_defaults()
        self._build_eval_metrics()

    def _targets(self, batch: Any) -> torch.Tensor:
        return batch_tensor(batch, self.target_key, self.device, dtype=torch.long)

    def _default_loss(self) -> nn.Module:
        return nn.CrossEntropyLoss()

    def _default_metrics(self) -> MetricsSpec:
        return {"accuracy": MulticlassAccuracy(num_classes=3, average="micro")}

    def _prediction_output(self, preds: Any) -> Dict[str, Any]:
        return {"logits": preds}


def test_a_trainers_val_metrics_slot_reports_it_beside_its_own_metric() -> None:
    rng = np.random.default_rng(1)
    records = [
        {"image": rng.normal(size=4).astype("float32"), "target": np.int64(index % 3), "idx": index}
        for index in range(12)
    ]
    runnable = _TinyClassifier(
        model=nn.Linear(4, 3),
        val_metrics={"own": TorchRecordMetric(metric=Correct())},
        batch_size=5,
        task="evaluate",
    )
    runnable.val_set = Stream(source=records)
    runnable.run()
    scored = runnable.computed_metrics
    assert {"val/accuracy", "val/own_accuracy"} <= set(scored)
    assert scored["val/own_accuracy"] == pytest.approx(scored["val/accuracy"])
