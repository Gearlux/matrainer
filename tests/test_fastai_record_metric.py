"""A record metric in a fastai ``Learner``'s metrics (`matrainer.fastai.FastaiRecordMetric`).

fastai's own ``AvgMetric`` averages a metric over batches, weighted by their sizes. The known answer of
``tests/test_record_metrics.py`` (three records, 2 of 2, 0 of 1 and 1 of 2 objects found) is validated in batches
of two, where that mean would be 0.583 and a mean of per-record values 0.5; the Learner must report the fold of
the rows computed directly, 0.6.
"""

from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Sequence

import pytest

pytest.importorskip("fastai")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from confluid import flow  # noqa: E402
from recordstream import Stream, batch_tensor  # noqa: E402

from matrainer.fastai import FastaiRecordMetric, FastaiRunnable  # noqa: E402
from tests.test_record_metrics import OBJECTS, SCORES, ObjectRecall, object_rows  # noqa: E402


def _same() -> nn.Linear:
    """A model whose output is its input: each record's image IS the scores the metric reads."""
    layer = nn.Linear(2, 2)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))
        layer.bias.zero_()
    return layer


class _Scorer(FastaiRunnable):
    """The smallest task under a Learner: MSE on the scores, the record metric in the slot."""

    def initialize(self) -> None:
        self.val_set = self._prepare(self.val_set)
        self.model = flow(self.model)
        self._resolve_task_defaults()

    def _targets(self, batch: Any) -> torch.Tensor:
        return batch_tensor(batch, self.target_key, self.device)

    def _default_loss(self) -> nn.Module:
        return nn.MSELoss()

    def _default_fastai_metrics(self) -> List[str]:
        return []

    def _prediction_output(self, preds: Any) -> Dict[str, Any]:
        return {"scores": preds}


def _validated(metric: Any) -> FastaiRunnable:
    runnable = _Scorer(model=_same(), batch_size=2, task="evaluate", val_metrics=[metric])
    runnable.val_set = Stream(source=[{"image": SCORES[i], "target": OBJECTS[i], "idx": i} for i in range(3)])
    runnable.run()
    return runnable


def _learn() -> Any:
    """What a Learner holds after a batch, as far as a metric reads it."""
    return SimpleNamespace(pred=torch.tensor(SCORES), y=torch.tensor(OBJECTS))


def test_a_validation_reports_the_fold_of_the_rows_not_a_mean_of_its_batches() -> None:
    runnable = _validated(FastaiRecordMetric(metric=ObjectRecall()))
    expected = ObjectRecall().fold(object_rows())["object_recall"]
    assert expected == pytest.approx(0.6)
    assert set(runnable.computed_metrics) == {"val/loss", "val/object_recall"}
    assert runnable.computed_metrics["val/object_recall"] == pytest.approx(expected)


def test_the_column_is_named_as_fastai_names_a_metric_class() -> None:
    """fastai names its columns before the first batch, so the name is the metric class's, not the fold's."""

    class SmallRecallMetric(ObjectRecall):
        pass

    runnable = _validated(FastaiRecordMetric(metric=SmallRecallMetric()))
    assert runnable.computed_metrics["val/small_recall"] == pytest.approx(0.6)


def test_reset_forgets_the_rows() -> None:
    metric = FastaiRecordMetric(metric=ObjectRecall())
    metric.reset()
    metric.accumulate(_learn())
    metric.reset()
    metric.accumulate(SimpleNamespace(pred=torch.tensor(SCORES[1:2]), y=torch.tensor(OBJECTS[1:2])))
    assert float(metric.value) == 0.0, "record b alone: 0 of 1"


class TwoNumbers(ObjectRecall):
    def fold(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        return {**super().fold(rows), "objects": float(sum(row["objects"] for row in rows))}


class TestWhatItRefuses:
    def test_an_empty_slot(self) -> None:
        metric = FastaiRecordMetric()
        metric.reset()
        with pytest.raises(TypeError, match="FastaiRecordMetric: `metric` must be a RecordMetric, got NoneType"):
            metric.accumulate(_learn())

    def test_a_fold_of_more_than_one_number(self) -> None:
        metric = FastaiRecordMetric(metric=TwoNumbers())
        metric.reset()
        metric.accumulate(_learn())
        with pytest.raises(ValueError, match="one number per metric.*TwoNumbers folds to 2: object_recall, objects"):
            metric.value

    def test_an_evaluation_spread_over_several_processes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        metric = FastaiRecordMetric(metric=ObjectRecall())
        metric.reset()
        with pytest.raises(RuntimeError, match="folds its rows in one process"):
            metric.accumulate(_learn())
