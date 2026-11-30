"""A record metric in an MLX loop's metric slots (`matrainer.mlx.MlxRecordMetric`), Apple silicon only.

The jax sibling's suite on the MLX loop: the known answer of ``tests/test_record_metrics.py`` evaluated in batches
of two (a mean of per-batch values would be 0.583, of per-record values 0.5) must report the fold of the rows
computed directly, 0.6.
"""

from typing import Any, Optional

import pytest

mx = pytest.importorskip("mlx.core")

import mlx.nn as nn  # noqa: E402
from confluid import PartialClass  # noqa: E402
from recordstream import Stream  # noqa: E402

from matrainer.mlx import MlxRecordMetric  # noqa: E402
from matrainer.mlx.loop import MlxLoopRunnable, MlxLoss  # noqa: E402
from tests.test_record_metrics import OBJECTS, SCORES, ObjectRecall, object_rows  # noqa: E402


class _Same(nn.Module):
    """A model whose output is its input: each record's image IS the scores the metric reads."""

    def __call__(self, x: Any) -> Any:
        return x


class _Scorer(MlxLoopRunnable):
    """The smallest task on the MLX loop: the base scores the slots' record metrics."""

    def initialize(self) -> None:
        self._resolve_task_defaults()

    def _default_mlx_loss(self) -> Optional[MlxLoss]:
        return "mse_loss"


def _records() -> Stream:
    return Stream(source=[{"image": SCORES[i], "target": OBJECTS[i], "idx": i} for i in range(len(SCORES))])


def _evaluated(**slots: Any) -> MlxLoopRunnable:
    runnable = _Scorer(model=_Same(), batch_size=2, task="evaluate", **slots)
    runnable.val_set = _records()
    runnable.run()
    return runnable


def test_an_evaluation_reports_the_fold_of_the_rows_not_a_mean_of_its_batches() -> None:
    runnable = _evaluated(val_metrics=[MlxRecordMetric(metric=ObjectRecall())])
    expected = ObjectRecall().fold(object_rows())["object_recall"]
    assert expected == pytest.approx(0.6)
    assert runnable.computed_metrics["val/object_recall"] == pytest.approx(expected)


def test_a_marker_in_the_shared_slot_is_built_and_scored_beside_the_names_the_task_resolves() -> None:
    """The base scores only the record metrics: a name in the same slot stays the task's to resolve."""
    runnable = _evaluated(metrics=["mse", PartialClass(MlxRecordMetric, metric=ObjectRecall())])
    assert set(runnable.computed_metrics) == {"val/loss", "val/object_recall"}
    assert runnable.computed_metrics["val/object_recall"] == pytest.approx(0.6)


def test_each_pass_folds_only_its_own_rows() -> None:
    """A second pass over record b alone: 0 of 1, where the rows of both passes would give 3 of 6."""
    runnable = _evaluated(val_metrics=[MlxRecordMetric(metric=ObjectRecall())])
    runnable.val_set = Stream(source=[{"image": SCORES[1], "target": OBJECTS[1], "idx": 1}])
    runnable.run()
    assert runnable.computed_metrics["val/object_recall"] == 0.0


class TestWhatItRefuses:
    def test_an_empty_slot(self) -> None:
        with pytest.raises(TypeError, match="MlxRecordMetric: `metric` must be a RecordMetric, got NoneType"):
            MlxRecordMetric().update(mx.array(SCORES), mx.array(OBJECTS))

    def test_an_evaluation_spread_over_several_processes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Two:
            def size(self) -> int:
                return 2

        monkeypatch.setattr(mx.distributed, "init", lambda *args, **kwargs: _Two())
        with pytest.raises(RuntimeError, match="folds its rows in one process.*2 processes"):
            MlxRecordMetric(metric=ObjectRecall()).update(mx.array(SCORES), mx.array(OBJECTS))
