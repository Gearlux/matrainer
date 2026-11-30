"""A record metric in a JAX loop's metric slots (`matrainer.jax.JaxRecordMetric`).

The loop scores a record metric it finds in a split's slots by itself: each batch's rows are kept, and the pass's
value is the metric's fold over every row. The known answer of ``tests/test_record_metrics.py`` (three records,
2 of 2, 0 of 1 and 1 of 2 objects found) is evaluated in batches of two, where a mean of per-batch values would be
0.583 and a mean of per-record values 0.5; the loop must report the fold of the rows computed directly, 0.6.
"""

from typing import Any, Optional

import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

from confluid import PartialClass  # noqa: E402
from flax import nnx  # noqa: E402
from recordstream import Stream  # noqa: E402

from matrainer.jax import JaxRecordMetric  # noqa: E402
from matrainer.jax.loop import JaxLoopRunnable, JaxLoss  # noqa: E402
from tests.test_record_metrics import OBJECTS, SCORES, ObjectRecall, object_rows  # noqa: E402


class _Same(nnx.Module):
    """A model whose output is its input: each record's image IS the scores the metric reads."""

    def __call__(self, x: Any, training: bool = False) -> Any:
        return x


class _Scorer(JaxLoopRunnable):
    """The smallest task on the JAX loop: the base scores the slots' record metrics."""

    def initialize(self) -> None:
        self._resolve_task_defaults()

    def _default_jax_loss(self) -> Optional[JaxLoss]:
        return "squared_error"


def _records() -> Stream:
    return Stream(source=[{"image": SCORES[i], "target": OBJECTS[i], "idx": i} for i in range(len(SCORES))])


def _evaluated(**slots: Any) -> JaxLoopRunnable:
    runnable = _Scorer(model=_Same(), batch_size=2, task="evaluate", **slots)
    runnable.val_set = _records()
    runnable.run()
    return runnable


def test_an_evaluation_reports_the_fold_of_the_rows_not_a_mean_of_its_batches() -> None:
    runnable = _evaluated(val_metrics=[JaxRecordMetric(metric=ObjectRecall())])
    expected = ObjectRecall().fold(object_rows())["object_recall"]
    assert expected == pytest.approx(0.6)
    assert runnable.computed_metrics["val/object_recall"] == pytest.approx(expected)


def test_a_marker_in_the_shared_slot_is_built_and_scored_beside_the_names_the_task_resolves() -> None:
    """The base scores only the record metrics: a name in the same slot stays the task's to resolve."""
    runnable = _evaluated(metrics=["mse", PartialClass(JaxRecordMetric, metric=ObjectRecall())])
    assert set(runnable.computed_metrics) == {"val/loss", "val/object_recall"}
    assert runnable.computed_metrics["val/object_recall"] == pytest.approx(0.6)


def test_each_pass_folds_only_its_own_rows() -> None:
    """A second pass over record b alone: 0 of 1, where the rows of both passes would give 3 of 6."""
    runnable = _evaluated(val_metrics=[JaxRecordMetric(metric=ObjectRecall())])
    runnable.val_set = Stream(source=[{"image": SCORES[1], "target": OBJECTS[1], "idx": 1}])
    runnable.run()
    assert runnable.computed_metrics["val/object_recall"] == 0.0


class TestWhatItRefuses:
    def test_an_empty_slot(self) -> None:
        with pytest.raises(TypeError, match="JaxRecordMetric: `metric` must be a RecordMetric, got NoneType"):
            JaxRecordMetric().update(SCORES, OBJECTS)

    def test_an_evaluation_spread_over_several_processes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(jax, "process_count", lambda: 2)
        with pytest.raises(RuntimeError, match="folds its rows in one process.*2 processes"):
            JaxRecordMetric(metric=ObjectRecall()).update(SCORES, OBJECTS)
