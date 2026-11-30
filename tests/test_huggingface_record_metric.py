"""A record metric as a Hugging Face ``Trainer``'s metrics hook (`matrainer.huggingface.HuggingFaceRecordMetric`).

The base hands the ``Trainer`` one ``compute_metrics`` over the record metrics in a split's slots. The known answer
of ``tests/test_record_metrics.py`` (three records, 2 of 2, 0 of 1 and 1 of 2 objects found) is evaluated by a real
``Trainer`` in batches of two — once with the predictions of the whole split handed over at the end, once batch by
batch (``batch_eval_metrics``), where a mean of per-batch values would be 0.583 — and must report the fold of the
rows computed directly, 0.6.
"""

from pathlib import Path
from typing import Any, Dict

import pytest

pytest.importorskip("transformers")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from confluid import PartialClass  # noqa: E402
from recordstream import Stream  # noqa: E402

from matrainer.huggingface import HuggingFaceRecordMetric, HuggingFaceRunnable  # noqa: E402
from tests.test_record_metrics import OBJECTS, SCORES, ObjectRecall, object_rows  # noqa: E402


class _Same(nn.Module):
    """A model whose output is its input: each record's image IS the scores the metric reads."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(2, 2)
        with torch.no_grad():
            self.layer.weight.copy_(torch.eye(2))
            self.layer.bias.zero_()

    def forward(self, pixel_values: torch.Tensor, labels: torch.Tensor) -> Dict[str, Any]:
        logits = self.layer(pixel_values)
        return {"loss": nn.functional.mse_loss(logits, labels), "logits": logits}


class _Scorer(HuggingFaceRunnable):
    def initialize(self) -> None:
        self._resolve_task_defaults()


def _evaluated(tmp_path: Path, **arguments: Any) -> HuggingFaceRunnable:
    runnable = _Scorer(
        model=_Same(),
        batch_size=2,
        task="evaluate",
        output_dir=str(tmp_path),
        val_metrics=[HuggingFaceRecordMetric(metric=ObjectRecall())],
    )
    runnable.training_arguments = PartialClass("transformers.TrainingArguments", use_cpu=True, **arguments)
    runnable.val_set = Stream(source=[{"image": SCORES[i], "target": OBJECTS[i], "idx": i} for i in range(3)])
    runnable.run()
    return runnable


def test_an_evaluation_reports_the_fold_of_the_rows(tmp_path: Path) -> None:
    runnable = _evaluated(tmp_path)
    expected = ObjectRecall().fold(object_rows())["object_recall"]
    assert expected == pytest.approx(0.6)
    assert runnable.computed_metrics["val/object_recall"] == pytest.approx(expected)


def test_scored_batch_by_batch_the_rows_of_every_batch_are_folded_once(tmp_path: Path) -> None:
    runnable = _evaluated(tmp_path, batch_eval_metrics=True)
    assert runnable.computed_metrics["val/object_recall"] == pytest.approx(0.6)


def test_a_slot_without_a_record_metric_wires_no_hook() -> None:
    """Names and torchmetrics templates stay the task's: the base's own hook is for record metrics only."""
    runnable = _Scorer(val_metrics=["accuracy"])
    assert runnable._metrics_hook("val") is None
    assert runnable._metrics_hook("test") is None


def test_the_hook_scores_the_splits_own_record_metrics(tmp_path: Path) -> None:
    runnable = _Scorer(test_metrics=[PartialClass(HuggingFaceRecordMetric, metric=ObjectRecall())])
    assert runnable._metrics_hook("val") is None
    hook = runnable._metrics_hook("test")
    assert hook is not None
    from transformers import EvalPrediction

    assert hook(EvalPrediction(predictions=SCORES, label_ids=OBJECTS)) == {"object_recall": pytest.approx(0.6)}


class TestWhatItRefuses:
    def test_an_empty_slot(self) -> None:
        from transformers import EvalPrediction

        with pytest.raises(TypeError, match="HuggingFaceRecordMetric: `metric` must be a RecordMetric, got NoneType"):
            HuggingFaceRecordMetric()(EvalPrediction(predictions=SCORES, label_ids=OBJECTS))

    def test_an_evaluation_spread_over_several_processes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from transformers import EvalPrediction

        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        with pytest.raises(RuntimeError, match="folds its rows in one process"):
            HuggingFaceRecordMetric(metric=ObjectRecall())(EvalPrediction(predictions=SCORES, label_ids=OBJECTS))
