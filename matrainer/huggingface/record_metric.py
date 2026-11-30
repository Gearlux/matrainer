"""``HuggingFaceRecordMetric`` — a project's own record metric as a Hugging Face ``Trainer``'s ``compute_metrics``.

The ``Trainer``'s protocol is one callable, ``compute_metrics(evaluation)``, handed the predictions and labels of
the whole split at the end of an evaluation — or, under ``batch_eval_metrics``, one batch at a time with
``compute_result`` true on the last. :class:`HuggingFaceRecordMetric` answers both: it keeps a row per record
through :class:`~matrainer.torch.TorchRecordMetric` and gives the fold over every row when the result is asked
for. :class:`~matrainer.huggingface.HuggingFaceRunnable` hands the ``Trainer`` the record metrics of a split's
slots as its ``compute_metrics``.
"""

from typing import Any, Dict, Optional

from confluid import Partial, configurable
from loggair import get_logger

from matrainer.record_metrics import RecordMetric, as_record_metric
from matrainer.torch.metrics import TorchRecordMetric, scalar_metrics

logger = get_logger(__name__)

__all__ = ["HuggingFaceRecordMetric"]


@configurable(role="metric", framework="huggingface")
class HuggingFaceRecordMetric:
    """A record metric (:class:`~matrainer.record_metrics.RecordMetric`) as a ``Trainer``'s ``compute_metrics``.

    Called with an ``EvalPrediction``, record ``i`` is ``predictions[i]`` and ``label_ids[i]``. The answer is the
    metric's fold over every row since the last answer, by the fold's own names (the ``Trainer`` prefixes them:
    ``eval_<name>``). Before the last batch of a ``batch_eval_metrics`` evaluation it answers ``{}``.

    Args:
        metric: The record metric: an instance, or the marker a config wrote for one.
    """

    def __init__(self, metric: Optional[Partial[RecordMetric]] = None) -> None:
        self.metric = metric
        self._scored: Optional[TorchRecordMetric] = None

    def __call__(self, evaluation: Any, compute_result: bool = True) -> Dict[str, float]:
        if self._scored is None:
            self.metric = as_record_metric(self.metric, "HuggingFaceRecordMetric")
            self._scored = TorchRecordMetric(metric=self.metric)
        self._scored.update(evaluation.predictions, evaluation.label_ids)
        if not compute_result:
            return {}
        values = scalar_metrics(self._scored.compute())
        logger.debug(f"HuggingFaceRecordMetric: {type(self.metric).__name__} folded to {values}")
        self._scored = None
        return values
