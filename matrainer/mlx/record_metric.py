"""``MlxRecordMetric`` — a project's own record metric in an MLX loop's metric slots (Apple silicon only).

The MLX twin of :class:`matrainer.jax.JaxRecordMetric`, answering the same loop protocol:
:class:`~matrainer.mlx.loop.MlxLoopRunnable` finds it in a split's slots, calls :meth:`MlxRecordMetric.update`
with each batch's outputs and targets, and reports :meth:`MlxRecordMetric.compute` once per pass — the record
metric's fold over every row of the pass, never a mean of per-batch values.
"""

from typing import Any, Dict, List, Mapping, Optional

import mlx.core as mx
import numpy as np
from confluid import Partial, configurable
from loggair import get_logger

from matrainer.record_metrics import RecordMetric, as_record_metric, batch_rows

logger = get_logger(__name__)

__all__ = ["MlxRecordMetric"]


@configurable(role="metric", framework="mlx")
class MlxRecordMetric:
    """A record metric (:class:`~matrainer.record_metrics.RecordMetric`) as an MLX loop scores one.

    ``update(outputs, targets)`` reads a batch one record at a time (record ``i`` is ``outputs[i]`` and
    ``targets[i]``, as numpy arrays); ``compute()`` is the metric's fold over every row since the last
    ``reset()``. The rows are kept in this process, so an evaluation spread over several MLX processes
    (``mx.distributed``) is refused.

    Args:
        metric: The record metric: an instance, or the marker a config wrote for one.
    """

    def __init__(self, metric: Optional[Partial[RecordMetric]] = None) -> None:
        self.metric = metric
        self._rows: List[Mapping[str, Any]] = []

    def update(self, outputs: Any, targets: Any) -> None:
        """Score one batch: a row per record, kept for :meth:`compute`."""
        processes = mx.distributed.init().size()
        if processes > 1:
            raise RuntimeError(
                f"MlxRecordMetric folds its rows in one process, and this evaluation is spread over {processes} "
                "processes. Evaluate in one process."
            )
        self.metric = as_record_metric(self.metric, "MlxRecordMetric")
        plain = None if targets is None else np.asarray(targets)
        self._rows.extend(batch_rows(self.metric, np.asarray(outputs), plain, "MlxRecordMetric"))

    def compute(self) -> Dict[str, float]:
        """The metric's value over every row kept since the last :meth:`reset`, by the fold's own names."""
        self.metric = as_record_metric(self.metric, "MlxRecordMetric")
        logger.debug(f"MlxRecordMetric: folding {len(self._rows)} rows of {type(self.metric).__name__}")
        return {name: float(value) for name, value in self.metric.fold(self._rows).items()}

    def reset(self) -> None:
        """Forget every kept row."""
        self._rows = []
