"""``JaxRecordMetric`` — a project's own record metric in a JAX loop's metric slots.

The JAX twin of :class:`matrainer.torch.TorchRecordMetric`. JAX ships no metric protocol, so the one this
answers is the loop's: :class:`~matrainer.jax.loop.JaxLoopRunnable` finds it in a split's slots, calls
:meth:`JaxRecordMetric.update` with each batch's outputs and targets, and reports :meth:`JaxRecordMetric.compute`
once per pass — the record metric's fold over every row of the pass, never a mean of per-batch values.
"""

from typing import Any, Dict, List, Mapping, Optional

import jax
from confluid import Partial, configurable
from loggair import get_logger

from matrainer.record_metrics import RecordMetric, as_record_metric, batch_rows

logger = get_logger(__name__)

__all__ = ["JaxRecordMetric"]


@configurable(role="metric", framework="jax")
class JaxRecordMetric:
    """A record metric (:class:`~matrainer.record_metrics.RecordMetric`) as a JAX loop scores one.

    ``update(outputs, targets)`` reads a batch one record at a time (record ``i`` is ``outputs[i]`` and
    ``targets[i]``, as numpy arrays); ``compute()`` is the metric's fold over every row since the last
    ``reset()``. The rows are kept in this process, so an evaluation spread over several JAX processes is refused.

    Args:
        metric: The record metric: an instance, or the marker a config wrote for one.
    """

    def __init__(self, metric: Optional[Partial[RecordMetric]] = None) -> None:
        self.metric = metric
        self._rows: List[Mapping[str, Any]] = []

    def update(self, outputs: Any, targets: Any) -> None:
        """Score one batch: a row per record, kept for :meth:`compute`."""
        processes = jax.process_count()
        if processes > 1:
            raise RuntimeError(
                f"JaxRecordMetric folds its rows in one process, and this evaluation is spread over {processes} "
                "processes. Evaluate in one process."
            )
        self.metric = as_record_metric(self.metric, "JaxRecordMetric")
        self._rows.extend(batch_rows(self.metric, jax.device_get(outputs), jax.device_get(targets), "JaxRecordMetric"))

    def compute(self) -> Dict[str, float]:
        """The metric's value over every row kept since the last :meth:`reset`, by the fold's own names."""
        self.metric = as_record_metric(self.metric, "JaxRecordMetric")
        logger.debug(f"JaxRecordMetric: folding {len(self._rows)} rows of {type(self.metric).__name__}")
        return {name: float(value) for name, value in self.metric.fold(self._rows).items()}

    def reset(self) -> None:
        """Forget every kept row."""
        self._rows = []
