"""``KerasRecordMetric`` — a project's own record metric as a ``keras.metrics.Metric``.

Keras' protocol is ``update_state(y_true, y_pred)`` / ``result()`` / ``reset_state()``, and a Keras 3 metric may
answer a dict: ``model.evaluate`` reports each of its names. :class:`KerasRecordMetric` keeps a row per record in
Python and answers the record metric's fold over every row since the last reset, by the fold's own names — so it
goes in ``KerasRunnable``'s compiled metrics and in ``TensorFlowRunnable``'s per-split ones.

Python rows meet two engine facts, both measured (2026-11-30):

* **The tensorflow engine traces steps** (``tf.function``). An update inside a trace runs through
  ``tf.py_function``, so the rows are kept when the step runs. ``TensorFlowRunnable`` reads ``result()`` outside
  its trace and gets the fold; ``model.compile`` traces the step that reads it as well, where no row exists yet,
  so a compiled model on that engine is refused unless it runs eagerly (``run_eagerly=True``).
* **The jax engine traces every metric update**, also with ``run_eagerly=True`` (Keras builds its compiled
  metrics through ``jax.eval_shape``), so it is refused.

The torch engine runs Keras' steps eagerly, and the metric works as written there.
"""

from typing import Any, Dict, List, Mapping, Optional

from confluid import Partial, configurable
from loggair import get_logger
from recordstream.keras import keras, keras_backend

from matrainer.record_metrics import RecordMetric, as_record_metric, batch_rows

logger = get_logger(__name__)

__all__ = ["KerasRecordMetric"]


def _several_processes() -> bool:
    """Whether this evaluation is spread over several processes, as the engine Keras runs on reports it."""
    if keras_backend() == "torch":
        import torch.distributed

        return bool(torch.distributed.is_available() and torch.distributed.is_initialized())
    if keras_backend() == "tensorflow":
        import tensorflow as tf

        return tf.distribute.get_strategy().cluster_resolver is not None  # a multi-worker strategy
    return False


def _tracing() -> bool:
    """Whether Keras is tracing the call (``tf.function``) rather than running it, on the tensorflow engine."""
    if keras_backend() != "tensorflow":
        return False
    import tensorflow as tf

    return not tf.executing_eagerly()


@configurable(role="metric", framework="keras")
class KerasRecordMetric(keras.metrics.Metric):
    """A record metric (:class:`~matrainer.record_metrics.RecordMetric`) as a Keras metric.

    It goes wherever a Keras metric goes: ``KerasRunnable``'s ``metrics:`` / ``val_metrics:`` / ``test_metrics:``
    slots, ``TensorFlowRunnable``'s per-split ones, a ``model.compile(metrics=...)``. ``update_state(y_true,
    y_pred)`` keeps a row per record (record ``i`` is ``y_pred[i]`` and ``y_true[i]``); ``result()`` is the
    metric's fold over every row since ``reset_state()``.

    Args:
        metric: The record metric: an instance, or the marker a config wrote for one.
        name: Keras' own metric name; the reported names are the fold's.
        dtype: Keras' own metric dtype.
    """

    def __init__(
        self, metric: Optional[Partial[RecordMetric]] = None, name: Optional[str] = None, dtype: Any = None
    ) -> None:
        super().__init__(name=name, dtype=dtype)
        self.metric = metric
        self._rows: List[Mapping[str, Any]] = []

    def update_state(self, y_true: Any, y_pred: Any, sample_weight: Any = None) -> None:
        """Keep a row per record of the batch — through ``tf.py_function`` inside a trace."""
        if keras_backend() == "jax":
            raise RuntimeError(
                "KerasRecordMetric keeps its rows in Python, and on the jax engine Keras traces every metric "
                "update. Run Keras on the torch or tensorflow engine (KERAS_BACKEND)."
            )
        if _several_processes():
            raise RuntimeError(
                "KerasRecordMetric folds its rows in one process, and this evaluation is spread over several. "
                "Evaluate in one process."
            )
        if _tracing():
            import tensorflow as tf

            tf.py_function(self._keep, [y_true, y_pred], [])
        else:
            self._keep(y_true, y_pred)

    def _keep(self, y_true: Any, y_pred: Any) -> None:
        self.metric = as_record_metric(self.metric, "KerasRecordMetric")
        predictions, target = keras.ops.convert_to_numpy(y_pred), keras.ops.convert_to_numpy(y_true)
        self._rows.extend(batch_rows(self.metric, predictions, target, "KerasRecordMetric"))

    def result(self) -> Dict[str, float]:
        """The metric's value over every row kept since the last :meth:`reset_state`, by the fold's own names."""
        if _tracing():
            raise RuntimeError(
                "KerasRecordMetric folds rows kept in Python, and Keras traces the step that reads it (a compiled "
                "model on the tensorflow engine), where no row exists yet. Compile with run_eagerly=True, run Keras "
                "on the torch engine, or train with TensorFlowRunnable, which reads its metrics outside the trace."
            )
        self.metric = as_record_metric(self.metric, "KerasRecordMetric")
        logger.debug(f"KerasRecordMetric: folding {len(self._rows)} rows of {type(self.metric).__name__}")
        return {name: float(value) for name, value in self.metric.fold(list(self._rows)).items()}

    def reset_state(self) -> None:
        """Forget every kept row."""
        self._rows = []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "KerasRecordMetric":
        """Refused: Keras' config of a metric is JSON, and the record metric is not in it.

        Keras saves a compiled model's metrics by their config, so a config holding the record metric would make
        ``model.save`` (a ``ModelCheckpoint``) fail. ``TensorFlowRunnable`` clones a live metric per split through
        ``from_config`` and, refused, shares the instance: safe here, because each pass resets the rows before it
        runs and reads them after.
        """
        raise NotImplementedError(
            f"KerasRecordMetric cannot be rebuilt from Keras' config {sorted(config)}: the record metric is not "
            "in it. Build one with KerasRecordMetric(metric=...)."
        )
