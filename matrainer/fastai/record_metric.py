"""``FastaiRecordMetric`` — a project's own record metric in a fastai ``Learner``'s metrics.

fastai's ``Metric`` protocol is ``reset()`` / ``accumulate(learn)`` / ``value`` / ``name``, and its own
``AvgMetric`` averages a function over batches weighted by their sizes — a mean, never a record metric's fold.
:class:`FastaiRecordMetric` keeps the rows instead, through :class:`~matrainer.torch.TorchRecordMetric` (fastai runs
on torch, so a batch is torch's), and its ``value`` is the fold over every row of the pass.

Two fastai facts shape it. The ``Recorder`` names its columns before the first batch, so the name cannot be the
fold's: it is the record metric's class name in fastai's own spelling (``class2attr``: ``SmallObjectRecall`` →
``small_object_recall``). And a column holds one number, so a fold that gives several is refused in words.
"""

from typing import Any, Optional

from confluid import Partial, configurable
from fastai.learner import Metric
from fastcore.basics import class2attr
from loggair import get_logger

from matrainer.record_metrics import RecordMetric, as_record_metric
from matrainer.torch.metrics import TorchRecordMetric

logger = get_logger(__name__)

__all__ = ["FastaiRecordMetric"]


@configurable(role="metric", framework="fastai")
class FastaiRecordMetric(Metric):
    """A record metric (:class:`~matrainer.record_metrics.RecordMetric`) as a fastai ``Metric``.

    It goes in a ``Learner``'s ``metrics`` — a :class:`~matrainer.fastai.FastaiRunnable`'s ``metrics:`` /
    ``val_metrics:`` / ``test_metrics:`` slot. After each batch, ``accumulate(learn)`` keeps a row per record of
    ``learn.pred`` and ``learn.y``; ``value`` is the metric's fold over every row since ``reset()``.

    Args:
        metric: The record metric: an instance, or the marker a config wrote for one.
    """

    def __init__(self, metric: Optional[Partial[RecordMetric]] = None) -> None:
        self.metric = metric
        self._scored: Optional[TorchRecordMetric] = None

    def reset(self) -> None:
        """Forget every kept row."""
        self._scored = None

    def accumulate(self, learn: Any) -> None:
        """Keep a row per record of the batch the ``Learner`` just ran."""
        if self._scored is None:
            self.metric = as_record_metric(self.metric, "FastaiRecordMetric")
            self._scored = TorchRecordMetric(metric=self.metric)
        self._scored.update(learn.pred, learn.y)

    @property
    def value(self) -> Any:
        """The fold over every row since :meth:`reset` — ``None`` before a batch, as fastai's own metrics."""
        if self._scored is None:
            return None
        values = self._scored.compute()
        if len(values) != 1:
            raise ValueError(
                f"FastaiRecordMetric: fastai reports one number per metric, and {type(self.metric).__name__} folds "
                f"to {len(values)}: {', '.join(values)}. Score it with a fold of one number here."
            )
        logger.debug(f"FastaiRecordMetric: {type(self.metric).__name__} folded to {values}")
        return next(iter(values.values()))

    @property
    def name(self) -> str:
        """The column's name: the record metric's class name, as fastai names a metric class."""
        self.metric = as_record_metric(self.metric, "FastaiRecordMetric")
        return str(class2attr(self.metric, "Metric"))
