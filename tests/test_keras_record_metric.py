"""A record metric in a Keras trainer's metric slots (`matrainer.keras.KerasRecordMetric`).

Keras binds ONE engine per process, at import, so each engine is measured in a fresh interpreter with
``KERAS_BACKEND`` set (:func:`_measure` runs there and prints what it found). The known answer of
``tests/test_record_metrics.py`` (three records, 2 of 2, 0 of 1 and 1 of 2 objects found) is evaluated in batches
of two, where a mean of per-batch values would be 0.583 and a mean of per-record values 0.5; the trainer must
report the fold of the rows computed directly, 0.6:

* on the torch engine through ``KerasRunnable`` (``model.compile`` + ``model.evaluate``, whose steps run eagerly);
* on the tensorflow engine through ``TensorFlowRunnable``, whose traced step updates the metric and whose loop
  reads it outside the trace, and through a model compiled with ``run_eagerly=True``.

Where Keras traces the step that reads the metric (``KerasRunnable`` on the tensorflow engine) or every update
(the jax engine), the fold cannot run, and the metric says so.
"""

import functools
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict

import pytest

from tests.test_record_metrics import OBJECTS, SCORES, ObjectRecall, object_rows

if importlib.util.find_spec("keras") is None:
    pytest.skip("keras is not installed", allow_module_level=True)

_MARK = "MEASURED "


@functools.lru_cache(maxsize=None)
def _measured(engine: str) -> Dict[str, Any]:
    """What :func:`_measure` found in a fresh interpreter bound to ``engine`` (once per engine and process)."""
    if importlib.util.find_spec(engine) is None:
        pytest.skip(f"the {engine} engine is not installed")
    result = subprocess.run(
        [sys.executable, "-c", "from tests.test_keras_record_metric import _measure; _measure()"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "KERAS_BACKEND": engine},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"measuring on {engine} failed:\n{result.stderr[-4000:]}"
    line = next(line for line in result.stdout.splitlines() if line.startswith(_MARK))
    return dict(json.loads(line[len(_MARK) :]))


def _refusal(call: Callable[[], Any]) -> str:
    try:
        call()
    except (RuntimeError, TypeError) as error:
        return str(error)
    return ""


def _measure() -> None:
    """Run in the fresh interpreter: evaluate the known answer, and collect what is refused."""
    from recordstream import Stream
    from recordstream.keras import keras, keras_backend

    from matrainer.keras import KerasRecordMetric, KerasRunnable

    engine = keras_backend()
    found: Dict[str, Any] = {"engine": engine}

    def records() -> Stream:
        return Stream(source=[{"image": SCORES[i], "target": OBJECTS[i], "idx": i} for i in range(3)])

    def same() -> Any:  # a model whose output is its input: each record's image IS the scores
        return keras.Sequential([keras.Input((2,)), keras.layers.Identity()])

    def update_once() -> None:
        KerasRecordMetric(metric=ObjectRecall()).update_state(OBJECTS, SCORES)

    class Compiled(KerasRunnable):
        def initialize(self) -> None:
            self._resolve_task_defaults()

    compiled = Compiled(
        model=same(), loss="mse", batch_size=2, task="evaluate", val_metrics=[KerasRecordMetric(metric=ObjectRecall())]
    )
    compiled.val_set = records()
    found["compiled_refused"] = _refusal(compiled.run)
    if not found["compiled_refused"]:
        found["compiled"] = compiled.computed_metrics["val/object_recall"]
    found["empty_refused"] = _refusal(lambda: KerasRecordMetric().update_state(OBJECTS, SCORES))

    if engine == "torch":
        import tempfile

        import torch.distributed

        with tempfile.TemporaryDirectory() as folder:  # what a ModelCheckpoint does during a fit
            found["save_refused"] = _refusal(lambda: compiled.model.save(str(Path(folder) / "model.keras")))

        spread = (torch.distributed.is_available, torch.distributed.is_initialized)
        torch.distributed.is_available = lambda: True
        torch.distributed.is_initialized = lambda: True
        found["spread_refused"] = _refusal(update_once)
        torch.distributed.is_available, torch.distributed.is_initialized = spread

    if engine == "tensorflow":
        from types import SimpleNamespace

        import tensorflow as tf

        from matrainer.tensorflow.loop import TensorFlowRunnable

        class Loop(TensorFlowRunnable):
            def initialize(self) -> None:
                self._resolve_task_defaults()

        loop = Loop(
            model=same(),
            loss=keras.losses.MeanSquaredError(),
            batch_size=2,
            task="evaluate",
            val_metrics=[KerasRecordMetric(metric=ObjectRecall())],
        )
        loop.val_set = records()
        loop.run()
        found["loop"] = loop.computed_metrics["val/object_recall"]

        eager = same()
        eager.compile(loss="mse", metrics=[KerasRecordMetric(metric=ObjectRecall())], run_eagerly=True)
        found["eager"] = eager.evaluate(SCORES, OBJECTS, batch_size=2, return_dict=True, verbose=0)["object_recall"]

        strategy = tf.distribute.get_strategy
        tf.distribute.get_strategy = lambda: SimpleNamespace(cluster_resolver=object())  # a multi-worker strategy
        found["spread_refused"] = _refusal(update_once)
        tf.distribute.get_strategy = strategy

    print(_MARK + json.dumps(found), flush=True)


def _the_fold() -> float:
    value = ObjectRecall().fold(object_rows())["object_recall"]
    assert value == pytest.approx(0.6)
    return value


def test_keras_on_the_torch_engine_reports_the_fold_of_the_rows() -> None:
    found = _measured("torch")
    assert found["engine"] == "torch"
    assert found["compiled_refused"] == ""
    assert found["compiled"] == pytest.approx(_the_fold())
    assert found["save_refused"] == "", "a model compiled with the metric still saves"
    assert "KerasRecordMetric: `metric` must be a RecordMetric, got NoneType" in found["empty_refused"]
    assert "folds its rows in one process" in found["spread_refused"]


def test_on_the_tensorflow_engine_the_loop_and_an_eager_model_report_the_fold_of_the_rows() -> None:
    found = _measured("tensorflow")
    assert found["engine"] == "tensorflow"
    assert found["loop"] == pytest.approx(_the_fold())
    assert found["eager"] == pytest.approx(_the_fold()), "model.compile(run_eagerly=True) reads the rows it kept"
    assert "folds its rows in one process" in found["spread_refused"]


def test_a_traced_keras_step_is_refused_in_words() -> None:
    """``KerasRunnable`` on the tensorflow engine traces the step that reads the metric; the jax engine traces every
    update, also with ``run_eagerly`` (measured 2026-11-30)."""
    on_tensorflow, on_jax = _measured("tensorflow"), _measured("jax")
    assert "Keras traces the step that reads it" in on_tensorflow["compiled_refused"]
    assert "run_eagerly=True" in on_tensorflow["compiled_refused"]
    assert "on the jax engine" in on_jax["compiled_refused"]
