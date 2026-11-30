"""Model stages — the named points of a package's graph an analysis may read.

Two graphs. The first is the package tests' smallest one (``PutField`` standing in for every step), so what a
stage returns says which steps ran. The second runs a real two-layer network through recordstream's
``ModelPredict`` with a tap, so a stage's data is what the network computed.
"""

import pickle
from pathlib import Path
from typing import Any, Dict, Iterator, List, get_args

import numpy as np
import pytest
from recordstream.items import Embedding, FeatureMap, Label, Mask
from recordstream.ops.predict import PredictKind
from recordstream.record_id import MADE_FROM, MadeFrom, box_region, derived_id

from matrainer.model_package import PackageModel, read_package
from matrainer.model_stages import AnalysisModel, ModelStage, Stage, package_stages, stage_space_id

_GRAPH = """\
flow:
  pre:
    op: !class:recordstream.ops.structure.PutField {key: model_input, value: 1}
  predict:
    op: !class:recordstream.ops.structure.PutField {key: weights, value: ""}
    from: pre
  post:
    op: !class:recordstream.ops.structure.PutField {key: predictions, value: x}
    from: predict
outputs: post
"""

_SLOT = "flow.predict.op.value"

_STAGES: Dict[str, Dict[str, Any]] = {
    "model_input": {"step": "pre", "entry": "model_input", "type": "Image", "frame": "model"},
    "model_output": {"step": "predict", "entry": "weights"},
    "output": {"step": "post", "entry": "predictions", "type": "Label", "frame": "record"},
}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "model.yaml").write_text(_GRAPH)
    (root / "best.pth").write_bytes(b"weights v1")
    return root


def _package(source: Path, out: Path, graph: str = _GRAPH, weights: bytes = b"weights v1", **kwargs: Any) -> str:
    (source / "model.yaml").write_text(graph)
    (source / "best.pth").write_bytes(weights)
    settings: Dict[str, Any] = {
        "graph": str(source / "model.yaml"),
        "weights": {_SLOT: str(source / "best.pth")},
        "output_dir": str(out),
        "stages": _STAGES,
        **kwargs,
    }
    return PackageModel(**settings).run()


def _values(record: Any) -> Dict[str, Any]:
    assert record is not None
    return {key: getattr(value, "value", value) for key, value in record.items()}


class TestAPackageDeclaresItsStages:
    def test_the_package_file_lists_them(self, source: Path, tmp_path: Path) -> None:
        path = _package(source, tmp_path / "pkg")
        assert read_package(path)["stages"]["model_input"] == {
            "step": "pre",
            "entry": "model_input",
            "type": "Image",
            "frame": "model",
            "per": "record",
        }
        stages = package_stages(path)
        assert list(stages) == ["model_input", "model_output", "output"]
        assert stages["output"] == Stage("output", "post", "predictions", type="Label", frame="record")

    def test_what_else_a_stage_says_is_kept(self, source: Path, tmp_path: Path) -> None:
        stages = {**_STAGES, "feature_map": {"step": "predict", "entry": "weights", "stride": 16, "per": "record"}}
        path = _package(source, tmp_path / "pkg", stages=stages)
        assert package_stages(path)["feature_map"].more == {"stride": 16}

    def test_a_package_without_stages_declares_none(self, source: Path, tmp_path: Path) -> None:
        path = _package(source, tmp_path / "pkg", stages=None)
        assert "stages" not in read_package(path) and package_stages(path) == {}

    @pytest.mark.parametrize(
        ("stages", "said"),
        [
            ({"output": {"step": "nowhere", "entry": "x"}}, "not a top-level step"),
            ({"output": {"step": "post"}}, "names no `entry`"),
            ({"latent": {"step": "predict", "entry": "x"}}, "lack 'output'"),
        ],
    )
    def test_a_stage_the_graph_cannot_give_is_refused_when_the_package_is_written(
        self, source: Path, tmp_path: Path, stages: Dict[str, Any], said: str
    ) -> None:
        with pytest.raises(ValueError, match=said):
            _package(source, tmp_path / "pkg", stages=stages)
        assert not (tmp_path / "pkg").exists()


class TestModelStageRunsTheGraphUpToAStage:
    def test_a_stage_stops_at_its_step(self, source: Path, tmp_path: Path) -> None:
        path = _package(source, tmp_path / "pkg")
        assert _values(ModelStage(path=path, to="model_input")({"image": 0})) == {"image": 0, "model_input": 1}
        middle = _values(ModelStage(path=path, to="model_output")({"image": 0}))
        assert sorted(middle) == ["image", "model_input", "weights"] and middle["weights"].endswith("best.pth")
        last = _values(ModelStage(path=path)({"image": 0}))
        assert sorted(last) == ["image", "model_input", "predictions", "weights"]

    def test_the_data_can_be_written_under_another_entry_too(self, source: Path, tmp_path: Path) -> None:
        path = _package(source, tmp_path / "pkg")
        record = _values(ModelStage(path=path, to="model_input", output="picture")({"image": 0}))
        assert record["picture"] == record["model_input"] == 1

    def test_an_override_reaches_the_graph(self, source: Path, tmp_path: Path) -> None:
        path = _package(source, tmp_path / "pkg")
        op = ModelStage(path=path, to="model_input", overrides={"flow.pre.op.value": 7})
        assert _values(op({}))["model_input"] == 7
        op.overrides = {"flow.pre.op.value": 8}
        assert _values(op({}))["model_input"] == 8

    def test_a_stage_the_package_lacks_is_refused_naming_the_ones_it_has(self, source: Path, tmp_path: Path) -> None:
        path = _package(source, tmp_path / "pkg")
        with pytest.raises(ValueError, match=r"declares no stage 'latent' \(its stages: \['model_input'"):
            ModelStage(path=path, to="latent")({})

    def test_a_stage_whose_entry_the_step_did_not_write_is_refused(self, source: Path, tmp_path: Path) -> None:
        stages = {**_STAGES, "latent": {"step": "predict", "entry": "absent"}}
        path = _package(source, tmp_path / "pkg", stages=stages)
        with pytest.raises(KeyError, match="wrote no such entry"):
            ModelStage(path=path, to="latent")({})

    def test_constructing_reads_nothing_and_it_pickles_without_its_graph(self, source: Path, tmp_path: Path) -> None:
        assert ModelStage(path="nowhere", to="latent")._inner is None
        op = ModelStage(path=_package(source, tmp_path / "pkg"), to="model_input")
        op({})
        copied = pickle.loads(pickle.dumps(op))
        assert copied._inner is None and _values(copied({}))["model_input"] == 1


class TestASpaceIdNamesWhatTheDataWasMadeBy:
    def test_it_is_the_same_wherever_the_package_is_written(self, source: Path, tmp_path: Path) -> None:
        first = _package(source, tmp_path / "one")
        second = _package(source, tmp_path / "elsewhere" / "two")
        for stage in _STAGES:
            assert stage_space_id(first, stage) == stage_space_id(second, stage)
        assert len({stage_space_id(first, stage) for stage in _STAGES}) == 3

    def test_a_step_after_the_stage_does_not_change_it(self, source: Path, tmp_path: Path) -> None:
        first = _package(source, tmp_path / "one")
        changed = _package(source, tmp_path / "two", graph=_GRAPH.replace("value: x", "value: y"))
        assert stage_space_id(first, "model_input") == stage_space_id(changed, "model_input")
        assert stage_space_id(first, "model_output") == stage_space_id(changed, "model_output")
        assert stage_space_id(first, "output") != stage_space_id(changed, "output")

    def test_a_step_before_it_and_other_weights_do(self, source: Path, tmp_path: Path) -> None:
        first = _package(source, tmp_path / "one")
        earlier = _package(source, tmp_path / "two", graph=_GRAPH.replace("value: 1", "value: 2"))
        weights = _package(source, tmp_path / "three", weights=b"weights v2")
        assert stage_space_id(first, "model_input") != stage_space_id(earlier, "model_input")
        assert stage_space_id(first, "model_input") == stage_space_id(weights, "model_input")  # before the weights
        assert stage_space_id(first, "model_output") != stage_space_id(weights, "model_output")

    def test_an_override_is_part_of_it_unless_it_only_says_where_to_run(self, source: Path, tmp_path: Path) -> None:
        path = _package(source, tmp_path / "one")
        plain = stage_space_id(path, "model_input")
        assert stage_space_id(path, "model_input", {"flow.pre.op.value": 5}) != plain
        assert ModelStage(path=path, to="model_input").space_id == plain


class _Net:
    """Built lazily, as a checkpointed wrapper is: a two-layer network with fixed weights."""

    def __init__(self, checkpoint_path: str = "") -> None:
        self.checkpoint_path = checkpoint_path
        self._net: Any = None

    def solidify(self) -> None:
        import torch

        torch.manual_seed(0)
        body = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6, 4))
        self._net = torch.nn.ModuleDict({"body": body, "head": torch.nn.Linear(4, 2)})

    def get_submodule(self, path: str) -> Any:
        return self._net.get_submodule(path)

    def __call__(self, batch: Any) -> Any:
        return self._net["head"](self._net["body"](batch))


_TORCH_GRAPH = """\
flow:
  prepare:
    op: !class:recordstream.ops.structure.CopyField {src: image, dst: model_input}
  network:
    op: !class:recordstream.ops.predict.ModelPredict
      model: !class:tests.test_model_stages._Net {checkpoint_path: ""}
      key: model_input
      output: predictions
      raw: logits
      device: cpu
      taps: {latent: body}
    from: prepare
outputs: network
"""


class TestStagesOfARealNetwork:
    def test_each_stage_gives_what_the_network_computed(self, source: Path, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        stages = {
            "model_input": {"step": "prepare", "entry": "model_input", "type": "Image", "frame": "model"},
            "latent": {"step": "network", "entry": "latent", "type": "Embedding"},
            "model_output": {"step": "network", "entry": "logits", "type": "Logits"},
            "output": {"step": "network", "entry": "predictions", "type": "Label"},
        }
        path = PackageModel(
            graph=str(_write(source, _TORCH_GRAPH)),
            weights={"flow.network.op.model.checkpoint_path": str(source / "best.pth")},
            output_dir=str(tmp_path / "pkg"),
            stages=stages,
        ).run()
        model = AnalysisModel(path)
        records = [{"image": torch.full((2, 3), float(value))} for value in (0.0, 1.0)]

        assert list(model.stages()) == ["model_input", "latent", "model_output", "output"]
        latents = model.transform(records, to="latent")
        assert [latent.shape for latent in latents] == [(4,), (4,)] and not np.allclose(latents[0], latents[1])
        logits = model.transform(records[1], to="model_output")
        assert logits.shape == (2,)
        prediction = model.transform(records[1])
        assert isinstance(prediction, Label) and prediction.value == int(np.argmax(logits))
        assert model.transform(records[0], to="model_input") is records[0]["image"]
        assert model.space_id("latent") != model.space_id("model_input")
        assert model.space_id("latent") == stage_space_id(path, "latent", {"flow.network.op.device": "mps"})


_NETWORK_STAGES: Dict[str, Dict[str, Any]] = {
    "model_input": {"step": "prepare", "entry": "model_input", "type": "Image", "frame": "model"},
    "latent": {"step": "network", "entry": "latent", "type": "Embedding"},
    "model_output": {"step": "network", "entry": "logits", "type": "Logits"},
    "output": {"step": "network", "entry": "predictions", "type": "Label"},
}


class TestTheNetworkStepAlone:
    def _model(self, source: Path, tmp_path: Path, stages: Any = None) -> AnalysisModel:
        path = PackageModel(
            graph=str(_write(source, _TORCH_GRAPH)),
            weights={"flow.network.op.model.checkpoint_path": str(source / "best.pth")},
            output_dir=str(tmp_path / "pkg"),
            stages=stages or _NETWORK_STAGES,
        ).run()
        return AnalysisModel(path)

    def test_the_paths_are_read_from_the_graph(self, source: Path, tmp_path: Path) -> None:
        model = self._model(source, tmp_path)
        assert model.gradient_paths() == [("model_input", "latent"), ("model_input", "model_output")]

    def test_a_forward_can_be_differentiated_with_respect_to_its_batch(self, source: Path, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        model = self._model(source, tmp_path)
        batch = torch.ones((2, 2, 3), requires_grad=True)

        logits = model.forward(batch)
        assert logits.shape == (2, 2) and logits.grad_fn is not None
        logits[:, 1].sum().backward()
        assert batch.grad is not None and batch.grad.shape == batch.shape and float(batch.grad.abs().sum()) > 0

        latent = model.forward(batch, to="latent")
        assert latent.shape == (2, 4) and latent.grad_fn is not None
        assert model.forward(batch, gradients=False).grad_fn is None

    def test_it_gives_what_reading_the_stage_gives(self, source: Path, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        model = self._model(source, tmp_path)
        record = {"image": torch.full((2, 3), 1.0)}
        batch = torch.stack([model.transform(record, to="model_input")])
        assert np.allclose(model.forward(batch)[0].detach().numpy(), model.transform(record, to="model_output"))
        assert np.allclose(model.forward(batch, to="latent")[0].detach().numpy(), model.transform(record, to="latent"))

    def test_the_internal_model_is_the_one_the_stage_runs(self, source: Path, tmp_path: Path) -> None:
        pytest.importorskip("torch")
        model = self._model(source, tmp_path)
        inner = model.internal_model("model_output")
        assert isinstance(inner, _Net) and inner._net is not None  # built, not the bare wrapper
        assert model.internal_model("model_output") is inner

    def test_without_a_stage_the_internal_model_is_the_network_steps(self, source: Path, tmp_path: Path) -> None:
        pytest.importorskip("torch")
        model = self._model(source, tmp_path)
        assert model.internal_model() is model.internal_model("model_output")

        # A step after the network holds the output: the network step is still the one whose model is given.
        later = PackageModel(
            graph=str(_write(source, _TORCH_GRAPH.replace("outputs: network\n", _FINISH_STEP))),
            output_dir=str(tmp_path / "later"),
        ).run()
        split = AnalysisModel(later)
        assert split.stages()["output"].step == "finish"
        inner = split.internal_model()
        assert isinstance(inner, _Net) and inner is split.internal_model("model_output")
        with pytest.raises(
            ValueError, match="stage 'output' .* is written by step 'finish', .* which holds no network"
        ):
            split.internal_model("output")

    def test_a_package_without_one_network_step_has_no_internal_model(self, source: Path, tmp_path: Path) -> None:
        plain = AnalysisModel(_package(source, tmp_path / "plain"))
        with pytest.raises(
            ValueError, match=r"has no network step on the way to its output \(its steps there: \['pre'"
        ):
            plain.internal_model()

        two = PackageModel(
            graph=str(_write(source, _TORCH_GRAPH.replace("outputs: network\n", _SECOND_PREDICT_STEP))),
            output_dir=str(tmp_path / "two"),
            stages={"output": {"step": "again", "entry": "more"}},
        ).run()
        with pytest.raises(
            ValueError, match=r"has 2 network steps on the way to its output \(\['network', 'again'\]\)"
        ):
            AnalysisModel(two).internal_model()

    def test_a_path_that_is_more_than_the_network_is_refused_naming_the_ones_there_are(
        self, source: Path, tmp_path: Path
    ) -> None:
        torch = pytest.importorskip("torch")
        model = self._model(source, tmp_path)
        batch = torch.ones((1, 2, 3))
        with pytest.raises(ValueError, match="keeps no gradients.*'model_input', 'latent'"):
            model.forward(batch, to="output")
        with pytest.raises(ValueError, match="more than the network between them"):
            model.forward(batch, from_="latent", to="model_output")
        with pytest.raises(ValueError, match="holds no network"):
            model.internal_model("model_input")
        with pytest.raises(ValueError, match="declares no stage 'nowhere'"):
            model.forward(batch, to="nowhere")

    def test_a_network_that_keeps_no_graph_is_refused_when_gradients_are_asked(
        self, source: Path, tmp_path: Path
    ) -> None:
        torch = pytest.importorskip("torch")
        model = self._model(source, tmp_path)
        inner = model.internal_model("model_output")
        for parameter in inner._net.parameters():
            parameter.requires_grad_(False)
        with pytest.raises(ValueError, match="without a gradient graph"):
            model.forward(torch.ones((1, 2, 3)))
        assert model.forward(torch.ones((1, 2, 3)), gradients=False).shape == (1, 2)


def _write(source: Path, graph: str) -> Path:
    (source / "model.yaml").write_text(graph)
    return source / "model.yaml"


class _Answers:
    """Answers as a model of each kind does, in numpy: what a predict step of that kind makes its prediction from."""

    def __init__(self, kind: str = "classification") -> None:
        self.kind = kind

    def __call__(self, batch: Any) -> Any:
        if self.kind == "detection":
            one = {"boxes": np.array([[0.0, 0.0, 2.0, 2.0]]), "scores": np.array([0.9]), "labels": np.array([1])}
            return [dict(one) for _ in batch]
        if self.kind == "classification":
            return np.tile(np.array([[0.2, 0.8]]), (len(batch), 1))
        if self.kind == "embedding":
            return np.tile(np.array([[1.0, 2.0, 3.0]]), (len(batch), 1))
        return np.zeros((len(batch), 3, 4, 4))


_KIND_GRAPH = """\
flow:
  prepare:
    op: !class:recordstream.ops.structure.CopyField {{src: image, dst: model_input}}
  network:
    op: !class:recordstream.ops.predict.ModelPredict
      model: !class:tests.test_model_stages._Answers {{kind: {kind}}}
      kind: {kind}
      key: model_input
      output: predictions
      raw: answer
    from: prepare
outputs: network
"""

_FINISH_STEP = """\
  finish:
    op: !class:recordstream.ops.structure.PutField {key: seen, value: 1}
    from: network
outputs: finish
"""

_PREDICT_STEP_IN_A_SUBGRAPH = """\
flow:
  inner:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        network:
          op: !class:recordstream.ops.predict.ModelPredict {key: image, output: predictions}
      result: network
outputs: inner
"""

_SECOND_PREDICT_STEP = """\
  again:
    op: !class:recordstream.ops.predict.ModelPredict {key: model_input, output: more}
    from: network
outputs: again
"""


class TestTheStandardStagesAreReadOffThePredictStep:
    def _written(self, source: Path, out: Path, graph: str = _TORCH_GRAPH, stages: Any = None) -> str:
        return PackageModel(graph=str(_write(source, graph)), output_dir=str(out), stages=stages).run()

    def test_a_graph_with_a_predict_step_needs_no_stages_written(self, source: Path, tmp_path: Path) -> None:
        stages = package_stages(self._written(source, tmp_path / "pkg"))
        assert stages == {
            "model_input": Stage("model_input", "prepare", "model_input"),
            "model_output": Stage("model_output", "network", "logits"),
            "output": Stage("output", "network", "predictions", type="Label"),
        }
        assert list(stages) == ["model_input", "model_output", "output"]

    def test_the_stages_it_writes_are_the_ones_the_graph_gives(self, source: Path, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        model = AnalysisModel(self._written(source, tmp_path / "pkg"))
        record = {"image": torch.full((2, 3), 1.0)}
        assert model.transform(record, to="model_input") is record["image"]
        logits = model.transform(record, to="model_output")
        assert logits.shape == (2,) and model.transform(record).value == int(np.argmax(logits))
        assert model.gradient_paths() == [("model_input", "model_output")]

    def test_what_is_written_wins_field_by_field(self, source: Path, tmp_path: Path) -> None:
        written = {
            "output": {"frame": "record"},
            "latent": {"step": "network", "entry": "latent", "type": "Embedding"},
            "model_input": {"type": "Image", "frame": "model"},
        }
        stages = package_stages(self._written(source, tmp_path / "pkg", stages=written))
        assert stages["model_input"] == Stage("model_input", "prepare", "model_input", type="Image", frame="model")
        assert stages["output"] == Stage("output", "network", "predictions", type="Label", frame="record")
        assert stages["model_output"] == Stage("model_output", "network", "logits")
        # The package file lists them as a record meets them, whatever order they were written in.
        assert list(stages) == ["model_input", "latent", "model_output", "output"]

    def test_a_stage_written_whole_is_written_as_it_was(self, source: Path, tmp_path: Path) -> None:
        path = self._written(source, tmp_path / "pkg", stages=_NETWORK_STAGES)
        block = read_package(path)["stages"]
        assert block == {name: {**stage, "per": "record"} for name, stage in _NETWORK_STAGES.items()}
        assert list(block) == list(_NETWORK_STAGES)

        elsewhere = {"output": {"step": "prepare", "entry": "model_input", "type": "Image", "per": "window"}}
        moved = package_stages(self._written(source, tmp_path / "moved", stages=elsewhere))
        assert moved["output"] == Stage("output", "prepare", "model_input", type="Image", per="window")

    def test_the_steps_kind_says_what_its_prediction_is(self, source: Path, tmp_path: Path) -> None:
        # kind -> the prediction's entry and type, what one record gives there, the raw output's type.
        expected = {
            "classification": ("predictions", "Label", "record", ""),
            "detection": ("predictions", "Boxes", "detection", "Boxes"),
            "segmentation": ("predictions_mask", "Mask", "record", ""),
            "restoration": ("predictions", "Image", "record", ""),
            "embedding": ("predictions", "Embedding", "record", ""),
        }
        assert set(expected) == set(get_args(PredictKind))
        for kind, (entry, type_, per, raw_type) in expected.items():
            path = self._written(source, tmp_path / kind, _KIND_GRAPH.format(kind=kind))
            stages = package_stages(path)
            assert stages["output"] == Stage("output", "network", entry, type=type_, per=per)
            assert stages["model_output"] == Stage("model_output", "network", "answer", type=raw_type, per=per)
            # The entry it names is the one a step of that kind writes: reading the stage finds it.
            read = ModelStage(path=path, to="output")({"image": np.zeros((4, 4, 3), dtype=np.float32)})
            assert read is not None and entry in read

    def test_a_step_after_the_predict_step_holds_the_output(self, source: Path, tmp_path: Path) -> None:
        graph = _TORCH_GRAPH.replace("outputs: network\n", _FINISH_STEP)
        stages = package_stages(self._written(source, tmp_path / "pkg", graph))
        assert stages["output"] == Stage("output", "finish", "predictions", type="Label")
        assert stages["model_output"].step == "network" and stages["model_input"].step == "prepare"

    def test_what_the_graph_does_not_say_is_not_written(self, source: Path, tmp_path: Path) -> None:
        no_raw = _TORCH_GRAPH.replace("      raw: logits\n", "")
        assert list(package_stages(self._written(source, tmp_path / "raw", no_raw))) == ["model_input", "output"]

        first = _TORCH_GRAPH.replace("    from: prepare\n", "")
        first = "flow:\n" + first[first.index("  network:") :]  # the predict step reads the record it is handed
        assert list(package_stages(self._written(source, tmp_path / "first", first))) == ["model_output", "output"]

        referred = "entry: model_input\n" + _TORCH_GRAPH.replace("key: model_input", "key: !ref:entry")
        assert list(package_stages(self._written(source, tmp_path / "ref", referred))) == ["model_output", "output"]

    def test_a_graph_that_names_no_single_predict_step_gets_no_stages(self, source: Path, tmp_path: Path) -> None:
        two = _TORCH_GRAPH.replace("outputs: network\n", _SECOND_PREDICT_STEP)
        aside = _TORCH_GRAPH.replace("outputs: network", "outputs: prepare")  # the predict step is a side branch
        unknown = _GRAPH.replace(
            "recordstream.ops.structure.PutField {key: weights", "not.installed.Thing {key: weights"
        )
        several = _TORCH_GRAPH.replace("outputs: network", "outputs: [prepare, network]")
        broken = _TORCH_GRAPH.replace("from: prepare", "from: nowhere")  # refused when the package first runs
        graphs = {"two": two, "aside": aside, "unknown": unknown, "several": several, "broken": broken}
        graphs["inside"] = _PREDICT_STEP_IN_A_SUBGRAPH  # a stage is a TOP-LEVEL step
        for name, graph in graphs.items():
            path = self._written(source, tmp_path / name, graph)
            assert "stages" not in read_package(path) and package_stages(path) == {}

    def test_a_step_of_a_class_that_is_not_installed_has_no_role_and_the_rest_is_read(
        self, source: Path, tmp_path: Path
    ) -> None:
        graph = _TORCH_GRAPH.replace("recordstream.ops.structure.CopyField", "not.installed.Thing")
        stages = package_stages(self._written(source, tmp_path / "pkg", graph))
        assert stages["model_input"] == Stage("model_input", "prepare", "model_input")

    def test_a_written_stage_the_graph_cannot_give_is_still_refused(self, source: Path, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="stage 'output' names the step 'nowhere'"):
            self._written(source, tmp_path / "pkg", stages={"output": {"step": "nowhere"}})
        with pytest.raises(ValueError, match="stage 'latent' names the step ''"):
            self._written(source, tmp_path / "pkg", stages={"latent": {"type": "Embedding"}})
        assert not (tmp_path / "pkg").exists()


class _Ran:
    """A step that notes it ran."""

    names: List[str] = []

    def __init__(self, name: str = "") -> None:
        self.name = name

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        type(self).names.append(self.name)
        return {**record, self.name: 1}


class _Counted:
    """A model that counts how often its weights are read — once per instance, as a checkpointed wrapper reads
    them — and how often it is run."""

    loads = 0
    forwards = 0

    def __init__(self, checkpoint_path: str = "") -> None:
        self.checkpoint_path = checkpoint_path
        self._read = False

    def solidify(self) -> None:
        if not self._read:
            self._read = True
            type(self).loads += 1

    def __call__(self, batch: Any) -> Any:
        type(self).forwards += 1
        return np.asarray(batch, dtype=float)


_COUNTED_GRAPH = """\
flow:
  pre:
    op: !class:tests.test_model_stages._Ran {name: pre}
  net:
    op: !class:recordstream.ops.predict.ModelPredict
      model: !class:tests.test_model_stages._Counted {checkpoint_path: ""}
      key: image
      output: predictions
      raw: logits
    from: pre
  post:
    op: !class:tests.test_model_stages._Ran {name: post}
    from: net
outputs: post
"""

# `post` reads the record of `pre` and takes its value from `side`; `unused` feeds nothing.
_BOUND_GRAPH = """\
flow:
  pre:
    op: !class:tests.test_model_stages._Ran {name: pre}
  side:
    op: !class:recordstream.ops.structure.PutField {key: x, value: 5}
    from: pre
  unused:
    op: !class:tests.test_model_stages._Ran {name: unused}
    from: pre
  post:
    op: !class:recordstream.ops.structure.PutField {key: out}
    from: pre
    bind: {value: "side[x]"}
outputs: post
"""


class TestAStagesValueComesBackInTheTypeItNames:
    """A step writes a plain array; the stage says what it is (``type: FeatureMap``), and that is what is read."""

    def _read(self, source: Path, out: Path, kind: str, to: str, stages: Any = None) -> Any:
        path = PackageModel(
            graph=str(_write(source, _KIND_GRAPH.format(kind=kind))), output_dir=str(out), stages=stages
        ).run()
        read = ModelStage(path=path, to=to)({"image": np.zeros((4, 4, 3), dtype=np.float32)})
        assert read is not None
        return read[package_stages(path)[to].entry]

    def test_an_encoders_vector_is_an_embedding(self, source: Path, tmp_path: Path) -> None:
        vector = self._read(source, tmp_path / "pkg", "embedding", "output")
        assert isinstance(vector, Embedding) and vector.tolist() == [1.0, 2.0, 3.0]

    def test_a_feature_map_carries_the_stride_its_stage_states(self, source: Path, tmp_path: Path) -> None:
        stages = {"model_output": {"type": "FeatureMap", "stride": 4}}
        planes = self._read(source, tmp_path / "pkg", "restoration", "model_output", stages)
        assert isinstance(planes, FeatureMap) and planes.stride == 4 and planes.shape == (3, 4, 4)

    def test_a_mask_written_as_an_array_is_a_mask(self, source: Path, tmp_path: Path) -> None:
        assert isinstance(self._read(source, tmp_path / "pkg", "segmentation", "output"), Mask)

    def test_a_type_that_is_no_array_item_and_a_stage_naming_none_leave_the_value_as_it_is(
        self, source: Path, tmp_path: Path
    ) -> None:
        assert isinstance(self._read(source, tmp_path / "label", "classification", "output"), Label)
        raw = self._read(source, tmp_path / "raw", "classification", "model_output")
        assert type(raw) is np.ndarray, "the raw answer's stage names no type"


class TestAStageRunsAndLoadsOnlyWhatItNeeds:
    @pytest.fixture(autouse=True)
    def counted(self) -> Iterator[None]:
        _Ran.names, _Counted.loads, _Counted.forwards = [], 0, 0
        yield
        _Ran.names, _Counted.loads, _Counted.forwards = [], 0, 0

    def _package(self, source: Path, out: Path, graph: str = _COUNTED_GRAPH, stages: Any = None) -> str:
        return PackageModel(graph=str(_write(source, graph)), output_dir=str(out), stages=stages).run()

    def _record(self) -> Dict[str, Any]:
        return {"image": np.array([0.2, 0.8])}

    def test_a_stage_before_the_network_neither_loads_nor_runs_it(self, source: Path, tmp_path: Path) -> None:
        out = ModelStage(path=self._package(source, tmp_path / "pkg"), to="model_input")(self._record())
        assert out is not None and sorted(out) == ["image", "pre"]
        assert _Ran.names == ["pre"] and (_Counted.loads, _Counted.forwards) == (0, 0)

    def test_a_stage_at_the_network_runs_no_step_after_it(self, source: Path, tmp_path: Path) -> None:
        out = ModelStage(path=self._package(source, tmp_path / "pkg"), to="model_output")(self._record())
        assert out is not None and sorted(out) == ["image", "logits", "pre", "predictions", "score"]
        assert _Ran.names == ["pre"] and (_Counted.loads, _Counted.forwards) == (1, 1)

    def test_the_last_stage_runs_every_step(self, source: Path, tmp_path: Path) -> None:
        op = ModelStage(path=self._package(source, tmp_path / "pkg"), to="output")
        for _ in range(2):
            out = op(self._record())
            assert out is not None and out["predictions"].value == 1 and "post" in out
        assert _Ran.names == ["pre", "post", "pre", "post"] and (_Counted.loads, _Counted.forwards) == (1, 2)

    def test_a_step_a_value_is_bound_from_runs_and_a_step_that_feeds_nothing_does_not(
        self, source: Path, tmp_path: Path
    ) -> None:
        stages = {"output": {"step": "post", "entry": "out"}}
        path = self._package(source, tmp_path / "pkg", _BOUND_GRAPH, stages)
        out = ModelStage(path=path, to="output")({})
        # `side` ran: `post` wrote the value it was handed from there. Its own entry is not in the record.
        assert out is not None and out["out"].value.value == 5 and "x" not in out
        assert _Ran.names == ["pre"]

    def test_an_analysis_model_reads_the_weights_once_for_every_stage_it_reads(
        self, source: Path, tmp_path: Path
    ) -> None:
        model = AnalysisModel(self._package(source, tmp_path / "pkg"))
        assert model.gradient_paths() == [("model_input", "model_output")]
        assert model.space_id("model_output") != model.space_id("model_input")
        assert list(model.stages()) == ["model_input", "model_output", "output"]
        assert (_Counted.loads, _Counted.forwards) == (0, 0)  # asking what the graph holds builds nothing

        model.transform(self._record(), to="model_input")
        assert _Counted.forwards == 0
        logits = model.transform(self._record(), to="model_output")
        assert model.transform(self._record()).value == int(np.argmax(logits))
        assert np.allclose(model.forward(np.array([[0.2, 0.8]]), gradients=False), [[0.2, 0.8]])
        inner = model.internal_model("model_output")
        assert isinstance(inner, _Counted) and inner is model.internal_model("model_output")
        assert (_Counted.loads, _Counted.forwards) == (1, 3)

    def test_a_space_id_is_read_without_building_the_graph(self, source: Path, tmp_path: Path) -> None:
        path = self._package(source, tmp_path / "pkg")
        ids = {stage: stage_space_id(path, stage) for stage in ("model_input", "model_output", "output")}
        assert len(set(ids.values())) == 3 and ModelStage(path=path, to="output").space_id == ids["output"]
        assert stage_space_id(path, "model_input", {"flow.post.op.name": "later"}) == ids["model_input"]
        assert stage_space_id(path, "model_input", {"flow.pre.op.name": "other"}) != ids["model_input"]
        assert (_Counted.loads, _Ran.names) == (0, [])

    def test_a_step_a_value_is_bound_from_is_part_of_the_space_id(self, source: Path, tmp_path: Path) -> None:
        stages = {"output": {"step": "post", "entry": "out"}}
        path = self._package(source, tmp_path / "pkg", _BOUND_GRAPH, stages)
        plain = stage_space_id(path, "output")
        assert stage_space_id(path, "output", {"flow.side.op.value": 6}) != plain  # the stage's data is another
        assert stage_space_id(path, "output", {"flow.unused.op.name": "other"}) == plain


class TestPoolBoxesGivesEachBoxAVector:
    def _map(self) -> np.ndarray:
        # 2 channels over a 4x4 map: channel 0 holds the cell's column, channel 1 its row.
        columns, rows = np.meshgrid(np.arange(4.0), np.arange(4.0))
        return np.stack([columns, rows]).astype(np.float32)

    def _record(self, boxes: Any, canvas: Any = (64, 64)) -> Dict[str, Any]:
        from recordstream.items import Boxes

        return {"feature_map": self._map(), "target": Boxes(boxes=boxes, canvas=canvas)}

    def test_a_box_is_the_mean_of_the_cells_it_covers(self) -> None:
        from matrainer.model_stages import PoolBoxes

        out = PoolBoxes(stride=16)(self._record([[0, 0, 32, 16], [16, 32, 64, 64], [40, 40, 41, 41]]))
        assert out["box_latent"].tolist() == [[0.5, 0.0], [2.0, 2.5], [2.0, 2.0]]
        assert PoolBoxes(stride=16, pool="max")(self._record([[0, 0, 32, 16]]))["box_latent"].tolist() == [[1.0, 0.0]]

    def test_each_box_can_be_made_a_record_of_its_own(self) -> None:
        from recordstream.core.stream import Stream
        from recordstream.ops.structure import BoxesToRecords

        from matrainer.model_stages import PoolBoxes

        picture = {**self._record([[0, 0, 32, 16], [16, 32, 64, 64]]), "record_id": "file:///data/pictures#a/1.png"}
        ops = [PoolBoxes(stride=16), BoxesToRecords(boxes="target", rows={"box_latent": "latent"})]
        first, second = list(Stream(source=[picture], ops=ops))
        assert first["record_id"] == "file:///data/pictures#a/1.png@target.0"
        assert second["parent_id"] == "file:///data/pictures#a/1.png"
        assert first["latent"].tolist() == [0.5, 0.0] and second["latent"].tolist() == [2.0, 2.5]
        assert second["box"].boxes == [[16, 32, 64, 64]] and sorted(second) == [
            "box",
            "latent",
            "parent_id",
            "record_id",
        ]

    def test_a_box_outside_the_map_has_no_vector_and_no_boxes_give_none(self) -> None:
        from matrainer.model_stages import PoolBoxes

        out = PoolBoxes(stride=16)(self._record([[70, 0, 90, 10], [-20, -20, 8, 8]]))["box_latent"]
        assert np.isnan(out[0]).all() and out[1].tolist() == [0.0, 0.0]
        assert PoolBoxes(stride=16)(self._record([]))["box_latent"].shape == (0, 2)

    def test_boxes_of_the_stored_picture_are_taken_through_the_records_frames(self) -> None:
        from recordstream.frames import add_step

        from matrainer.model_stages import PoolBoxes

        # stored 128x256, resized to the network's 64x64: a box on the stored picture's right half.
        record = add_step(self._record([[128, 0, 256, 128]], canvas=(128, 256)), "model", (0.25, 0.5, 0.0, 0.0))
        assert PoolBoxes(stride=16)(record)["box_latent"].tolist() == [[2.5, 1.5]]
        in_model = PoolBoxes(stride=16, boxes_frame="model")(self._with_boxes(record, [[32, 0, 64, 64]]))
        assert in_model["box_latent"].tolist() == [[2.5, 1.5]]

    def _with_boxes(self, record: Dict[str, Any], boxes: Any) -> Dict[str, Any]:
        from recordstream.items import Boxes

        return {**record, "target": Boxes(boxes=boxes)}

    def test_a_resized_picture_without_its_frame_is_refused_not_guessed(self) -> None:
        from matrainer.model_stages import PoolBoxes

        with pytest.raises(ValueError, match="carries no mapping into the frame 'model'"):
            PoolBoxes(stride=16)(self._record([[0, 0, 10, 10]], canvas=(128, 256)))
        with pytest.raises(ValueError, match="carries no mapping"):
            PoolBoxes(stride=16)({"feature_map": self._map(), "target": np.array([[0, 0, 10, 10]])})

    def test_what_is_wrong_is_said(self) -> None:
        from matrainer.model_stages import PoolBoxes

        with pytest.raises(ValueError, match="`stride` is unset"):
            PoolBoxes()(self._record([]))
        with pytest.raises(KeyError, match="no 'target' entry"):
            PoolBoxes(stride=16)({"feature_map": self._map()})
        with pytest.raises(ValueError, match="not a .C, H, W. feature map"):
            PoolBoxes(stride=16)({"feature_map": np.zeros(4), "target": np.zeros((0, 4))})


_PICTURE = "file:///data/pictures#a/1.png"


class _Found:
    """A detector that finds up to three boxes — as many as the picture's first value says — the second scoring
    highest."""

    def __call__(self, batch: Any) -> Any:
        boxes = np.array([[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0], [0.0, 2.0, 4.0, 4.0]])
        scores, labels = np.array([0.25, 0.75, 0.5]), np.array([1, 2, 1])
        counts = [int(np.asarray(picture).flat[0]) for picture in batch]
        return [{"boxes": boxes[:count], "scores": scores[:count], "labels": labels[:count]} for count in counts]


_DETECTOR_GRAPH = """\
flow:
  prepare:
    op: !class:recordstream.ops.structure.CopyField {src: image, dst: model_input}
  network:
    op: !class:recordstream.ops.predict.ModelPredict
      model: !class:tests.test_model_stages._Found {}
      kind: detection
      key: model_input
      output: predictions
      raw: answer
    from: prepare
outputs: network
"""


class _Windows:
    """A model that cuts a record's signal into windows of two values: a vector per window, and an answer per
    window that scores it by its largest value."""

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        latent = np.asarray(record["signal"], dtype=float).reshape(-1, 2)
        answer = {"probs": latent / 10.0, "scores": latent.max(axis=1)}
        return {**record, "window_latent": latent, "window_answer": answer}


_WINDOW_GRAPH = """\
flow:
  windows:
    op: !class:tests.test_model_stages._Windows {}
  vote:
    op: !class:recordstream.ops.structure.PutField {key: predictions, value: 1}
    from: windows
outputs: vote
"""

_WINDOW_STAGES: Dict[str, Dict[str, Any]] = {
    "latent": {"step": "windows", "entry": "window_latent", "type": "Embedding", "per": "window", "reduce": "mean"},
    "model_output": {"step": "windows", "entry": "window_answer", "per": "window", "reduce": "deciding"},
    "output": {"step": "vote", "entry": "predictions", "type": "Label"},
}


def _written(source: Path, out: Path, graph: str, stages: Any = None) -> str:
    return PackageModel(graph=str(_write(source, graph)), output_dir=str(out), stages=stages).run()


def _picture(found: int = 3) -> Dict[str, Any]:
    return {"record_id": _PICTURE, "image": np.full((4, 4, 3), float(found), dtype=np.float32)}


def _signal(*values: float) -> Dict[str, Any]:
    return {"record_id": "captures#7", "signal": list(values)}


class TestAStageNamesItsReduceRule:
    def test_the_package_file_and_the_stages_carry_it(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _WINDOW_GRAPH, _WINDOW_STAGES)
        block = read_package(path)["stages"]
        assert block["latent"] == {
            "step": "windows",
            "entry": "window_latent",
            "type": "Embedding",
            "per": "window",
            "reduce": "mean",
        }
        assert "reduce" not in block["output"]  # a stage that names none is written as it always was
        stages = AnalysisModel(path).stages()
        assert (stages["latent"].per, stages["latent"].reduce) == ("window", "mean")
        assert stages["model_output"].reduce == "deciding" and stages["model_output"].more == {}
        assert stages["output"].reduce == ""

    def test_it_is_laid_over_what_the_graph_gives(self, source: Path, tmp_path: Path) -> None:
        stages = {"model_output": {"reduce": "deciding"}}
        found = package_stages(_written(source, tmp_path / "pkg", _DETECTOR_GRAPH, stages))
        assert found["model_output"] == Stage(
            "model_output", "network", "answer", type="Boxes", per="detection", reduce="deciding"
        )
        assert found["output"] == Stage("output", "network", "predictions", type="Boxes", per="detection")

    def test_a_rule_on_a_stage_that_gives_one_value_per_record_is_refused(self, source: Path, tmp_path: Path) -> None:
        stages = {**_WINDOW_STAGES, "output": {"step": "vote", "entry": "predictions", "reduce": "mean"}}
        with pytest.raises(ValueError) as refusal:
            _written(source, tmp_path / "pkg", _WINDOW_GRAPH, stages)
        assert str(refusal.value) == (
            "PackageModel: stage 'output' declares `reduce: mean` and gives one value per record (`per: record`), "
            "so there is nothing to reduce — leave `reduce` out, or say what the stage gives several of "
            "(`per: window`, `per: detection`)"
        )
        assert not (tmp_path / "pkg").exists()

    def test_an_unknown_rule_is_refused_naming_the_rules(self, source: Path, tmp_path: Path) -> None:
        stages = {**_WINDOW_STAGES, "latent": {**_WINDOW_STAGES["latent"], "reduce": "median"}}
        with pytest.raises(ValueError) as refusal:
            _written(source, tmp_path / "pkg", _WINDOW_GRAPH, stages)
        assert str(refusal.value) == (
            "PackageModel: stage 'latent' declares `reduce: median`, which is no rule — write `reduce: mean` "
            "(the mean of the stage's samples) or `reduce: deciding` (the sample that scores highest)"
        )
        assert not (tmp_path / "pkg").exists()


class TestTheManyOfAStageAreRecords:
    def test_a_stage_of_boxes_gives_the_records_boxes_to_records_makes(self, source: Path, tmp_path: Path) -> None:
        from recordstream.ops.structure import BoxesToRecords

        path = _written(source, tmp_path / "pkg", _DETECTOR_GRAPH)
        whole = ModelStage(path=path, to="output")(_picture())
        assert whole is not None and len(whole["predictions"].boxes) == 3  # as its step wrote it: one record
        made = ModelStage(path=path, to="output", per="detection")(_picture())
        assert isinstance(made, list) and len(made) == 3
        assert made == BoxesToRecords(boxes="predictions", output="predictions")(whole)
        assert [one["record_id"] for one in made] == [
            derived_id(_PICTURE, box_region("predictions", place)) for place in range(3)
        ]
        assert made[1]["record_id"] == "file:///data/pictures#a/1.png@predictions.1"
        assert all(one["parent_id"] == _PICTURE for one in made)
        assert sorted(made[1]) == ["parent_id", "predictions", "record_id"]  # nothing else of the picture
        assert made[1]["predictions"].boxes == [[1.0, 1.0, 3.0, 3.0]] and made[1]["predictions"].scores == [0.75]

    def test_a_models_own_answer_gives_a_record_per_row(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _DETECTOR_GRAPH)
        made = ModelStage(path=path, to="model_output", per="detection")(_picture())
        assert isinstance(made, list)
        assert [one["record_id"] for one in made] == [
            derived_id(_PICTURE, box_region("answer", place)) for place in range(3)
        ]
        second = made[1]["answer"]
        assert sorted(second) == ["boxes", "labels", "scores"]
        assert second["boxes"].tolist() == [1.0, 1.0, 3.0, 3.0] and second["scores"] == 0.75 and second["labels"] == 2

    def test_another_kind_of_many_is_read_the_same_way(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _WINDOW_GRAPH, _WINDOW_STAGES)
        made = ModelStage(path=path, to="latent", per="window", output="vector")(_signal(1, 2, 9, 4, 5, 6))
        assert isinstance(made, list)
        assert [one["record_id"] for one in made] == [
            "captures#7@window_latent.0",
            "captures#7@window_latent.1",
            "captures#7@window_latent.2",
        ]
        assert [one["window_latent"].tolist() for one in made] == [[1.0, 2.0], [9.0, 4.0], [5.0, 6.0]]
        assert sorted(made[0]) == ["parent_id", "record_id", "vector", "window_latent"]
        assert made[2]["vector"] is made[2]["window_latent"] and made[2]["parent_id"] == "captures#7"

    def test_the_steps_after_it_run_once_per_sample(self, source: Path, tmp_path: Path) -> None:
        from recordstream.core.stream import Stream
        from recordstream.ops.structure import PutField

        path = _written(source, tmp_path / "pkg", _WINDOW_GRAPH, _WINDOW_STAGES)
        other = {"record_id": "captures#8", "signal": [7.0, 8.0]}
        ops = [ModelStage(path=path, to="latent", per="window"), PutField(key="seen", value=1)]
        stream = Stream(source=[_signal(1, 2, 9, 4), other], ops=ops)
        records = list(stream)
        assert [record["record_id"] for record in records] == [
            "captures#7@window_latent.0",
            "captures#7@window_latent.1",
            "captures#8@window_latent.0",
        ]
        assert all(record["seen"].value == 1 for record in records)
        with pytest.raises(TypeError, match="expanding op 'ModelStage'"):
            len(stream)
        # Read as its step wrote it, or one sample per record, it makes one record of one: such a stream has a length.
        for per in ("", "record"):
            assert (
                len(Stream(source=[_signal(1, 2, 9, 4), other], ops=[ModelStage(path=path, to="latent", per=per)])) == 2
            )

    def test_a_record_carries_what_its_parents_kept_values_were_made_from(self, source: Path, tmp_path: Path) -> None:
        kept = MadeFrom("a1b2")
        path = _written(source, tmp_path / "pkg", _WINDOW_GRAPH, _WINDOW_STAGES)
        made = ModelStage(path=path, to="latent", per="window")({**_signal(1, 2, 9, 4), MADE_FROM: kept})
        assert isinstance(made, list) and [one[MADE_FROM] for one in made] == [kept, kept]

    def test_a_record_without_samples_gives_no_record(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _DETECTOR_GRAPH)
        assert ModelStage(path=path, to="output", per="detection")(_picture(found=0)) == []
        assert ModelStage(path=path, to="model_output", per="detection")(_picture(found=0)) == []

    def test_what_cannot_be_read_as_records_is_refused(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _DETECTOR_GRAPH)
        with pytest.raises(KeyError, match="carries no 'record_id' entry"):
            ModelStage(path=path, to="output", per="detection")({"image": _picture()["image"]})
        with pytest.raises(ValueError) as wrong:
            ModelStage(path=path, to="output", per="window")(_picture())
        assert str(wrong.value) == (
            f"ModelStage: stage 'output' of {path} gives one sample per detection, not per window — read it with "
            "`per: detection` (a record per detection), `per: record` (one sample per record, by the stage's "
            "`reduce:` rule), or leave `per` out (the stage as its step wrote it)"
        )
        with pytest.raises(ValueError) as single:
            ModelStage(path=path, to="model_input", per="detection")(_picture())
        assert str(single.value) == (
            f"ModelStage: stage 'model_input' of {path} gives one sample per record, not per detection — leave "
            "`per` out, or write `per: record`"
        )

    def test_a_stage_whose_value_has_no_rows_is_refused(self, source: Path, tmp_path: Path) -> None:
        stages = {**_WINDOW_STAGES, "output": {"step": "vote", "entry": "predictions", "per": "window"}}
        path = _written(source, tmp_path / "pkg", _WINDOW_GRAPH, stages)
        with pytest.raises(ValueError) as rowless:
            ModelStage(path=path, to="output", per="window")(_signal(1, 2))
        assert str(rowless.value) == (
            f"ModelStage: stage 'output' of {path} is declared `per: window`, and its entry 'predictions' holds a "
            "Label, which has no rows — one row per window is read from a Boxes, an array, a list, or a mapping "
            "of arrays. A stage that gives one value declares `per: record`"
        )

        uneven = {**_WINDOW_STAGES, "model_output": {"step": "windows", "entry": "uneven", "per": "window"}}
        path = _written(source, tmp_path / "uneven", _WINDOW_GRAPH, uneven)
        record = {**_signal(1, 2, 9, 4), "uneven": {"probs": np.zeros((2, 2)), "sizes": np.zeros(3)}}
        with pytest.raises(ValueError) as mixed:
            ModelStage(path=path, to="model_output", per="window")(record)
        assert str(mixed.value) == (
            f"ModelStage: stage 'model_output' of {path} is declared `per: window`, and its entry 'uneven' is a "
            "mapping whose values hold {'probs': 2, 'sizes': 3} row(s) — every value of a mapping holds one row "
            "per window"
        )

    def test_an_analysis_model_gives_the_samples_the_records_hold(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _DETECTOR_GRAPH)
        made = ModelStage(path=path, to="output", per="detection")(_picture())
        assert isinstance(made, list)
        other = {**_picture(found=1), "record_id": "file:///data/pictures#a/2.png"}
        samples = AnalysisModel(path).transform([_picture(), other], to="output", per="detection")
        assert [len(found) for found in samples] == [3, 1]  # a list of samples per record, in the records' order
        assert samples[0] == [one["predictions"] for one in made]


class TestOneSamplePerRecordByTheStagesRule:
    def test_the_mean_of_a_records_samples(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _WINDOW_GRAPH, _WINDOW_STAGES)
        record = _signal(1, 2, 9, 4, 5, 6)
        out = ModelStage(path=path, to="latent", per="record", output="vector")(record)
        assert isinstance(out, dict) and out["window_latent"].tolist() == [5.0, 4.0]
        assert out["vector"] is out["window_latent"]
        # It is the record itself, with ONE sample where its several were: its own id, no parent.
        assert out["record_id"] == "captures#7" and "parent_id" not in out and out["signal"] == record["signal"]
        whole = ModelStage(path=path, to="latent")(record)
        assert whole is not None and whole["window_latent"].shape == (3, 2)  # as its step wrote it

    def test_the_deciding_sample_is_the_one_that_scores_highest(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _WINDOW_GRAPH, _WINDOW_STAGES)
        out = ModelStage(path=path, to="model_output", per="record")(_signal(1, 2, 9, 4, 5, 6))
        assert isinstance(out, dict)
        assert out["window_answer"]["scores"] == 9.0 and out["window_answer"]["probs"].tolist() == [0.9, 0.4]
        tied = ModelStage(path=path, to="model_output", per="record")(_signal(1, 7, 7, 4))
        assert isinstance(tied, dict) and tied["window_answer"]["probs"].tolist() == [0.1, 0.7]  # a tie: the first

    def test_the_deciding_box_of_a_detector_is_its_highest_scoring_one(self, source: Path, tmp_path: Path) -> None:
        stages = {"output": {"reduce": "deciding"}, "model_output": {"reduce": "mean"}}
        path = _written(source, tmp_path / "pkg", _DETECTOR_GRAPH, stages)
        model = AnalysisModel(path)
        decided = model.transform(_picture(), to="output", per="record")
        assert decided.boxes == [[1.0, 1.0, 3.0, 3.0]] and decided.scores == [0.75] and decided.labels == [2]
        assert decided.canvas == (4, 4)
        assert decided == model.transform(_picture(), to="output", per="detection")[1]  # one of the stage's samples
        # The rule is the package's: the op and the notebook's model give the same sample, and neither names it.
        again = ModelStage(path=path, to="output", per="record")(_picture())
        assert isinstance(again, dict) and again["predictions"] == decided

        averaged = model.transform(_picture(), to="model_output", per="record")
        assert averaged["scores"] == pytest.approx(0.5) and averaged["labels"] == pytest.approx(4 / 3)
        assert averaged["boxes"].tolist() == pytest.approx([1 / 3, 1.0, 3.0, 3.0])

    def test_a_stage_read_at_each_level_from_python(self, source: Path, tmp_path: Path) -> None:
        model = AnalysisModel(_written(source, tmp_path / "pkg", _WINDOW_GRAPH, _WINDOW_STAGES))
        record = _signal(1, 2, 9, 4, 5, 6)
        assert model.transform(record, to="latent").shape == (3, 2)
        assert model.transform(record, to="latent", per="record").tolist() == [5.0, 4.0]
        samples = model.transform(record, to="latent", per="window")
        assert [sample.tolist() for sample in samples] == [[1.0, 2.0], [9.0, 4.0], [5.0, 6.0]]
        several = model.transform([record, _signal(3, 5)], to="latent", per="record")
        assert [vector.tolist() for vector in several] == [[5.0, 4.0], [3.0, 5.0]]
        assert model.transform(record, to="output", per="record").value == 1  # one value per record: as written

    def test_a_record_without_samples_has_none(self, source: Path, tmp_path: Path) -> None:
        stages = {"output": {"reduce": "deciding"}, "model_output": {"reduce": "mean"}}
        path = _written(source, tmp_path / "pkg", _DETECTOR_GRAPH, stages)
        for stage in ("output", "model_output"):
            assert ModelStage(path=path, to=stage, per="record")(_picture(found=0)) is None
        assert AnalysisModel(path).transform([_picture(found=0), _picture()], to="output", per="record")[0] is None

    def test_a_stage_of_several_that_names_no_rule_is_refused(self, source: Path, tmp_path: Path) -> None:
        path = _written(source, tmp_path / "pkg", _DETECTOR_GRAPH)
        with pytest.raises(ValueError) as refusal:
            ModelStage(path=path, to="output", per="record")(_picture())
        assert str(refusal.value) == (
            f"ModelStage: stage 'output' of {path} gives one sample per detection and names no rule that makes "
            "one of them — declare `reduce: mean` or `reduce: deciding` for the stage where the package is written "
            "(PackageModel's `stages:`), or read it with `per: detection` (a record per detection)"
        )

    def test_a_rule_the_stages_value_cannot_follow_is_refused(self, source: Path, tmp_path: Path) -> None:
        boxes = _written(source, tmp_path / "boxes", _DETECTOR_GRAPH, {"output": {"reduce": "mean"}})
        with pytest.raises(ValueError) as mean:
            ModelStage(path=boxes, to="output", per="record")(_picture())
        assert str(mean.value) == (
            f"ModelStage: stage 'output' of {boxes} declares `reduce: mean`, and its entry 'predictions' holds a "
            "Boxes — the mean of several boxes is no box of the picture. Declare `reduce: deciding` (the box that "
            "scores highest)"
        )
        rows = {**_WINDOW_STAGES, "latent": {**_WINDOW_STAGES["latent"], "reduce": "deciding"}}
        plain = _written(source, tmp_path / "rows", _WINDOW_GRAPH, rows)
        with pytest.raises(ValueError) as deciding:
            ModelStage(path=plain, to="latent", per="record")(_signal(1, 2, 9, 4))
        assert str(deciding.value) == (
            f"ModelStage: stage 'latent' of {plain} declares `reduce: deciding`, and its entry 'window_latent' (an "
            "Embedding) carries no scores to decide by — the deciding sample is the one that scores highest, read "
            "from a Boxes' `scores` or from the `scores` of a mapping of arrays. Declare `reduce: mean` for a stage "
            "of plain rows"
        )
