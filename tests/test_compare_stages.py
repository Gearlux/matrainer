"""Two models compared record by record: the same stage of two packages, read for each record (user choice 2026-11-30:
subjects — model A against model B by what each answers).

Two stages may be compared when they are in one space (equal space ids), or when both are an ANSWER — a ``Label`` or
``Probabilities`` — over the same class names: such an answer means the same thing whichever model gave it. Anything
else (two models' latent vectors) is refused in words before a record is read.

The known answers: model A says ``cat`` (probabilities 0.7 / 0.3), model B ``dog`` (0.2 / 0.8): they disagree, and
their probabilities lie 0.5 apart (half the summed differences).
"""

from pathlib import Path
from typing import Any, Dict, List

import pytest

from matrainer.model_package import PackageModel
from matrainer.model_stages import CompareStages, comparable

_GRAPH = """\
flow:
  pre:
    op: !class:recordstream.ops.structure.PutField {{key: model_input, value: 1}}
  predict:
    op: !class:recordstream.ops.structure.PutField {{key: latent, value: ""}}
    from: pre
  post:
    op: !class:recordstream.ops.structure.PutField {{key: predictions, value: {label}}}
    from: predict
  scores:
    op: !class:recordstream.ops.structure.PutField {{key: probabilities, value: {scores}}}
    from: post
outputs: scores
"""

_STAGES: Dict[str, Dict[str, Any]] = {
    "latent": {"step": "predict", "entry": "latent", "type": "Embedding"},
    "output": {"step": "post", "entry": "predictions", "type": "Label"},
    "probabilities": {"step": "scores", "entry": "probabilities", "type": "Probabilities"},
}


def _package(
    tmp_path: Path, name: str, label: str, scores: List[float], weights: bytes, classes: Any = ("cat", "dog")
) -> str:
    folder = tmp_path / f"{name}-source"
    folder.mkdir()
    (folder / "model.yaml").write_text(_GRAPH.format(label=label, scores=list(scores)))
    (folder / "best.pth").write_bytes(weights)
    return PackageModel(
        graph=str(folder / "model.yaml"),
        weights={"flow.predict.op.value": str(folder / "best.pth")},
        output_dir=str(tmp_path / name),
        stages=_STAGES,
        class_names=list(classes) if classes else None,
    ).run()


@pytest.fixture
def a(tmp_path: Path) -> str:
    return _package(tmp_path, "a", "cat", [0.7, 0.3], b"weights of a")


@pytest.fixture
def b(tmp_path: Path) -> str:
    return _package(tmp_path, "b", "dog", [0.2, 0.8], b"weights of b")


class TestWhichStagesCanBeCompared:
    def test_two_answers_over_the_same_classes_can_be_whichever_model_gave_them(self, a: str, b: str) -> None:
        assert comparable(a, b, "output") is None
        assert comparable(a, b, "probabilities") is None

    def test_two_models_latent_vectors_are_two_spaces(self, a: str, b: str) -> None:
        refused = comparable(a, b, "latent")
        assert refused is not None and "two spaces" in refused and "an answer (Label, Probabilities)" in refused

    def test_one_space_is_one_space_whatever_the_stage(self, tmp_path: Path, a: str) -> None:
        again = _package(tmp_path, "again", "cat", [0.7, 0.3], b"weights of a")
        assert comparable(a, again, "latent") is None, "the same graph and weights in another folder"

    def test_answers_over_other_classes_are_refused_naming_both(self, tmp_path: Path, a: str) -> None:
        other = _package(tmp_path, "other", "cat", [0.7, 0.3], b"weights of c", classes=("cat", "fox"))
        refused = comparable(a, other, "output")
        assert refused is not None and "['cat', 'dog']" in refused and "['cat', 'fox']" in refused

    def test_an_answer_whose_package_names_no_classes_is_refused(self, tmp_path: Path, a: str) -> None:
        bare = _package(tmp_path, "bare", "cat", [0.7, 0.3], b"weights of d", classes=None)
        refused = comparable(a, bare, "output")
        assert refused is not None and "names no classes" in refused


class TestEachRecordGetsWhatTheTwoModelsSay:
    def test_two_labels_agree_or_not(self, tmp_path: Path, a: str, b: str) -> None:
        said = CompareStages(a=a, b=b, to="output")({"image": 1})
        assert said is not None and said["agree"] is False and "output_distance" not in said
        same = _package(tmp_path, "same", "cat", [0.6, 0.4], b"weights of e")
        agreed = CompareStages(a=a, b=same, to="output")({"image": 1})
        assert agreed is not None and agreed["agree"] is True

    def test_two_sets_of_probabilities_agree_by_their_top_class_and_lie_a_distance_apart(self, a: str, b: str) -> None:
        said = CompareStages(a=a, b=b, to="probabilities", distance="apart")({"image": 1})
        assert said is not None and said["agree"] is False
        assert said["apart"] == pytest.approx(0.5)
        assert said["image"] == 1, "the record keeps what it carried"

    def test_two_models_that_cannot_be_compared_are_refused_before_a_record_is_read(self, a: str, b: str) -> None:
        with pytest.raises(ValueError, match="CompareStages: .*two spaces"):
            CompareStages(a=a, b=b, to="latent")({"image": 1})

    def test_it_builds_with_nothing_and_says_what_it_needs_when_it_runs(self) -> None:
        with pytest.raises(ValueError, match="CompareStages: name the two packages"):
            CompareStages()({"image": 1})


class TestSeveralAnswersPerRecord:
    def test_a_stage_of_several_answers_is_refused_naming_why(self, tmp_path: Path) -> None:
        several = {**_STAGES, "output": {**_STAGES["output"], "per": "detection", "reduce": "deciding"}}
        packages = []
        for name, weights in (("x", b"weights of x"), ("y", b"weights of y")):
            folder = tmp_path / f"{name}-source"
            folder.mkdir()
            (folder / "model.yaml").write_text(_GRAPH.format(label="cat", scores=[0.5, 0.5]))
            (folder / "best.pth").write_bytes(weights)
            packages.append(
                PackageModel(
                    graph=str(folder / "model.yaml"),
                    weights={"flow.predict.op.value": str(folder / "best.pth")},
                    output_dir=str(tmp_path / name),
                    stages=several,
                    class_names=["cat", "dog"],
                ).run()
            )
        refused = comparable(packages[0], packages[1], "output")
        assert refused is not None and "several answers per record" in refused
