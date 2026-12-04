"""Reading a training run back from its folder (`matrainer.runs`): its metric table, its record, the runs under a
folder, and the same runs as a recordstream source."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml
from confluid import load

from matrainer.runs import MetricTable, Run, RunFolders, find_runs, is_run, read_metrics, read_run

#: The shape of an RF-DETR ``metrics.csv``: a validation row and a training row per epoch, each leaving the other's
#: columns empty — so the LAST row never holds a validation number.
SPARSE = """epoch,step,train/loss,train/lr,val/AP/Mask,val/mAP_50,val/loss
0,11,,,0.10,0.20,5.0
0,11,7.0,0.0001,,,
1,23,,,0.30,0.40,4.0
1,23,6.0,0.0001,,,
"""


def _write(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _manifest(folder: Path, **sections: Any) -> None:
    document: Dict[str, Any] = {
        "manifest_version": 1,
        "status": "success",
        "run": {
            "experiment_name": "detector",
            "run_name": "small_boxes",
            "task": "fit",
            "started_at": "2026-10-15T14:58:26+00:00",
            "stopped_at": "2026-10-15T16:40:16+00:00",
        },
        "params": {"Detector.epochs": 60, "Detector.resolution": 512},
        "datasets": [{"name": "boxes", "uri": "$DATA_ROOT/boxes", "role": "train"}],
        "models": [],
        "outputs": [{"path": str(folder / "best.pth"), "role": "best"}],
    }
    document.update(sections)
    _write(folder, "manifest.yaml", yaml.safe_dump(document))


class TestTheMetricTable:
    def test_each_columns_final_value_is_its_last_written_one(self, tmp_path: Path) -> None:
        table = read_metrics(_write(tmp_path, "metrics.csv", SPARSE).parent)
        assert isinstance(table, MetricTable)
        assert table.final() == {
            "epoch": 1.0,
            "step": 23.0,
            "train/loss": 6.0,
            "train/lr": 0.0001,
            "val/AP/Mask": 0.30,
            "val/mAP_50": 0.40,
            "val/loss": 4.0,
        }

    def test_a_row_holds_only_the_columns_written_in_it(self, tmp_path: Path) -> None:
        table = read_metrics(_write(tmp_path, "metrics.csv", SPARSE).parent)
        assert table is not None
        assert table.columns == ["epoch", "step", "train/loss", "train/lr", "val/AP/Mask", "val/mAP_50", "val/loss"]
        assert table.rows[0] == {"epoch": 0.0, "step": 11.0, "val/AP/Mask": 0.10, "val/mAP_50": 0.20, "val/loss": 5.0}
        assert table.rows[1] == {"epoch": 0.0, "step": 11.0, "train/loss": 7.0, "train/lr": 0.0001}

    def test_a_value_that_is_no_number_is_kept_as_written(self, tmp_path: Path) -> None:
        table = read_metrics(_write(tmp_path, "metrics.csv", "step,phase,loss\n1,warmup,0.5\n").parent)
        assert table is not None and table.final() == {"step": 1.0, "phase": "warmup", "loss": 0.5}

    def test_the_file_is_found_under_the_run_folder(self, tmp_path: Path) -> None:
        """A Lightning ``CSVLogger`` writes ``<run>/version_0/metrics.csv``."""
        _write(tmp_path, "version_0/metrics.csv", "epoch,val/loss\n0,1.0\n")
        table = read_metrics(tmp_path)
        assert table is not None and table.file == tmp_path / "version_0" / "metrics.csv"

    def test_the_run_folders_own_file_comes_first(self, tmp_path: Path) -> None:
        _write(tmp_path, "a/metrics.csv", "epoch,val/loss\n0,9.0\n")
        _write(tmp_path, "metrics.csv", "epoch,val/loss\n0,1.0\n")
        table = read_metrics(tmp_path)
        assert table is not None and table.final()["val/loss"] == 1.0

    def test_a_folder_without_a_metrics_file_has_none(self, tmp_path: Path) -> None:
        assert read_metrics(tmp_path) is None
        _write(tmp_path, "metrics.csv", "epoch,val/loss\n")
        assert read_metrics(tmp_path) is None

    def test_what_a_csv_tracker_writes_is_read_back(self, tmp_path: Path) -> None:
        from matrainer.tracking.csv_backend import CsvTracker

        tracker = CsvTracker(experiment_name="mnist", run_name="r1", save_dir=str(tmp_path))
        tracker.log_metrics({"train/loss": 0.9, "val/loss": 1.0}, step=10)
        tracker.log_metrics({"val/loss": 0.7}, step=20)
        tracker.finalize("success")
        table = read_metrics(tmp_path / "mnist" / "r1")
        assert table is not None and table.final() == {"step": 20.0, "train/loss": 0.9, "val/loss": 0.7}


class TestARun:
    def test_a_run_with_a_manifest_is_read_from_it(self, tmp_path: Path) -> None:
        _manifest(tmp_path)
        _write(tmp_path, "metrics.csv", SPARSE)
        run = read_run(tmp_path)
        assert isinstance(run, Run)
        assert (run.name, run.experiment, run.status, run.task) == ("small_boxes", "detector", "success", "fit")
        assert (run.started, run.stopped) == ("2026-10-15T14:58:26+00:00", "2026-10-15T16:40:16+00:00")
        assert run.params == {"Detector.epochs": 60, "Detector.resolution": 512}
        assert run.datasets == [{"name": "boxes", "uri": "$DATA_ROOT/boxes", "role": "train"}]
        assert run.outputs == [{"path": str(tmp_path / "best.pth"), "role": "best"}]
        assert run.metrics["val/mAP_50"] == 0.40 and run.metrics_file == str(tmp_path / "metrics.csv")
        assert run.folder == str(tmp_path.resolve())

    def test_the_model_is_the_class_the_final_config_runs(self, tmp_path: Path) -> None:
        _manifest(tmp_path)
        _write(tmp_path, "config/final.yaml", "_target_: some.detectors.BoxDetector\nresolution: 512\nvariant: nano\n")
        assert read_run(tmp_path).model == "BoxDetector"

    def test_the_input_size_is_read_at_the_key_the_caller_names(self, tmp_path: Path) -> None:
        _manifest(tmp_path)
        _write(
            tmp_path, "config/final.yaml", "_target_: a.B\nmodel:\n  input:\n    size: [512, 256]\nresolution: 512\n"
        )
        assert read_run(tmp_path).input_size is None
        assert read_run(tmp_path, input_size_key="resolution").input_size == 512
        assert read_run(tmp_path, input_size_key="model.input.size").input_size == [512, 256]
        assert read_run(tmp_path, input_size_key="model.missing").input_size is None

    def test_a_running_run_says_so(self, tmp_path: Path) -> None:
        _manifest(tmp_path, status="running")
        run = read_run(tmp_path)
        assert run.status == "running" and run.stopped == "2026-10-15T16:40:16+00:00"

    def test_without_a_metrics_file_the_manifests_metrics_are_the_runs(self, tmp_path: Path) -> None:
        _manifest(tmp_path, metrics={"val/mAP_50": 0.5})
        run = read_run(tmp_path)
        assert run.metrics == {"val/mAP_50": 0.5} and run.metrics_file is None

    def test_a_run_without_a_manifest_is_named_by_its_folders(self, tmp_path: Path) -> None:
        run_folder = tmp_path / "cppe5" / "rfdetr"
        _write(run_folder, "metrics.csv", SPARSE)
        _write(run_folder, "hparams.yaml", "epochs: 10\nlr: 0.0001\n")
        run = read_run(run_folder)
        assert (run.name, run.experiment, run.status) == ("rfdetr", "cppe5", None)
        assert (run.started, run.stopped, run.model, run.task) == (None, None, None, None)
        assert run.params == {"epochs": 10, "lr": 0.0001}
        assert run.metrics["val/AP/Mask"] == 0.30

    def test_a_csv_trackers_hyperparameters_are_its_params(self, tmp_path: Path) -> None:
        _write(tmp_path, "metrics.csv", "step,val/loss\n1,0.5\n")
        _write(tmp_path, "hparams.json", json.dumps({"epochs": 3}))
        assert read_run(tmp_path).params == {"epochs": 3}

    def test_an_empty_hparams_file_is_no_params(self, tmp_path: Path) -> None:
        _write(tmp_path, "metrics.csv", "step,val/loss\n1,0.5\n")
        _write(tmp_path, "hparams.yaml", "{}\n")
        assert read_run(tmp_path).params == {}

    def test_a_folder_that_holds_no_run_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="manifest.yaml"):
            read_run(tmp_path)
        assert not is_run(tmp_path)

    def test_a_manifest_that_does_not_read_is_refused_naming_it(self, tmp_path: Path) -> None:
        _write(tmp_path, "manifest.yaml", "status: [unclosed\n")
        with pytest.raises(ValueError, match="manifest.yaml"):
            read_run(tmp_path)

    def test_a_run_is_plain_data(self, tmp_path: Path) -> None:
        _manifest(tmp_path)
        assert json.loads(json.dumps(read_run(tmp_path).as_dict()))["name"] == "small_boxes"


class TestTheRunsUnderAFolder:
    @pytest.fixture
    def runs(self, tmp_path: Path) -> Path:
        _manifest(tmp_path / "detector" / "run002")
        _manifest(tmp_path / "detector" / "run001")
        _write(tmp_path / "cppe5" / "rfdetr", "metrics.csv", SPARSE)
        # A run's own subfolders are part of it, never runs of their own.
        _write(tmp_path / "cppe5" / "rfdetr" / "version_0", "metrics.csv", SPARSE)
        _write(tmp_path / "notes", "readme.txt", "no run here")
        return tmp_path

    def test_every_run_under_the_folder_in_path_order(self, runs: Path) -> None:
        assert find_runs(runs) == [
            runs / "cppe5" / "rfdetr",
            runs / "detector" / "run001",
            runs / "detector" / "run002",
        ]

    def test_the_folder_itself_can_be_a_run(self, runs: Path) -> None:
        assert find_runs(runs / "detector" / "run001") == [runs / "detector" / "run001"]

    def test_a_folder_that_does_not_exist_holds_no_run(self, tmp_path: Path) -> None:
        assert find_runs(tmp_path / "gone") == []

    def test_runs_deeper_than_the_depth_are_left_out(self, runs: Path) -> None:
        assert find_runs(runs, max_depth=1) == []
        assert len(find_runs(runs, max_depth=2)) == 3


class TestRunFolders:
    @pytest.fixture
    def runs(self, tmp_path: Path) -> Path:
        _manifest(tmp_path / "detector" / "run001")
        _write(tmp_path / "detector" / "run001", "config/final.yaml", "_target_: a.Detector\nresolution: 640\n")
        _write(tmp_path / "cppe5" / "rfdetr", "metrics.csv", SPARSE)
        return tmp_path

    def test_it_builds_with_no_settings_and_reads_nothing(self) -> None:
        RunFolders()

    def test_each_run_is_a_record_of_its_fields(self, runs: Path) -> None:
        source = RunFolders(root=str(runs), input_size_key="resolution")
        assert len(source) == 2
        record = source[1]
        assert (record["name"], record["experiment"], record["model"], record["input_size"]) == (
            "small_boxes",
            "detector",
            "Detector",
            640,
        )
        assert source[0]["metrics"]["val/mAP_50"] == 0.40
        assert set(record) == set(RunFolders.produces)

    def test_a_record_is_keyed_by_its_folder_under_the_root(self, runs: Path) -> None:
        from recordstream.record_id import record_ids

        source = RunFolders(root=str(runs))
        assert source.record_keys() == ["cppe5/rfdetr", "detector/run001"]
        ids = record_ids(source)
        assert ids[0].endswith("#cppe5/rfdetr") and ids[1].endswith("#detector/run001")

    def test_a_run_started_since_is_listed_after_reset(self, runs: Path) -> None:
        source = RunFolders(root=str(runs))
        assert len(source) == 2
        _manifest(runs / "detector" / "run002")
        assert len(source) == 2
        source.reset()
        assert len(source) == 3

    def test_a_root_that_is_no_folder_is_refused_when_read(self, tmp_path: Path) -> None:
        source = RunFolders(root=str(tmp_path / "gone"))
        with pytest.raises(ValueError, match="gone"):
            len(source)

    def test_it_is_a_source_a_config_builds(self, runs: Path) -> None:
        from recordstream import Stream

        config = load(
            f"stream: !class:recordstream.Stream\n  source: !class:matrainer.runs.RunFolders\n    root: {runs}\n"
        )
        stream = config["stream"]
        assert isinstance(stream, Stream)
        names: List[str] = [record["name"] for record in stream]
        assert names == ["rfdetr", "small_boxes"]

    def test_the_root_expands_its_variables(self, runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_RUNS", str(runs))
        assert len(RunFolders(root="$MY_RUNS")) == 2
