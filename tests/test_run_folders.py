"""Numbered run folders: the newest run of a folder, and the next one (`matrainer.run_folders`)."""

import os
from pathlib import Path

import pytest
from confluid import load

from matrainer.run_folders import last_run, next_run


def _run(folder: Path, name: str, *files: str) -> Path:
    run = folder / name
    run.mkdir(parents=True)
    for file in files:
        (run / file).write_text("weights")
    return run


def test_the_newest_run_is_the_highest_number_not_the_newest_date(tmp_path: Path) -> None:
    _run(tmp_path, "run009")
    old = _run(tmp_path, "run010")
    os.utime(old, (0, 0))  # a run copied to another disk gets a new date; the number is what keeps the order

    assert last_run(str(tmp_path)) == str(tmp_path / "run010")


def test_the_next_run_is_one_past_the_highest_and_nothing_is_created(tmp_path: Path) -> None:
    _run(tmp_path, "run001")
    _run(tmp_path, "run002")

    assert next_run(str(tmp_path)) == str(tmp_path / "run003")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run001", "run002"], "the trainer makes the folder"


def test_the_number_grows_past_three_digits(tmp_path: Path) -> None:
    _run(tmp_path, "run999")

    assert next_run(str(tmp_path)) == str(tmp_path / "run1000")


def test_an_empty_or_missing_folder_starts_at_run001_and_has_no_newest_run(tmp_path: Path) -> None:
    missing = tmp_path / "runs"

    assert next_run(str(missing)) == str(missing / "run001")
    assert not missing.exists(), "naming the next run creates nothing"
    with pytest.raises(FileNotFoundError, match=r"no run in .*runs — the folder does not exist"):
        last_run(str(missing))

    missing.mkdir()
    assert next_run(str(missing)) == str(missing / "run001")
    with pytest.raises(FileNotFoundError, match=r"no run in .*runs — it holds no folder named run<number>"):
        last_run(str(missing))


def test_a_newest_run_without_the_file_is_refused_never_an_older_run(tmp_path: Path) -> None:
    _run(tmp_path, "run001", "last.ckpt")
    newest = _run(tmp_path, "run002")  # killed before its first checkpoint, or still training

    with pytest.raises(FileNotFoundError, match=r"the newest run, .*run002, holds no last\.ckpt"):
        last_run(str(tmp_path), file="last.ckpt")

    (newest / "last.ckpt").write_text("weights")
    assert last_run(str(tmp_path), file="last.ckpt") == str(newest / "last.ckpt")


def test_names_that_are_not_runs_are_ignored(tmp_path: Path) -> None:
    _run(tmp_path, "run001")
    _run(tmp_path, "run002")
    _run(tmp_path, "run_old")
    _run(tmp_path, "notes")
    (tmp_path / ".DS_Store").write_text("")
    (tmp_path / "run002.train.log").write_text("")
    (tmp_path / "run099").write_text("a file, not a run")

    assert last_run(str(tmp_path)) == str(tmp_path / "run002")
    assert next_run(str(tmp_path)) == str(tmp_path / "run003")


@pytest.mark.parametrize("next_first", [True, False])
def test_last_and_next_of_one_config_are_run001_and_run002_in_either_order(tmp_path: Path, next_first: bool) -> None:
    _run(tmp_path, "run001", "last.ckpt")
    output = "output_dir: !class:matrainer.run_folders.next_run\n  folder: !ref:runs\n"
    resume = "resume: !class:matrainer.run_folders.last_run\n  folder: !ref:runs\n  file: last.ckpt\n"
    text = f"runs: {tmp_path}\n" + (output + resume if next_first else resume + output)

    built = load(text)

    assert built["output_dir"] == str(tmp_path / "run002")
    assert built["resume"] == str(tmp_path / "run001" / "last.ckpt")
