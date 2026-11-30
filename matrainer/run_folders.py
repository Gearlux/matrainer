"""Numbered run folders — the newest run of a folder, and the next one.

A training that writes every run into ONE folder overwrites the run before it, and a config that reads a run's
checkpoint must be edited after every training. A folder of NUMBERED runs — ``run001``, ``run002``, … — keeps every
run, and two functions name them from a config:

* :func:`next_run` — the folder this run writes into: one past the highest number, ``run001`` in an empty folder.
* :func:`last_run` — the newest run, the highest number; or a file inside it.

The order is the NUMBER, never a date: a run copied to another disk gets a new folder date. Neither function creates
or changes anything — the trainer makes the folder :func:`next_run` names when it writes — so a dry run never uses up
a number, and both read the folder before the run writes into it: in one config, :func:`last_run` and
:func:`next_run` of a folder holding ``run001`` are ``run001`` and ``run002``, whichever is built first.

.. code-block:: yaml

    runs: ${env:RUN_DIR,./runs}/detector
    output_dir: !class:matrainer.run_folders.next_run   # .../run002
      folder: !ref:runs
    resume: !class:matrainer.run_folders.last_run       # .../run001/last.ckpt
      folder: !ref:runs
      file: last.ckpt
"""

import re
from pathlib import Path
from typing import List, Optional, Tuple

from confluid import configurable

#: A run folder's name: ``run`` and its number, in any number of digits (``run001``, ``run1000``).
_RUN_NAME = re.compile(r"run(\d+)")
#: The fewest digits a new run's number is written with, so ``run002`` lists before ``run010``.
_DIGITS = 3


def _runs(folder: Path) -> List[Tuple[int, Path]]:
    """The run folders in ``folder``, lowest number first; none when the folder does not exist."""
    if not folder.is_dir():
        return []
    runs = []
    for entry in folder.iterdir():
        match = _RUN_NAME.fullmatch(entry.name)
        if match is not None and entry.is_dir():
            runs.append((int(match.group(1)), entry))
    return sorted(runs)


@configurable(category="value", group="runs")
def last_run(folder: str = "./runs", file: Optional[str] = None) -> str:
    """The newest run in ``folder`` — its highest ``run<number>`` — or ``file`` inside it.

    Args:
        folder: The folder holding the numbered runs.
        file: A file inside the newest run (``last.ckpt``, ``checkpoints/best.pth``). Blank: the run's folder.

    Raises:
        FileNotFoundError: ``folder`` holds no run, or the newest run holds no ``file`` (killed, or still running). An
            older run is never taken in its place: write that run's path to use it.
    """
    runs = _runs(Path(folder))
    if not runs:
        why = "it holds no folder named run<number>" if Path(folder).is_dir() else "the folder does not exist"
        raise FileNotFoundError(f"last_run: no run in {folder} — {why}")
    newest = runs[-1][1]
    if file is None:
        return str(newest)
    path = newest / file
    if not path.exists():
        raise FileNotFoundError(
            f"last_run: the newest run, {newest}, holds no {file} — killed, or still running? "
            "To use an older run, write its path."
        )
    return str(path)


@configurable(category="value", group="runs")
def next_run(folder: str = "./runs") -> str:
    """The folder the next run in ``folder`` writes into: one past the highest ``run<number>``, ``run001`` if none.

    Nothing is created: the trainer makes the folder when it writes.

    Args:
        folder: The folder holding the numbered runs.
    """
    runs = _runs(Path(folder))
    number = runs[-1][0] + 1 if runs else 1
    return str(Path(folder) / f"run{number:0{_DIGITS}d}")


__all__ = ["last_run", "next_run"]
