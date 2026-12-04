"""Reading a training run back from its folder — its record, its metric table, and the runs under a folder.

A run's folder is what a training leaves: the manifest (:mod:`matrainer.tracking.manifest`: ``manifest.yaml``, its
resolved configuration ``config/final.yaml``) and a ``metrics.csv`` — the one a ``CsvTracker`` writes, a Lightning
``CSVLogger``'s, or a library's own. Three readers answer what a dashboard, a comparison or an agent asks of it:

* :func:`read_metrics` — the metric table: every row as it was written, and each column's FINAL value, its last
  written one. A file whose rows each fill some columns (a validation row, then a training row) has its last row
  empty in half of them; the final value of a column is never read off the last row alone.
* :func:`read_run` — the :class:`Run`: name, experiment, status, times, task, the model (the class the final
  configuration runs), the input size (at the configuration key the caller names), params, the final metrics, the
  datasets and outputs, and the folder.
* :func:`find_runs` — every run under a folder; :class:`RunFolders` serves them as records, a recordstream source.

A folder is a run when it holds ``manifest.yaml`` or ``metrics.csv``. A run without a manifest (written before
there was one, or by a library on its own) is named by its folders: its own name, its parent's as the experiment.
Nothing here writes, and nothing imports a framework or a tracker library.
"""

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import yaml
from confluid import configurable
from loggair import get_logger

from matrainer.tracking.manifest import CONFIG_DIR, FINAL_CONFIG_FILE, MANIFEST_YAML

logger = get_logger(__name__)

#: The metric file a run's folder holds — a ``CsvTracker``'s, a Lightning ``CSVLogger``'s, a library's own.
METRICS_FILE = "metrics.csv"
#: The hyperparameter files of a run without a manifest: a ``CsvTracker``'s, then a Lightning logger's.
HPARAMS_FILES = ("hparams.json", "hparams.yaml")
#: How deep under a folder :func:`find_runs` looks by default: ``<experiment>/<run>`` and one level more.
DEFAULT_DEPTH = 3

#: A metric's value: a number, or the text written when it reads as none.
MetricValue = Union[float, str]


@dataclass
class MetricTable:
    """A run's metric file: its columns, and every row holding only the columns written in it.

    Args:
        file: The file read.
        columns: Every column, in the file's order.
        rows: One mapping per row, an empty cell left out; a number read as a ``float``, anything else as written.
    """

    file: Path
    columns: List[str]
    rows: List[Dict[str, MetricValue]]

    def final(self) -> Dict[str, MetricValue]:
        """Each column's last written value — over every row, never the last row alone."""
        values: Dict[str, MetricValue] = {}
        for row in self.rows:
            values.update(row)
        return {column: values[column] for column in self.columns if column in values}


def _value(text: str) -> MetricValue:
    try:
        return float(text)
    except ValueError:
        return text


def _metrics_file(folder: Path) -> Optional[Path]:
    """The run folder's own ``metrics.csv``, else the first one under it in path order (a Lightning
    ``version_<n>/``)."""
    own = folder / METRICS_FILE
    if own.is_file():
        return own
    found = sorted(path for path in folder.rglob(METRICS_FILE) if path.is_file())
    return found[0] if found else None


def read_metrics(folder: Union[str, Path]) -> Optional[MetricTable]:
    """The metric table of the run in ``folder`` — ``None`` when it holds no ``metrics.csv`` with a row."""
    file = _metrics_file(Path(folder))
    if file is None:
        return None
    try:
        with file.open(newline="") as handle:
            reader = csv.reader(handle)
            columns = next(reader, [])
            rows = [
                {column: _value(cell) for column, cell in zip(columns, line) if cell.strip()}
                for line in reader
                if any(cell.strip() for cell in line)
            ]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        logger.debug(f"{file} cannot be read as a metric table: {exc}")
        return None
    if not columns or not rows:
        return None
    return MetricTable(file=file, columns=columns, rows=rows)


@dataclass
class Run:
    """A training run as its folder records it. A field its folder does not say is ``None`` (a list or mapping:
    empty).

    Args:
        name: The run's name — the manifest's, else its folder's.
        experiment: The experiment — the manifest's, else the folder above.
        folder: The run's folder, absolute.
        status: ``running``, ``success``, ``failed`` or ``interrupted`` (the manifest's).
        task: What the runnable ran (``fit``, ``test``).
        started: When it started, ISO 8601.
        stopped: When it stopped, ISO 8601.
        model: The class the final configuration runs (its root ``_target_``'s name).
        input_size: The final configuration's value at the key the reader was given.
        params: The hyperparameters: the manifest's, else the hparams file's.
        metrics: Each logged metric's final value; the manifest's when no metric file was written.
        metrics_file: The metric file read.
        datasets: What the run read (the manifest's).
        outputs: What the run wrote (the manifest's).
    """

    name: str
    experiment: Optional[str]
    folder: str
    status: Optional[str] = None
    task: Optional[str] = None
    started: Optional[str] = None
    stopped: Optional[str] = None
    model: Optional[str] = None
    input_size: Any = None
    params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, MetricValue] = field(default_factory=dict)
    metrics_file: Optional[str] = None
    datasets: List[Dict[str, Any]] = field(default_factory=list)
    outputs: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """The run as plain data — what a record and a JSON answer hold."""
        return asdict(self)


def is_run(folder: Union[str, Path]) -> bool:
    """Whether ``folder`` holds a run: a ``manifest.yaml`` or a ``metrics.csv`` of its own."""
    path = Path(folder)
    return (path / MANIFEST_YAML).is_file() or (path / METRICS_FILE).is_file()


def _yaml(file: Path) -> Any:
    try:
        return yaml.safe_load(file.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"{file} cannot be read: {exc}") from exc


def _at(document: Any, key: str) -> Any:
    """The value at a dotted ``key`` of ``document`` (``model.input.size``), ``None`` where it holds none."""
    value = document
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _hparams(folder: Path) -> Dict[str, Any]:
    for name in HPARAMS_FILES:
        file = folder / name
        if file.is_file():
            try:
                loaded = json.loads(file.read_text()) if file.suffix == ".json" else yaml.safe_load(file.read_text())
            except (OSError, ValueError, yaml.YAMLError) as exc:
                logger.debug(f"{file} cannot be read: {exc}")
                continue
            return dict(loaded) if isinstance(loaded, dict) else {}
    return {}


def read_run(folder: Union[str, Path], input_size_key: str = "") -> Run:
    """The :class:`Run` in ``folder``.

    Args:
        folder: The run's folder.
        input_size_key: The dotted key of the final configuration holding the model's input size
            (``resolution``, ``model.input.size``) — a library's own name, so the caller says it. Blank: none read.

    Raises:
        FileNotFoundError: ``folder`` holds no ``manifest.yaml`` and no ``metrics.csv``.
        ValueError: its ``manifest.yaml`` cannot be read.
    """
    path = Path(folder).resolve()
    if not is_run(path):
        raise FileNotFoundError(f"{path} holds no run: a run's folder holds {MANIFEST_YAML} or {METRICS_FILE}")
    loaded = _yaml(path / MANIFEST_YAML) if (path / MANIFEST_YAML).is_file() else None
    manifest: Dict[str, Any] = loaded if isinstance(loaded, dict) else {}
    about: Dict[str, Any] = manifest["run"] if isinstance(manifest.get("run"), dict) else {}
    final_file = path / CONFIG_DIR / FINAL_CONFIG_FILE
    final = _yaml(final_file) if final_file.is_file() else None
    target = final.get("_target_") if isinstance(final, dict) else None
    table = read_metrics(path)
    params = manifest.get("params")
    logged = manifest.get("metrics")
    return Run(
        name=str(about.get("run_name") or path.name),
        experiment=str(about.get("experiment_name") or path.parent.name) or None,
        folder=str(path),
        status=manifest.get("status"),
        task=about.get("task"),
        started=about.get("started_at"),
        stopped=about.get("stopped_at"),
        model=str(target).rsplit(".", 1)[-1] if target else None,
        input_size=_at(final, input_size_key) if input_size_key else None,
        params=dict(params) if isinstance(params, dict) else _hparams(path),
        metrics=table.final() if table is not None else dict(logged) if isinstance(logged, dict) else {},
        metrics_file=str(table.file) if table is not None else None,
        datasets=list(manifest.get("datasets") or []),
        outputs=list(manifest.get("outputs") or []),
    )


def find_runs(folder: Union[str, Path], max_depth: int = DEFAULT_DEPTH) -> List[Path]:
    """Every run in ``folder`` — the folder itself, or the folders under it up to ``max_depth`` levels down — in path
    order. A run's own subfolders are part of it: nothing under a run is looked at."""
    root = Path(folder)
    if not root.is_dir():
        return []
    found: List[Path] = []

    def walk(here: Path, depth: int) -> None:
        if is_run(here):
            found.append(here)
            return
        if depth >= max_depth:
            return
        try:
            children = sorted(child for child in here.iterdir() if child.is_dir() and not child.name.startswith("."))
        except OSError as exc:
            logger.debug(f"{here} cannot be listed: {exc}")
            return
        for child in children:
            walk(child, depth + 1)

    walk(root, 0)
    return found


@configurable(category="source", group="runs")
class RunFolders:
    """The runs under a folder as records — a recordstream source: one record per run, its :class:`Run`'s fields.

    A record's key is its folder under ``root`` (``detector/run002``). The folder is listed on first use and kept;
    :meth:`reset` lists it again, so a run started since is served.

    Args:
        root: The folder holding the runs. ``~`` and ``$VAR`` are expanded (``$RUN_DIR/detector``).
        input_size_key: The dotted key of each run's final configuration holding the model's input size; blank for
            none.
        max_depth: How many folder levels under ``root`` a run may lie.
    """

    #: Every entry a record carries: the fields of a :class:`Run`.
    produces = tuple(Run.__dataclass_fields__)

    def __init__(self, root: str = "", input_size_key: str = "", max_depth: int = DEFAULT_DEPTH) -> None:
        self.root = str(root)
        self.input_size_key = str(input_size_key)
        self.max_depth = int(max_depth)
        self._listed: Optional[List[Path]] = None

    def _root(self) -> Path:
        root = Path(os.path.expanduser(os.path.expandvars(self.root)))
        if not self.root or not root.is_dir():
            raise ValueError(f"RunFolders: root {str(root)!r} is not a folder")
        return root

    def runs(self) -> List[Path]:
        """Every run's folder, in record order."""
        if self._listed is None:
            self._listed = find_runs(self._root(), self.max_depth)
        return self._listed

    def reset(self) -> None:
        """List the folder again on the next use."""
        self._listed = None

    def record_keys(self) -> List[str]:
        """Every record's key, in record order: its folder under ``root``. Implements recordstream's
        ``SupportsRecordKeys``."""
        root = self._root()
        return [run.relative_to(root).as_posix() or "." for run in self.runs()]

    def __len__(self) -> int:
        return len(self.runs())

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return read_run(self.runs()[index], input_size_key=self.input_size_key).as_dict()

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for run in self.runs():
            yield read_run(run, input_size_key=self.input_size_key).as_dict()


__all__ = [
    "DEFAULT_DEPTH",
    "METRICS_FILE",
    "MetricTable",
    "Run",
    "RunFolders",
    "find_runs",
    "is_run",
    "read_metrics",
    "read_run",
]
