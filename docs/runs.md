# Reading runs back

Read a training run back from its folder: its metric table, its record, and every run under a folder — as plain data
or as a recordstream source.

Runnable twin: [`examples/read_runs.py`](../examples/read_runs.py) — two runs written the way trainings write them,
one with a manifest and one without, read back and listed.

## What a run's folder holds

A training leaves a folder: the [run manifest](run-manifest.md) (`manifest.yaml`, and the resolved configuration
`config/final.yaml`) and a `metrics.csv` — the one a `CsvTracker` writes, a Lightning `CSVLogger`'s (under
`version_<n>/`), or a library's own. A folder holding `manifest.yaml` or `metrics.csv` is a run.

## The metric table

`read_metrics(folder)` reads the metric file: `columns`, and `rows`, each holding only the columns written in it.
`final()` is each column's LAST WRITTEN value:

```python
from matrainer.runs import read_metrics

table = read_metrics("runs/cppe5/rfdetr")
table.final()["val/mAP_50"]     # 0.578
```

Some libraries write a validation row and then a training row each epoch, each leaving the other's columns empty.
The last row then holds no validation number at all: the final value of a column is never read off the last row
alone.

## A run

`read_run(folder, input_size_key="")` answers a `Run`:

| Field | From |
|---|---|
| `name`, `experiment` | the manifest's run name and experiment; without a manifest, the folder's name and the one above |
| `status`, `task`, `started`, `stopped` | the manifest (`running` until the run ends) |
| `model` | the class the final configuration runs: its root `_target_`'s name |
| `input_size` | the final configuration's value at `input_size_key` (`resolution`, `model.input.size`) — a library's own name, so the caller says it |
| `params` | the manifest's params; without one, `hparams.json` (a `CsvTracker`'s) or `hparams.yaml` (Lightning's) |
| `metrics`, `metrics_file` | the metric table's final values; the manifest's `metrics` when no metric file was written |
| `datasets`, `outputs` | the manifest |
| `folder` | the run's folder, absolute |

A field the folder does not say is `None` (a list or a mapping: empty). `as_dict()` is the run as plain data.

## The runs under a folder

`find_runs(folder, max_depth=3)` lists every run under a folder in path order; a run's own subfolders are part of
it. `RunFolders` serves them as a recordstream source — one record per run, the run's fields as entries, keyed by its
folder under the root:

```yaml
runs: !class:recordstream.Stream
  source: !class:matrainer.runs.RunFolders
    root: $RUN_DIR/detector
    input_size_key: resolution
```

The folder is listed on first use and kept; `reset()` lists it again, so a run started since is served.
