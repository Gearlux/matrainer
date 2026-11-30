# Numbered run folders

Keep every run in its own numbered folder, and name the newest one or the next one from a config.

Runnable twin: [`examples/run_folders.py`](../examples/run_folders.py) — a folder holding `run001`, and a config that writes into `run002` and carries on from `run001/last.ckpt` without naming either.

## The problem

A training config that names one output folder overwrites the run before it. A config that reads a run's checkpoint
(an evaluation, a training that carries on) names that run, and must be edited after every training.

## Two functions

A folder of numbered runs — `run001`, `run002`, … — keeps every run. Two functions name them:

| Function | Gives | In a folder holding `run001`, `run002` |
|---|---|---|
| `next_run(folder)` | the folder this run writes into: one past the highest number | `<folder>/run003` |
| `last_run(folder)` | the newest run: the highest number | `<folder>/run002` |
| `last_run(folder, file=...)` | a file inside the newest run | `<folder>/run002/<file>` |

Both are values a config builds:

```yaml
runs: ${env:RUN_DIR,./runs}/detector

# This run writes into the next number.
output_dir: !class:matrainer.run_folders.next_run
  folder: !ref:runs

# It carries on from the newest run's checkpoint.
resume: !class:matrainer.run_folders.last_run
  folder: !ref:runs
  file: last.ckpt
```

With `run001` in the folder, `output_dir` is `.../run002` and `resume` is `.../run001/last.ckpt`. An evaluation
config uses `last_run` alone. Write the arguments as a block, as above: in the one-line form
`{folder: !ref:runs, file: last.ckpt}`, YAML reads the comma as part of the `!ref:` tag.

## The rules

- **A run is a folder named `run` and a number.** Any number of digits is read (`run7`, `run001`, `run1000`); a new
  one is written with at least three (`run001` … `run999`, then `run1000`). Files, and folders named otherwise
  (`run_old`, `notes`, `.DS_Store`), are ignored.
- **The newest run is the highest number, never the newest date.** A run copied to another disk gets a new folder
  date.
- **Nothing is created.** The trainer makes the folder `next_run` names when it writes. So a dry run never uses up a
  number, and both functions read the folder before the run writes into it: `last_run` and `next_run` of one config
  give `run001` and `run002` whichever is built first.
- **An empty folder** starts at `run001`; `last_run` there is refused, naming the folder.
- **A newest run without the file** — killed before its first checkpoint, or still training — is refused, naming the
  run and the file. An older run is never taken in its place: write that run's path to use it.

A refusal comes through the config load with the YAML line that built it:

```
Failed to construct last_run at train.yaml:12:9: last_run: the newest run, runs/detector/run002, holds no
last.ckpt — killed, or still running? To use an older run, write its path.
```
