# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versioning is
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Reading runs back** (`matrainer.runs`) — `read_run(folder)` answers a run's record from its folder (name,
  experiment, status, times, the model its final configuration runs, the input size at a key the caller names,
  params, final metrics, datasets, outputs), `read_metrics(folder)` its metric table, where a column's final value is
  its LAST WRITTEN one (a file of alternating validation and training rows answers both), and `find_runs(folder)`
  every run under a folder. `RunFolders` serves them as a recordstream source.
- **Numbered run folders** — `next_run(folder)` names the folder this run writes into (one past the highest
  `run<number>`, `run001` in an empty folder) and `last_run(folder, file=None)` the newest run or a file in it, so a
  config keeps every run and carries on from the newest without naming it. The order is the number, never a date;
  nothing is created; a newest run without the file is refused, never replaced by an older one.
- **Two models compared record by record** — `comparable(a, b, to)` says whether stage `to` of two packages may be
  compared: one space (equal space ids), or one answer per record (`Label`, `Probabilities`) over the same class
  names; two models' latent vectors stay two spaces. `CompareStages(a, b, to)` writes each record's `agree` and, for
  probabilities, `output_distance` (half the summed differences), refusing two stages that cannot be compared before
  the first record.
- **A stage's data is the type its stage names** — an array a package's step wrote plainly comes back from
  `ModelStage` and `AnalysisModel.transform` as the recordstream item the stage's `type` names: an `Embedding`, a
  `FeatureMap` with the stage's `stride`, `Logits`, `Probabilities`, an `Image`, a `Mask`. A predict step of recordstream's
  new `kind: embedding` gives an `output` stage of `type: Embedding`, one vector per record.
- **A metric row per box** — a record per box (recordstream's `BoxesToRecords`) is scored like any record: its row is
  kept by `Derive` under the box's id (`<picture>@target.0`) and read back by `kept_rows`, `fold` and `folded`. A
  metric says which set of boxes its row adds up over with the class attribute `RecordMetric.per_box`
  (`"target"`, `"predictions"`); as an op it refuses, in words, a box's record of any other set, and every box's
  record when it declares none. Measured 2026-11-30: a recall where one detection finds one annotated box gave 0.5
  per picture and 1.0 per box for two boxes under one detection. See `docs/record-metrics.md` → "A row per box".
- **A Hub training's saved folders can predict** — `HuggingFaceRunnable` hands its `Trainer` the task's
  processor (the new hook `_processing_class()`, `None` for a task that has none), so every folder the
  `Trainer` saves holds the processor's settings beside the model. A training keeps its model by pinning
  the `Trainer`'s own saving (`training_arguments: {save_strategy: epoch, save_only_model: true,
  save_total_limit: 1}`); the default stays to save nothing.
- **A package's weights may be a folder** — `PackageModel(weights={slot: <folder>})` holds a model its library
  keeps as several files read from one folder (settings, weights, the settings of what prepares its input):
  the folder is copied whole into `weights/<its name>/`, a link as the file it points to, and the slot is
  filled with the folder's path. Its entry in `package.yaml` lists each file with its size and digest, and
  carries one `sha256` over that listing, so two packages of the same folder share a space id. A folder used
  to be refused as weights that "do not exist".
- **A model package declares stages** — `PackageModel(stages=)` writes the named points of its graph an analysis
  may read (`model_input`, `latent`, `feature_map`, `model_output`, `output`, or its own) into `package.yaml`.
  `ModelStage(path, to)` takes a record to a stage by running the package's own graph up to that step — only the
  steps the stage needs are built and run, so a stage before the network reads no weights;
  `AnalysisModel(path)` does the same from Python (`stages()`, `transform(records, to=)`) and builds the graph
  once for every stage it reads; `stage_space_id` names the space a stage's data is in, equal for two packages
  exactly when the steps that decide the stage's record (the steps a value is bound from included), their
  settings and their weights are, and is read without building anything (`matrainer.model_stages`).
- `package_request(path, overrides)` — what `confluid.load` is given to load a package, for a reader that needs
  its graph as written; `load_package_graph` loads the same request to objects (`matrainer.model_package`).
- **The standard stages are read off the graph** — `PackageModel` writes `model_input`, `model_output` and
  `output` from the graph's predict step (the entries its `key`, `raw` and `output` name; `type` and `per` from
  its `kind`), so `stages:` holds only what the graph cannot say — a frame, a type, a stage inside the network —
  and a written field wins (`standard_stages`, `complete_stages`).
- **The network step alone, with gradients** — `AnalysisModel.forward(x, from_=, to=)` runs a package's network step
  on a batch and returns the model's own tensors for a stage it gives (its raw output or a tap), graph kept, so the
  result can be differentiated with respect to the batch; `gradient_paths()` lists the `(from, to)` pairs it runs,
  and `internal_model()` is the network step's model as inference runs it (a stage's name picks the step where a
  package has several).
- **`PoolBoxes`** — one feature vector per box, a feature-map stage pooled over the cells each box covers; boxes
  stated on the stored picture are taken into the network's frame by the record's frame mappings.
- **Record metrics** — a metric a project defines itself, as a row per record and a fold over any set of rows
  (`matrainer.record_metrics.RecordMetric`: a recordstream `Algorithm` reading `predictions` and `target`, plus
  `fold(rows)`). Its rows are kept by record id through recordstream's `Derive`, so a slice is folded from kept rows
  without running the model (`kept_rows`); `offered_metrics(output=, target=)` lists the metrics a model and a
  dataset allow and says why another is not; `matrainer.torch.TorchRecordMetric` puts one in a `metrics:` slot
  beside the torchmetrics ones
  ([`docs/record-metrics.md`](https://github.com/Gearlux/matrainer/blob/main/docs/record-metrics.md)).
- **`matrainer.record_metrics.folded(ops, records)`** — the value of every record metric of a graph over the
  records an app keeps (the numbers its filter and sort already read): what a list shows for the records a filter
  keeps, with how many records it was folded over. No record is read and no model runs.
- **`matrainer.record_metrics.kept_truth_metrics(ops)`** — the record metrics of a graph that read the annotations
  from inside a `Derive`, each with the reason in words. A kept row does not follow an edited annotation, so an app
  whose annotations can change refuses such a graph; the page shows the layout that follows an edit (the model's
  answer kept, the metric computed from it).
- **A record metric in every trainer** — `KerasRecordMetric` (Keras' compiled metrics and the TensorFlow loop),
  `JaxRecordMetric`, `MlxRecordMetric`, `FastaiRecordMetric` and `HuggingFaceRecordMetric` put a record metric in
  each trainer's own metric slots; each reports the fold over an evaluation's rows, never a mean of batches. The
  jax and mlx loops and `HuggingFaceRunnable` score the adapters of a split's slots by default. Keras' compiled
  steps on the tensorflow and jax engines are refused in words, and a fastai column carries the metric's class
  name. `batch_rows` and `as_record_metric` hold the per-record split every adapter shares; the TensorFlow loop
  reports a metric that answers a dict by the dict's names
  ([`docs/record-metrics.md`](https://github.com/Gearlux/matrainer/blob/main/docs/record-metrics.md#in-the-other-trainers)).
- **A stage of several is read as records, or as one sample by the package's rule** — `ModelStage(per=)` reads a
  stage at a level. The stage's own `per` (`detection`, `window`) gives one record per sample, derived from the
  record it was read from: the sample, the id `<record id>@<entry>.<place>` and `parent_id` (recordstream's
  `derive`; a set of boxes through its `BoxesToRecords`). `per: record` gives one sample per record by the rule the
  stage declares, `reduce: mean` (the mean of the samples) or `reduce: deciding` (the one that scores highest).
  `PackageModel` writes `reduce` into `package.yaml`, `AnalysisModel.stages()` reports it and
  `AnalysisModel.transform(per=)` reads at the same levels. An unknown rule, and a rule on a stage of one value per
  record, are refused when the package is written
  ([`docs/model-packages.md`](https://github.com/Gearlux/matrainer/blob/main/docs/model-packages.md)). Every
  `ModelStage` is now named with its `per`, so rows a `Derive` kept around one are computed once more.
- **A run's manifest records what the run produced** — a new `metrics` section holds the run's final scalar metrics,
  and `outputs` lists the checkpoints the trainer reports (a `pl.Trainer`'s best and last, the best one with its
  `monitor` and value; the torch loop's `model.pt`) and the metrics sidecar this run wrote. `capture_log_file` fills
  both when the run ends (`RunManifest.capture_results()`), from the runnable `log_run_context` was given, so a tool
  goes from a run to its model. `outputs` used to stay empty and the final metrics were not in the manifest.
  `MANIFEST_VERSION` stays 1
  ([`docs/run-manifest.md`](https://github.com/Gearlux/matrainer/blob/main/docs/run-manifest.md#what-the-run-produced-metrics-and-outputs)).

## [0.1.0a3] — 2026-11-26

### Added
- **`matrainer.tracking.ending_the_run(trackers, manifest)`** — a context manager around a run's work: work that
  finishes ends the run as `success`, work that raises ends it as `failed` (`interrupted` for a Ctrl-C) and the error
  is raised again. Both go through `capture_log_file`, so a failed run keeps its log file
  ([`docs/run-manifest.md`](https://github.com/Gearlux/matrainer/blob/main/docs/run-manifest.md)).

### Fixed
- **A run that raises is ended on its trackers** — the torch loop, fastai, Hugging Face, JAX and MLX trainers,
  `KerasRunnable` and `TensorFlowRunnable` ended a run only on their last line, so a training that raised stayed "running" on the tracker for
  ever, without its log file. They now end it as `failed` or `interrupted`.
- **A run that fails on a Mac ends** — the Apple-GPU sampler's thread is a daemon its exit hook stops and joins. As a
  non-daemon thread it kept the process alive for ever when a run raised before its tracker was finalized: Python
  joins such threads before it runs exit hooks.

### Changed
- **matrainer requires liquifai 0.4.0 and confluid 0.5.0** (`liquifai>=0.4.0`, was `>=0.3.0`; `confluid>=0.5.0`, was
  `>=0.4.1`): every verb passes `script_command(config_keys=...)`, new in liquifai 0.4.0, which itself requires
  confluid 0.5.0.
- **The licence is now the PolyForm Noncommercial License 1.0.0** (`LICENSE`, `pyproject.toml`): free for personal, academic and other noncommercial use; commercial use needs a separate licence from the author. It was MIT; the versions released under MIT keep that licence.
- **`<project> evaluate cfg.yaml --dump-config` shows the task the verb runs** — `task: test` (`predict` for
  `predict`), where it showed the config's own `task:`. Each verb adds `runnable.task` to the configuration when the
  runnable's class takes a `task`; a runnable without one gets nothing added, and the other verbs still refuse it.

### Documentation
- **Four docs pages gained the runnable example that proves them** — `examples/metrics.py` (the metric-spec
  rules, the batch-averaging error measured at ~5 points of macro-F1, the name translation),
  `examples/run_manifest.py` (a manifest written and read back, `$DATA_ROOT` contraction included),
  `examples/project_cli.py` (an app from a frameworks table, the `--framework` rewrite, the lazy package
  root) and `examples/model_package.py` (a package written `copy` and `reference`, read back, its weights in
  the slot). Those four run with no training framework; `examples/lightning_tracking.py` adds a real
  one-epoch fit showing a `ModelCheckpoint` with no `dirpath` landing under the tracker's `save_dir`
  rather than the launch directory, the logged metrics arriving, and a run that raises recorded as
  `failed`, and `examples/torch_helpers.py` loads a checkpoint in each of its three on-disk shapes, has a
  state dict refused by `TorchModelFile`, and shows `resolve_device('cpu')` giving CPU on a GPU machine.
  `examples/trainer_api_loop.py` and `examples/trainer_api_lightning.py` compose ONE task mixin onto two
  machinery bases, which is the four-layer claim made checkable: 19 constructor slots come from the shared
  layers, the loop base adds `checkpoint_dir` / `device` / `grad_clip`, and the Lightning base adds none.
  `examples/sweep.py` drives a four-row sweep — one backend absent, one cell dying — through to the folded
  comparison table, with the spec's `command:` key replacing the per-cell training with a stub, so the real
  driver, the failure isolation, the tracker-counted experiment name and the report all run in well under
  a second. CI runs them all, and nine of the ten pages link to a twin; `backends.md` says it has none by
  design, because comparing what each backend costs to run needs a server per backend.
- **The README is a quickstart and each topic is its own page.** It was 1339 lines; it is now install, a
  first run with its output, how to configure a tracker, a common-tasks table and an index — and the ten
  feature sections moved, unchanged, to `docs/`: `tracking.md`, `backends.md`, `run-manifest.md`,
  `trainer-api.md`, `lightning.md`, `metrics.md`, `torch.md`, `model-packages.md`, `cli.md`, `sweeps.md`.
  Nothing was dropped, so a link into a README section now goes to that topic's page.

### Tracking
- **The MLflow tracking server is a workspace service of this package** (`aisland mlflow start`), beside
  Aim and ClearML: `mlflow server` over a SQLite store and an artifact folder in the service's data folder,
  on port 5005, ready once `/health` answers. Without `mlflow` installed it names the command that adds it to
  the `tracker` selection.
- **`MlflowTracker` logs parameter, metric and tag names MLflow accepts** — every key goes through the new
  public `matrainer.tracking.mlflow_backend.mlflow_safe_name`: `[key]` becomes `.key` (so the config walk's
  `kwargs[source].Target.target` lands as `kwargs.source.Target.target` and `callbacks[0].patience` as
  `callbacks.0.patience`), any other character outside `[A-Za-z0-9_\-. :/]` becomes `_`, a name that is not
  canonical as a path loses its slashes, and one over 250 characters keeps its tail behind a digest. A name
  MLflow already accepts is unchanged. Previously one bracketed key made `log_hyperparams` — and the
  `log_manifest` that projects it — raise, so the run lost its whole `params` section.
- **A run tracked only on a server keeps its manifest beside its checkpoints**: when the first tracker keeps
  no local folder, `log_run_context` writes `manifest.yaml`, `config/final.yaml` and
  `environment/requirements.txt` into the runnable's `output_dir` instead of `runs/<experiment>/<run>`.
- **`capture_log_file` copies the run's log into the run folder's `logs/`**, beside the manifest.

## [0.1.0a2] — 2026-10-15

### Trainers
- **`mps_low_watermark`** on every torch trainer (`TorchTrainerRunnable`: the Lightning, owned-loop, fastai and
  Hugging Face bases) and **`matrainer.torch.apply_mps_low_watermark`** — on Apple's GPU, torch gives its cached
  memory back above that share of the GPU's working set (`PYTORCH_MPS_LOW_WATERMARK_RATIO`, set before the model is
  built). A config or the command line sets it (`runnable.mps_low_watermark=0.5`); unset leaves torch's default.

### Tracking
- **`ResilientTracker`** — wraps one tracker so a slow or unreachable tracking server never stops a
  run or loses a value: a time limit per call (an artifact's grows with its size), a call the
  network lost queued and replayed in order, a queued artifact's bytes kept (and backed up under
  `runs/<experiment>/<run>/pending_artifacts/`) so a deleted file still uploads, a 5xx turning off
  only that kind of call (the status read from the error, never a 500 in its message), and a run
  that cannot start turning tracking off instead of stopping training. It turns the wrapped
  tracker's `raise_errors` on, so a failed MLflow, W&B, Aim or ClearML call is queued and replayed.
- **`raise_errors`** on every tracker, off by default: a failed backend call is logged at debug
  level and the run goes on, as before; on, the error is raised as well. A call that sends several
  values tries every one and raises the first failure; `log_manifest` sends every part before it
  raises.

### Model packages
- **`matrainer.model_package`** — a model's whole inference graph (a flow graph: preprocessing, the
  predictor, postprocessing), its weights and its class names in one folder. `PackageModel` (a
  runnable) writes one, copying or referencing the graph files and the weights files separately;
  `package.yaml` lists every file with its SHA-256 and the installed versions of the graph's
  distributions. `ModelPackage` (an op) runs a package as one step, with `overrides` into its graph
  applied last. `read_package` returns the package file as plain data. `load_package_graph` loads a
  package's graph the one way the op runs it — for another reader of packages, such as a compiler —
  and returns a `LoadedPackage` holding the document it gave `confluid.load`, so another stage of the
  same document can be loaded.

### Dependencies
- `recordstream>=0.1.0a3` (core, `[keras]`, `[jax]`) — the first release with the flow subgraph the
  model packages run; `confluid>=0.4.1`, which that recordstream requires.

## [0.1.0a1] — 2026-09-27

First public pre-release. The surface it ships:

### Tracking
- **`Tracker`** — one abstract base mirroring the PyTorch Lightning logger shape
  (`log_hyperparams`, `log_metrics`, `save`, `finalize`) plus `set_tags`, `log_artifact`,
  `log_figure`, `log_text` and `log_manifest`. `TrackerGroup` fans a call out to several.
- **Six backends**, each in its own extra and imported lazily, so `import matrainer` loads none
  of their libraries: `CsvTracker` (standard library only, always available), `MlflowTracker`
  (`[mlflow]`), `TensorBoardTracker` (`[tensorboard]`), `WandbTracker` (`[wandb]`), `AimTracker`
  (`[aim]`) and `ClearMLTracker` (`[clearml]`). A missing library raises one error naming the
  extra to install. Backends are discovered from the package, so a new one is one new file.
- **The run manifest** (`RunManifest`, `log_run_context`) — one record per run holding everything
  known about it: the command line to rerun it, every editable package's git commit, the installed
  packages, the resolved config, the datasets and models it used (with size and SHA-256 for local
  files), and its terminal status. Written as YAML and JSON after every change, so an interrupted
  run still leaves a complete record. Every backend receives it as an artifact; backends with a
  native home for a fact (MLflow dataset and model inputs, W&B artifacts, ClearML input models,
  Aim run values) also get it there. Secrets in environment variables are redacted. Paths under
  `$PROJECT_ROOT` / `$DATA_ROOT` / `$MODEL_ROOT` are recorded relative to them.
- **Provenance** — git commit (with `-dirty`), the config files a run included, and the log file,
  uploaded to every tracker; `capture_log_file` ends the run on every tracker.
- **System metrics** (`matrainer.tracking.system`) — CPU, memory and disk through MLflow, and an
  Apple-Silicon GPU sampler that needs no `sudo`.
- **Rendering** — confusion matrices and per-class vectors as markdown tables or figures
  (`[plot]` for the figures).

### Metrics
- `MetricNames` translates metric keys between engine vocabularies (`val_loss`, `valid_loss`,
  `eval_loss`, `val/loss`), so one quantity lands in one column whichever engine produced it.
- `matrainer.metric_slots` merges per-split metric choices; `matrainer.metric_functions` computes
  macro-F1, accuracy and IoU from a confusion matrix accumulated over a whole split, for loops
  that see one batch at a time. Both are standard-library/numpy only.

### Trainer API
- `TrainerRunnable` — the framework-neutral base of a train / evaluate / test / predict runnable.
- Per-framework bases behind extras: `LightningRunnable` (`[lightning]`), `TorchLoopRunnable`
  (`[torch]`), `FastaiRunnable` (`[fastai]`), `KerasRunnable` (`[keras]`), `TensorFlowRunnable`
  (`[tensorflow]`), `HuggingFaceRunnable` (`[huggingface]`), `JaxLoopRunnable` (`[jax]`) and
  `MlxLoopRunnable` (`[mlx]`).
- Framework-neutral checkpoint policies (`SaveLast`, `SaveEveryEpoch`, `SaveBest`) and their
  Lightning translation.
- `matrainer.torch` — `load_lightning_checkpoint` (Lightning `.ckpt`, Ultralytics `.pt`, plain
  state dict), `TorchModelFile` (a whole pickled model as a model slot), `resolve_device`, and
  the torchmetrics helpers.
- Random human-readable run names (`generate_run_name`).

### Command line
- `matrainer.cli` builds a project's trainer CLI (`train` / `evaluate` / `predict`,
  `--framework`) from a table of frameworks.
- The `matrainer` console script: the same three verbs over any runnable config, plus
  `matrainer sweep backends | trackers | all <sweep.yaml>` to run one config under every backend
  and tracker and report the results side by side.
