# Matrainer Mandates

Rules only. The reasons are in [`docs/architecture.md`](docs/architecture.md) (cited as §N) and
the module docstrings; usage is in the [README](README.md). Root `AGENTS.md` rules are not
repeated here.

## Current state

Experiment tracking plus the workspace's shared trainer machinery (user-authorized 2026-08-06,
§9). On PyPI as pre-releases (`0.1.0aN`, the version in `pyproject.toml`); the repo is public.

| area | modules |
|---|---|
| tracking | `tracking/`: `Tracker` + `TrackerGroup` (`base.py`); `ResilientTracker` (`resilient.py`); six backends, one file each (csv, mlflow, tensorboard, wandb, aim, clearml); `manifest.py`, `provenance.py`, `render.py`, `system.py` |
| trainer API | `TrainerRunnable` (`runnable.py`) → family bases `TorchTrainerRunnable`, `KerasTrainerRunnable` → machinery bases `LightningRunnable`, `TorchLoopRunnable`, `FastaiRunnable`, `KerasRunnable`, `TensorFlowRunnable`, `HuggingFaceRunnable`, `JaxLoopRunnable`, `MlxLoopRunnable` |
| framework-free | `metric_slots`, `metric_names`, `metric_functions`, `record_metrics`, `uri`, `run_names`, `run_folders`, `runs`, `checkpoints`, `artifacts`, `model_package`, `model_stages` |
| `matrainer.torch` | `load_lightning_checkpoint`, `TorchModelFile`, metric helpers, `resolve_device`, dump spellings |
| CLI | `cli.py` (factory), `console.py` (the `matrainer` binary), `_exports.py`, `sweep/` |

Every framework and tracker library is behind an extra, imported lazily via `_imports.require`.

**Who owns what:** recordstream owns records, collate and batch read-back, dataset
normalization, loader slots, prediction contracts and sink, the class-weight statistic, the
runnable protocol and `DatasetProcessor` (README "What lives elsewhere"). Consuming projects own
task semantics. A collate or batch reader written here belongs in recordstream.

## Tracking

- `ResilientTracker` (`tracking/resilient.py`) is a composite `Tracker` like `TrackerGroup`, not a
  layer over the abstraction (the next rule's "no wrapper layer" means no adapter of NON-trackers).
  Every wrapped call goes through `run_with_timeout`; a new call never overtakes a queued one; the
  wrapper never raises into a loop except for a missing `tracker:`; its name, run name, `save_dir`
  and `log_dir` are the wrapped tracker's (`tests/tracking/test_resilient.py`). §14.
- `raise_errors` (every tracker's constructor, default `False`): off, a failed backend call is a
  debug line and the call returns — never change that default; on, the error is raised after the
  same line. A loop over names tries every name and raises the first failure; a call made of parts
  (`log_manifest`) runs them through `Tracker._run_all`. `ResilientTracker.inner` turns it on.
  Quiet even when on: Aim's starting tags, W&B's `_add_reference`, MLflow's monitor shutdown. A new
  backend's failure handler logs, then calls `self._raise_failure(exc)`
  (`tests/tracking/test_base.py::test_every_backend_takes_raise_errors_in_its_constructor`, each
  backend's `test_a_refused_*`, `tests/tracking/test_mlflow_backend.py::test_a_resilient_tracker_replays_the_metric_mlflow_could_not_send`). §14.
- `is_server_error` reads the status the error carries (`status_code`, `response.status_code`,
  `get_http_status_code()`); a message counts only when it writes a 5xx status, never a bare 500
  (`tests/tracking/test_resilient.py::test_a_server_error_is_read_from_its_status`,
  `::test_a_refusal_naming_500_drops_that_call_only`).
- `Tracker` is the whole abstraction; no wrapper layer over it. Backends are zero-arg, build their
  handle on first `.experiment`, and import their library inside methods via `require(module,
  extra)`. `import matrainer` loads no tracker or framework (`tests/test_light_import.py`). §2.
- Backends are DISCOVERED (`discover_backends()` + PEP 562 `__getattr__`), never listed in an
  import list or `__all__`; a new backend is one new file
  (`tests/tracking/test_discovery.py::test_a_new_backend_file_needs_no_edit_to_an_existing_file`).
  The `tracker` selection (`[tool.aisland.selection.tracker]`, which this project defines) stays a sibling of
  `framework`. In-tree backends are free and
  self-hostable. §4.
- Keep all three hookup styles (functions, `TrackingCallback`, `TrackerLogger`); never reimplement
  a `pytorch_lightning` logger. `TrackingCallback` / `keras_tracking_callback` take `runnable=`;
  `TrackingCallback` stamps `failed`/`interrupted` from `on_exception`.
- Git, config-tree and log-file provenance go only through `log_run_context` / `capture_log_file`.
- `log_text`: the base writes a `.md` file; a backend with a native text channel uses it INSTEAD
  (ClearML `upload_artifact`, never `report_text`; W&B inherits the file). `step` is part of the
  filename (`tests/tracking/test_base.py`).
- Renderers build `matplotlib.figure.Figure`, never `pyplot`
  (`tests/tracking/test_render.py::test_the_figure_is_not_registered_with_pyplot`, twin in
  `test_render_vector.py`). Per-class vectors keep their own renderer pair (worst-first);
  `per_class_vectors` selects by SHAPE, never name. `tabulate` gets
  floats + `floatfmt` (`test_render_vector.py::test_the_values_keep_the_precision_the_column_advertises`).
  Keep the blank line after a table title (`test_render.py::test_a_blank_line_separates_the_title_from_the_table`).
- Checkpoint policies are declarative carriers; each framework subpackage translates them
  (`build_checkpoint_callbacks`). System metrics stay framework-free in `tracking.system`.
- Run names: `generate_run_name(prefix=run_prefix(task))`, never a bespoke timestamp or uuid;
  `run_prefix` is many-to-one and never raises (`tests/test_run_names.py`).
- Numbered run folders (`run_folders.py`, `docs/run-folders.md`): a run is a FOLDER named `run<number>`; the newest is
  the highest number, never a date (a copy to another disk dates the folder anew); `next_run` creates nothing (the
  trainer makes the folder, so a dry run uses up no number); `last_run(file=)` refuses a newest run without the
  file and never takes an older run in its place. §21. (`tests/test_run_folders.py`)
- Reading runs back (`runs.py`, `docs/runs.md`): a folder is a run when it holds `manifest.yaml` or `metrics.csv`; a
  column's final value is its LAST WRITTEN one, never the last row's (an RF-DETR file alternates validation and
  training rows: read off the last row, `rfdetr_cppe5` lost every validation metric). The model is the final
  configuration's root `_target_`; a library's own key (the input size) is named by the caller, never guessed here.
  Nothing here writes or imports a framework; `RunFolders` lists on first use and again after `reset()`.
  navigaitor's `read_run_metrics` reads the CSV through it. (`tests/test_runs.py`)
- `matrainer.artifacts` delegates to `LabelMap.save`/`.load` and is a no-op on `None`
  (`tests/test_artifacts.py`).

## The tracking servers as services (`matrainer/services/`)

User choice 2026-10-25: Aim and ClearML moved here from the service manager; MLflow followed 2026-10-28 (user choice:
its "not installed" message named a `tracker` selection only this project defines). Each is a class behind an `aisland.plugins`
entry point (`pyproject.toml`) that imports nothing of the manager — it gets a context (`ctx.data_dir`, `ctx.port`,
`ctx.options`, `ctx.run`, `ctx.read_env`/`write_env`, `ctx.choose_command`, `ctx.fail`, …) — and nothing here is
imported by `import matrainer`. (`tests/services/`, `::test_the_module_imports_nothing_of_the_service_manager`)
- None installs its backend: a missing one fails with `_messages.not_installed`, naming
  `ctx.choose_command("tracker", <name>)` — the chosen trackers plus this one, never this one alone.
- MLflow: `python -m mlflow server` with this venv's interpreter over `data_dir`'s `mlflow.db` (SQLite) and
  `artifacts/` (made before the start), ready on `/health`, default port 5005 (`tests/services/test_mlflow_service.py`).
- Aim: `start` publishes `AIM_REPO` to `.env` (run and UI must share it), passes `--yes`, finds `aim` venv-first;
  `--repo` (`options`) serves another repository and publishes that one.
- ClearML vendors nothing and is `supervised = False` (Docker runs it): upstream compose at a release TAG, checked
  against `COMPOSE_SHA256` (bump both together); the override GENERATED from upstream, second in `-f`; the fixed
  user in `state/config/apiserver.conf` (0600) before `up`, never `CLEARML__…fixed_users…` env vars; an existing
  login reused, else the workspace's name and a generated password; minting credentials never raises.

## Run manifest (§3)

- Every fact lands in the manifest; a native slot is written ALSO, never instead. The base
  `log_manifest` projects `params` via `log_hyperparams`; an override calls `super()` first.
- The manifest's folder (`provenance._manifest_folder`): the first tracker's `log_dir`; else (a remote-only
  tracker) the runnable's `output_dir`, beside its checkpoints; else `runs/<experiment>/<run>`. Never a second
  folder for a run whose trainer has one. `capture_log_file` copies the log into that folder's `logs/` — a copy,
  never a manifest artifact (the trackers already receive the log), a log already there left alone, a failed copy
  a debug line (`tests/tracking/test_provenance.py::test_a_remote_only_tracker_puts_the_manifest_in_the_runnables_output_folder`,
  `::test_a_tracker_with_a_local_folder_keeps_the_manifest_beside_it`, `::test_capture_log_file_copies_the_log_into_the_run_folder`). §3.
- `log_run_context` is the one entry and captures datasets, models and packages itself; never a
  per-consumer `record_dataset`/`record_model` call. `kind`/`name` come from the URI, so capture
  holds no source-specific code. A capture failure is a debug log, never a raise.
- `capture_log_file` finalizes every tracker LAST, after the pushes; `finalize=False` is the
  escape hatch; a backend never finalizes itself
  (`tests/tracking/test_provenance.py::test_the_run_is_ended_AFTER_the_artifacts_are_pushed`,
  `::test_capture_log_file_can_upload_without_ending_the_run`; consumer-side
  `test_the_terminal_call_is_the_one_that_ends_the_run`).
- What a run produced is read ONCE, at its end: `capture_log_file` calls `RunManifest.capture_results()` before the
  push, over the runnable `log_run_context` was given (held WEAKLY), by name — `computed_metrics` → `metrics`; each
  `trainer.checkpoint_callbacks`' `best_model_path` / `last_model_path` → `outputs` (local paths absolute); a
  `metrics_sidecar_path` file only when its stamp is the runnable's `experiment_name` / `run_name`. A trainer adds
  code only for what that cannot see: the torch loop's `record_output(model.pt, role="last")`, the Keras callback's
  `metrics` from `on_train_end`'s logs (Keras ends the run inside `fit`). `MANIFEST_VERSION` stays 1 for an added
  section (`tests/tracking/test_provenance.py::test_a_finished_run_has_its_metrics_and_outputs_in_the_manifest`,
  `::test_a_sidecar_an_earlier_run_left_is_not_this_runs_output`, `::test_a_local_checkpoint_is_recorded_by_its_absolute_path`,
  `tests/tracking/test_manifest.py::test_the_manifest_does_not_keep_the_object_that_ran_alive`,
  `tests/lightning/test_lightning_runnable.py::test_a_tracked_fit_leaves_its_metrics_and_its_checkpoint_in_the_manifest`,
  `tests/test_torch_loop.py::test_a_tracked_fit_leaves_its_metrics_weights_and_sidecar_in_the_manifest`,
  `tests/test_keras.py::test_the_last_epochs_values_are_the_manifests_metrics`). §18.
- A trainer's work between `log_run_context` and the run's end runs inside `with ending_the_run(trackers, manifest):`,
  never before a last-line `capture_log_file(..., status="success")`: a run that raises is ended as `failed`
  (`interrupted` for a Ctrl-C) with its log file, and the error raised again. Keras calls no callback when a fit
  raises, and `TensorFlowRunnable.fit` drives the callbacks by hand, so both tell the tracking callback (`end_run`)
  through `matrainer.keras.trainer.end_tracked_run`
  (`tests/tracking/test_provenance.py::test_work_that_raises_ends_the_run_as_what_happened_and_raises_again`,
  `tests/test_torch_loop.py::test_a_fit_that_raises_ends_the_trackers_run_as_failed`,
  `tests/test_keras_family.py::test_a_fit_that_raises_ends_the_trackers_run`,
  `::test_a_tensorflow_fit_that_raises_ends_the_trackers_run`).
- `primary_code()` returns `None` rather than `entries[0]`
  (`tests/tracking/test_manifest.py::test_primary_code_is_none_when_nothing_ties_the_run_to_a_repository`).
- `capture_code` returns a LIST. `environment_snapshot` keeps a `SECRET_MARKERS` name, redacts the
  value. `accelerator_state` reads `sys.modules.get("torch")`, never imports, and stays separate
  from `resolve_device`. `config_params` is the one hyperparameter derivation.
- `configured_slots` (objects) stays distinct from `config_params` (scalars) and reads `_modules`
  children, detected structurally, never via `isinstance`. Fakes must reproduce the diversion
  (`tests/tracking/test_provenance.py::test_a_child_object_a_framework_diverts_is_still_a_slot`).
- `matrainer/uri.py` is top level, stdlib-only, not re-exported
  (`tests/test_model_uri.py::test_the_module_imports_nothing_but_the_standard_library`).
  `model_refs` is a LIST of `ModelRef`s with a `role` (datasets expose two strings; keep the
  asymmetry). An empty list is an answer (`refs is not None`). Asking never builds: flow only a
  deferred marker whose class could answer (`declares_key`, never `hasattr(cls, "model")`; the
  never-built group in `tests/test_model_uri.py`). `hf_model_ref` is the one `hf://models/`
  spelling; a zoo without a web page reports no url.
- Portable roots are contracted once over the whole document (`to_dict` and `section`), never at a
  capture site; `env.roots` is skipped; boundary match, longest root wins; a word with a variable
  is double-quoted (`tests/tracking/test_provenance.py::test_expandvars_is_the_exact_inverse`).
  Keep the autouse `tests/conftest.py::no_ambient_portable_roots`.
- `command.argv` and `command.line` both stay; `line` is omitted for `UNREPRODUCIBLE_ARGV0`.
- `local_file_facts`: size always, digest up to `MAX_DIGEST_BYTES`, nothing for remote URIs or
  directories, computed before contraction.
- Side files from `RunManifest.artifacts()` travel with the manifest; `_write_artifact` is the one
  side-artifact write. Both manifest files are rewritten atomically after EVERY mutation. The
  YAML is tag-free; the resolved config is its own `config/final.yaml`. `pyyaml` stays a core dep.
- Torch dump spellings (`torch/spellings.py`): each recipe gets a dump → load → equivalence test;
  tensors decline above `TENSOR_DUMP_CAP`; metrics never use the generic slot walk
  (`tests/test_dump_spellings.py`).

## Model packages (§13)

- A package is a FOLDER: `package.yaml` + `graphs/` / `weights/` when copied + `class_names.json`
  (via `save_class_names`). The author's graph files are copied byte for byte in their own layout,
  never rewritten; the weights path is never written into a graph — `package.yaml` maps the slot
  (`tests/test_model_package.py::test_a_copied_package_holds_every_graph_file_the_weights_and_the_class_names`).
- A weights entry is a FILE or a FOLDER (a model its library reads from one folder: settings, weights and more).
  A folder is taken whole, links followed, into `weights/<its name>/`; its entry carries the SAME keys as a
  file's (`path`, `size`, `sha256`, `source`) plus `files`, and its `sha256` is the digest of its listing
  (`<sha256>  <path>` a line, path order) — the one key `stage_space_id` reads, so never leave it out. The writer
  never picks which files of a folder matter, and the loader knows nothing of folders: it fills the slot with
  `root / path` either way. A file entry is written as it always was (`tests/test_model_package.py`, the
  "weights entry that is a FOLDER" block; `::test_the_package_file_names_each_file_with_its_digest`).
- `ModelPackage` loads `{include: [graph], <slot>: <weights>, **overrides}` through `confluid.load`:
  the one document-order rule, overrides last. Never a precedence or a spelling of its own
  (`::test_overrides_are_applied_last`, `::test_an_override_naming_an_included_block_reaches_it`).
- `graphs` and `weight_files` stay two separate `copy | reference` settings (user choice
  2026-10-12: both must be possible) (`::test_graphs_and_weights_are_copied_or_referenced_independently`).
- `ModelPackage` is a sealed op holding a private `Subgraph`, NOT a `Subgraph` subclass (a tracer
  rebuilds subgraphs with `steps=`); its constructor reads nothing, it reloads when `path` or
  `overrides` change, and it pickles without the loaded graph
  (`::test_constructing_the_op_reads_nothing`, `::test_a_changed_override_takes_effect_on_the_next_record`,
  `::test_an_op_that_has_run_pickles_without_its_loaded_graph`).
- The writer replaces a package and refuses any other non-empty folder untouched; it writes into
  `<output_dir>.partial` and moves it into place last
  (`::test_a_folder_that_is_not_a_package_is_never_written_into`). `package.yaml` carries the
  generated-file header (`::test_the_package_file_carries_the_generator_header`).
- `load_package_graph(path, overrides, owner=)` is the ONE loader of a package: the op calls it, and so
  does torpaido's compiler (`owner="CompilePackage"`), so the loading rule is written once. Its
  `request` is what `confluid.load` was given (the entry graph included, the weight slots, the
  overrides), for a reader that needs the same document at another stage
  (`::test_load_package_graph_gives_the_graph_the_op_runs`, `::test_load_package_graph_names_its_caller_in_a_refusal`).
- Stages (`matrainer.model_stages`, `tests/test_model_stages.py`): a stage is a top-level step of the package's graph plus
  an entry, declared under `stages:` of the package file by `PackageModel(stages=)`; `output` is the one mandatory
  stage. The writer reads `model_input`, `model_output` and `output` off the graph's predict step
  (`standard_stages`: a step's role is its op — the one with `forward` and `loaded_model` on the lineage of the
  returned step — and its `key` / `raw` / `output` / `kind` name the entries, type and `per`), from the document's
  MARKERS: never a built graph, a loaded weight or a `role:` key in the graph. A written field wins, field by
  field (`complete_stages`); a `frame`, the input's type and a tap's stage are never guessed; no single predict
  step = nothing read, never a refusal (`::TestTheStandardStagesAreReadOffThePredictStep`).
- A stage's value is read as the item its `type` names (`_typed`): a PLAIN numpy array becomes the recordstream array
  item (`get_item_type`, an `NDArrayItem` subclass) with the stage's own fields for its attributes (`stride`); an item,
  a tensor, an unknown or non-array type are left as they are — never a conversion of a tensor, never a type guessed
  from a shape (`tests/test_model_stages.py::TestAStagesValueComesBackInTheTypeItNames`).
- `ModelStage` reads a stage by running the package's OWN graph up to the stage's step — never a second copy of a
  preprocessing or a hook of its own; an entry inside the network is the predict step's (`ModelPredict(taps=,
  raw=)`). It builds and runs ONLY the steps the stage needs (`_steps_needed`: the steps its record comes from and
  the steps a value is bound from): a `Subgraph` runs every step it holds, so never hand it the whole flow with
  `result=` the stage's step — a stage before the network then ran the model for every record and read its
  weights. The trimmed flow is built from the request of `package_request` (the loading rule, written once)
  settled, never from a rule of its own. An `AnalysisModel` builds the graph ONCE (`load_package_graph`) and hands
  it to every stage it reads; `stages()`, `space_id()` and `gradient_paths()` read the graph as written and build
  nothing (`tests/test_model_stages.py::TestAStageRunsAndLoadsOnlyWhatItNeeds`).
- A stage of several (`per:` not `record`) is read at a level by ONE setting, `ModelStage(per=)` (and
  `AnalysisModel.transform(per=)`), never a second op. The stage's own `per` gives a record per sample: recordstream's
  derived record (`derive`, `box_region`: `<record id>@<entry>.<place>`, `parent_id`, nothing else of the record), a
  set of boxes made records by `BoxesToRecords` itself — never a naming or a box cut of matrainer's own. `record`
  gives ONE sample per record by the stage's `reduce:` (`mean`; `deciding` = the highest-scoring sample, the first of
  a tie, by the value's own scores), which `PackageModel` writes and `stages()` reports — never a rule the reader
  names. A rule that is none, or on a stage of one value, is refused when the package is written; one sample of a
  stage naming no rule, another kind of several, a mean of boxes and `deciding` without scores when it is read, each
  naming what to write. `EXPANDS` follows `per`; `__call__` is typed `Any`, so its callers' indexing still types
  (`tests/test_model_stages.py::TestAStageNamesItsReduceRule`, `::TestTheManyOfAStageAreRecords`,
  `::TestOneSamplePerRecordByTheStagesRule`). §17.
- `stage_space_id` hashes the markers of the steps that decide the stage's record — `_steps_needed`, the steps a
  value is bound from included — the weights by digest and never by path, without `SPACE_NEUTRAL_SETTINGS`; a step
  after the stage never changes it. Two different datas under one id is the one thing it must never give
  (`::test_a_step_a_value_is_bound_from_is_part_of_the_space_id`).
- **Two models' stages are compared only when `comparable` says so** (user choice 2026-11-30: subjects — model A
  against B by what each answers): equal space ids, or both an answer of one type of `ANSWER_TYPES` (`Label`,
  `Probabilities`), one per record, over the same class names (the stage's own `classes`, else its package's) — the
  space id itself is never relaxed, so two models' latents stay two spaces. `CompareStages` reads both through
  `ModelStage` (each package's own graph), refuses before the first record with `comparable`'s words, and writes
  `agree` and, for probabilities, `distance` (half the summed differences). Nothing is built to answer
  `comparable`. (`tests/test_compare_stages.py`)
- `AnalysisModel.forward` / `internal_model` reach the network through the step's OWN op (`forward(batch, gradients=)`,
  `loaded_model()`, duck-typed: recordstream's `ModelPredict`) — never a second load of the weights or a hook of
  their own, and no torch import here. `forward` runs one step only (`from_` = the entry it reads, `to` = its raw
  output or a tap) and refuses a result without a gradient graph when gradients were asked
  (`tests/test_model_stages.py::TestTheNetworkStepAlone`). `internal_model()` with no stage is the model of the ONE
  network step on the way to the output — never "the step that writes `output`", which a postprocessing step
  after the network may be; none or several is a refusal naming them
  (`::test_without_a_stage_the_internal_model_is_the_network_steps`).
- `PoolBoxes` writes ONE `[N, C]` array on the picture's record and never makes records itself: a record per box
  is the next step's, recordstream's `BoxesToRecords` (`rows: {box_latent: latent}`), which names each box
  `<record id>@<entry>.<place>` (`tests/test_model_stages.py::TestPoolBoxesGivesEachBoxAVector::test_each_box_can_be_made_a_record_of_its_own`).
- `PoolBoxes` pools a `[C, H, W]` feature map over boxes taken into the network's frame by the record's `frames`
  (recordstream); with no mapping it accepts only boxes whose canvas fits the map and refuses otherwise, never
  assuming a stretch. numpy only.
- A compiled form of a package (torpaido's `compiled.yaml` + artifact) lives in `<package>/compiled/<name>/`
  by default; `PackageModel` replacing the package deletes them, as intended — they were of the old weights
  (§13 amendment). matrainer never reads or writes that folder.

## Backend behaviour (measured; the docstrings say why)

- Lineage projections are rule 2 (also, never instead). Test fakes ENFORCE the real library's name
  and scheme rules.
- MLflow: keep the `_logged_models` memo; names are sanitised labels; read lineage back with
  `client.get_run(id).inputs.model_inputs`, not `search_runs`
  (`tests/tracking/test_mlflow_backend.py::test_a_second_log_manifest_does_not_duplicate_the_models`).
- MLflow: every param, metric and tag KEY goes through `mlflow_safe_name` — one validator holds all
  three to a character set, to being readable as a path, and to 250 characters. A walked config path
  satisfied none of them while confluid's walk bracketed a container step, so one refused name cost the
  run its whole `params` section; since confluid §34 (2026-10-28) that walk writes `kwargs.source`, so
  the common case needs no mapping. Keep the rule anyway — it is what MLflow accepts, not what one
  producer emits (a framework metric `metrics/mAP50-95(B)`, a user's tag key, an older confluid). `[key]`→`.key`, anything else outside `[A-Za-z0-9_\-. :/]`→`_`, slashes
  dropped only when the name is not canonical as a path, over-length truncated to its TAIL behind an
  8-char digest; an accepted name is returned unchanged. It is PUBLIC so a backend elsewhere speaking
  MLflow's dialect applies the rule rather than copying it. The rule lives in the MLflow backend
  ALONE — Aim, W&B, ClearML, TensorBoard and CSV keep names as written (user choice 2026-10-28). Keep
  the fake client enforcing MLflow's real key rules; the three rules are pinned to the installed
  library by `::test_the_name_rules_match_the_installed_mlflow`. §15.
- W&B: `_add_reference` keeps its own `try`; `expandvars` the URI first; only
  `REFERENCEABLE_SCHEMES` become references
  (`tests/tracking/test_wandb_backend.py::test_an_unresolvable_reference_still_reaches_the_lineage_graph`).
- ClearML: `auto_connect_frameworks=False`
  (`tests/tracking/test_clearml_backend.py::test_frameworks_are_never_auto_connected`). Only
  `ADDRESSABLE_SCHEMES` reach `import_model`; offline skips it once; the memo is written before
  `connect`; the models section stays. Tests restore `CLEARML_OFFLINE_MODE` via `monkeypatch`.
  `clearml.Dataset` lineage is deliberately not built (decided 2026-08-03, do not reopen) unless
  ClearML addresses `hf://` or datasets move to `s3://`. §3.
- Aim: `log_hyperparams` merges by hand; `set_tags` resolves the run first
  (`tests/tracking/test_aim_backend.py::test_set_tags_before_the_run_exists_does_not_double_add`);
  `log_dir` is `None`; `capture_terminal_logs=False`. Run values are the lineage ceiling (no fake
  registry). An empty `iter_runs()` right after a run is expected.

## Trainer machinery (§9)

- Four layers: neutral `TrainerRunnable` (no model/loss/metric slot) → family base naming the
  framework types → machinery base → the consumer's concrete class. Nothing user-facing is `Any`.
- No abstract trainer OBJECT; machinery bases share module functions only (`flow_trackers`,
  `write_collection_sidecar`, `report_matrices`/`report_vectors`).
- A concrete class keeps its FULL flat `__init__` (no `**kwargs`) and stores task state before
  `super().__init__(...)`.
- `model` is `Optional[Mandatory[Partial[T]]] = None`; `_require_model()` raises at the top of
  every `run()`, after that base's own precondition
  (`tests/test_runnable.py::test_an_empty_model_slot_raises_a_clear_error_at_run`,
  `::test_a_runnable_without_a_model_slot_is_untouched_by_the_guard`).
- A machinery hook never shares a name with a machinery method that consumers shadow-scan.
- The no-op metric builders (fastai, huggingface, keras family, jax, mlx) stay no-ops; a
  torchmetrics-scoring consumer restores the family builders. Every base's `evaluate()` scores
  VAL; the huggingface, jax and mlx bases also record eval runs.
- `KerasRunnable` fits with `shuffle=False`
  (`tests/test_keras_family.py::test_the_fit_never_lets_keras_shuffle_batch_order`); a
  tracker-touching write goes in `_before_fit`. `TensorFlowRunnable` clones per-split metric
  objects, traces steps over locals (never `self`), builds the optimizer outside the graph.
  `HuggingFaceRunnable`: `report_to="none"` + `log_history` replay, a config-pinned
  `TrainingArguments` key beats the floor, no `train_metrics` param, `metric_key_prefix="test"`,
  no module-level transformers import. Its `Trainer` is handed the task's processor through the hook
  `_processing_class()` (`None` = the task has none, and then no such argument is passed), so every folder the
  `Trainer` saves holds the processor's settings and can predict; the floor stays `save_strategy: "no"` — a
  training keeps its model by pinning the `Trainer`'s own saving on `training_arguments`, never by a save of
  the base's own (`tests/test_huggingface_family.py::test_a_tasks_processor_is_handed_to_the_trainer`,
  `::test_a_task_without_a_processor_builds_its_trainer_without_one`). Jax jits each step once; mlx `mx.eval`s parameters,
  optimizer state and loss every step. `FastaiRunnable` keeps `from fastai.callback import
  schedule`.
- A base change ships with every consumer updated in the same workspace change.

## Metrics

- `metric_slots`: top level, stdlib-only, not re-exported; no consumer re-derives the merge
  (`tests/test_metric_slots.py::test_the_module_imports_nothing_but_the_standard_library`).
- `metric_names` (§6): idempotent parse; no alias inversion; `epoch`/`step` pass through; an
  unknown framework raises; rename the tracker's copy, never the engine's `logs`; never inside
  `Tracker.log_metrics`. It IS re-exported. A hand-written loop calls
  `as_metric_names(self.metric_names)` (`tests/test_metric_names.py`).
- `metric_functions` (§7): top level, numpy only, not re-exported. Out-of-range targets raise;
  single-label only; `np.bincount`; an absent class's IoU is `nan`; `ignore_index` drops before
  the range check. Tests pin agreement with sklearn/torchmetrics and batch-size independence
  (`tests/test_metric_functions.py`).
- `build_metric_collection` sizes only templates that DECLARE the dimension (`inspect.signature`,
  never `confluid.accepts_key`) and have not pinned it (`tests/test_metrics.py::TestSizingKwargs`).
- `record_metrics` (§16): a project's own metric is a `RecordMetric` — recordstream's `Algorithm` (inputs
  `predictions` and `target`, each output one plain number) plus `fold(rows)`. Never a second op base, and never a
  hand-written declaration of what it reads: `metric_needs` reads the two item types off the inputs. A value is the
  FOLD of rows, never a mean of per-record values. Top level, no ML framework, not re-exported
  (`tests/test_record_metrics.py::TestTheKnownAnswer`, `::TestWhatAMetricReads`,
  `::test_the_module_loads_no_ml_framework`).
- Rows are kept by recordstream's `Derive`, nested — the inner keeps `predictions` under the model, the outer the
  metric's outputs under model and metric settings — never a store or a cache key of matrainer's own; each output is
  a table of its own, and `kept_rows` reads a row back by the metric's output names
  (`tests/test_record_metrics.py::TestTheRowsAreKeptByRecordId`).
- Whoever chooses metrics for a model and a dataset asks `offered_metrics(output=, target=)`; a refusal is `why_not`'s
  words (`tests/test_record_metrics.py::TestFindingMetrics`).
- An app that shows a metric's value over the records its filter keeps calls `folded(ops, records)` with the ops of the
  graph it ran and the per-record numbers it already keeps — never a fold or a `keys` lookup of its own. A record
  without the numbers is left out and counted out (`records`); a value that is not finite is `None`, so the answer is
  JSON (`tests/test_record_metrics.py::TestTheValueOverAnAppsKeptRecords`).
- A kept row is found by its producer and the record's id, so it does not follow an edited annotation (measured
  2026-11-28: three kept rows folded to 0.6 where the edited annotations gave 0.8). An app whose annotations can
  change asks `kept_truth_metrics(ops)` of the graph it is about to run — the metrics reading a `target` from inside
  an op that keeps (an `ops` list and a `store`, by shape) — and refuses with its `why`; the words are written
  here, once. Never a refusal inside `RecordMetric` or a setting on `Derive`: a run over annotations that do not
  change keeps its rows as before (user choice 2026-11-28)
  (`tests/test_record_metrics.py::TestATruthReadingMetricInsideAKeepingOp`).
- A row per box is a row of a box's record (§20): recordstream's `BoxesToRecords` makes the records, a `Derive` keeps
  the rows by box id (read back under the name the records carry, `made_from`), and `fold` / `kept_rows` / `folded`
  read them as any rows — never a box loop, an id spelling or a box record of matrainer's own; which box a record is,
  is asked of recordstream's `box_of`. The op refuses a box's record in words unless the metric declares `per_box`
  (the input whose boxes its row adds up over) and reads that input from the entry the box's set was under; blank
  refuses, so a metric that matches boxes with each other is never folded per box unseen (measured 2026-11-30: 0.5
  per picture, 1.0 per box). The refusal is the op's (`__call__`), not `run()`'s
  (`tests/test_record_metrics.py::TestARowPerBox`, `::TestAMetricIsReadPerBoxOnlyWhereItAddsUp`).
- `TorchRecordMetric` is a torchmetrics `Metric` written out in the slot's YAML: `build_metric_collection` and
  `MetricsSpec` do not know record metrics. Its rows are a plain list, not torchmetrics states, so it overrides
  `forward` (torchmetrics' own would drop the kept rows) and refuses an evaluation on several processes; a metric
  beside it gives what it gives alone (`tests/test_torch_record_metric.py`).
- Every other trainer takes a record metric through ONE adapter in its framework's package, written out in the slot
  (§19): `KerasRecordMetric` (also the TensorFlow loop's), `JaxRecordMetric`, `MlxRecordMetric`, `FastaiRecordMetric`,
  `HuggingFaceRecordMetric`. The per-record split is `record_metrics.batch_rows` / `as_record_metric`, never a copy
  in an adapter; fastai and Hugging Face go through `TorchRecordMetric`. The jax/mlx default state hooks and the
  Hugging Face default `_metrics_hook` score the adapters of a split's slots and nothing else. Keras: rows through
  `tf.py_function` inside a trace, a traced `result()` and the jax engine refused in words, `from_config` refused so
  `model.save` works. fastai's column is the class name (`class2attr`), one number. Each adapter's value is the fold
  over a pass's rows, never a mean of batches, and each refuses several processes (`tests/test_record_metrics.py::TestTheKnownAnswerAsArrays`,
  `tests/test_keras_record_metric.py`, `tests/test_jax_record_metric.py`, `tests/test_mlx_record_metric.py`,
  `tests/test_fastai_record_metric.py`, `tests/test_huggingface_record_metric.py`).

## `matrainer.torch`, `matrainer.lightning`, `matrainer.keras`

- `matrainer.torch` never imports `pytorch_lightning` *(unpinned here)* and is no grab bag: data
  helpers go to recordstream, a framework's training convention to the consuming runnable.
  `matrainer.lightning` keeps re-exporting the four metric helpers. §5.
- `load_lightning_checkpoint` learns no library's own format, and a zero-match load stays an INFO
  line, never an error (user ruling 2026-09-27, do not re-litigate). §12. *(unpinned)*
- `TorchModelFile`: `role="model"`, `framework="torch"`, no task; refuses a dict-holding file
  naming the `checkpoint_path` fix; own entry point (`tests/test_model_file.py`).
- `mps_low_watermark` is a BODY slot of `TorchTrainerRunnable` (never a constructor parameter: every concrete
  trainer gets it without its flat `__init__` listing it) and is applied by `_before_run()`, which every torch
  `run()` calls FIRST, before `initialize` builds the model — torch reads the variable at the GPU's first use.
  `apply_mps_low_watermark` only sets `PYTORCH_MPS_LOW_WATERMARK_RATIO`; a shell value wins; never use
  `set_per_process_memory_fraction` (a hard limit: measured OOM). Pins: `tests/test_device.py`, the
  `test_the_run_hands_mps_low_watermark_to_torch_before_the_task_starts` in each base's suite.
- `resolve_device` takes an explicit choice at its word
  (`tests/test_device.py::test_an_explicit_choice_is_taken_at_its_word`).
- `TrackerLogger.save_dir` returns `self.tracker.save_dir`, which places Lightning checkpoints
  under `runs/` (root "Run Output Lands In A Gitignored `runs/`"). Never drop it; never add an
  independent checkpoint root
  (`tests/lightning/test_trackers.py::test_checkpoints_land_under_the_trackers_save_dir_not_the_launch_directory`). §11.
- An extra names the API it imports: `[keras]` is keras, not tensorflow. Import keras only via
  `require("keras", "keras", feature=…, via="recordstream.keras")`; never a bare `import keras`
  (`tests/test_keras.py::test_the_callback_builds_with_no_KERAS_BACKEND_chosen`,
  `::test_a_missing_keras_still_names_keras_not_the_shim`).

## CLI and sweep

- `matrainer.cli` is the factory (§10). A project's `cli.py` is its FRAMEWORKS table plus two
  calls; the factory never learns a task (`verb_docs=`). Pre-step order `requested_framework` →
  `pin_keras_backend` → `register_frameworks` → `normalize_framework_flag` → `app.run()`
  (`tests/test_cli.py::test_the_pre_step_order_is_the_established_one`). `--framework` is
  rewritten to `--scope framework=…`, never appended. A runnable with no `task` runs for `train`
  only; other verbs raise (`::test_a_taskless_runnable_trains_as_is_and_refuses_the_other_verbs`).
  Each verb's `config_keys=` (`_verb_task_keys`, user choice 2026-10-30) adds `runnable.task: <task>` to the loaded
  configuration only when `confluid.accepts_key(<runnable's target>, "task")`, so `--dump-config` shows the verb's task
  and a taskless runnable gets no undeclared-attribute warning; `default_dispatch` keeps forcing it on the built object
  (`tests/test_cli_verb_task.py`).
  Package roots use `lazy_exports`; an empty extra marks a core name (`tests/test_exports.py`).
- ONE binary, the `matrainer` console script (user-authorized 2026-08-07, do not re-litigate):
  `train|evaluate|predict <config.yaml>` plus `sweep`, built from `make_trainer_app(frameworks=None)`.
  It uses `materialize_runnable`, never a bare `flow()`, and strips `--registrations` before
  liquifai. No task verbs, FRAMEWORKS table, registrations knowledge, `download`/`convert`/
  `process` verbs or `matrainer.commands` plugin group (`tests/test_console.py`).
- Sweep (§8): driver, naming and read-back live here (`matrainer sweep` and
  `python -m matrainer.sweep` are one `main`); the matrix, engine quirks and metric
  alignment stay in the project's `examples/sweep/`. One subprocess per cell, row `env` scoped to
  it, failures isolated, report before the non-zero exit. Numbering counts from the tracker.
  `QUERYABLE` is what `collect` reads. `save_dir` moves written logs too. Folded columns are
  hidden, never dropped (`--all`); `render` takes a `note` for a tracker it cannot read.
  (`tests/test_sweep.py`, `tests/test_sweep_runner.py`)

## Packaging, release, tests

- "Light core" means framework-free, not small: never describe it as a short package list. A heavy
  library goes behind an extra plus a lazy `require(...)`.
- Releases use the hand-written `release.yml` (scaffold owns only `ci.yml`/`Jenkinsfile*`), with
  recordstream's discipline: an extra may name only a PyPI package (the release resolves every
  extra); each release raises every workspace floor, core and extras, to the newest release and
  runs the suite there, and a dependent's next release raises its `matrainer>=` the same way (user choice 2026-11-26,
  replacing 2026-10-14's first-pre-release rule; aisland `tests/test_workspace_dependency_specs.py` checks each is
  satisfiable); floors state what the
  suite runs against; README links are absolute
  (`tests/test_docs_links.py`); the newest CHANGELOG entry is the version (`tests/test_packaging.py`).
- **The README is the quickstart; a feature lives in `docs/<topic>.md` (2026-10-28).** It holds install, a
  first run with its real output, configuring a tracker, the common-tasks table, the docs index, the
  environment variables, what lives elsewhere and the dependencies — about 200 lines. A feature section
  never grows back into it: add the page, add its index row and its common-tasks row in the same change.
  Links from the README into the repo are ABSOLUTE (it is the PyPI landing page), links between
  `docs/*.md` pages are relative — both pinned by `tests/test_docs_links.py`, which also fails a docs page
  missing from the index. Each page names its runnable twin under its intro — nine of ten do, and
  `trainer-api` names TWO (the same task mixin composed onto the loop base and the Lightning one,
  user choice 2026-10-28). `backends` has none BY DESIGN — it compares what each backend costs to
  run, which needs a server per backend — and its intro says so, naming the suites that pin its
  checkable claims instead (user choice 2026-10-28: the wording, without a test over the table). A twin that would need a framework, a server or a long run uses the project's own
  seam instead — the sweep twin replaces the per-cell command with a stub via the spec's
  `command:` key, so it drives the real matrix in under a second (`TASKS.md`).
- CI runs `mypy .` here with only its extras and stricter flags: list every extra-gated import CI
  lacks in `[[tool.mypy.overrides]] ignore_missing_imports`, and reproduce CI in a throwaway
  Python 3.12 venv before pushing.
- Keep `addopts = "--cov-branch"`; never delete `branch = true` to fix a combine error
  (`tests/test_coverage_config.py`).
