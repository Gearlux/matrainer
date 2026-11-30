# Model packages

A trained model as a folder another tool can run: its graph, its weights and its class names.

Runnable twin: [`examples/model_package.py`](../examples/model_package.py) — a package written both ways, read back, and its weights in the slot.

## Model packages (`matrainer.model_package`, no extra needed)

A checkpoint alone does not say how to run it: the model answers correctly only on inputs made the
way its training inputs were made, and its raw outputs need the steps that turn them back into the
caller's terms. A **model package** is one folder holding that whole inference graph — a
recordstream flow graph: preprocessing, the predictor, postprocessing — beside the weights it loads
and the class names, so any pipeline runs the model as ONE step.

Write a package with the `PackageModel` runnable (`recordstream run package.yaml`):

```yaml
runnable: !class:matrainer.model_package.PackageModel
  graph: config/model.yaml                 # a flow graph: `flow:` + `outputs:`, includes allowed
  weights:                                 # predictor slot (a dotted key into the graph) -> its file or folder
    flow.detect.op.model.checkpoint_path: ./runs/a/checkpoint_best_total.pth
  graphs: copy                             # copy | reference
  weight_files: copy                       # copy | reference
  class_names: [bird, cat, dog]            # optional, id order
  description: the detector of run a
  output_dir: ./runs/a/package
```

```
runs/a/package/
  package.yaml        # the entry graph, every graph and weights file with its sha256, the class
                      # names, the installed versions of the distributions the graph's classes come from
  graphs/...          # graphs: copy — the graph and every file it includes, in their own layout
  weights/...         # weight_files: copy — each weights file, a weights folder whole
  class_names.json    # recordstream's LabelMap format (as save_class_names writes it)
```

| setting | `copy` | `reference` |
|---|---|---|
| `graphs` | the package holds the graph files: an edit of the source later changes nothing | the package records their paths relative to itself and follows every edit |
| `weight_files` | the package holds the weights | the package records the weights file's (or folder's) path |

Running the writer again replaces the package; a folder holding anything else is refused untouched
(`PackageModel: runs/a holds files and is not a package (it has no package.yaml)`).

**Weights that are a folder.** Some libraries keep a model as several files read from one folder: its
settings, its weights, the settings of what prepares its input. Name the folder as the slot's weights and the
package holds it whole — every file under it, a link copied as the file it points to — and fills the slot
with the folder's path:

```yaml
  weights:
    flow.detect.op.model.model_name: ./runs/hub/model     # config.json, model.safetensors, preprocessor_config.json
```

```yaml
# package.yaml
weights:
  flow.detect.op.model.model_name:
    path: weights/model
    size: 80910521                 # its files together
    sha256: 00efcefb09f2…          # of its listing: one `<sha256>  <path>` line a file, in path order
    files:
    - {path: config.json, size: 5437, sha256: ed051ec77cb4…}
    - {path: model.safetensors, size: 80904640, sha256: d18309d0d7ea…}
    - {path: preprocessor_config.json, size: 444, sha256: cd38cd59999e…}
```

Two folders holding the same files under the same names give one `sha256`, wherever they are; one byte or one
name apart, another. The folder is taken as it is: one that also holds a training's state (an optimizer's)
brings that along, so name the folder that holds the model alone. A folder holding no file is refused.

Run a package with the `ModelPackage` op — one step in any flow graph or stream:

```yaml
flow:
  model:
    op: !class:matrainer.model_package.ModelPackage
      path: $PROJECT_ROOT/runs/a/package
      overrides:                           # dotted keys into the package's graph, applied LAST
        flow.detect.op.device: mps
        flow.detect.op.model.score_threshold: 0.3
  score:
    op: ...
    from: model
```

The op reads the package on first use (its constructor reads nothing), fills each weights slot with
the file's (or the folder's) absolute path, and applies `overrides` after both — confluid's one rule, the last spec
wins — so any setting of the package's graph is reachable without editing the package. It is one
sealed step: a step-through tracer sees `model`, not the package's inner steps. A worker process
gets the op without its loaded graph and reads the package itself. `read_package(path)` returns
`package.yaml` as plain data. Rationale: [`docs/architecture.md`](architecture.md) record 13.

## Stages: reading a model at a named point (`matrainer.model_stages`)

An analysis rarely wants the prediction alone. It wants the picture the network was given, a feature vector
inside it, or what the network answered before that was turned into the caller's terms — and it must be exactly
what the model saw, not a second copy of the preprocessing. A package's graph already holds all of it as named
steps and record entries, so a **stage** only names one: the step, the entry there, and what the entry is.

The stages are written into the package file when the package is written, and three of them are read off the
graph. A step's role is its op: the step whose op runs the model (recordstream's `ModelPredict`) is the network
step, and its own settings name the entries.

```yaml
flow:
  prepare:
    op: !class:recordstream.ops.structure.CopyField {src: image, dst: model_input}
  network:
    op: !class:recordstream.ops.predict.ModelPredict
      model: !class:mypackage.Classifier {checkpoint_path: ""}
      key: model_input           # model_input: this entry, at the step this one reads
      raw: logits                # model_output: this entry, at this step
      output: predictions        # output: this entry, at the step the graph returns
      taps: {latent: backbone.global_pool}
    from: prepare
outputs: network
```

Written as a package by a config that names no stages, this graph gives:

```yaml
stages:
  model_input:  {step: prepare, entry: model_input, per: record}
  model_output: {step: network, entry: logits, per: record}
  output:       {step: network, entry: predictions, type: Label, per: record}
```

Under `stages:` a config writes only what the graph cannot say — a stage's frame, a type, a stage inside the
network:

```yaml
runnable: !class:matrainer.model_package.PackageModel
  graph: config/model.yaml
  weights: {flow.network.op.model.checkpoint_path: runs/a/best.ckpt}
  output_dir: ./runs/a/package
  stages:
    model_input:  {type: Image, frame: model}
    latent:       {step: network, entry: latent, type: Embedding}
    model_output: {type: Logits}
    output:       {frame: record}
```

What is written wins, field by field: `model_input` above keeps the step and the entry the graph gives and gains
its type and frame, and a stage written with a `step` and an `entry` of its own is taken as written.

| Stage | What it is | Read off the graph |
| --- | --- | --- |
| `model_input` | what the network is given, after every preprocessing step | the predict step's `key`, at the step it reads |
| `latent` | one feature vector per record, from inside the network | no: write it |
| `feature_map` | a spatial map from inside the network (say its `stride`) | no: write it |
| `model_output` | what the network answers, before postprocessing | the predict step's `raw`, when it has one |
| `output` | the prediction — the one stage every staged package declares | the predict step's `output`, at the step the graph returns |

The predict step's `kind` gives `type` and `per` where it fixes them:

| `kind` | `output` | `model_output` |
| --- | --- | --- |
| `classification` | `type: Label` | |
| `detection` | `type: Boxes`, `per: detection` | `type: Boxes`, `per: detection` |
| `segmentation` | `type: Mask`, the entry `<output>_mask` | |
| `restoration` | `type: Image` | |
| `embedding` | `type: Embedding` (an encoder's one vector per record) | |

A package may declare stages of its own beside these. Each stage names a top-level step of the graph and an
entry; `type`, `frame` (`record` or `model`) and `per` (what one record gives there: `record`, or what there are
several of) are for the reader, `reduce` names how a stage of several gives one sample (see "A stage of several"
below), and anything else written (a `stride`) is kept. A stage naming a step the graph
does not have, and stages without an `output`, are refused when the package is written. The package file lists
the stages in the order a record meets them.

A stage's `type` is also what is read there. An array a step wrote plainly comes back from `ModelStage` and
`AnalysisModel.transform` as the recordstream item its stage names — an `Embedding`, a `FeatureMap` carrying the
stage's `stride`, `Logits`, `Probabilities`, an `Image`, a `Mask`. A value that already is an item, a tensor, and a
type that is no array item (`Label`, `Boxes`) come back as they are.

Nothing is read off a graph whose returned step has no predict step before it, has several, or holds it inside a
subgraph: write each stage whole, `step` and `entry` included. The same goes for one stage whose entry the graph
names through a reference (`key: !ref:…`). A graph with no predict step and a config with no `stages:` give a
package without stages.

The entries inside the network come from the predict step. recordstream's `ModelPredict` takes `taps` — record
entry to the dotted path of a module inside the model, whose output is written under that entry — and `raw`, the
entry the raw output is written under, as the graph above does.

Reading a stage is running the package's own graph up to that step — the steps inference runs, and no others.
Only the steps the stage needs are built and run: the steps its record comes from, and the steps a value is
bound from. A stage before the network therefore reads no weights and runs no model, and no stage runs a step
that comes after it.

```yaml
- !class:matrainer.model_stages.ModelStage
  path: $PROJECT_ROOT/runs/a/package
  to: latent
  output: embedding          # also written under this entry
```

```python
from matrainer.model_stages import AnalysisModel

model = AnalysisModel("runs/a/package")
model.stages()["latent"].type                # 'Embedding'
vectors = model.transform(records, to="latent")
model.space_id("latent")                     # 'b41f0c…'
```

An `AnalysisModel` builds the package's graph once, at the first stage it reads, and every stage it reads
afterwards shares it: the weights are read once. Asking what the package holds — `stages()`, `space_id()`,
`gradient_paths()` — builds nothing.

### A stage of several: a record per sample, or one sample by the stage's rule

A stage says what one record gives there (`per`): one value (`record`), or several — a detector's detections, a
windowing model's windows. A stage of several may also name the rule that makes ONE sample of them (`reduce`). The
rule is written in the package, so every analysis that needs one sample per record reads the same one:

```yaml
stages:
  model_output: {frame: record, reduce: mean}        # per: detection is read off the predict step
  output:       {frame: record, reduce: deciding}
```

`AnalysisModel(path).stages()["output"].reduce` is then `'deciding'`. `ModelStage(per=)` says at which level a
stage is read:

| `per` | What the op gives |
| --- | --- |
| blank (default) | the record as the stage's step wrote it: the several in one entry |
| the stage's own (`detection`, `window`) | one record per sample, each derived from the record it was read from |
| `record` | one sample per record, by the stage's `reduce` rule |

**A record per sample.** It is recordstream's derived record: the sample under the stage's entry (and under
`output`, when set), the id `<record id>@<entry>.<place>` (recordstream's `derive` and `box_region`) and the record's
id as `parent_id`. Nothing else of the record comes along. A set of boxes is made records by recordstream's
`BoxesToRecords` itself, so a detection read this way is the record `BoxesToRecords` makes of that box. Any other
value gives its rows: an array's or a list's rows, and for a mapping of arrays (a model's own answer) a mapping of
each array's row. The op then makes several records of one: the steps after it run once per sample, a pipeline
holding it can only be iterated, and the records must carry their id (read the dataset through `IdentifiedSource`).
A record that gives no sample gives no record.

```yaml
- !class:matrainer.model_stages.ModelStage {path: runs/a/package, to: output, per: detection}
```

**One sample per record.** The stage names the rule; the reader only asks for `per: record`:

- `mean` — the mean of the samples: of an array's rows, or of each array of a mapping.
- `deciding` — the sample the model's answer was decided on: the one that scores highest, the first of a tie (a
  detector's best detection, a voting classifier's winning window). The scores are the value's own: a `Boxes`'
  `scores`, or the `scores` of a mapping of arrays.

The record keeps its id and its other entries; the stage's entry holds the one sample. A record that gives no
sample is dropped. `AnalysisModel.transform(records, to=, per=)` takes the same `per`: `record` gives the one sample,
the stage's own `per` the list of a record's samples.

Measured on 2026-11-30 on a COCO-trained torchvision Faster R-CNN (`fasterrcnn_resnet50_fpn_v2`) written as a
package, its score cut at 0.5, on one street picture (810 wide, 1080 high) of a bus and four people:

```python
stage = ModelStage(path="runs/a/package", to="output", per="detection")
made = stage(record)                  # record["record_id"] == '$DATA_ROOT#pictures/bus.jpg'
len(made)                             # 6 — the output held 6 boxes: 4 people, the bus, a tie
made[1]["record_id"]                  # '$DATA_ROOT#pictures/bus.jpg@predictions.1'
made[1]["parent_id"]                  # '$DATA_ROOT#pictures/bus.jpg'
sorted(made[1])                       # ['parent_id', 'predictions', 'record_id']
made[1]["predictions"].scores         # [0.9991518259048462] — the bus

model = AnalysisModel("runs/a/package")
best = model.transform(record, to="output", per="record")    # reduce: deciding
best.boxes                            # [[53.44, 401.78, 235.58, 907.62]] (rounded here) — a person
best.scores                           # [0.9991590976715088], the highest of the 6
model.transform(record, to="model_output", per="record")     # reduce: mean, over the 29 rows of the raw answer
# {'boxes': array([287.6308, 455.1736, 370.4536, 603.0124]), 'scores': 0.30867872, 'labels': 19.862068965517242}
```

- The 6 records were equal to the ones `BoxesToRecords(boxes: predictions)` made of the same output.
- The detector's own answer (`model_output`, before the cut) gave 29 records, `…@raw.0` to `…@raw.28`.
- `deciding` on `model_output` gave the same person at 0.999 as on `output`.
- The `mean` of a detector's answer is a box no detection has, a score of 0.309 and a "label" of 19.862: numbers
  without a meaning. `mean` is for samples that are vectors, such as an embedding per window.

Only the detector was measured on a real model. No package gives windows or queries yet; the tests read them from a
small stand-in model (`tests/test_model_stages.py`).

What is refused, and what the refusal says to write instead:

| What | When | What to write instead |
| --- | --- | --- |
| a `reduce` that is no rule (`reduce: median`) | the package is written | `reduce: mean` or `reduce: deciding` |
| a `reduce` on a stage of one value (`per: record`) | the package is written | no `reduce`, or what the stage gives several of |
| `per: record` on a stage of several that names no rule | the stage is read | a `reduce` for the stage, or `per: <its per>` |
| another kind of several (`per: window` on a stage per detection) | the stage is read | the stage's own `per`, `per: record`, or no `per` |
| `reduce: mean` on a set of boxes | the stage is read | `reduce: deciding` |
| `reduce: deciding` on a value without scores | the stage is read | `reduce: mean` |
| `per: window` on a value with no rows (a `Label`) | the stage is read | `per: record` for the stage |

For example, `stages: {output: {reduce: median}}` is refused with:

```text
PackageModel: stage 'output' declares `reduce: median`, which is no rule — write `reduce: mean` (the mean of the
stage's samples) or `reduce: deciding` (the sample that scores highest)
```

### The network step alone, with gradients

`transform` gives a stage as arrays, for looking at. An attribution (a saliency map, Integrated Gradients) needs
the network itself: a forward whose result can be differentiated with respect to its input.

```python
model.gradient_paths()                        # [('model_input', 'latent'), ('model_input', 'model_output')]
x = torch.stack([model.transform(r, to="model_input") for r in records]).requires_grad_()
logits = model.forward(x)                     # from_="model_input", to="model_output"; the model's own tensors
logits[:, 1].sum().backward()                 # x.grad: what moved class 1
model.forward(x, to="latent")                 # a tapped module's output, graph kept
model.internal_model()                        # the network step's model as inference runs it (a torch nn.Module)
```

- `forward` runs ONE step: `from_` must be the entry that step reads, and `to` its model's raw output or one of
  its taps. The prediction (`output`) is made from the raw output by a conversion that keeps no gradients, and is
  refused; so is a path with a preprocessing step in it. A refusal lists the paths the package has.
- The batch is what the model itself takes — the stage's values stacked, or a list of pictures for a detector.
- `gradient_paths()` is read off the graph as written (each step's `key`, `raw` and `taps`): it builds nothing
  and reads no weights. A network that gives its output without a
  gradient graph (a compiled one) is refused when `forward` runs it; `gradients=False` runs it as a prediction does.
- `internal_model()` is the model of the network step — the object `forward` and `transform` run, never a copy:
  built, its weights loaded, in eval mode, on the step's device. Hand it to an attribution library that asks for
  the module. It is the network step's wherever the output is written (a step after the network may hold it); a
  package with several network steps names a stage the wanted step writes, `internal_model("latent")`.

### Which data may be compared: the space id

`stage_space_id(path, stage, overrides)` names the *space* a stage's data is in. Two packages give the same id
exactly when the steps that decide the stage's record — the steps it comes from and the steps a value is bound
from — their settings and the content of the weights they load are the same. It is read off the graph as
written, so asking for it builds nothing and reads no weights. So:

- a step AFTER the stage does not change it — two packages that differ only in their postprocessing share the
  space of their `model_input` and `latent`. So a setting that only shapes the prediction belongs in a step after
  the network: a detector's score cut as recordstream's `CutScores` step, not as a setting of the model, which
  would be part of the id of everything the network step writes;
- another weights file changes the id of every stage at or after the step that loads it, and of none before;
- where the package folder is does not matter;
- a setting that only says where or how fast a step runs (`device`, `batch_size`, `workers`) is left out.

Compare, or keep under one name, only data whose ids are equal.

### Two models compared record by record: `comparable`, `CompareStages`

Two models' latent vectors are two spaces, so they are never compared with each other. Their ANSWERS can be: a `Label`
or `Probabilities` over the same class names means the same thing whichever model gave it. `comparable(a, b, to)`
says whether stage `to` of package `a` and of package `b` may be compared — `None` when they may (equal space ids, or
one answer type per record over the same classes), else why not:

```python
comparable(a, b, "output")    # None: two Labels over ['cat', 'dog']
comparable(a, b, "latent")    # "stage 'latent' of … (Embedding, space 1f…) and of … (Embedding, space 9c…) are two spaces — …"
```

`CompareStages(a, b, to)` is the op that reads the stage of both packages for each record and writes what they say of
it: `agree` (two labels equal, or two sets of probabilities with the same top class) and, for probabilities,
`output_distance` — half the summed differences, 0 for the same answer and 1 for answers sharing nothing. Two stages
that cannot be compared are refused before the first record is read.

```yaml
ops:
  - !class:matrainer.model_stages.CompareStages
    a: $PROJECT_ROOT/runs/resnet/package
    b: $PROJECT_ROOT/runs/vit/package
    to: probabilities          # a stage of type Probabilities in both packages
```

The record keeps everything it carried, so the two entries are columns like any other: filter and keep `agree =
false` as a slice, or sum `output_distance` up over a dataset.

### The box level of a detector: `PoolBoxes`

A detector's features belong to the whole picture. `PoolBoxes` gives each box a vector of its own by pooling a
feature-map stage over the cells the box covers:

```yaml
- !class:matrainer.model_stages.ModelStage {path: runs/a/package, to: feature_map}
- !class:matrainer.model_stages.PoolBoxes {features: feature_map, boxes: target, stride: 32, output: box_latent}
```

`box_latent` is an `[N, C]` array, row `i` for box `i`. Which boxes it is given decides what the vectors mean:
the labelled boxes give every labelled object a vector, also one the detector missed; the detector's own give
one per detection.

For an analysis of the boxes themselves, one more step makes each box a record of its own (recordstream's
`BoxesToRecords`): it holds its box, its vector, the id `<the picture's id>@target.<place>` and the picture's id
as `parent_id`. The picture's records must carry their id (read the dataset through `IdentifiedSource`).

```yaml
- !class:matrainer.model_stages.ModelStage {path: runs/a/package, to: feature_map}
- !class:matrainer.model_stages.PoolBoxes {features: feature_map, boxes: target, stride: 32, output: box_latent}
- !class:recordstream.ops.structure.BoxesToRecords {boxes: target, rows: {box_latent: latent}}
```

The boxes are taken from the frame they are stated in (`boxes_frame`, the stored picture by default) into the
network's input (`frame`, `model` by default) through the mappings the record carries — the ones the package's
resizing step wrote (`ResizeDetection(frame: model)`, or `ModelPredict(model_frame: model)` for a detector that
resizes inside itself; recordstream's `frames`) — and divided by `stride`. A box
covers every cell it overlaps and at least the cell under its centre; `pool` is `mean` or `max`; a box wholly
outside the map gets a row of `nan`. When the record carries no mapping and the boxes' canvas does not fit the
map, the op refuses: the picture was resized on the way and a guess would pool the wrong cells.
