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
  weights:                                 # predictor slot (a dotted key into the graph) -> its file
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
  weights/...         # weight_files: copy — each weights file
  class_names.json    # recordstream's LabelMap format (as save_class_names writes it)
```

| setting | `copy` | `reference` |
|---|---|---|
| `graphs` | the package holds the graph files: an edit of the source later changes nothing | the package records their paths relative to itself and follows every edit |
| `weight_files` | the package holds the weights | the package records the weights file's path |

Running the writer again replaces the package; a folder holding anything else is refused untouched
(`PackageModel: runs/a holds files and is not a package (it has no package.yaml)`).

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
the file's absolute path, and applies `overrides` after both — confluid's one rule, the last spec
wins — so any setting of the package's graph is reachable without editing the package. It is one
sealed step: a step-through tracer sees `model`, not the package's inner steps. A worker process
gets the op without its loaded graph and reads the package itself. `read_package(path)` returns
`package.yaml` as plain data. Rationale: [`docs/architecture.md`](architecture.md) record 13.

## Stages: reading a model at a named point (`matrainer.model_stages`)

An analysis rarely wants the prediction alone. It wants the picture the network was given, a feature vector
inside it, or what the network answered before that was turned into the caller's terms — and it must be exactly
what the model saw, not a second copy of the preprocessing. A package's graph already holds all of it as named
steps and record entries, so a **stage** only names one: the step, the entry there, and what the entry is.

Declare the stages when the package is written:

```yaml
runnable: !class:matrainer.model_package.PackageModel
  graph: config/model.yaml
  weights: {flow.network.op.model.checkpoint_path: runs/a/best.ckpt}
  output_dir: ./runs/a/package
  stages:
    model_input:  {step: prepare, entry: model_input, type: Image, frame: model}
    latent:       {step: network, entry: latent, type: Embedding}
    model_output: {step: network, entry: logits, type: Logits}
    output:       {step: network, entry: predictions, type: Label, frame: record}
```

| Stage | What it is |
| --- | --- |
| `model_input` | what the network is given, after every preprocessing step |
| `latent` | one feature vector per record, from inside the network |
| `feature_map` | a spatial map from inside the network (say its `stride`) |
| `model_output` | what the network answers, before postprocessing |
| `output` | the prediction — the one stage every staged package declares |

A package may declare stages of its own beside these. Each stage names a top-level step of the graph and an
entry; `type`, `frame` (`record` or `model`) and `per` (what one record gives there: `record`, or what there are
several of) are for the reader, and anything else written (a `stride`) is kept. A stage naming a step the graph
does not have is refused when the package is written.

The entries inside the network come from the predict step. recordstream's `ModelPredict` takes `taps` — record
entry to the dotted path of a module inside the model, whose output is written under that entry — and `raw`, the
entry the raw output is written under:

```yaml
flow:
  prepare:
    op: !class:recordstream.ops.structure.CopyField {src: image, dst: model_input}
  network:
    op: !class:recordstream.ops.predict.ModelPredict
      model: !class:mypackage.Classifier {checkpoint_path: ""}
      key: model_input
      output: predictions
      raw: logits
      taps: {latent: backbone.global_pool}
    from: prepare
outputs: network
```

Reading a stage is running the package's own graph up to that step — the steps inference runs, and no others:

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

### The network step alone, with gradients

`transform` gives a stage as arrays, for looking at. An attribution (a saliency map, Integrated Gradients) needs
the network itself: a forward whose result can be differentiated with respect to its input.

```python
model.gradient_paths()                        # [('model_input', 'latent'), ('model_input', 'model_output')]
x = torch.stack([model.transform(r, to="model_input") for r in records]).requires_grad_()
logits = model.forward(x)                     # from_="model_input", to="model_output"; the model's own tensors
logits[:, 1].sum().backward()                 # x.grad: what moved class 1
model.forward(x, to="latent")                 # a tapped module's output, graph kept
model.internal_model("model_output")          # the step's model as inference runs it (a torch nn.Module)
```

- `forward` runs ONE step: `from_` must be the entry that step reads, and `to` its model's raw output or one of
  its taps. The prediction (`output`) is made from the raw output by a conversion that keeps no gradients, and is
  refused; so is a path with a preprocessing step in it. A refusal lists the paths the package has.
- The batch is what the model itself takes — the stage's values stacked, or a list of pictures for a detector.
- `gradient_paths()` is read from the graph and loads no weights. A network that gives its output without a
  gradient graph (a compiled one) is refused when `forward` runs it; `gradients=False` runs it as a prediction does.
- `internal_model(stage)` is the object `forward` and `transform` run for that stage, never a copy: built, its
  weights loaded, in eval mode, on the step's device. Hand it to an attribution library that asks for the module.

### Which data may be compared: the space id

`stage_space_id(path, stage, overrides)` names the *space* a stage's data is in. Two packages give the same id
exactly when the steps on the stage's lineage, their settings and the content of the weights they load are the
same. So:

- a step AFTER the stage does not change it — two packages that differ only in their postprocessing share the
  space of their `model_input` and `latent`;
- another weights file changes the id of every stage at or after the step that loads it, and of none before;
- where the package folder is does not matter;
- a setting that only says where or how fast a step runs (`device`, `batch_size`, `workers`) is left out.

Compare, or keep under one name, only data whose ids are equal.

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

The boxes are taken from the frame they are stated in (`boxes_frame`, the stored picture by default) into the
network's input (`frame`, `model` by default) through the mappings the record carries — the ones the package's
resizing step wrote (`ResizeDetection(frame: model)`, or `ModelPredict(model_frame: model)` for a detector that
resizes inside itself; recordstream's `frames`) — and divided by `stride`. A box
covers every cell it overlaps and at least the cell under its centre; `pool` is `mean` or `max`; a box wholly
outside the map gets a row of `nan`. When the record carries no mapping and the boxes' canvas does not fit the
map, the op refuses: the picture was resized on the way and a guess would pool the wrong cells.
