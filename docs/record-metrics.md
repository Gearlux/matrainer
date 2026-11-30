# Record metrics

A metric your project or your workspace defines itself: a row per record, a fold over any set of rows, the rows kept by record id, and the same definition scored in every trainer of this package.

Runnable twin: [`examples/record_metrics.py`](../examples/record_metrics.py) — three records scored by hand, a slice folded from kept rows without running the model, an edited annotation, and the metric in a torchmetrics collection.

## A row per record, a fold over rows (`matrainer.record_metrics`, no extra needed)

A metric over records has two halves:

1. **Per record:** the model's predictions and the truth give a few plain numbers, the record's *row*.
2. **Over any set of rows:** the rows give the metric's value, the *fold*.

The example below asks: of the annotated objects under 32 pixels, how many did the detector find?

| record | small objects | found | why |
| --- | --- | --- | --- |
| a | 2 | 2 | both found; a 100-pixel object is not counted |
| b | 1 | 0 | the one detection overlaps the object by 3 % |
| c | 2 | 1 | the other object is detected as the wrong class |

Over all three records the recall is 3 / 5 = 0.6. Over a and c alone it is 3 / 4 = 0.75. The mean of the
three per-record recalls is 0.5, which is not the answer: a metric's value is a fold over its rows, never an
average of per-record values.

```python
from confluid import configurable
from recordstream.algorithm import Input, Output, Param
from recordstream.items import Boxes

from matrainer.record_metrics import RecordMetric


@configurable(task="detection", role="metric")
class SmallObjectRecall(RecordMetric):
    max_side: float = Param(default=32.0, doc="A box is small when its longer side is under this many pixels.")
    iou: float = Param(default=0.5, doc="The overlap a detection of the same class needs to find an object.")
    predictions: Boxes = Input(doc="The detections.")
    target: Boxes = Input(doc="The annotated boxes.")
    small_objects: int = Output(doc="Annotated small objects.")
    small_found: int = Output(doc="Those the detector found.")
    small_missed: int = Output(doc="Those it missed.")

    def compute(self):                      # one record -> its row
        ...
        return {"small_objects": objects, "small_found": hits, "small_missed": objects - hits}

    def fold(self, rows):                   # any set of rows -> the value
        objects = sum(row["small_objects"] for row in rows)
        found = sum(row["small_found"] for row in rows)
        return {"small_object_recall": found / objects if objects else float("nan")}
```

A record metric is a recordstream `Algorithm` plus `fold`:

- A `Param` is a setting. Do not write `__init__`; the constructor is made from the settings.
- The input named `predictions` is the model's output. The input named `target` is the truth it is compared
  with; a metric that compares with no truth declares no `target`.
- Each `Output` is one plain number of the row.
- `compute(self)` reads the settings and the inputs as `self.<name>` and returns every output by name.
- `fold(self, rows)` takes any set of rows, each a mapping holding every output by name.

The metric is an op. It reads its inputs from the record entries of the same names and adds its outputs:

```python
metric = SmallObjectRecall()
scored = metric({"predictions": detections, "target": annotated})
scored["small_objects"], scored["small_found"]          # (2, 1)

metric.fold([row_a, row_b, row_c])                      # {'small_object_recall': 0.6}
metric.fold([row_a, row_c])                             # {'small_object_recall': 0.75}
```

A record that lacks an input, or carries it as another type, is refused in words. Entries under other names
are read and written through `keys`: `SmallObjectRecall(keys={"predictions": "detections"})`.

## Registering a metric, and choosing one

**A project** registers its metric with the decorator above and lists the module under the
`confluid.configurables` entry point of its `pyproject.toml`:

```toml
[project.entry-points."confluid.configurables"]
myproject-metrics = "myproject.metrics"
```

**A workspace** writes no code. Its metric is a class of an installed package, under the workspace's own
name and with its own settings, in a config:

```yaml
val_metrics:
  tiny: !lazy:matrainer.torch.TorchRecordMetric
    metric: !class:myproject.metrics.SmallObjectRecall {max_side: 16}
```

## Which metrics a model and a dataset allow

What a metric reads is read off its inputs, so it is never written a second time:

```python
from matrainer.record_metrics import metric_needs, offered_metrics

metric_needs(SmallObjectRecall)                 # MetricNeeds(output='Boxes', target='Boxes')

offered_metrics(output="Boxes", target="Boxes")
# [{'metric': 'SmallObjectRecall', 'class': 'myproject.metrics.SmallObjectRecall', 'task': 'detection',
#   'output': 'Boxes', 'target': 'Boxes', 'gives': ['small_objects', 'small_found', 'small_missed'],
#   'offered': True, 'why': ''}]

offered_metrics(output="Boxes")                 # records without a truth
# [... 'offered': False, 'why': "it compares with each record's Boxes truth, and the records carry none"]
```

- `output` is the item type of the model's output: the `type` of the `output` stage of its
  [model package](model-packages.md).
- `target` is the item type of the records' truth, as the dataset declares it; leave it out for none.
- `task=` keeps the metrics registered for one task.
- An input that is no item type (a plain array) reads `*`: it fits any type.

`offered_metrics` lists what is registered. A metric is registered once its module is imported; to see every
installed package's metrics, call `confluid.registry.load_configurables()` first.

## Keeping the rows by record id

recordstream's `Derive` op keeps what its inner ops write, by record id, in a `DerivedStore`. Two of them
keep a metric's rows: the inner keeps the model's predictions, the outer the metric's numbers.

```yaml
store: !class:recordstream.storage.derived.DerivedStore
  root: $RUN_DIR/derived

ops:
  - !class:recordstream.ops.derive.Derive
    store: !ref:store
    outputs: [small_objects, small_found, small_missed]
    ops:
      - !class:recordstream.ops.derive.Derive       # the predictions, kept once per model
        store: !ref:store
        outputs: [predictions]
        files: [runs/package/weights/model.pt]
        ops:
          - !class:matrainer.model_package.ModelPackage {path: runs/package}
      - !class:myproject.metrics.SmallObjectRecall {max_side: 32}
```

The records must carry their id (read the dataset through recordstream's `IdentifiedSource`).

This layout keeps the metric's rows as well as the predictions. Use it for a run over annotations that do not
change while the store lives, an evaluation. Where annotations are edited, see
[Where the annotations change](#where-the-annotations-change).

| what is run | the model runs | what happens |
| --- | --- | --- |
| the records, a first time | once per record | predictions and rows are kept |
| the same records again | not at all | the rows are read |
| the metric with another setting | not at all | new rows are kept beside the old; the predictions are read |
| another model, or other weights | once per record | its predictions and its rows are kept beside the first model's |

Each output is a table of its own, so an app sorts and filters its records on it:

```python
missed = store.table(rows.producer, "small_missed")     # `rows` is the outer Derive
sorted(missed.ids(), key=missed.get, reverse=True)      # the records with the most missed objects first
```

The value over a slice is the fold of the rows of the records the slice keeps. No model runs:

```python
from matrainer.record_metrics import kept_rows

metric.fold(kept_rows(store, rows.producer, metric, ["a", "c"]))     # {'small_object_recall': 0.75}
```

`kept_rows` reads a row back by the metric's own output names, whatever entry `keys` wrote each under, and
names the record that has no kept row.

### One store for several programs

A row is found again when three things are the same: the store's folder, the producer (the wrapped ops, every
setting of theirs, the files named) and the record's id. Two programs that run the same `Derive` block over the
same store therefore share its rows: the second runs the wrapped ops on no record the first one scored.

- **Name the same folder** in each program's graph (`root:`). The store has no default folder.
- **Write the same block** in both graphs: the same ops, settings and files give the same producer. The ops are
  asked what they are before every record, so a setting changed between two records puts the later rows under the
  new settings' name; the earlier rows stay where they are.
- **Give the record the same id.** The id is recordstream's to decide: two programs that read the same folder the
  same way agree on it.
- **The record must carry its id** under `record_id`. recordstream's `IdentifiedSource` writes it; a program that
  runs a graph over records of its own hands it over with each record.
- **Nothing is told to the store when a run ends.** A kept row is on disk when its record leaves the `Derive`: a
  run of a few records, and one that stops half way, leave their rows for the next reader.

Keep there what depends on the record alone, because a kept row is never computed again:

- The model's answer (the inner `Derive` above) is safe to share.
- A metric's numbers also depend on the truth: see [Where the annotations change](#where-the-annotations-change).

### Where the annotations change

A kept row is found by what computed it and by the record's id. An edited annotation changes neither, so a
metric's row kept in the store is read again as it was. Measured on the three records above (2026-11-28), after
record b's box was moved onto its detection:

| the metric sits | value before the edit | value after it |
| --- | --- | --- |
| inside the `Derive`, its rows kept | 0.6 | 0.6 |
| after the `Derive`, computed from the kept predictions | 0.6 | 0.8 |

So where annotations are edited, keep the model's answer and compute the metric from it:

```yaml
ops:
  - !class:recordstream.ops.derive.Derive          # the model's answer: kept
    store: !ref:store
    outputs: [predictions]
    files: [runs/package/weights/model.pt]
    ops:
      - !class:matrainer.model_package.ModelPackage {path: runs/package}
  - !class:myproject.metrics.SmallObjectRecall {max_side: 32}    # computed each time; no model runs
```

No time is lost by it: over 5000 records of 20 detections and 8 annotations each, the metric took 54 µs a record
to compute and 21 µs to read back from the store (measured 2026-11-28).

Two programs may also hold two versions of one record's annotations at once — an edit on screen in one, the saved
file in the other. The kept answer of the model serves both; each computes its own score.

An app whose annotations can be edited asks which metrics of a graph would be kept, and refuses the graph with
the answer's words:

```python
from matrainer.record_metrics import kept_truth_metrics

kept_truth_metrics(graph_ops)
# [{'metric': 'SmallObjectRecall', 'target': 'target', 'keeper': 'Derive',
#   'why': "SmallObjectRecall reads the annotations (target) and sits inside a Derive, which would keep its
#           numbers past an annotation edit. Keep the model's answer in the Derive and put SmallObjectRecall
#           after it."}]
```

- A keeping op is known by its shape: it holds an `ops` list and a `store`. A metric inside it is found at any
  depth.
- `target` is the record entry the metric reads its truth from, through `keys`.
- A metric that declares no `target` is not listed: its numbers depend on the record alone.
- An op that is no record metric is not looked at. One that reads annotations inside a `Derive` is not caught.

## The value over the records an app keeps

An app that runs a graph over its records usually keeps each record's numbers in a cache of its own: the
numbers its filter and its sort already read. `folded` gives the value of every metric of that graph over any
of those records, for example the ones a filter keeps:

```python
from matrainer.record_metrics import folded

folded(graph_ops, kept)
# [{'metric': 'SmallObjectRecall', 'name': 'small_object_recall', 'value': 0.6, 'records': 6}]

folded(graph_ops, [record for record in kept if record["small_missed"] > 0])
# [{'metric': 'SmallObjectRecall', 'name': 'small_object_recall', 'value': 0.333…, 'records': 4}]
```

- `graph_ops` is the list of ops the app ran, or one metric. Ops that are no record metric are passed over,
  and a metric inside another op's own `ops` list (a `Derive`) is found.
- `kept` holds one mapping per record, entry name to the value kept. A record that lacks one of a metric's
  numbers is left out for that metric, and `records` says how many were folded.
- A value that is not a finite number comes back as `None`, so the answer can be sent as JSON. A value of a
  fold that is no number at all (a list) is left out.

No record is read and no model runs.

## A row per box

A row is per record. For a row per box, make each box a record of its own with recordstream's `BoxesToRecords`
([A record per box](https://github.com/Gearlux/recordstream/blob/main/docs/sources.md#a-record-per-box-boxestorecords)).
A box's record holds one box of one set, the other set whole, and an id of its own: `<picture>@<entry>.<place>`.
A metric scores it like any record, a `Derive` keeps its row under the box's id, and `fold`, `kept_rows` and
`folded` read those rows like any rows. An app's list of records then lists boxes, and sorts them by a column.

The value over box rows is the value over picture rows only when a picture's row is the SUM of its boxes' rows.
So a metric says which set of boxes its row adds up over, with `per_box`:

```python
@configurable(task="detection", role="metric")
class ObjectsCovered(RecordMetric):
    per_box = "target"                      # a picture's row is the sum of its annotated boxes' rows
    iou: float = Param(default=0.5, doc="The overlap a detection of the object's class needs.")
    predictions: Boxes = Input(doc="The detections.")
    target: Boxes = Input(doc="The annotated boxes.")
    objects: int = Output(doc="Annotated objects.")
    covered: int = Output(doc="Those a detection of their class overlaps by `iou`.")

    def compute(self):
        found = hits(self.predictions, self.target, self.iou).any(axis=0)    # one per annotated box
        return {"objects": len(found), "covered": int(found.sum())}

    def fold(self, rows):
        objects = sum(row["objects"] for row in rows)
        return {"coverage": sum(row["covered"] for row in rows) / objects if objects else float("nan")}
```

`hits` is your own: `[detection, annotated box]`, true where the detection is of the box's class and overlaps it by
`iou`. An annotated box is covered whatever the other boxes do, so its row needs nothing but itself and the
detections. Its twin about detections, `StrayDetections` (`per_box = "predictions"`), counts the detections that
overlap no annotated box of their class, and folds to a precision.

### The recipe

A record per annotated box, after the model's kept answer:

```yaml
ops:
  - !class:recordstream.ops.derive.Derive          # the model's answer, kept per picture
    store: !ref:store
    outputs: [predictions]
    files: [runs/package/weights/model.pt]
    ops:
      - !class:matrainer.model_package.ModelPackage {path: runs/package}
  - !class:recordstream.ops.structure.BoxesToRecords
    boxes: target              # a record per annotated box ...
    keep: [predictions]        # ... with the picture's detections whole
    output: target             # the box stays under the entry its set was under
  - !class:recordstream.ops.derive.Derive          # a row per box, kept under the box's id
    store: !ref:store
    outputs: [objects, covered]
    ops:
      - !class:myproject.metrics.ObjectsCovered {iou: 0.5}
```

A record per detection is `boxes: predictions`, `keep: [target]`, `output: predictions`. Where annotations are
edited, leave the last `Derive` out and run the metric alone ([Where the annotations change](#where-the-annotations-change)).

The rows are kept under the name each box's record carries, `made_from`: they follow the model's kept answer
(recordstream's [`Derive`](https://github.com/Gearlux/recordstream/blob/main/docs/storage.md#what-was-computed-from-records-derivedstore)).
So `kept_rows` takes that name, not the last `Derive`'s own `producer`:

```python
from recordstream.core.stream import Stream
from recordstream.record_id import MADE_FROM, RECORD_ID

from matrainer.record_metrics import folded, kept_rows

made = list(Stream(source=pictures, ops=ops))
ids = [record[RECORD_ID] for record in made]
producer = made[0][MADE_FROM].name
metric.fold(kept_rows(store, producer, metric, ids))
folded(ops, made)                           # 'records' counts the boxes
```

### On a real detector

A torchvision Faster R-CNN (`fasterrcnn_resnet50_fpn_v2` with its COCO weights) as a model package, on one picture
of two cats and two remotes on a couch (its record named `cats#cats.png`), with four boxes drawn by hand. It gave
five detections at the package's cut of 0.5: the two cats, the two remotes and the couch. The rows, measured
2026-11-30:

```text
cats#cats.png@target.0       {"objects": 1, "covered": 1}
cats#cats.png@target.1       {"objects": 1, "covered": 1}
cats#cats.png@target.2       {"objects": 1, "covered": 1}
cats#cats.png@target.3       {"objects": 1, "covered": 1}
cats#cats.png@predictions.0  {"detections": 1, "stray": 0}
cats#cats.png@predictions.1  {"detections": 1, "stray": 0}
cats#cats.png@predictions.2  {"detections": 1, "stray": 0}
cats#cats.png@predictions.3  {"detections": 1, "stray": 1}      the couch: not annotated
cats#cats.png@predictions.4  {"detections": 1, "stray": 0}
```

`folded` gave a coverage of 1.0 over 4 records and a precision of 0.8 over 5, the values of the picture's own row.
A second run read the model's kept answer: the model step took 0.11 s instead of 2.59 s.

### Measured: where a box read alone differs

The two folds were compared on 2026-11-30 for two metrics that match the boxes with each other — a recall where one
detection finds at most one annotated box (`SmallObjectRecall` above) and a precision where one annotated box makes
at most one detection true:

| picture | metric, read per | per picture | per box |
| --- | --- | --- | --- |
| records a, b and c of the known answer | recall, per annotated box | 0.6 | 0.6 |
| two annotated boxes under one detection | recall, per annotated box | 0.5 | 1.0 |
| two detections on one annotated box | precision, per detection | 0.5 | 1.0 |
| the real picture, cut at 0.05: a second cat box on one cat | precision, per detection | 0.4 | 0.5 |
| records a, b and c | recall, per detection | 0.6 | 0.27 |
| records a, b and c | precision, per annotated box | 0.67 | 0.29 |

Read alone, a box does not see what the other boxes of its picture take. And a metric read per box of the wrong set
counts the other set once for every box. A picture without annotated boxes gave no box record and so no row; its
picture row of zeros changed neither value.

`ObjectsCovered` and `StrayDetections` gave the same value both ways on four test pictures and on the real picture
at both cuts:

| picture | `ObjectsCovered` | `StrayDetections` |
| --- | --- | --- |
| records a, b and c | 0.67 | 0.67 |
| two annotated boxes under one detection | 1.0 | 1.0 |
| a picture without annotated boxes | no value | 0.0 |
| two detections on one annotated box | 1.0 | 1.0 |
| the real picture, cut at 0.5 | 1.0 | 0.8 |
| the real picture, cut at 0.05 | 1.0 | 0.5 |

### What is refused

So a metric is read on a box's record only when it declares `per_box`, and only per box of that input. Everything
else is refused, in words, when the metric runs:

```text
SmallObjectRecall is not read per box: the record 'd@target.0' is box 0 of 'target', and SmallObjectRecall declares
no `per_box`. Read alone, a box loses what the other boxes of its picture take: one detection over two annotated
boxes finds both per box and one per picture. Score the pictures' records, before BoxesToRecords. A metric whose row
for a picture is the sum of its rows for that picture's boxes of one input declares that input as `per_box`.
```

```text
ObjectsCovered is read per box of its 'target' input, which it reads from the entry 'target', and the record
'a@predictions.0' is a box of the entry 'predictions'. Read it on a record per box of 'target' that holds its box
under that same entry: BoxesToRecords(boxes: target, output: target).
```

- A box's record is known by recordstream's `box_of(record)`, from its id and its parent's id.
- The metric must read its `per_box` input from the entry the box's set was under, so `output` is `boxes`. A box
  left under `box` (the default `output`) and read through `keys` is refused by the second message.
- A `per_box` that names no input is refused when the class is defined. A slot may not be named `per_box`.
- A picture, and a record made of another that is no box (a crop), are read as before.
- Declaring `per_box` is a promise the code cannot check: that the fold over the rows of a record per box gives
  the fold over the pictures' rows. A fold that divides by the number of rows (a mean per record) breaks it.

## In a training loop (`matrainer.torch.TorchRecordMetric`, `matrainer[torch]`)

`TorchRecordMetric` is a torchmetrics metric that holds a record metric. It goes wherever a torchmetrics
metric goes: a `metrics:`, `val_metrics:` or `test_metrics:` slot, a `MetricCollection`.

```yaml
val_metrics:
  map: !lazy:torchmetrics.detection.MeanAveragePrecision {iou_type: bbox}
  small: !lazy:matrainer.torch.TorchRecordMetric
    metric: !class:myproject.metrics.SmallObjectRecall {max_side: 32}
```

```python
from torchmetrics import MetricCollection

from matrainer.torch import TorchRecordMetric

validation = MetricCollection({"small": TorchRecordMetric(metric=SmallObjectRecall())}).clone(prefix="val/")
validation.update(predictions[:2], targets[:2])         # two batches: two records, then one
validation.update(predictions[2:], targets[2:])
validation.compute()                                    # {'val/small_object_recall': tensor(0.6000)}
```

- `update(preds, target)` reads a batch one record at a time: record `i` is `preds[i]` and `target[i]`,
  whether a stacked tensor or a list of per-picture dicts holds them.
- Tensors reach the metric as numpy arrays. Where an input is declared as an item type, the item is built
  from what the loop handed: a mapping gives the item's fields of the same names (a detector's
  `{boxes, scores, labels}` is a `Boxes`), any other value is the item's one value (a class id is a `Label`).
- `compute()` is the metric's `fold` over every row since the last `reset()`. The names are the fold's own,
  so a collection cloned with `prefix="val/"` reports `val/small_object_recall`. Two metrics in one collection
  that give the same name are reported as `<their key>_<name>`.
- Calling the metric on a batch answers for that batch and keeps its rows.
- The value does not depend on the batch size: the rows are folded once, never averaged per batch.

What it refuses, in words: an empty `metric`; a metric that reads an input a loop does not hand over (run
that one over records); predictions and targets of different lengths; and an evaluation spread over several
processes, because the rows are folded in one process.

The other metrics of the slot are untouched: a torchmetrics object beside a record metric gives the value it
gives alone.

## In the other trainers

Every other trainer of this package takes a record metric in its own metric protocol, through an adapter
written out in the slot, as `TorchRecordMetric` is. Each adapter keeps a row per record and gives the fold over
the rows of a pass, under the fold's own names (fastai is the one exception, below).

Measured on 2026-11-30 with the three records as arrays: a model that gives two scores per record, and a metric
`ObjectRecall` that counts an annotated object as found when its score is at least 0.5 (2 of 2, 0 of 1, 1 of 2).
Each trainer evaluated them in a batch of two records, then a batch of one. Each reported 0.6, where the mean of
the two batches' values was 0.583 and the mean of the three records' values 0.5.

| trainer | adapter | goes into | reported |
| --- | --- | --- | --- |
| `KerasRunnable`, torch engine | `matrainer.keras.KerasRecordMetric` | the compiled metrics | 0.6 |
| `TensorFlowRunnable` | `matrainer.keras.KerasRecordMetric` | each split's metric objects | 0.6 |
| `JaxLoopRunnable` | `matrainer.jax.JaxRecordMetric` | the loop's metric state | 0.6 |
| `MlxLoopRunnable` | `matrainer.mlx.MlxRecordMetric` | the loop's metric state | 0.6 |
| `FastaiRunnable` | `matrainer.fastai.FastaiRecordMetric` | the `Learner`'s metrics | 0.6 |
| `HuggingFaceRunnable` | `matrainer.huggingface.HuggingFaceRecordMetric` | the `Trainer`'s `compute_metrics` | 0.6 |

Each goes in a `metrics:`, `val_metrics:` or `test_metrics:` list:

```yaml
val_metrics:
  - !lazy:matrainer.jax.JaxRecordMetric          # or the adapter of the trainer, from the table
    metric: !class:myproject.metrics.SmallObjectRecall {max_side: 32}
```

### Keras and the TensorFlow loop (`matrainer[keras]`)

`KerasRecordMetric` is a Keras metric whose `result()` is a dict, so `model.evaluate` reports every name of the
fold. `KerasRunnable` on the torch engine printed, after the second batch:

```text
2/2 ━━━━━━━━━━━━━━━━━━━━ 0s 2ms/step - object_recall: 0.6000 - loss: 0.2650
```

After the first batch the bar showed 0.6667, the fold of the first two records. `computed_metrics` held
`val/object_recall: 0.6`.

The rows are kept in Python, and Keras traces its steps on two engines (each measured 2026-11-30):

| engine | `KerasRunnable`, a compiled model | `TensorFlowRunnable` |
| --- | --- | --- |
| torch | works: Keras runs the steps as written | needs the tensorflow engine |
| tensorflow | refused in words: Keras traces the step that reads the metric. A model compiled with `run_eagerly=True` works (0.6) | works (0.6): the traced step keeps the rows through `tf.py_function`, and the loop reads the metric outside the trace |
| jax | refused in words: Keras traces every metric update, also with `run_eagerly=True` | needs the tensorflow engine |

Not built: `KerasRunnable` on the tensorflow and jax engines. It sets no `run_eagerly`.

A model compiled with the metric still saves (`model.save`, what a `ModelCheckpoint` does): its Keras config does
not hold the record metric. So `from_config` is refused, and `TensorFlowRunnable` shares one instance between its
splits instead of cloning it. That is safe: each pass resets the rows before it runs.

### JAX and MLX (`matrainer[jax]`, `matrainer[mlx]`)

The loop scores the record metrics among a split's slots itself. Its default metric state hooks hand each one the
batch's outputs and targets (`arrays[1]`), and report its fold at the end of the pass. An evaluation printed:

```python
{'val/loss': 0.2900000140070915, 'val/object_recall': 0.6}       # JaxLoopRunnable
{'val/loss': 0.28999999910593033, 'val/object_recall': 0.6}      # MlxLoopRunnable
```

A name in the same slot (`"accuracy"`) is still the task's to resolve. A task that overrides the three state
hooks scores its slots its own way, record metrics included.

### fastai (`matrainer[fastai]`)

`FastaiRecordMetric` is a fastai `Metric` in the `Learner`'s metrics. A validation printed
`{'val/loss': 0.26499998569488525, 'val/object_recall': 0.6000000238418579}`. fastai's own `AvgMetric` over the
same recall gave 0.611: it weighs each batch's value by the batch's size.

- fastai names its columns before the first batch, so the column is the record metric's class name, as fastai
  names a metric class: `SmallObjectRecall` gives `small_object_recall`, `SmallRecallMetric` gives
  `small_recall`. It is not the fold's name.
- A column holds one number. A fold that gives several is refused, naming them.

### Hugging Face (`matrainer[huggingface]`)

`HuggingFaceRunnable` hands the `Trainer` the record metrics of the split's slots as its `compute_metrics`; with
none, it hands none, as before. The `Trainer` reported `eval_object_recall`, recorded as
`val/object_recall: 0.6000000238418579`. It was the same with `batch_eval_metrics: true` on
`training_arguments`, where the `Trainer` hands over one batch at a time and asks for the fold on the last.

A task that writes its own `_metrics_hook` scores its slots its own way.

### What every adapter refuses

The same as `TorchRecordMetric`: an empty `metric`, a metric that reads more than a loop hands over,
predictions and targets of different lengths, and an evaluation spread over several processes. Each finds the
processes in its own framework: `torch.distributed` (torch, fastai, Hugging Face, and Keras on the torch engine),
a multi-worker strategy (Keras on the tensorflow engine), `jax.process_count()`, and the size of the
`mx.distributed` group.
