"""Reading runs back — two runs written the way trainings write them, read back and listed.

One run carries the manifest a tracked training leaves (``manifest.yaml``, ``config/final.yaml``); the other only a
``metrics.csv`` whose rows each fill some columns, a validation row and a training row per epoch. Each run's final
metrics are every column's last written value.

Run:  python examples/read_runs.py
"""

import tempfile
from pathlib import Path

import yaml

from matrainer.runs import RunFolders, find_runs, read_run

SPARSE = """epoch,step,train/loss,val/mAP_50
0,11,,0.20
0,11,7.0,
1,23,,0.40
1,23,6.0,
"""


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="matrainer_runs_") as folder:
        runs = Path(folder)
        tracked = runs / "detector" / "run001"
        (tracked / "config").mkdir(parents=True)
        (tracked / "manifest.yaml").write_text(
            yaml.safe_dump(
                {
                    "manifest_version": 1,
                    "status": "success",
                    "run": {"experiment_name": "detector", "run_name": "small_boxes", "task": "fit"},
                    "params": {"epochs": 2},
                }
            )
        )
        (tracked / "config" / "final.yaml").write_text("_target_: my_project.BoxDetector\nresolution: 512\n")
        (tracked / "metrics.csv").write_text(SPARSE)
        untracked = runs / "cppe5" / "rfdetr"
        untracked.mkdir(parents=True)
        (untracked / "metrics.csv").write_text(SPARSE)

        for run_folder in find_runs(runs):
            run = read_run(run_folder, input_size_key="resolution")
            print(
                f"{run.experiment}/{run.name}: model {run.model}, input {run.input_size}, status {run.status}, "
                f"val/mAP_50 {run.metrics['val/mAP_50']}"
            )

        source = RunFolders(root=str(runs), input_size_key="resolution")
        print(f"as records: {source.record_keys()}")
        assert [record["name"] for record in source] == ["rfdetr", "small_boxes"]
        assert read_run(tracked).metrics == {"epoch": 1.0, "step": 23.0, "train/loss": 6.0, "val/mAP_50": 0.4}


if __name__ == "__main__":
    main()
