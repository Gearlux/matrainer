"""Numbered run folders — a config that carries on from the newest run and writes the next one.

A folder of runs holds ``run001``; the config below names ``run002`` as this run's folder and ``run001/last.ckpt``
as the checkpoint to carry on from — with no run named in it. Nothing is created by loading it: the trainer makes
``run002`` when it writes.

Run:  python examples/run_folders.py
"""

import tempfile
from pathlib import Path

from confluid import load

CONFIG = """
runs: {runs}

# This run writes into the next number.
output_dir: !class:matrainer.run_folders.next_run
  folder: !ref:runs

# It carries on from the newest run's checkpoint.
resume: !class:matrainer.run_folders.last_run
  folder: !ref:runs
  file: last.ckpt
"""


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="matrainer_runs_") as folder:
        runs = Path(folder)
        (runs / "run001").mkdir()
        (runs / "run001" / "last.ckpt").write_text("weights of the first run")

        config = load(CONFIG.format(runs=runs))
        print(f"output_dir: {config['output_dir']}")
        print(f"resume:     {config['resume']}")

        assert config["output_dir"] == str(runs / "run002")
        assert config["resume"] == str(runs / "run001" / "last.ckpt")
        assert not (runs / "run002").exists(), "loading the config creates no folder"


if __name__ == "__main__":
    main()
