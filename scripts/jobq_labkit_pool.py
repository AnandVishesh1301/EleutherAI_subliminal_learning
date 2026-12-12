"""LabKit entry point of a jobq pool: ``python -m scripts.jobq_labkit_pool --cell <cell.yaml>``.

LabKit runs this module for every cell of a batch that ``jobq labkit-supervise`` submits
(``jobqueue/labkit.py``): a pool on the job's GPU, or a same-host claim sweep.
"""

from __future__ import annotations

from pathlib import Path

import typer
import yaml

from subliminal_learning.jobqueue import labkit
from subliminal_learning.utils.logging_setup import configure_loguru

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(cell: Path = typer.Option(..., "--cell", help="LabKit cell.yaml of this job.")) -> None:
    """Run the pool (or sweep) the cell describes; exits 0 once it ends cleanly."""
    configure_loguru()
    labkit.run_cell(yaml.safe_load(cell.read_text()))


if __name__ == "__main__":
    app()
