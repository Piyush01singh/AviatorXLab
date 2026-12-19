"""Keep integration tests and import-time singletons away from real telemetry."""
import os
from pathlib import Path
import shutil
import tempfile

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collectstart(collector):
    # Module imports instantiate the live collector, ledger and training pipeline.
    # A fixture would run too late. Resolve test paths before changing directory.
    if not isinstance(collector, pytest.Module) or getattr(collector.config, "_lab_dir", None):
        return
    root = Path(__file__).resolve().parents[1]
    original = Path.cwd()
    temp = tempfile.TemporaryDirectory(prefix="aviator-tests-")
    collector.config._lab_dir = temp
    work = Path(temp.name)
    collector.config.add_cleanup(temp.cleanup)
    collector.config.add_cleanup(lambda: os.chdir(original))
    for directory in ("data/raw", "data/live/sessions", "data/processed", "models", "results/reports"):
        shutil.copytree(root / directory, work / directory)
    shutil.copytree(root / "data/live", work / "archive", ignore=shutil.ignore_patterns("sessions"))
    shutil.copy2(root / "config.yaml", work)
    os.chdir(work)
