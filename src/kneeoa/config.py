"""Shared project paths for all methods."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def project_path(name, default):
    return Path(os.environ.get(name) or ROOT / default).expanduser().resolve()


SPLIT_DIR = project_path("KNEEOA_SPLIT_DIR", "manifests/oai/qc_v2")
RUNS = project_path("KNEEOA_RUNS", "runs")
