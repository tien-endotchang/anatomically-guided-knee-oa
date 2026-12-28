"""Patch files and output directories for the two Ours tasks."""
from kneeoa.config import RUNS, project_path


DEFAULT_H5_FILE = project_path("KNEEOA_OAI_H5", "data/oai.h5")
MOST_H5_FILE = project_path("KNEEOA_MOST_H5", "data/most.h5")

# runs/<method>/<task>/<train, oai or most>
OURS = RUNS / "ours"
TASKS = ("kl", "kl_oarsi")
CHECKPOINTS = {task: OURS / task / "train" for task in TASKS}
RESULTS = {dataset: {task: OURS / task / dataset for task in TASKS} for dataset in ("oai", "most")}
