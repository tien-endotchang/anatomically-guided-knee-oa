"""Identify the implementation that actually produced each private cache."""
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from kneeoa.data.cv_protocol import digest
from kneeoa.methods.ours.p0 import sha

ROOT = Path(__file__).resolve().parents[1]
INPUT = ("data/cv_protocol", "methods/ours/preprocessing/patch_extraction",
         "methods/tiulpin2018/roi", "explainability/workflow")
CLEAN = ("methods/ours/model", "methods/ours/myutils", "methods/ours/inference_k_fold",
         "methods/ours/p0", "methods/tiulpin2018/experiment", "methods/tiulpin2018/model",
         "explainability/cam", "explainability/models")
STAGES = {
    "inputs": INPUT,
    "clean": CLEAN,
    "perturb": ("explainability/perturb", "explainability/sampling"),
    "anatomy": ("explainability/anatomy", "explainability/geometry", "explainability/statistics"),
    "figures": ("explainability/figures", "explainability/geometry", "explainability/anatomy"),
    "quantus": ("explainability/quantus", "explainability/statistics",
                "explainability/perturb", "explainability/sampling"),
}


@lru_cache(maxsize=None)
def implementation(stage):
    """Cache within a single CLI process. Downstream keys include their input digests."""
    modules = (*STAGES[stage], "explainability/fingerprint")
    packages = ("numpy", "scipy", "opencv-python", "torch", "pydicom", "h5py")
    if stage in ("perturb", "quantus"):
        packages += ("quantus",)
    return digest(dict(code={p: sha(ROOT / (p + ".py")) for p in modules},
                       packages={p: version(p) for p in packages}))
