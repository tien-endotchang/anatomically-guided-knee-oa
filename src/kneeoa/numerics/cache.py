"""Read H14 private numerical caches without requiring a figure selection, TeX or a PDF."""
from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.explainability import release, workflow
from kneeoa.explainability.fingerprint import implementation
from kneeoa.methods.ours.p0 import read, sha
from .bundle import require


def inputs(config, out, stage):
    root = config["hirescam"]
    private = root / "private"
    from kneeoa.refits import check_marker
    check_marker(private, config.get("refit"))
    record = read(private / (stage + ".json"))
    binding = record["binding"]
    if "refit" in config:
        require(binding.get("h5") == sha(config["oai"])
                and binding.get("scheme") == sha(config["models"]["tiulpin2018/kl"] / "oai/metrics.json"),
                "Refit H5 or Scheme C mismatch")
    require(binding["implementation"] == implementation(stage), "Stage implementation differs")
    require(release.hashes(root, release.STAGES[stage]) == record["files"], "Changed stage outputs")
    out.sources.update(record["files"])
    out.sources[stage] = binding["implementation"]
    if (root / "manifest.json").exists():
        # Bind only numerical fields. A change to caption, figure or bibliography is irrelevant.
        info = read(root / "manifest.json")
        require(sha(config["oai"]) == info["h5_sha256"]
                and sha(config["models"]["tiulpin2018/kl"] / "oai/metrics.json") == info["scheme_sha256"],
                "OAI or Scheme C mismatch")
        require(info["method"] == release.METHOD and info["metrics"] == release.METRICS
                and info["protocol"] == PORTABLE_SHA256 and info["coverage"] == "native"
                and info["target"] == "clean_predicted_kl" and record["backend"] == info["backend"][stage]
                and all(info[k] == binding[k] for k in ("inputs", "clean_key", "clean_folds"))
                and all(info["artifacts"][k] == v for k, v in record["files"].items()),
                "Different numerical release")
    data = workflow.load_inputs(private, binding["inputs"])
    out.sources["inputs"] = binding["inputs"]
    out.sources["clean_key"] = binding["clean_key"]
    for f, expected in zip(workflow.FOLDS, binding["clean_folds"], strict=True):
        require(sha(private / f"clean{f}.npz") == expected, "Changed clean predictions")
        out.sources[f"clean{f}"] = expected
    return private, data, binding["clean_key"], record["backend"]
