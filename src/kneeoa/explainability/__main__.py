"""Build a P0/Scheme C explanation release in a private output directory."""
import argparse
import os
from importlib.metadata import version
from pathlib import Path

import cv2
import torch

from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.methods.ours.p0 import read, sha

from . import release
from . import workflow as w
from .fingerprint import implementation


def config_for(action, path):
    cfg = w.configure(path.resolve())
    if action in ("figures", "report", "all"):
        selection = cfg.get("selection")
        if not selection or not selection.is_file() or sha(selection) != release.SELECTION:
            raise ValueError("Expected the approved nine-knee selection in original column order")
    else:
        cfg.pop("selection", None)
    return cfg


def stage_binding(stage, common):
    result = dict(common, implementation=implementation(stage))
    if stage == "figures":
        result["selection"] = release.SELECTION
    return result


def run(args):
    root = args.out.resolve()
    if args.action == "verify":
        release.verify(root)
        print("Verified manuscript files")
        return
    if not args.config:
        raise ValueError("Specify --config with the private paths")
    cfg = config_for(args.action, args.config)
    if any(root == p or root.is_relative_to(p) or p.is_relative_to(root) for p in cfg.values()):
        raise ValueError("Keep outputs separate from input directories")
    private = root / "private"
    for folder in ("private", "tables", "figures", "statistics", "supplementary", "manuscript"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    from kneeoa.refits import active_root, mark
    mark(private, active_root())
    cv = w.protocol(cfg)
    input_key = w.prepare(cfg, private, cv) if args.action in ("all", "prepare") else w.inputs_signature(cfg, cv)
    if args.action == "prepare":
        print("Verified 902 radiographs and 1,794 knees")
        return
    data = w.load_inputs(private, input_key)
    from kneeoa.refits import clean_key as refit_key
    key = (refit_key if args.refit else w.clean_key)(cfg, cv, private, input_key)
    if args.action in ("all", "hirescam"):
        w.run_clean(cfg, cv, data, private, key)
    if args.action == "hirescam":
        return
    if args.action == "pilot":
        from .perturb import blocks
        blocks(cfg, cv, data, private, key, args.device, pilot=True)
        return
    clean = [w.verify_block(private / f"clean{f}.npz", [key, f]) for f in w.FOLDS]
    binding = dict(inputs=input_key, clean_key=key, clean_folds=clean)
    if args.refit:
        binding["h5"] = sha(cfg["h5"])
        binding["scheme"] = sha(cfg["scheme"] / "results/ensemble/tiulpin2018/kl/oai/metrics.json")
    maps = logits = None
    if args.action in ("anatomy", "figures", "all"):
        maps, logits = w.load_clean(private, key, data["ids"])
    for stage in release.STAGES:
        if args.action not in ("all", stage):
            continue
        if stage == "anatomy":
            from . import anatomy
            anatomy.calculate(data, maps, root)
        elif stage == "quantus":
            from . import perturb, quantus
            perturb.blocks(cfg, cv, data, private, key, args.device)
            quantus.calculate(data, root, key, args.device)
        elif stage == "figures":
            from . import figures
            figures.calculate(cfg, data, maps, logits, root)
        w.save_json(private / (stage + ".json"),
                    dict(binding=stage_binding(stage, binding),
                         backend=args.device if stage == "quantus" else "cpu",
                         files=release.hashes(root, release.STAGES[stage])))
    if args.action in ("report", "all"):
        from . import report
        stages = {}
        for stage, names in release.STAGES.items():
            record = read(private / (stage + ".json"))
            if (record["binding"] != stage_binding(stage, binding) or
                    record["files"] != release.hashes(root, names)):
                raise ValueError(f"Stale or mismatched inputs for {stage}")
            stages[stage] = record["backend"]
        report.build(root, not args.no_pdf)
        names = release.FILES + ([] if args.no_pdf else ["Review.pdf"])
        w.save_json(root / "manifest.json", dict(
            **binding, protocol=PORTABLE_SHA256, method=release.METHOD, metrics=release.METRICS,
            selection=release.SELECTION, implementations={s: implementation(s) for s in release.STAGES},
            coverage="native", display="B", target="clean_predicted_kl", backend=stages,
            scheme_sha256=sha(cfg["scheme"] / "results/ensemble/tiulpin2018/kl/oai/metrics.json"),
            h5_sha256=sha(cfg["h5"]), compiled=not args.no_pdf,
            packages={p: version(p) for p in ("torch", "numpy", "opencv-python", "quantus", "scipy",
                                               "pandas", "Pillow", "pydicom", "matplotlib", "h5py")},
            source=release.source_hashes(), artifacts=release.hashes(root, names)))
        release.verify(root)
        print("Verified HiResCAM release", root)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "hirescam", "pilot", *release.STAGES,
                                          "report", "all", "verify"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu",
                        help="Quantus backend. Clean targets always use the CPU reference.")
    parser.add_argument("--no-pdf", action="store_true", help="Write TeX only")
    parser.add_argument("--refit", action="store_true", help="Use the P0 study root in ours")
    args = parser.parse_args()
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    if args.refit:
        from kneeoa.refits import attribution
        if not args.config or args.action not in ("prepare","hirescam","pilot","anatomy","quantus"):
            parser.error("Refits require a config and a numerical attribution stage")
        with attribution(w.configure(args.config.resolve())["ours"]):
            run(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
