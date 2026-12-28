"""Run one numerical stage on private inputs. No training, rendering or TeX compilation."""
import argparse
from importlib import import_module
import os
from pathlib import Path

from .bundle import Bundle, paths, verify, require
from .reference import check


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    stages = "kl oarsi cohort loss grid coverage quantus geometry".split()
    parser.add_argument("stage", choices=stages + ["verify"])
    parser.add_argument("--complete", action="store_true", help="With verify, require all eight stages")
    parser.add_argument("--config", type=Path, help="Private numerical input paths, relative to this file")
    parser.add_argument("--out", type=Path, required=True, help="Parent directory for new stage bundles")
    parser.add_argument("--reference", type=Path, help="Private copy of the pinned aggregate CSVs")
    args = parser.parse_args()
    if args.stage == "verify":
        directories = sorted(args.out.glob("*/manifest.json"))
        require(directories, "No completed stages")
        if args.complete:
            require({d.parent.name for d in directories} == set(stages), "Incomplete numerical release")
        for directory in directories:
            info = verify(directory.parent)
            if args.reference:
                require("refit" not in info["settings"], "Paper reference disallows refits")
                check(directory.parent, args.reference, info["stage"])
            print("Verified", info["stage"])
        return
    if not args.config:
        parser.error("--config required to compute statistics")
    config = paths(args.config)
    if "refit" in config and args.reference:
        parser.error("A refit cannot certify the paper reference")
    module = import_module("." + args.stage, __package__)

    def protect(values):
        for path in values.values():
            if isinstance(path, dict):
                protect(path)
            else:
                target = (args.out / args.stage).resolve()
                require(not target.is_relative_to(path) and not path.is_relative_to(target),
                        "Keep outputs separate from input archives")

    protect(config)
    out = Bundle(args.out, args.stage)
    if "refit" in config:
        from kneeoa.refits import identity
        out.settings["refit"] = identity(config["refit"])
    module.run(config, out)
    checks = check(out.root, args.reference, args.stage) if args.reference else None
    out.finish(checks)
    print("Verified", args.stage, len(list(out.root.glob("*.csv"))), "aggregate files")


if __name__ == "__main__":
    main()
