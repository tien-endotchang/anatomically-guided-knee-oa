"""Produce study assets. All outputs are private. No training or manuscript edits."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from kneeoa.numerics.bundle import require

from .release import STAGES, build, confirm, statistics


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(extra=False)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("numbers", "tables", "matrices", "figures", "all", "verify"):
        p = sub.add_parser(name)
        p.add_argument(
            "--numbers",
            type=Path,
            required=True,
            help="Root of all eight numerical stages",
        )
        p.add_argument(
            "--reference", type=Path, help="Optional pinned aggregate CSV directory"
        )
        if name != "numbers":
            p.add_argument(
                "--out", type=Path, required=True, help="Private asset directory"
            )
        if name in ("all", "figures", "numbers"):
            p.add_argument(
                "--config",
                type=Path,
                required=True,
                help="Numerical input configuration",
            )
        if name in ("tables", "all"):
            p.add_argument(
                "--layout",
                type=Path,
                help="Alternative directory of editable table templates",
            )
        if name in ("figures", "all"):
            p.add_argument(
                "--images",
                type=Path,
                required=True,
                help="HiResCAM configuration with private selection",
            )
        if name in ("matrices", "figures", "all"):
            p.add_argument("--fonts", type=Path, help="Font role configuration")
            p.add_argument(
                "--extra",
                action="store_true",
                help="Also render the nine-model alternative for Figure 5",
            )
        if name == "verify":
            p.add_argument(
                "--proof",
                type=Path,
                help="Compare all included tables and figures in an author source directory",
            )
    args = parser.parse_args()
    if args.action == "numbers":
        require(not args.numbers.exists(), "Use a fresh numerical directory")
        for stage in STAGES:
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "kneeoa.numerics",
                stage,
                "--config",
                args.config,
                "--out",
                args.numbers,
            ]
            if args.reference:
                cmd.extend(["--reference", args.reference])
            subprocess.run(cmd, check=True)
        statistics(args.numbers, args.reference)
        print("Verified all numerical stages")
        return
    if args.action == "verify":
        record = confirm(args.out, args.proof)
        require(
            record["sources"] == statistics(args.numbers, args.reference),
            "Mismatched numerical bundles",
        )
    else:
        record = build(args)
    print("Verified", record["action"], len(record["artifacts"]), "files")


if __name__ == "__main__":
    main()
