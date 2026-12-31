"""Verify Tiulpin 2020 ImageNet files and optionally download missing weights."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .model import WEIGHTS, sha


def prepare(folder, *, download=False):
    for name, expected in WEIGHTS.items():
        dest = folder / f"{name}.safetensors"
        if not dest.exists():
            if not download:
                raise FileNotFoundError(f"Missing {dest}. Supply the file or use --download.")
            folder.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/smp-hub/{name}.imagenet/resolve/main/model.safetensors"
            with TemporaryDirectory(dir=folder) as tmp:
                staged = Path(tmp) / dest.name
                subprocess.run(
                    ["curl", "-fsSL", "--proto", "=https", "--retry", "3", "--connect-timeout",
                     "30", "-o", str(staged), url],
                    check=True,
                )
                if sha(staged) != expected:
                    raise ValueError(f"Unexpected checksum for ImageNet download: {name}")
                staged.rename(dest)
        if sha(dest) != expected:
            raise ValueError(f"Unexpected checksum for existing file {dest}")
        print("Verified", dest.name, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing files over HTTPS")
    args = parser.parse_args()
    prepare(args.weights, download=args.download)


if __name__ == "__main__":
    os.umask(0o077)
    main()
