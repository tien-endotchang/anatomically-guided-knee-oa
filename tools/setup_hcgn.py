"""Verify or restore the three HCGN files used in the study. See docs/hcgn.md."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "32bc88665a409ca3c0b428a351c8081856b9b184"
BASE = f"https://raw.githubusercontent.com/ddw2AIGROUP2CQUPT/HCGN/{REVISION}"
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/kneeoa/methods/hcgn")
UPSTREAM = {
    "HCGN.py": "aa698b14f4a6c5f9ef0a9e5a96669e6dc7de608726c5ffc47ba8aa1d2526b1a3",
    "convnext_fcn.py": "1ad1a674698c7fc4ebf20430b31e7e4a6ce39f49172b6fee53e46d3ec0395ff1",
    "gcn_lib/torch_edge.py": "7e925017093cfe8940cc42c2d9071c8a4d5b3eae909d3aad9bbc5b6942bb5d0c",
}
# The same files were used at study training revision 510be6e.
STUDY = {
    "model.py": "81ec3ac972e3d07b6881b1e488747ad6ecca67704ab41d3ef393c9d71b6863c5",
    "convnext_fcn.py": "40ec4c9fc14c7371138591f5b0eda4958cedb1f3d6e3317f6799074a2ebba08f",
    "torch_edge.py": "b672309651154cc62bd29432ea1e9d67a409f1170bc60001f25a8d82458f8578",
}

# Preserve the study's local documentation and import changes.
MODEL_HEADER = b'''"""HCGN model: a ConvNeXt-Tiny backbone with a GAT module after stages 1-3.

Copied from ddw2AIGROUP2CQUPT/HCGN HCGN.py (32bc886). Changes: relative
imports, timm imports from timm.layers, the unused attention pooling (the only
torch_scatter user) and the VGG/ResNet factories removed. The layers themselves
are unchanged, including the quirks listed in docs/hcgn.md (pixels as graph
nodes, KNN indices over channels, reshape without transpose); with k=1 the GAT
attends only to each node itself.

`args` needs: k, use_stochastic, epsilon, heads, num_classes, pretrained.
"""
'''
BACKBONE_HEADER = b'''"""ConvNeXt backbone split into four stages for HCGN.

Copied from ddw2AIGROUP2CQUPT/HCGN convnext_fcn.py (32bc886). Changes: timm
imports from timm.layers (timm 1.x), unused register_model import and the
factories other than convnext_tiny removed.
"""
'''
GRAPH_HEADER = b'''"""KNN graph builder used by HCGN.

Copied unchanged from ddw2AIGROUP2CQUPT/HCGN gcn_lib/torch_edge.py (32bc886),
which comes from Huawei's Vision GNN (ViG).
"""
'''


def assemble(raw):
    # Zero-based slices are valid only for the pinned bytes checked below.
    # Keep FFN, the graph and HCGN layers, and the ConvNeXt-Tiny factory.
    # Skip unused attention pooling, VGG/ResNet factories and their imports.
    model = raw["HCGN.py"].splitlines(keepends=True)
    backbone = raw["convnext_fcn.py"].splitlines(keepends=True)
    return {
        "model.py": (
            MODEL_HEADER
            + b"".join(model[5:7])
            + b"from timm.layers import DropPath\n"
            + model[11]
            + b"\nfrom .convnext_fcn import convnext_tiny\n"
            + b"from .torch_edge import DenseDilatedKnnGraph\n\n"
            + b"".join(model[18:46] + model[62:168] + model[212:217])
        ),
        "convnext_fcn.py": (
            BACKBONE_HEADER
            + b"".join(backbone[5:8])
            + b"from timm.layers import trunc_normal_, DropPath\n"
            + b"".join(backbone[10:175])
        ),
        "torch_edge.py": GRAPH_HEADER + raw["gcn_lib/torch_edge.py"],
    }


def verify(name, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(
            f"SHA-256 mismatch for {name}. Check the revision, local edits and LF line endings."
        )


def fetch(name):
    with urlopen(f"{BASE}/{name}", timeout=30) as response:
        return response.read(65536)


def missing_files(root):
    directory = root
    for part in PACKAGE.parts:
        directory /= part
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"Expected a real package directory at {directory}")
    missing = []
    for name, expected in STUDY.items():
        path = directory / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Refusing non-regular destination {path}")
        if path.exists():
            verify(path, path.read_bytes(), expected)
        else:
            missing.append(name)
    return missing


def setup(root, *, source=None, download=False):
    missing = missing_files(root)
    if not missing:
        return
    if source is None and not download:
        raise ValueError(
            f"Missing {', '.join(missing)}. Use --source DIR or --download. See docs/hcgn.md."
        )

    raw = {}
    for name, expected in UPSTREAM.items():
        data = (source / name).read_bytes() if source is not None else fetch(name)
        verify(name, data, expected)
        raw[name] = data
    outputs = assemble(raw)
    # Verify the whole set before writing. Never replace a local file.
    for name, expected in STUDY.items():
        verify(name, outputs[name], expected)
    for name in missing:
        with (root / PACKAGE / name).open("xb") as file:
            file.write(outputs[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify installed files offline (default)")
    mode.add_argument(
        "--source", type=Path, help="restore from a local directory of pinned upstream sources"
    )
    mode.add_argument("--download", action="store_true", help=f"restore from GitHub at HCGN {REVISION}")
    args = parser.parse_args()
    try:
        setup(ROOT, source=args.source, download=args.download)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"HCGN setup failed. {exc}\n")
    print(f"Verified {len(STUDY)} study files for HCGN {REVISION}.")


if __name__ == "__main__":
    main()
