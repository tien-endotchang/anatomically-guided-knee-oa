"""Write-once aggregate stages. The manifest has no document or figure dependency."""
import csv
import json
import sys
from pathlib import Path

from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.methods.ours.p0 import read, sha


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def paths(config):
    def resolve(value):
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        return (config.parent / value).resolve()
    return resolve(read(config))


def verify(root):
    info = read(root / "manifest.json")
    require(info["stage"] == root.name, "Stage directory mismatch")
    require(info["protocol"] == PORTABLE_SHA256 and info["statistics"], "Wrong protocol or empty output")
    require({p.name for p in root.glob("*.csv")} == set(info["statistics"]), "Unexpected statistics")
    for name, fingerprint in info["statistics"].items():
        require(sha(root / name) == fingerprint, f"Changed statistic: {name}")
    return info


def scalar_rows(fields):
    return [dict(metric=k, index=i, value=x) for k, v in fields.items()
            for i, x in enumerate(v if isinstance(v, list) else [v])]


class Bundle:
    def __init__(self, root, stage):
        self.root = root / stage
        self.root.mkdir(parents=True, exist_ok=False)
        self.sources = {}
        self.settings = {}

    def track(self, name, path):
        value = sha(path)
        require(self.sources.setdefault(name, value) == value, f"Input drift: {name}")
        return path

    def write(self, name, rows):
        rows = list(rows)
        require(rows, f"Empty statistic: {name}")
        with (self.root / (name + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                require(row.keys() == rows[0].keys(), "Inconsistent fields")
                writer.writerow(row)

    def finish(self, checks):
        root = Path(__file__).resolve().parents[1]
        modules = {Path(m.__file__).resolve() for k, m in sys.modules.copy().items()
                   if k.startswith("kneeoa.") and getattr(m, "__file__", None)}
        modules.add(Path(__file__).with_name("__main__.py"))
        info = dict(stage=self.root.name, protocol=PORTABLE_SHA256,
                    sources=self.sources, settings=self.settings, comparison=checks,
                    code={str(p.relative_to(root)): sha(p) for p in modules if p.is_relative_to(root)},
                    statistics={p.name: sha(p) for p in self.root.glob("*.csv")})
        with (self.root / "manifest.json").open("x") as stream:
            json.dump(info, stream, indent=2, sort_keys=True, allow_nan=False)
        verify(self.root)
