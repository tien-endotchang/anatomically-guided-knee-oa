"""Build private author assets from validated statistical bundles."""

import json
import shutil
from pathlib import Path

from kneeoa.methods.ours.p0 import read, sha
from kneeoa.numerics.bundle import paths, require, verify
from kneeoa.numerics.reference import INVENTORY, check
from kneeoa.numerics.resampling import DRAWS

from .inventory import FIGURES, TABLES, paper_assets
from .tables import LAYOUT, render
from .values import collect

STAGES = ("kl", "oarsi", "cohort", "loss", "grid", "coverage", "quantus", "geometry")
MATRICES = ["4", "5", "S1", "S2"]
PANELS = ["1", "2a", "2b", "2c", "2d", "3a", "3b", "6", "7a", "7b"]


def statistics(root, reference=None):
    inventory = read(INVENTORY)["artifacts"]
    require(
        {p.parent.name for p in root.glob("*/manifest.json")} == set(STAGES),
        "Missing or extra numerical stages",
    )
    require(
        {str(p.relative_to(root)) for p in root.glob("*/*.csv")}
        == {v["stage"] + "/" + k for k, v in inventory.items()},
        "Wrong aggregate inventory",
    )
    shared = {}
    digests = {}
    for name in STAGES:
        bundle = verify(root / name)
        mode = bundle["settings"].get("refit")
        require(shared.setdefault("refit",mode) == mode, "Mixed refit and paper statistics")
        require(not reference or mode is None, "Refits cannot certify the paper reference")
        if name in ("kl", "grid", "coverage", "quantus"):
            require(
                bundle["settings"].get("draws") == DRAWS,
                f"Unexpected participant draw count in {name}",
            )
        require(
            set(bundle["statistics"])
            == {k for k, v in inventory.items() if v["stage"] == name},
            "Wrong export set",
        )
        for key, digest in bundle["sources"].items():
            require(
                shared.setdefault(key, digest) == digest,
                f"Inconsistent sources in {name}",
            )
        if reference:
            check(root / name, reference, name)
        digests[name] = sha(root / name / "manifest.json")
    require(
        shared["oarsi"] == sha(root / "oarsi/oarsi_classification.csv"),
        "Stale cohort comparisons",
    )
    return digests


def expected(action, extra):
    files = set()
    if action in ("tables", "all"):
        files.update(f"tables/Table_{n}.tex" for n in TABLES)
        files.add("data/values.json")
    if action in ("matrices", "figures", "all"):
        files.update(f"figures/Figure_{n}.pdf" for n in MATRICES)
        if extra:
            files.add("figures/Figure_4_all.pdf")
    if action in ("figures", "all"):
        files.update(f"figures/Figure_{n}.pdf" for n in PANELS)
        files.update(
            f"figure1/{name}"
            for name in (
                "radiograph_bf74.png",
                "joint_smoothed_bf74.png",
                "radiograph.png",
                "joint_smoothed.png",
                "joint_unsmoothed.png",
                "landmarks.csv",
                "measurements.npz",
                "landmarks.svg",
                "patches.svg",
                "overlays.svg",
                "Figure_1.pdf",
                "Figure_1.svg",
            )
        )
        files.update(
            f"figure1/{folder}/{i:02}.png"
            for folder in ("patches", "maps", "overlays")
            for i in range(1, 42)
        )
    require(files, "Unknown build")
    return files


def inventory(root, action, extra):
    files = expected(action, extra)
    found = {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p != root / "manifest.json"
    }
    require(files == found, "Incomplete or unexpected asset inventory")
    return {name: sha(root / name) for name in sorted(files)}


def confirm(root, proof=None):
    record = read(root / "manifest.json")
    files = inventory(root, record["action"], record["extra"])
    require(files == record["artifacts"], "Modified author assets")
    if record["action"] == "all":
        require(
            record.get("manuscript_figures")
            == {k: list(v) for k, v in FIGURES.items()},
            "Unexpected manuscript figure order",
        )
    if proof:
        require(not record.get("refit"), "Refits cannot certify the paper proof")
        require(record["action"] == "all", "Proof comparison requires a full build")
        for name in sorted(paper_assets()):
            require(
                name in files
                and (proof / name).is_file()
                and sha(proof / name) == files[name],
                "Proof mismatch in " + name,
            )
    return record


def save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def build(args):
    action, root = args.action, args.out.resolve()
    require(not root.exists(), "Choose a fresh output directory")
    numbers = args.numbers.resolve()
    require(not root.is_relative_to(numbers), "Keep outputs separate from statistics")
    record = {
        "action": action,
        "manuscript_figures": FIGURES,
        "extra": args.extra,
        "sources": statistics(numbers, args.reference),
    }
    refit = verify(numbers / "kl")["settings"].get("refit")
    if refit:
        require(action in ("tables","matrices"), "Private proof panels require paper mode")
        record["refit"] = refit
    root.mkdir(parents=True, exist_ok=False)
    if action in ("tables", "all"):
        values = collect(numbers, refit=bool(refit))
        (root / "data").mkdir()
        save(root / "data/values.json", values)
        layout = args.layout or LAYOUT
        render(values, root / "tables", layout)
        if refit:
            note = root / "tables/Table_S5.tex"
            text = note.read_text().replace("Both faithfulness intervals include zero in the KL 2--4 subset. ", "")
            note.write_text(text)
        record["layout"] = {p.name: sha(p) for p in layout.glob("Table_*.tex")}
    if action in ("matrices", "figures", "all"):
        from .drawing import register
        from .matrices import Matrices

        record["fonts"] = register(args.fonts)
        folder = root / "figures"
        folder.mkdir()
        Matrices(folder).render(numbers, args.extra)
    if action in ("figures", "all"):
        from .attribution import Attribution
        from .diagrams import Diagrams, parts
        from .examples import recover
        from .overview import draw_overview

        panels = recover(paths(args.config), args.images, numbers)
        diagrams = Diagrams(folder)
        diagrams.draw2(panels)
        diagrams.draw3(panels)
        parts(panels, root / "figure1")
        draw_overview(root / "figure1", root / "figure1/Figure_1.pdf")
        shutil.copyfile(root / "figure1/Figure_1.pdf", folder / "Figure_1.pdf")
        attribution = Attribution(folder)
        attribution.draw6(panels)
        attribution.draw7(panels)
    require(
        record["sources"] == statistics(numbers),
        "Numerical inputs changed during export",
    )
    record["implementation"] = {
        p.name: sha(p) for p in Path(__file__).parent.glob("*.py")
    }
    record["artifacts"] = inventory(root, action, args.extra)
    save(root / "manifest.json", record)
    return confirm(root)
