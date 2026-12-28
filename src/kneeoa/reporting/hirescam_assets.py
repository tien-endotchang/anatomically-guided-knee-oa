"""Install a verified positive HiResCAM release into the classification proof."""
import shutil

from kneeoa.explainability.release import FILES, verify
from kneeoa.methods.ours.p0 import sha


def integrate(root, out, oai, models, hashes):
    info = verify(root)
    if (info["h5_sha256"] != sha(oai) or
            info["scheme_sha256"] != sha(models["tiulpin2018/kl"] / "oai/metrics.json")):
        raise ValueError("HiResCAM and classification must use the same OAI and Scheme C inputs")
    # The calling manuscript builder verifies both P0 archives against their locked inventory.
    hashes["hirescam/manifest.json"] = sha(root / "manifest.json")
    for name in FILES:
        if name == "Review.tex":
            continue
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise ValueError(f"Conflicting manuscript output {name}")
        shutil.copyfile(root / name, dest)
        if sha(dest) != info["artifacts"][name]:
            raise ValueError(f"Artifact changed during copy: {name}")
        hashes["hirescam/" + name] = info["artifacts"][name]
    return dict(method=info["method"], metrics=info["metrics"], backend=info["backend"],
                clean_key=info["clean_key"], display=info["display"])
