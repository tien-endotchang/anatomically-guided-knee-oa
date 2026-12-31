"""Device selection and seed-42 logit records for independent MIL runs."""

import numpy as np
import torch

from kneeoa.evaluation import most_joint
from kneeoa.evaluation.most_oarsi import ATOL

from .inference_k_fold import predict
from .model import HEADS
from .p0 import PRIMARY, read, sha

FORMAT = "mil-single-pass-v1"
DEVICES = ("auto", "cpu", "cuda")


def add_device(parser):
    parser.add_argument(
        "--mil-inference-device", choices=DEVICES, default="auto",
        help="MIL grading only. Auto uses CUDA when available, otherwise CPU.",
    )


def resolve(device):
    if device not in DEVICES:
        raise ValueError(f"Unknown MIL inference device: {device}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for MIL inference but unavailable")
    return device


def runtime(device):
    return dict(device=device, batch=16, torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if device == "cuda" else None)


def matches_runtime(meta, expected):
    fields = ("device", "batch", "torch", "cuda", "gpu")
    return all(k in meta and k in expected and meta[k] == expected[k] for k in fields)


def capture(model, loader, device, task, missing):
    """Run each bag once. Use the same CPU logits for probabilities and seed sums."""
    heads = ("kl",) if task == "kl" else tuple(HEADS)
    chunks = {h: [] for h in heads}

    def forward(bags):
        outputs, *other = model(bags)
        if torch.is_tensor(outputs):
            outputs = {"kl": outputs}
        if set(outputs) != set(heads):
            raise ValueError("Unexpected MIL output heads")
        for h, z in outputs.items():
            chunks[h].append(z.cpu())
        return {h: parts[-1] for h, parts in chunks.items()}, *other

    rows, scores = predict(forward, loader, device, missing)
    logits = {h: torch.cat(parts) for h, parts in chunks.items()}
    check(rows, logits, heads)
    return rows, scores, logits


def check(rows, logits, heads):
    ids = rows["ids"]
    if (ids.ndim != 1 or ids.dtype.kind != "U" or not len(ids)
            or len(np.unique(ids)) != len(ids) or set(logits) != set(heads)):
        raise ValueError("Invalid MIL IDs or heads")
    for h, z in logits.items():
        if (z.shape != (len(ids), HEADS[h]) or z.dtype != torch.float32
                or not torch.isfinite(z).all()):
            raise ValueError(f"Invalid MIL logits for {h}")
        if "true_" + h in rows:
            p = z.softmax(1).numpy()
            saved = rows["prob_" + h]
            if (p.shape != saved.shape or not np.allclose(p, saved, atol=ATOL, rtol=0)
                    or not np.array_equal(p.argmax(1), rows["pred_" + h])
                    or not np.array_equal(saved.argmax(1), rows["pred_" + h])):
                raise ValueError(f"MIL predictions disagree with logits for {h}")


def record(directory, train, task, fold):
    return dict(
        fold=fold,
        checkpoint=sha(train / f"best_model_{PRIMARY[task]}_kappa_fold{fold}.pth"),
        normalization=sha(train / f"mean_std_train_patches_fold{fold}.npy"),
        reference=sha(directory / f"test_pred_fold{fold}.npz"),
        logits=sha(directory / f"mil_logits/fold{fold}.npz"),
    )


def save(directory, train, task, fold, rows, logits):
    # The parent evaluation directory is published atomically once all folds pass.
    dest = directory / "mil_logits"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f"fold{fold}.npz", ids=rows["ids"],
                        **{h: z.numpy() for h, z in logits.items()})
    return record(directory, train, task, fold)


def load(directory, task, fold, ids):
    """Read one verified primary fold in its original order, including the MOST joint export."""
    with np.load(directory / f"test_pred_fold{fold}.npz", allow_pickle=False) as data:
        rows = dict(data)
    if not np.array_equal(rows["ids"], ids):
        raise ValueError("Wrong seed-42 knee order")
    if task == "kl_oarsi" and directory.name == "most":
        logits = most_joint.load(directory, fold, rows["ids"], rows["true_kl"])
    else:
        with np.load(directory / f"mil_logits/fold{fold}.npz", allow_pickle=False) as data:
            if not np.array_equal(data["ids"], ids):
                raise ValueError("Wrong seed-42 logit order")
            logits = {h: torch.from_numpy(data[h]) for h in data.files if h != "ids"}
        check(rows, logits, HEADS if task == "kl_oarsi" else ("kl",))
    return rows, logits


def verify(directory, train, inputs):
    """Check sidecars through the metrics file bound by completed.json."""
    report = read(directory / "metrics.json")
    task = inputs["task"]
    if (inputs.get("mil_format") != FORMAT or inputs.get("device") not in ("cpu", "cuda")
            or inputs.get("batch") != 16 or not matches_runtime(report, inputs)
            or any(report.get(k) != v for k, v in inputs.items())):
        raise ValueError("Expected matching single-pass MIL predictions and device")
    if task == "kl_oarsi" and inputs["dataset"] == "most":
        meta = most_joint.verify(directory, "s42", inputs["protocol"], inputs["h5_sha256"],
                                 [most_joint.mil_source(train, f) for f in most_joint.FOLDS])
        if not matches_runtime(meta, inputs):
            raise ValueError("Changed MOST seed-42 runtime")
    else:
        expected = {f"fold{f}.npz" for f in most_joint.FOLDS}
        if ({p.name for p in (directory / "mil_logits").glob("*.npz")} != expected
                or report.get("mil_logits") != [record(directory, train, task, f)
                                                for f in most_joint.FOLDS]):
            raise ValueError("Changed or missing seed-42 logits")


def check_member(directory, member, task, fold, ids):
    """Require an exact copy of the primary rows and raw logits, even at a tie."""
    rows, logits = load(directory, task, fold, ids)
    for h in logits:
        if "true_" + h in rows:
            rows["logits_" + h] = logits[h].numpy()
    if set(member) != set(rows) or any(not np.array_equal(member[k], v) for k, v in rows.items()):
        raise ValueError("Ensemble member differs from seed-42 primary evaluation")
