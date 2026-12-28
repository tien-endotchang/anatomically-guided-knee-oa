"""Whole-knee D2 perturbations for the four primary Quantus outcomes."""
from functools import lru_cache
from importlib.metadata import version

import numpy as np
import quantus
import torch
from scipy.ndimage import uniform_filter
from torch.nn import functional as F

from .fingerprint import implementation
from .sampling import METRICS, batch_size, random_batches
from .models import load_ensemble, load_ours

from .cam import branch_cam, branch_grid, knee_scale, positive, resize_bag
from .workflow import FOLDS, PRIMARY, TASKS, available, save_block, verify_block


class Bag:
    """Fast P0 forward. Freeze the prefix only up to the attribution layer."""
    paired = False

    def __init__(self, cfg, cv, task, fold, device):
        net, tr = load_ours(cfg["ours"] / task / "train", cv, task, fold,
                            "cpu", PRIMARY[task], "per_knee")
        self.net = net.to(device).eval().requires_grad_(False)
        self.mean, self.sd = tr.mean.item(), tr.std.item()
        self.fe = net.patch_feature_extractor
        self.head = net.classifier if task == "kl" else net.oai_heads.head_0
        self.device = device

    @torch.no_grad()
    def features(self, x):
        n = len(x)
        z = ((x.to(self.device) - self.mean) / self.sd).reshape(-1, 1, 16, 16)
        for block in (self.fe.conv_block1, self.fe.conv_block2, self.fe.conv_block3[:2]):
            for layer in block:
                if isinstance(layer, torch.nn.BatchNorm2d):
                    if layer.eval_bn != "per_knee":
                        raise ValueError("Expected P0 per-knee BN")
                    # One group per channel. Each moment spans all 41 patches of one knee.
                    c, h, w = z.shape[1:]
                    u = z.reshape(n, 41, c, h, w).transpose(1, 2).contiguous()
                    u = F.group_norm(u, c, layer.weight, layer.bias, layer.eps)
                    z = u.transpose(1, 2).reshape(n * 41, c, h, w)
                else:
                    z = layer(z)
        return z

    def run(self, x, targets=()):
        a = self.features(x).detach().requires_grad_(bool(targets))
        embeddings = self.fe.fc(self.fe.conv_block3[2:](a).flatten(1)).view(-1, 41, 128)
        z = self.head(self.net.aggregator(embeddings)[1])
        cams = []
        for i, y in enumerate(targets):
            g, = torch.autograd.grad(z.gather(1, y[:, None]).sum(), a,
                                     retain_graph=i + 1 < len(targets))
            cams.append(positive(a.detach(), g).view(-1, 41, 4, 4))
        return z.detach().cpu(), torch.stack(cams, 1).cpu() if cams else None


class Scheme:
    """Shared branch in eval mode, with exact class derivatives at the GAP input."""
    paired = True

    def __init__(self, cfg, cv, task, fold, device):
        self.device = device
        self.nets, (self.mean, self.sd) = load_ensemble(cfg["scheme"], cv, fold, device)
        for net in self.nets:
            net.requires_grad_(False).to(memory_format=torch.channels_last)

    @torch.no_grad()
    def run(self, x, targets=()):
        n = len(x)
        u = ((x - self.mean) / self.sd).to(self.device).reshape(n * 2, 1, 128, 128)
        u = u.contiguous(memory_format=torch.channels_last)
        scores, maps = [], []
        for net in self.nets:
            features = net.branch(u)
            scores.append(net.classifier(net.pool(features).reshape(n, 512)))
            if targets:
                pair = features.contiguous().reshape(n, 2, 256, 10, 10)
                maps.append(torch.stack([branch_cam(net, pair, y) for y in targets], 1))
        return sum(scores).cpu(), torch.stack(maps).mean(0).cpu() if maps else None


@lru_cache(maxsize=2)
def masks(paired, block, n, total):
    size, budget = (32768, 816) if paired else (10496, 256)
    def draw(rng, length):
        return np.stack([rng.choice(size, budget, replace=False) for _ in range(length)])
    rng = random_batches(463, block, n, total if paired else None, draw)
    return np.stack([next(rng) for _ in range(100)]).astype(np.uint16)


def noise(x, paired, block, total):
    gen = random_batches(43, block, len(x), total if paired else None,
                         lambda rng, n: rng.uniform(-0.005, 0.005, (n, *x.shape[1:])))
    for _ in range(10):
        yield torch.from_numpy((x.numpy() + next(gen)).astype(np.float32).clip(0, 1))


def forward_block(engine, x, target, positions, block, total):
    """Target is selected once by the unperturbed reference fit, including on accelerators."""
    n = len(x)
    y = torch.tensor(target, dtype=torch.long, device=engine.device)
    clean, base = engine.run(x, [(y + j) % 5 for j in range(5)])
    count = 1 if engine.paired else 2
    noisy = []
    draws = noise(x, engine.paired, block, total)
    for _ in range(10 // count):
        z = torch.cat([next(draws) for _ in range(count)])
        _, heat = engine.run(z, [y.repeat(count)])
        noisy.extend(heat[:, 0].split(n))
    masked = []
    for start in range(0, 100, count):
        batch = x.flatten(1)[None].expand(count, -1, -1).clone()
        slots = torch.from_numpy(positions[start:start + count].astype(np.int64))
        batch.scatter_(2, slots, float(engine.mean))
        z, _ = engine.run(batch.reshape(-1, *x.shape[1:]))
        masked.append(z.reshape(count, n, 5))
    return clean.numpy(), torch.cat(masked).numpy(), torch.cat([base, torch.stack(noisy, 1)], 1).numpy()


def ssim(x, y):
    """Vectorized skimage SSIM with independent 7x7 windows on each native plane."""
    def avg(v):
        return uniform_filter(v, size=7, axes=(-2, -1))
    a, b = avg(x), avg(y)
    vx, vy = (avg(x*x) - a*a) * (49/48), (avg(y*y) - b*b) * (49/48)
    xy = (avg(x*y) - a*b) * (49/48)
    score = ((2*a*b + 0.0001) * (2*xy + 0.0009)) / ((a*a + b*b + 0.0001) * (vx + vy + 0.0009))
    return score[..., 3:-3, 3:-3].mean(axis=(-1, -2, -3), dtype=np.float64)


def pearson(mass, drop):
    x, y = mass.astype(float), drop.astype(float)
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    valid = (np.ptp(mass, axis=1) > 0) & (np.ptp(drop, axis=1) > 0)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return np.divide((x*y).sum(1), denom, out=np.full(len(x), np.nan), where=valid)


def grid(raw, paired):
    t = torch.from_numpy(raw)
    if paired:
        return branch_grid(t).numpy()
    return knee_scale(resize_bag(t.reshape(-1, 4, 4))).numpy()


def score_block(paired, y, positions, clean, masked, raw):
    """Return only the four primary scores. Index 0 is clean, 1:5 other classes, 5:15 noise."""
    ix = np.arange(len(y))
    if raw.shape[:2] != (len(y), 15) or masked.shape != (100, len(y), 5):
        raise ValueError("Unexpected perturbation dimensions")
    if not all(np.isfinite(t).all() for t in (clean, masked, raw)):
        raise ValueError("Nonfinite Quantus inputs")
    drop = (torch.from_numpy(clean).softmax(-1)[ix, y] -
            torch.from_numpy(masked).softmax(-1)[:, ix, y]).numpy().T
    base = grid(raw[:, 0], paired)
    heat = base.reshape(len(y), -1)
    mass = heat[ix[:, None, None], positions.transpose(1, 0, 2)].sum(-1)
    gini = quantus.Sparseness(normalise=False, disable_warnings=True).evaluate_batch(None, base.copy())
    similarity = np.mean([ssim(base, grid(raw[:, i], paired)) for i in range(1, 5)], axis=0)
    norm = np.linalg.norm(heat, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        changes = [np.linalg.norm(grid(raw[:, i], paired).reshape(heat.shape) - heat, axis=1) / norm
                   for i in range(5, 15)]
    scores = np.stack([gini, pearson(mass, drop), np.mean(changes, axis=0), similarity], axis=1)
    scores[norm == 0] = np.nan
    return scores


def identity(key, fingerprint, device, task, fold, block):
    return [implementation("perturb"), key, fingerprint, device, task, fold, block, list(METRICS)]


def check_maps(current, expected, paired):
    # Empirical CPU vs MPS guardrails from the independent 902-radiograph replay.
    # Log local maxima even when the relative error over the entire knee is small.
    error = np.abs(current - expected).reshape(len(current), -1)
    absolute = error.max(1)
    scale = np.linalg.norm(expected.reshape(len(current), -1), axis=1)
    relative = np.linalg.norm(error, axis=1) / np.maximum(scale, 1e-20)
    maximum, norm = (0.0001, 0.0001) if paired else (0.05, 0.03)
    if (not np.isfinite(relative).all() or absolute.max() > maximum or relative.max() > norm):
        raise ValueError(f"Check clean maps against CPU: max {absolute.max()}, relative {relative.max()}")
    return absolute, relative


def blocks(cfg, cv, data, private, key, device, *, pilot=False):
    """Fold-local blocks can resume only under the same clean graph and perturbation protocol."""
    if version("quantus") != "0.6.0":
        raise ValueError("Install the pinned Quantus version")
    count = len(data["ids"])
    root = private / ("pilot" if pilot else "perturbations")
    root.mkdir(exist_ok=True)
    for f in ([1] if pilot else FOLDS):
        file = private / f"clean{f}.npz"
        fingerprint = verify_block(file, [key, f])
        with np.load(file) as z:
            np.testing.assert_array_equal(z["ids"], data["ids"])
            for task in TASKS:
                paired = task == "tiulpin"
                engine = None
                batch = batch_size(task)
                targets = z[task + "_target"]
                clean_maps = z[task + "_map"]
                reference = z[task + "_logits"]
                for i, first in enumerate(range(0, batch if pilot else count, batch)):
                    path = root / f"{task}_{f}_{i:03}.npz"
                    binding = identity(key, fingerprint, device, task, f, i)
                    if available(path, binding):
                        continue
                    if engine is None:
                        engine = (Scheme if paired else Bag)(cfg, cv, task, f, device)
                    sl = slice(first, first + batch)
                    x = torch.from_numpy(data["ti" if paired else "mil"][sl]).float() / 255
                    y = targets[sl]
                    positions = masks(paired, i, len(y), count)
                    logits, perturbed, raw = forward_block(engine, x, y, positions, i, count)
                    np.testing.assert_allclose(logits, reference[sl], atol=0.002, rtol=1e-5)
                    expected = grid(clean_maps[sl], True) if paired else clean_maps[sl]
                    drift, rel = check_maps(grid(raw[:, 0], paired), expected, paired)
                    scores = score_block(paired, y, positions, logits, perturbed, raw)
                    save_block(path, binding, ids=data["ids"][sl], target=y, scores=scores,
                               local_class=logits.argmax(1), cam_error=drift, relative_error=rel)
                    if i % 10 == 0:
                        print(f"Quantus fold {f}, {task}, block {i+1}", flush=True)
                print(f"Verified {task} fold {f}", flush=True)
