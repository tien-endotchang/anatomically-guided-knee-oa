"""Native Table IV plus coverage sensitivity. Intersection never changes map scaling."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from kneeoa.explainability import anatomy, statistics as st, workflow
from kneeoa.explainability.geometry import REGIONS, outcomes
from .bundle import require
from .resampling import DRAWS, contrast, correlations
from .cache import inputs


def intersect(projection):
    _, _, _, _, med, regional, a, b, mil, ti = projection
    both = a & b
    masks = np.vstack((med, ~med, regional))
    counts = np.stack([np.r_[v.sum(), (masks & v).sum(1)] for v in (a, b, both)], axis=1)
    require((counts[:, 2] > 0).all(), "Empty intersection in a scoring region")
    means = []
    for visible, values in ((a, mil), (b, ti)):
        selected = values[both[visible]].reshape(int(both.sum()), -1, 5).mean(-1)
        means.append(np.stack([selected[mask].mean(0) for mask in masks[:, both]]))
    common = np.concatenate(means, axis=1)
    require(np.isfinite(common).all() and common.min() >= 0 and common.max() <= 1.0000001,
            "Invalid common coverage values")
    return common, counts


def area_rows(group, counts, people):
    for j, reg in enumerate(("total", "medial", "lateral", *REGIONS)):
        a, b, c = counts[:, j, :].T
        for label, den in (("MIL", a), ("Tiulpin 2018", b), ("union", a+b-c)):
            low, q1, median, q3, high = np.percentile(100*c/den, [0, 25, 50, 75, 100])
            yield dict(group=group, region=reg, denominator=label, knees=len(a), people=len(set(people)),
                       minimum=low, q25=q1, median=median, q75=q3, maximum=high,
                       pixel_weighted_pct=100*c.sum()/den.sum())


def analyze(grade, aux, people, native, common, counts, out):
    endpoints = list(outcomes(grade, aux))
    endpoints += [(h, v, v != -999) for h, v in zip(REGIONS, aux[:, anatomy.REGION_ORDER].T)]
    main, contrasts, scaling, areas, estimates, pairs = [], [], [], [], [], []
    for group, take in st.groups(grade).items():
        areas.extend(area_rows(group, counts[take], people[take]))
        for j, (feature, y, valid) in enumerate(endpoints):
            mask = take & valid
            info = dict(group=group, panel="compartment" if j < 2 else "regional", feature=feature,
                        knees=mask.sum(), people=len(set(people[mask])))
            # Same participant resamples for all models, scales and coverage rules.
            values = [v[:, 0] - v[:, 1] if j < 2 else v[:, j] for v in (native, common)]
            x = np.column_stack([v[mask].reshape(mask.sum(), -1) for v in values])
            draws = np.stack(list(correlations(x.T, y[mask], people[mask])))
            rho, restricted = draws[:9].reshape(3, 3, -1), draws[9:]
            row, sensitivity = info.copy(), info.copy()
            for s, rule in enumerate(workflow.SCALES):
                for i, model in enumerate(anatomy.SHORT):
                    row[f"{model}_{rule}"] = rho[i, s, 0]
                for a, b in st.PAIRS:
                    contrasts.append(dict(**info, rule=rule, model_a=workflow.MODELS[a],
                                          model_b=workflow.MODELS[b], **contrast(rho[a, s], rho[b, s])))
            main.append(row)
            for i, model in enumerate(workflow.MODELS):
                for a, b in ((1, 0), (2, 0), (1, 2)):
                    label = workflow.SCALES[a] + "-" + workflow.SCALES[b]
                    scaling.append(dict(**info, model=model, contrast=label,
                                        **contrast(rho[i, a], rho[i, b])))
                sensitivity[anatomy.SHORT[i] + "_native"] = rho[i, 0, 0]
                sensitivity[anatomy.SHORT[i] + "_common"] = restricted[i, 0]
            estimates.append(sensitivity)
            for a, b in st.PAIRS:
                pair = dict(**info, model_a=workflow.MODELS[a], model_b=workflow.MODELS[b])
                for name, left, right in (("native", rho[a, 0], rho[b, 0]),
                                          ("common", restricted[a], restricted[b]),
                                          ("shift", restricted[a]-restricted[b], rho[a, 0]-rho[b, 0])):
                    record = contrast(left, right)
                    require(np.isfinite(list(record.values())).all(), "Undefined coverage contrast")
                    pair.update({name+"_"+k: v for k, v in record.items()})
                pairs.append(pair)
    out.write("anatomical_correlations", main)
    out.write("anatomical_contrasts", contrasts)
    out.write("anatomical_scaling", scaling)
    out.write("coverage_rho", estimates)
    out.write("coverage_paired", pairs)
    out.write("coverage_area", areas)


def run(config, out):
    cv2.setNumThreads(1)
    private, data, key, _ = inputs(config, out, "anatomy")
    maps, _ = workflow.load_clean(private, key, data["ids"])
    indices = np.flatnonzero(data["grade"] >= 2)
    grade, aux, people = (data[k][indices] for k in ("grade", "aux", "person"))
    require((len(indices), len(set(people))) == (786, 524), "Wrong KL 2-4 cohort")

    def project(i):
        projection = anatomy.grid(data, maps, i)
        return anatomy.native_scores(projection), *intersect(projection)

    with ThreadPoolExecutor(2) as pool:
        native, common, counts = [np.stack(t) for t in zip(*pool.map(project, indices))]
    with np.load(out.track("native", private / "anatomy.npz")) as f:
        require(np.array_equal(f["ids"], data["ids"][indices]), "Wrong native selection")
        np.testing.assert_allclose(native, f["scores"], rtol=0, atol=1e-12)
    out.settings.update(seed=20261225, draws=DRAWS, native_values=native.size,
                        min_intersection=int(counts[:, :, 2].min()))
    analyze(grade, aux, people, native, common, counts, out)
