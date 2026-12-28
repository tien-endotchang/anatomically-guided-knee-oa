"""Two cohorts, nine single networks, five within-fit ensembles."""
import numpy as np

from kneeoa.evaluation.cohorts import verify
from kneeoa.evaluation.paired_qwk import bootstrap
from .archives import MODELS, FOLDS, load, prediction, roots, check_mil
from .bundle import require

DRAWS = 10000
SEED = 20261216


def scores(matrix):
    n = matrix.sum()
    require(n > 0, "No graded knees")
    rows, cols = matrix.sum(1), matrix.sum(0)
    distances = np.subtract.outer(np.arange(len(rows)), np.arange(len(rows))) ** 2
    obs = (matrix * distances).sum() / n
    exp = (np.outer(rows, cols) * distances).sum() / n**2
    require(exp > 0 and rows[0] > 0, "Undefined QWK or grade-0 recall")
    f1 = np.divide(2 * matrix.diagonal(), rows + cols, where=(rows + cols) > 0,
                   out=np.zeros(len(rows)))
    return dict(accuracy=100 * matrix.trace() / n, f1=100 * (rows @ f1) / n,
                qwk=100 * (1 - obs / exp), observed_mse=obs, expected_mse=exp,
                kl0_recall=100 * matrix[0, 0] / rows[0],
                one_grade_error=100 * matrix[distances == 1].sum() / n,
                two_plus_error=100 * matrix[distances >= 4].sum() / n)


def summarize(records):
    return {k + suffix: fn([r[k] for r in records])
            for k in records[0] for suffix, fn in (("_mean", np.mean), ("_sd", np.std))}


def comparisons(ds, ids, y, predictions, means):
    names = {"kl_seed42": "ours/kl", "kl_oarsi_seed42": "ours/kl_oarsi",
             "kl_ensemble": "kl_ensemble", "kl_oarsi_ensemble": "kl_oarsi_ensemble",
             "Tiulpin2018_ensemble": "tiulpin2018/kl"}
    k, j, ke, je, t = names
    people = np.array([i[:-2] for i in ids])
    for a, b in ((j, k), (je, ke), (ke, k), (je, j), (ke, t), (je, t)):
        x = np.vstack([predictions[names[b]], predictions[names[a]]]).astype(float)
        lo, hi = 100 * bootstrap(people, y.astype(float), x, DRAWS, SEED)
        yield dict(cohort=ds, first=a, minus=b, participants=len(set(people)), knees=len(y),
                   delta_points=means[names[a]] - means[names[b]], lower95=lo, upper95=hi,
                   draws=DRAWS, seed=SEED)


OUR_MODELS = {
    "ours/kl": "KL-only", "ours/kl_oarsi": "Joint",
    "kl_ensemble": "KL-only (3)", "kl_oarsi_ensemble": "Joint (3)",
}


def standardize(oai, most):
    """Change only the reference-grade mixture. Preserve conditional predictions."""
    for matrix in (oai, most):
        require(matrix.shape == (5, 5) and np.isfinite(matrix).all()
                and (matrix >= 0).all() and (matrix.sum(1) > 0).all(),
                "Invalid counts or absent reference grade")
    target, source = [m.sum(1) / m.sum() for m in (oai, most)]
    ratio = target / source
    adjusted = most * ratio[:, None]
    np.testing.assert_allclose(adjusted.sum(1) / most.sum(), target, atol=1e-14, rtol=0)
    return adjusted, target, source, ratio


def agreement(counts, out):
    """Post hoc sensitivity analysis for the note under supplementary Figure S1."""
    rows, by_fit, summary = [], [], []
    proportions = None
    for key, label in OUR_MODELS.items():
        for ds in ("oai", "most"):
            for fit in FOLDS:
                for g, row in enumerate(counts[key, ds, fit]):
                    rows.append(dict(model=label, cohort=ds, fit=fit, reference=g,
                                     **{f"n{i}": n for i, n in enumerate(row)}))
        records = {}
        for fit in FOLDS:
            oai, most = (counts[key, ds, fit] for ds in ("oai", "most"))
            adjusted, target, source, ratio = standardize(oai, most)
            if proportions is None:
                proportions = np.column_stack((target, source, ratio))
            np.testing.assert_array_equal(proportions, np.column_stack((target, source, ratio)))
            for ds, ref, tag, matrix in (("oai", "oai", "OAI", oai),
                                         ("most", "most", "MOST", most),
                                         ("most", "oai", "MOST_standardized", adjusted)):
                result = scores(matrix)
                by_fit.append(dict(model=label, cohort=ds, grade_distribution=ref, fit=fit,
                                   accuracy_pct=result["accuracy"], qwk_x100=result["qwk"]))
                for metric, suffix in (("accuracy", "acc"), ("qwk", "qwk")):
                    records.setdefault(f"{tag}_{suffix}", []).append(result[metric])
        summary.append(dict(model=label, **{k: np.mean(v) for k, v in records.items()}))
    out.write("kl_confusion_by_fit", rows)
    out.write("kl_grade_weights", (dict(grade=i, oai=a, most=b, weight=w)
                                   for i, (a, b, w) in enumerate(proportions)))
    out.write("kl_by_fit", by_fit)
    out.write("kl_summary", summary)
    out.settings["standardization"] = "MOST rows to OAI test reference mix, within fit"


def run(config, out):
    counts = {}
    paths = roots(config, out)
    specs = {m.key: m.specification() for m in MODELS}
    folds, summaries, pooled, paired = [], [], [], []
    for ds in ("oai", "most"):
        ids = None
        preds, means = {}, {}
        for i, model in enumerate(MODELS, 1):
            key = model.key
            matrices, records, preds[key] = [], [], []
            for fold in FOLDS:
                name = f"test_pred_fold{fold}.npz"
                data = load(paths[key] / ds / name, f"{key}/{ds}/{fold}", out, ids)
                if ids is None:
                    ids, y = data["ids"], data["true_kl"]
                    verify(ds, "kl", ids, y)
                pred = prediction(data, "kl", y)
                if key.endswith("_ensemble"):
                    task = key.removesuffix("_ensemble")
                    single = load(paths["ours/" + task] / ds / name, f"ours/{task}/{ds}/{fold}", out, ids)
                    check_mil(config, out, ds, task, fold, single, data, ["kl"])
                preds[key].append(pred)
                matrix = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5)
                if key in OUR_MODELS:
                    counts[key, ds, fold] = matrix
                matrices.append(matrix)
                records.append(scores(matrix))
                info = dict(dataset=ds, table_row=i, model=model.title,
                            members=len(model.parameters), knees=len(ids))
                folds.append(dict(**info, fold=fold, **records[-1]))
            stats = summarize(records)
            summaries.append(dict(**info, **stats))
            means[key] = stats["qwk_mean"]
            for col, metric in (("Accuracy", "accuracy"), ("Weighted_F1", "f1"), ("QWK", "qwk")):
                for suffix in ("_mean", "_sd"):
                    specs[key][ds.upper() + "_" + col + suffix] = stats[metric + suffix]
            for y0, row in enumerate(sum(matrices)):
                for yp, count in enumerate(row):
                    pooled.append(dict(**info, truth=y0, prediction=yp, grade_n=row.sum() // 5,
                                       five_fit_count=count, row_pct=100 * count / row.sum()))
        paired.extend(comparisons(ds, ids, y, preds, means))
    agreement(counts, out)
    out.write("kl_classification", specs.values())
    out.write("kl_confusion", pooled)
    out.write("kl_paired", paired)
    out.write("kl_error_by_fold", folds)
    out.write("kl_error_summary", summaries)
    out.settings.update(draws=DRAWS, seed=SEED, sd_ddof=0, unit="participant")
