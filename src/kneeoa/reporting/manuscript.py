"""Build the classification proof with optional verified HiResCAM and Grid41 results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from kneeoa.config import ROOT
from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.methods.ours.p0 import verify_archive
from kneeoa.evaluation.classification import evaluate
from kneeoa.evaluation.cohorts import distribution
from kneeoa.evaluation.paired_qwk import compare
from .distribution import save_table
from .paper_classification import ORDER, tables, figures, write_csv


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(config):
    raw = json.loads(config.read_text())
    old = {'anatomy', 'pre_bn', 'quantus', 'figure6'} & raw.keys()
    if old:
        raise ValueError(f"Archived attribution settings {sorted(old)} require release 3330fbf. Use hirescam.")

    def resolve(p):
        return (config.parent / p).resolve()

    if set(raw['models']) - set(ORDER):
        raise ValueError('Unexpected model key')
    models = {k: resolve(raw['models'][k]) for k in ORDER if k in raw['models']}
    if len(set(models.values())) != len(models):
        raise ValueError('Each model requires a distinct directory')
    if not set(ORDER[3:]) <= models.keys():
        raise ValueError('Five core model directories required')
    return models, resolve(raw['oai']), resolve(raw['most']), raw


def review(out, stats, missing, pairs, hirescam, *, grid=False):
    text = r"""\documentclass[10pt]{article}
\usepackage{graphicx,amsmath,amssymb}
\usepackage[margin=0.75in]{geometry}
\graphicspath{{figures/}{supplementary/}}
\renewcommand{\thetable}{\Roman{table}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\pagestyle{empty}
\makeatletter
\def\@oddhead{\footnotesize\rightmark\hfil\thepage}
\makeatother
\markright{Knee OA grading \quad / \quad Phase 1 draft \quad / \quad QC v2}
\begin{document}
{\Large\bfseries Knee osteoarthritis grading}\par
{\large P0 classification review}\par
P0 uses per-knee normalization. Table V is pending.
"""
    if hirescam:
        text = text.replace(' Table V is pending.', '').replace(
            'P0 classification review', 'P0 classification and explanation review')
    if missing:
        text += ' Three baseline slots await review.' if len(missing) == 3 else ' Partial baseline coverage.'
    text += r"""
\begingroup
\let\scriptsize\footnotesize
\input{tables/Table_I}
\endgroup
\subsection*{Paired comparison of the two Ours models}
Change in quadratic weighted kappa (QWK), joint minus KL only, in percentage
points. The interval resamples participants with both knees and all five fitted
pairs kept together. It conditions on the fitted models.
\begin{center}
\begin{tabular}{lrrrr}\hline
Cohort & Participants & Mean change & 95\% interval & Nominal $p$\\\hline
"""
    for s in stats:
        p = '---' if s['p'] is None else f"{s['p']:.4g}"
        text += (f"{s['dataset'].upper()} & {s['participants']:,} & {100*s['mean_delta']:+.2f}"
                 f" & [{100*s['ci_low']:+.2f}, {100*s['ci_high']:+.2f}] & {p}" + r'\\'+'\n')
    text += r"""\hline\end{tabular}
\end{center}
The two-sided paired $t$ test uses five fold differences. Shared test knees
and overlapping training sets limit interpretation of its nominal $p$ value.
\subsection*{Fold differences in QWK (percentage points)}
\begin{center}
\begin{tabular}{lrrrrr}\hline
Cohort & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Fold 5\\\hline
"""
    for dataset in ('oai', 'most'):
        values = [f'{100*r[-1]:+.2f}' for r in pairs if r[0] == dataset]
        text += ' & '.join([dataset.upper(), *values]) + r'\\'+'\n'
    text += r"""\hline\end{tabular}
\end{center}
The interval describes test participant sampling, while the paired test uses
variation across fits. These summaries address different sources of variation.
\clearpage
\input{tables/Table_II}
\input{tables/Table_III}
\clearpage
\setcounter{figure}{3}
\input{figures/Figure_4}
\input{figures/Figure_5}
\clearpage
"""
    if hirescam:
        text += r"""\input{tables/Table_IV}
\input{figures/Figure_6}
\clearpage
\input{figures/Figure_7}
\clearpage
\input{tables/Table_V}
\input{tables/Quantus_text}
"""
        if grid:
            text += r"""\clearpage
\subsection*{Patch placement on the OAI test set}
\input{tables/Table_VI}
\input{tables/Grid41_text}
"""
        text += r"""\clearpage
\renewcommand{\thetable}{S\arabic{table}}\setcounter{table}{0}
\renewcommand{\thefigure}{S\arabic{figure}}\setcounter{figure}{0}
\setcounter{topnumber}{5}\renewcommand{\topfraction}{0.98}
\renewcommand{\textfraction}{0.01}
\input{supplementary/Supplement_tables}
\clearpage
"""
        if grid:
            text += r"""\input{supplementary/Table_S10}
\input{supplementary/Table_S11}
\clearpage
\input{supplementary/Table_S12}
\input{supplementary/Table_S13}
"""
    text += r'\end{document}' + '\n'
    (out/'Review.tex').write_text(text)
    for i, caption in [(4, 'KL grading on OAI.'), (5, 'OARSI grading by our joint model on OAI. '
                        'Each panel excludes missing grades for that feature.')]:
        (out/f'figures/Figure_{i}.tex').write_text(
            r'\begin{figure*}[t]\centering'+'\n'+
            r'\includegraphics[width=0.91\textwidth]{Figure_'+str(i)+'.pdf}\n'+
            r'\caption{'+caption+' Counts were pooled across five fits and normalized by reference grade. Row labels give the number of knees per grade in a single test set.}'
            +r'\label{fig:grades'+str(i)+r'}\end{figure*}'+'\n')


def build(config, out, draws, seed, compile_pdf):
    paths, oai, most, options = inputs(config)
    hirescam = None
    if 'hirescam' in options:
        value = options['hirescam']
        if not isinstance(value, str) or not value.strip():
            raise ValueError('hirescam must name a verified release directory')
        hirescam = (config.parent / value).resolve()
    if 'grid41' in options and hirescam is None:
        raise ValueError('Grid41 requires HiResCAM Table V and Supplementary Table S9')
    missing = [k for k in ORDER if k not in paths]
    for task in ('kl', 'kl_oarsi'):
        root = paths['ours/'+task]
        verify_archive(root, task, 'oai')
        verify_archive(root, task, 'most')
    extra = {}
    if 'most_oarsi' in options:
        cfg = options['most_oarsi']
        if (not isinstance(cfg, dict) or set(cfg) != {'table', 'ours', 'tiulpin2020'}
                or not all(isinstance(v, str) and v.strip() for v in cfg.values())):
            raise ValueError('most_oarsi requires table, ours and tiulpin2020 directories')
        extra = {k: (config.parent / v).resolve() for k, v in cfg.items()}
    grid = (config.parent / options['grid41']).resolve() if 'grid41' in options else None
    if any(out.is_relative_to(p) for p in [hirescam, grid, *extra.values(), *paths.values()] if p is not None):
        raise ValueError('Keep output outside input archives')
    out.mkdir(parents=True, exist_ok=False)
    for folder in ('tables', 'figures', 'statistics', 'csv', 'supplementary'):
        (out/folder).mkdir()
    participants = {}
    rows = list(distribution(oai, most, participants=participants))
    save_table(rows, out/'distribution', participants)
    shutil.copyfile(out/'distribution/table_i.csv', out/'csv/Table_I.csv')
    first = (out/'distribution/table_i.tex').read_text()
    (out/'tables/Table_I.tex').write_text(first.replace('{table}[t]', '{table}[ht]'))
    reports, hashes = {}, {}
    for key, root in paths.items():
        reports[key] = {}
        for dataset in ('oai', 'most'):
            directory = root/dataset
            reports[key][dataset] = evaluate(directory, dataset, key.split('/')[-1], check=True)
            for name in ['metrics.json', *(f'test_pred_fold{i}.npz' for i in range(1, 6))]:
                hashes[f'{key}/{dataset}/{name}'] = sha(directory/name)
    (out/'results.json').write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')
    tables(out, reports)
    figures(out, paths, reports)
    revisions = {}
    most_sha = sha(most)
    if extra:
        from .most_assets import integrate
        revisions['most_oarsi'] = integrate(extra, out, hashes, most_sha)
    release = None
    if hirescam:
        from .hirescam_assets import integrate as integrate_hirescam
        release = integrate_hirescam(hirescam, out, oai, paths, hashes)
    if grid is not None:
        from .grid_ablation import build as grid_tables
        revisions['grid41'] = grid_tables(grid, paths, out, hashes)
    stats, rows = [], []
    if paths['ours/kl'].parent != paths['ours/kl_oarsi'].parent:
        raise ValueError('Expected sibling Ours task directories')
    for d in ('oai', 'most'):
        result, pairs = compare(paths['ours/kl'].parent, d, reports, draws, seed)
        stats.append(result)
        rows.extend([d, i, *pair] for i, pair in enumerate(pairs, 1))
    write_csv(out/'statistics/folds.csv', ['dataset', 'fold', 'kl', 'joint', 'delta'], rows)
    write_csv(out/'statistics/paired_comparisons.csv', stats[0].keys(), [s.values() for s in stats])
    review(out, stats, missing, rows, bool(hirescam), grid=grid is not None)
    if compile_pdf:
        subprocess.run(['tectonic', '--only-cached', 'Review.tex'], cwd=out, check=True)
    info = dict(status='draft', selection='P0', pending=(['D5'] if not hirescam else []) +
                ([] if release else ['Table V']) + missing, quantus=release,
                anatomy='P0 positive HiResCAM' if hirescam else None, protocol=PORTABLE_SHA256,
                inputs=hashes, h5={'oai': sha(oai), 'most': most_sha}, draws=draws, seed=seed,
                source={str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT/'src').rglob('*.py'))},
                outputs={str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    info.update(revisions)
    (out/'provenance.json').write_text(json.dumps(info, indent=2)+'\n')


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261216)
    parser.add_argument('--no-pdf', action='store_true', help='Skip compilation of Review.tex')
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('draws must be positive')
    build(args.config.resolve(), args.out.resolve(), args.draws, args.seed, not args.no_pdf)


if __name__ == '__main__':
    main()
