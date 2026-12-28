"""Generate Table VI and Tables S10--S13 from matched, validated OAI predictions."""
import numpy as np

from kneeoa.evaluation.grid_ablation import analyze
from .paper_classification import write_csv

GROUPS = ('grid', 'anatomical')
METRICS = ('acc', 'f1', 'kappa')


def label(r):
    return 'KL-only' if r['task'] == 'kl' else ('Joint KL' if r['head'] == 'kl' else r['head'].upper())


def interval(lo, hi):
    return f'$[{lo:.2f}, {hi:.2f}]$'


def table(title, key, columns, lines, note):
    def render(cells):
        return ' & '.join(cells) + r' \\'
    spec = 'l' + 'c'*(len(columns)-1)
    return '\n'.join([
        r'\begin{table*}[!ht]\centering\footnotesize',
        r'\caption{' + title + r'}\label{tab:grid-' + key + '}',
        r'\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.15}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}' + spec + r'@{}}\hline',
        render(columns) + r'\hline',
        *(render(line) for line in lines),
        r'\hline\end{tabular*}\par\smallskip',
        r'\begin{minipage}{\linewidth}\footnotesize ' + note + r'\end{minipage}',
        r'\end{table*}', ''])


def main_table(rows):
    lines = []
    for r in rows[:2]:
        for group in GROUPS:
            def fmt(value, candidates):
                text = f'{value:.2f}'
                return r'\textbf{'+text+'}' if value == max(candidates) else text
            metrics = [r[group+'_'+m+'_mean'] for m in METRICS]
            q = [r[g+'_kappa_mean'] for g in GROUPS]
            macro = [np.mean([s[g+'_kappa_mean'] for s in rows[2:]]) for g in GROUPS]
            lines.append(['KL-only' if r['task']=='kl' else 'KL + OARSI',
                          'Grid41' if group=='grid' else 'Anatomical',
                          f'{metrics[0]:.2f}', f'{metrics[1]:.2f}', fmt(metrics[2], q),
                          '---' if r['task']=='kl' else fmt(macro[GROUPS.index(group)], macro)])
    return table('Effect of patch placement on grading performance in the OAI test set.',
                 'main', ['Training','Placement','KL accuracy','KL F1','KL QWK','Mean OARSI QWK'],
                 lines, r'Both strategies used 41 patches per knee. Values are five-fit means ($\times 100$). '
                 r'F1 is support-weighted. Mean OARSI QWK gives equal weight to the six features. '
                 r'Bold indicates the higher QWK within each training setting. The dash denotes an unavailable output.')


def render(out, rows, folds, recall, extra):
    main, sup = out/'tables', out/'supplementary'
    csv = out/'csv'
    write_csv(csv/'Grid41.csv', rows[0].keys(), [r.values() for r in rows])
    write_csv(csv/'Grid41_folds.csv', ['task','head','placement','fold','n','accuracy','f1','qwk'], folds)
    write_csv(csv/'Grid41_recall.csv', ['task','placement','KL0','KL1','KL2','KL3','KL4','MAE','error_ge2'], recall)
    write_csv(csv/'Grid41_contrasts.csv', ['contrast','delta','low','high'], extra)
    (main/'Table_VI.tex').write_text(main_table(rows))
    (main/'Grid41_text.tex').write_text(summary_text(rows, extra))
    full, paired, differences = [], [], []
    for r in rows:
        for group in GROUPS:
            vals = [f"{r[group+'_'+k+'_mean']:.2f}" + r' $\pm$ ' + f"{r[group+'_'+k+'_std']:.2f}"
                    for k in METRICS]
            full.append([label(r), 'Grid41' if group == 'grid' else 'Anatomical', f"{r['n']:,}", *vals])
        paired.append([label(r), f"{r['participants']:,}", f"{r['delta']:+.2f}",
                       interval(r['low'],r['high']), interval(r['sim_low'],r['sim_high'])])
        differences.append([label(r), *[f"${r['fold'+str(i)]:+.2f}$" for i in range(1,6)],
                            f"{r['wins']}/5", interval(r['loo_min'],r['loo_max'])])
    for name, estimate, low, high in extra:
        paired.append([name.capitalize() if name=='interaction' else name, '902',
                       f'${estimate:+.2f}$', interval(low,high), '---'])
    (sup/'Table_S10.tex').write_text(table('OAI grading by outcome and patch placement.', 'scores',
        ['Outcome','Placement','$n$','Accuracy','Weighted F1','QWK'], full,
        r'Mean $\pm$ population SD across five fits ($\times 100$). Each fit was evaluated on the same knees. '
        'The six feature rows per strategy use the joint model. Missing labels were excluded per feature.'))
    (sup/'Table_S11.tex').write_text(table('Paired QWK differences in percentage points.', 'intervals',
        ['Outcome','Participants',r'$\Delta$',r'Pointwise 95\% CI',r'Simultaneous 95\% CI'], paired,
        'Anatomical minus Grid41, computed before rounding. Participants were resampled 10,000 times with both '
        'knees and all fits kept together. Pointwise percentile intervals use the participants observed for each outcome. '
        'For the exploratory simultaneous intervals, we resampled all participants jointly and used the 95th percentile '
        'of the maximum absolute centered error standardized by its bootstrap SD over eight outcomes. '
        'Macro denotes the mean of six feature differences. Interaction denotes the joint minus KL-only placement effect on KL. '
        'These two derived contrasts use synchronized draws and are outside the eight-outcome family.'))
    (sup/'Table_S12.tex').write_text(table('Placement differences by training fold on the fixed OAI test set.', 'folds',
        ['Outcome','1','2','3','4','5','Higher','Omit one fold'], differences,
        'Entries are QWK differences in percentage points (anatomical minus Grid41). Higher counts positive differences. '
        'The last column gives the range of four-fit means after omitting each fit in turn. Folds share test participants '
        'and overlap in training participants.'))
    error = [['KL-only' if task=='kl' else 'Joint', 'Grid41' if group=='grid' else 'Anatomical',
              *[f'{v:.2f}' for v in values[:5]], f'{values[5]:.3f}', f'{values[6]:.2f}']
             for task, group, *values in recall]
    (sup/'Table_S13.tex').write_text(table('KL recall and absolute error by patch placement.', 'recall',
        ['Training','Placement','KL 0','KL 1','KL 2','KL 3','KL 4','MAE',r'$|e|\geq 2$'], error,
        r'Recall (\%) is conditional on reference grade. The five grades include 683, 325, 473, 254 and 59 knees, respectively. '
        r'MAE is measured in grades. The last column is the percentage of knees misclassified by at least two grades.'))


def build(root, paths, out, hashes):
    settings = dict(draws=10000, seed=20261216)
    render(out, *analyze(root, paths, hashes, **settings))
    return settings


def summary_text(rows, extra):
    def effect(d, lo, hi):
        return rf'${d:.2f}$ percentage points (95\% CI ${lo:.2f}$ to ${hi:.2f}$)'

    kl, joint = [effect(r['delta'], r['low'], r['high']) for r in rows[:2]]
    macro = effect(*extra[0][1:])
    return rf"""
\paragraph{{Methods.}}
To assess the contribution of contour sampling after joint localization, we
trained both models from scratch on a regular grid. We centered the grid at
the mean of femoral landmarks 12 and 24 and tibial landmarks 47 and 63
(zero-based indices). We aligned the rows of centers along the tibial
plateau and used one eighth of the distance between landmarks 47 and 63
as the spacing on both axes. Removing the four corners of a $9\times5$
grid yielded 41 patches. Each crop retained the original image axes and
scale and was resized to $16\times16$ pixels. We held the architecture,
participant splits, seed, optimization, augmentation and checkpoint
criteria fixed within each training setting. We recomputed normalization
statistics on the training knees in each fold.

\paragraph{{Results.}}
Anatomical sampling increased mean KL QWK over Grid41 by {kl} for
KL-only and {joint} for joint grading. The direction was consistent
in all five fits for both models. All six OARSI features had higher mean
QWK with anatomical sampling. The mean paired gain across features was
{macro}. We resampled participants 10,000 times, keeping both knees and
all five fitted pairs together. Tables S10--S13 report feature scores,
paired intervals, fold differences and grade-specific recall.

\paragraph{{Scope.}}
Both strategies used BoneFinder. This comparison tests the allocation of
a fixed patch budget after localization. Local sampling density and overlap
changed with placement. The geometry was inspected on the nine selected
Figure 6 examples during revision. The intervals condition on the fitted
models and do not capture variation across training seeds.
"""
