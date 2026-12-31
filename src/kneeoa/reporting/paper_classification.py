"""Tables II/III and Figures 4/5 for the prespecified study comparisons."""
import csv
from math import prod

import numpy as np
from matplotlib import rc_context, colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from sklearn.metrics import confusion_matrix

from kneeoa.evaluation.predictions import read_fold

# Parameter counts per member. See archive/v1.0.0/docs/manuscript.md for sources.
MODELS = {
    'hcgn/kl': ('HCGN', (32177573,), (3, 384, 384)),
    'densenet_drs/antonycnn/kl': ('AntonyCNN', (6658021,), (3, 224, 224)),
    'densenet_drs/densenet121_drs/kl': ('DenseNet121-DRS', (6958981,)*3, (3, 224, 224)),
    'tiulpin2018/kl': ('Tiulpin 2018', (595077,)*3, (2, 128, 128)),
    'tiulpin2020/kl': ('Tiulpin 2020 (KL)', (26049269,), (3, 300, 300)),
    'ours/kl': ('Ours (KL)', (248262,), (41, 1, 16, 16)),
    'tiulpin2020/kl_oarsi': ('Tiulpin 2020 (Joint)', (26098445, 25570317), (3, 300, 300)),
    'ours/kl_oarsi': ('Ours (Joint)', (251358,), (41, 1, 16, 16)),
}
ORDER = list(MODELS)
FEATURES = ('jsnl', 'jsnm', 'ostl', 'osfl', 'ostm', 'osfm')
METRICS = ('acc', 'f1', 'kappa')
GREEN = colormaps["Greens"]
END = r' \\'
HEADER = r'Accuracy & Weighted F1 & QWK'


def write_csv(path, columns, rows):
    with path.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def model_info(key):
    label, params, shape = MODELS[key]
    if not params:
        return [label, '---', '---', '---']
    name = r'$\times$'.join(map(str, shape))
    return [label, str(len(params)), f'{sum(params):,}',
            name + r' $\cdot$ ' + f'{prod(shape)/256:,.1f}']


def cells(items):
    """Bold only the best QWK in a complete comparison, including displayed ties."""
    best = None if any(v is None for v in items) else max(
        float(format(100*v['kappa']['mean'], '.2f')) for v in items)
    for scores in items:
        if scores is None:
            yield ['---']*3
            continue
        row = []
        for metric in METRICS:
            mean = f"{100*scores[metric]['mean']:.2f}"
            sd = f"{100*scores[metric]['std']:.2f}"
            val = mean + r'\,\(\pm\)\,' + sd
            row.append(r'\textbf{' + val + '}' if metric == 'kappa' and float(mean) == best else val)
        yield row


def table(path, caption, label, spec, lines, note):
    text = [r'\begin{table*}[t]', r'\centering\footnotesize', r'\caption{'+caption+'}',
            r'\label{tab:'+label+'}', r'\setlength{\tabcolsep}{3pt}',
            r'\resizebox{\textwidth}{!}{\begin{tabular}{@{}'+spec+r'@{}}\hline',
            *lines, r'\hline\end{tabular}}', r'\par\smallskip',
            r'\begin{minipage}{\textwidth}\footnotesize '+note+r'\end{minipage}',
            r'\end{table*}']
    path.write_text('\n'.join(text)+'\n')


def feature_sample_size(reports, head):
    """Count graded knees once per task after per-fold ID/label verification."""
    counts = set()
    for key in ORDER[6:]:
        if key not in reports:
            continue
        folds = reports[key]['oai']['folds']
        if len(folds) != 5:
            raise ValueError(f'Expected five OAI folds for {key}')
        counts.update(fold[head]['n'] for fold in folds)
    if not counts:
        return '---'
    if len(counts) != 1 or min(counts) <= 0:
        raise ValueError(f'Inconsistent valid knee counts for {head}')
    return f'{counts.pop():,}'


def tables(out, reports):
    def scores(key, dataset='oai', head='kl'):
        return reports[key][dataset]['summary'][head] if key in reports else None

    # MOST shares the OAI model specifications. Span their four columns
    # so that each metric stays aligned across all three sections.
    lines = []
    for dataset, title, keys in [('oai', 'OAI / KL only', ORDER[:6]),
                                 ('oai', 'OAI / KL + OARSI', ORDER[6:]),
                                 ('most', 'MOST / External evaluation', ORDER)]:
        lines.append(r'\hline\multicolumn{7}{l}{\textit{'+title+'}}'+END)
        external = dataset == 'most'
        header = (r'\multicolumn{4}{l}{Model}' if external else
                  r'Model & Members & Params/fold & FP32 shape $\cdot$ KiB')
        lines.append(header+' & '+HEADER+END)
        for key, values in zip(keys, cells([scores(k, dataset) for k in keys])):
            info = ([r'\multicolumn{4}{l}{'+MODELS[key][0]+'}'] if external else model_info(key))
            lines.append(' & '.join(info+values)+END)
    note = (r'Mean $\pm$ population SD across five fits on each fixed test cohort (\%). '
            r'Members are networks per fold. Parameter totals exclude buffers. Tiulpin 2018 uses three seeds of 595,077 each with shared left/right weights. '
            r'DenseNet121-DRS uses three seeds of 6,958,981 each. Tiulpin 2020 Joint uses two networks. KiB counts one float32 input per knee. MOST uses the same models without fine-tuning. '
            r'Bold marks the highest QWK in each complete section.')
    if len(reports) < len(ORDER):
        note += ' Dashes indicate pending results.'
    table(out/'tables/Table_II.tex', 'KL grading on OAI and MOST.', 'kl', 'lcrcccc', lines, note)

    lines = [r'& & \multicolumn{3}{c}{Tiulpin 2020} & \multicolumn{3}{c}{Ours}'+END,
             r'\cline{3-5}\cline{6-8}Task & $n$ & '+HEADER+' & '+HEADER+END+r'\hline']
    for h in FEATURES:
        left, right = cells([scores(k, head=h) for k in ORDER[6:]])
        lines.append(' & '.join([h.upper(), feature_sample_size(reports, h), *left, *right])+END)
    table(out/'tables/Table_III.tex', 'Joint model performance on OAI by OARSI feature.',
          'oarsi', 'lrcccccc', lines,
          r'Mean $\pm$ population SD across five fits (\%). $n$ counts the same graded knees for both models in each fold. Missing '
          'grades are excluded per task. Grade 0 is retained. Bold marks the higher QWK per row. JSN denotes joint space narrowing, '
          'OSF and OST denote femoral and tibial osteophytes. L and M indicate lateral and medial.')

    write_csv(out/'csv/models.csv', ['model', 'members', 'parameters_total', 'parameters_per_member', 'shape', 'input_KiB'],
              ([k, len(p), sum(p) or None, '+'.join(map(str, p)), 'x'.join(map(str, s)), prod(s)/256 if s else None]
               for k, (_, p, s) in MODELS.items()))
    for number, heads in [('II', ['kl']), ('III', FEATURES)]:
        rows = []
        for d in ('oai', 'most'):
            for k in reports:
                for h in heads:
                    if h not in reports[k][d]['summary']:
                        continue
                    v = scores(k, d, h)
                    rows.append([d, k, h, reports[k][d]['folds'][0][h]['n'],
                                 *(100*v[m][s] for m in METRICS for s in ('mean', 'std'))])
        write_csv(out/f'csv/Table_{number}.csv',
                  ['dataset', 'model', 'head', 'n', 'accuracy_pct', 'accuracy_sd_pct',
                   'weighted_f1_pct', 'weighted_f1_sd_pct', 'qwk_pct', 'qwk_sd_pct'], rows)


def counts(root, task, heads):
    size = 5 if heads == ['kl'] else 4
    result = {h: np.zeros((size, size), dtype=int) for h in heads}
    for fold in range(1, 6):
        pairs = read_fold(root/f'test_pred_fold{fold}.npz', 'oai', task)
        for h in heads:
            current = confusion_matrix(*pairs[h], labels=range(size))
            if fold > 1:
                np.testing.assert_array_equal(result[h].sum(axis=1),
                                              (fold - 1) * current.sum(axis=1))
            result[h] += current
    return result


def normalize(matrix):
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, totals, out=np.full(matrix.shape, np.nan), where=totals > 0)


def grade_labels(matrix):
    knees, remainder = np.divmod(matrix.sum(axis=1), 5)
    if remainder.any():
        raise ValueError("Expected five predictions per knee")
    return [f"{grade} (n={count})" for grade, count in enumerate(knees)]


def figure(out, number, panels, cols):
    with rc_context({'pdf.fonttype': 42, 'font.family': 'DejaVu Serif', 'font.size': 7}):
        fig = Figure(figsize=(7.16, 4.15 if cols == 4 else 4.75), layout='constrained')
        axes = fig.subplots(2, cols)
        rows = []
        for i, (title, matrix) in enumerate(panels):
            ax = axes.flat[i]
            ax.set_title(title, fontsize=8, weight='bold', pad=5)
            if matrix is None:
                ax.set(xticks=[], yticks=[], facecolor='#f5f6f7', aspect='equal')
                ax.text(.5, .5, 'Pending', ha='center', va='center', color='#586779')
            else:
                values = normalize(matrix)
                for (r, c), v in np.ndenumerate(values):
                    rows.append([title, r, c, matrix[r, c], v if np.isfinite(v) else None])
                    color = 'white' if v >= .66 else '#102540'
                    ax.add_patch(Rectangle((c-.5, r-.5), 1, 1, edgecolor='white', lw=.45,
                                           facecolor=GREEN(v) if np.isfinite(v) else '#eeeeee'))
                    ax.text(c, r, f'{v:.2f}' if np.isfinite(v) else '–', color=color,
                            ha='center', va='center', fontsize=6 if cols == 4 else 8)
                n = len(values)
                ax.set(xlim=(-.5, n-.5), ylim=(n-.5, -.5), aspect='equal',
                       xticks=range(n), yticks=range(n))
                ax.set_yticks(range(n), labels=grade_labels(matrix),
                              fontsize=6 if cols == 4 else 7)
                ax.tick_params(length=0, pad=2)
            for spine in ax.spines.values():
                spine.set_visible(False)
        grade = 'KL' if number == 4 else 'OARSI'
        fig.supxlabel(f'Predicted {grade} grade', fontsize=9)
        fig.supylabel(f'Reference {grade} grade', fontsize=9)
        fig.savefig(out/f'figures/Figure_{number}.pdf', metadata={'CreationDate': None})
        write_csv(out/f'csv/Figure_{number}.csv',
                  ['panel', 'true', 'predicted', 'pooled_count', 'fraction'], rows)


def figures(out, paths, reports):
    panels = []
    for k, (label, _, _) in MODELS.items():
        matrix = None
        if k in paths:
            matrix = counts(paths[k]/'oai', k.split('/')[-1], ['kl'])['kl']
            np.testing.assert_allclose(normalize(matrix), reports[k]['oai']['confusion'])
        panels.append((label, matrix))
    figure(out, 4, panels, 4)
    matrices = counts(paths['ours/kl_oarsi']/'oai', 'kl_oarsi', FEATURES)
    figure(out, 5, [(h.upper(), m) for h, m in matrices.items()], 3)
