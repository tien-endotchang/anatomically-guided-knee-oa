"""Machine-readable table inputs and row-normalized OAI confusion matrices."""
import csv
import json

import numpy as np


def model_label(model):
    method, task = model.rsplit('/', 1)
    name = {'ours': 'Ours', 'tiulpin2018': 'Tiulpin 2018', 'tiulpin2020': 'Tiulpin 2020',
            'hcgn': 'HCGN', 'densenet_drs/antonycnn': 'AntonyCNN',
            'densenet_drs/densenet121_drs': 'DenseNet121-DRS',
            'densenet_drs/densenet121': 'DenseNet121'}[method]
    if method in ('ours', 'tiulpin2020'):
        return name + (' (KL)' if task == 'kl' else ' (KL + OARSI)')
    return name


def plot_confusion(path, matrices):
    from matplotlib.figure import Figure

    cols = min(len(matrices), 4)
    rows = (len(matrices) + cols - 1) // cols
    figure = Figure(figsize=(3.4 * cols, 3.5 * rows), layout='constrained')
    axes = figure.subplots(rows, cols, squeeze=False).flatten()
    for ax, (model, matrix) in zip(axes, matrices.items()):
        ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
        ax.set(title=model_label(model), xlabel='Predicted KL', ylabel='True KL',
               xticks=range(5), yticks=range(5))
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                    color='white' if value >= .60 else '#102540', fontsize=9)
    for ax in axes[len(matrices):]:
        ax.remove()
    figure.savefig(path, dpi=180)


def write_reports(directory, results):
    payload = json.dumps(results, indent=2, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'results.json').write_text(payload + '\n')
    tables = {'table_ii': [], 'table_iii': []}
    matrices = {}
    for model, datasets in results.items():
        for dataset, report in datasets.items():
            if dataset == 'oai':
                matrices[model] = report['confusion']
            for head, scores in report['summary'].items():
                row = [dataset, model, head, report['folds'][0][head]['n']]
                for metric in ('acc', 'f1', 'kappa'):
                    row.extend(100 * scores[metric][stat] for stat in ('mean', 'std'))
                tables['table_ii' if head == 'kl' else 'table_iii'].append(row)
    for name, rows in tables.items():
        if rows:
            with (directory / f'{name}.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['dataset', 'model', 'head', 'n', 'acc_pct', 'acc_sd_pct',
                                 'weighted_f1_pct', 'weighted_f1_sd_pct', 'qwk_pct', 'qwk_sd_pct'])
                writer.writerows(rows)
    if matrices:
        plot_confusion(directory / 'figure_4.png', matrices)
