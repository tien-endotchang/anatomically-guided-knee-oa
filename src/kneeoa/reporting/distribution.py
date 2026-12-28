"""Table I in manuscript order. Keep the long-form CSV available for analysis."""
import csv

COHORTS = {'oai_dev': 'Train/Val (OAI)', 'oai': 'Test (OAI)', 'most': 'Test (MOST)'}
COLUMNS = ('kl', 'osfl', 'osfm', 'ostl', 'ostm', 'jsnl', 'jsnm')
CAPTION = ('Participants, knees and grade distributions. The OAI training and validation set is split '
           'into five folds. Both test sets are fixed across folds.')
NOTE = ('L = lateral, M = medial. Missing counts are feature-specific. '
        'Grade 4 does not apply to OARSI features.')


def paper_rows(rows):
    values = {(split, head): (n, bins) for split, n, head, *bins in rows}
    for split, label in COHORTS.items():
        n = values[split, 'kl'][0]
        columns = []
        for head in COLUMNS:
            count, bins = values[split, head]
            if count != n or len(bins) != 6 or sum(x for x in bins if x != 'NA') != n:
                raise ValueError(f'Inconsistent counts for {split}/{head}')
            columns.append(bins)
        for grade, counts in zip((0, 1, 2, 3, 4, 'Missing'), zip(*columns), strict=True):
            yield [label, n, grade, *counts]


def save_table(rows, directory, participants):
    from matplotlib.figure import Figure

    data = list(paper_rows(rows))
    totals = {label: participants[key] for key, label in COHORTS.items()}
    for label, knees, *_ in data:
        if not totals[label] <= knees <= 2 * totals[label]:
            raise ValueError(f'Inconsistent participant count for {label}')
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / 'table_i.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Data', 'Participants', 'Knees', 'Grade', *[h.upper() for h in COLUMNS]])
        writer.writerows([row[0], totals[row[0]], *row[1:]] for row in data)

    fig = Figure(figsize=(7.4, 8.7))
    ax = fig.subplots()
    fig.subplots_adjust(left=.045, right=.955, top=.99, bottom=.01)
    ax.set(xlim=(0, 9), ylim=(26.7, -2.5))
    ax.axis('off')

    def put(x, y, text, **style):
        ax.text(x, y, str(text), va='center', fontfamily='DejaVu Serif',
                ha=style.pop('ha', 'center'), fontsize=style.pop('fontsize', 10), **style)

    put(0, -1.9, 'TABLE I.  Participants, knees and grade distributions',
        ha='left', weight='bold', fontsize=13)
    put(0, -1, 'OAI development uses five participant-grouped folds. Both test sets are fixed.',
        ha='left', fontsize=9)
    ax.axhline(-.45, color='black', lw=1)
    positions = [.7, 2, 3, 4, 5, 6, 7, 8]
    put(.7, .5, 'Grade', weight='bold')
    put(2, .5, 'KL', weight='bold')
    for i, heading in enumerate(('OSF', 'OST', 'JSN')):
        x = 3 + 2*i
        put(x+.5, 0, heading, weight='bold')
        ax.hlines(.48, x-.4, x+1.4, lw=.6, color='black')
        put(x, 1, 'L')
        put(x+1, 1, 'M')

    lines = [r'\begin{table}[t]', r'\centering', r'\caption{' + CAPTION + ' ' + NOTE + '}',
             r'\label{tab:distribution}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular}{lrrrrrrr}', r'\hline',
             r'Grade & KL & \multicolumn{2}{c}{OSF} & \multicolumn{2}{c}{OST} & \multicolumn{2}{c}{JSN} \\',
             r'\cline{3-4}\cline{5-6}\cline{7-8}', r'& & L & M & L & M & L & M \\']
    for i, (label, knees, grade, *counts) in enumerate(data):
        y = 3 + i + i//6
        if i % 6 == 0:
            heading = f'{label}   ({totals[label]:,} participants, {knees:,} knees)'
            ax.axhline(y-1.5, lw=.8, color='black')
            put(.1, y-1, heading, weight='bold', ha='left', color='#183f57')
            lines.append(r'\hline\multicolumn{8}{l}{\textbf{' + heading + r'}} \\')
        missing = grade == 'Missing'
        if missing:
            ax.axhspan(y-.47, y+.47, color='#edf3f6')
        cells = [str(grade), *(f'{v:,}' if isinstance(v, int) else v for v in counts)]
        for x, value in zip(positions, cells, strict=True):
            put(x, y, value, color='#264d64' if missing else 'black')
        if missing:
            cells[0] = r'\textit{Missing}'
        lines.append(' & '.join(cells) + r' \\')
    ax.axhline(22.5, color='black', lw=1)
    put(0, 23.4, 'Counts are knees. Missing indicates an unavailable grade for that feature. NA = not applicable.',
        ha='left', fontsize=8.3)
    put(0, 24.3, 'OSF = femoral osteophytes, OST = tibial osteophytes, JSN = joint space narrowing.',
        ha='left', fontsize=8.3)
    put(0, 25.2, 'L = lateral, M = medial.', ha='left', fontsize=8.3)
    fig.savefig(directory / 'table_i.pdf')
    fig.savefig(directory / 'table_i.png', dpi=200)
    lines.extend([r'\hline', r'\end{tabular}', r'\end{table}'])
    (directory / 'table_i.tex').write_text('\n'.join(lines) + '\n')
