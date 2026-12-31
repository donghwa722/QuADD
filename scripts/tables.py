"""Export the five paper tables and three comparisons from recorded scores."""
import argparse
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SEEDS = ('0', '100000', '200000')
SIGNS = ('plus', 'minus')


def fmt(x, digits=4):
    return format(x, f'.{digits}f')


def agreement(mu, digits):
    # The source stores the product moment. Report (1 + mu)/2 in percent.
    return fmt(50 * (1 + mu), digits)


def phase(scores):
    p = scores['phase_agreement']['phase']
    yield ['n', 'observables', 'target_plus_pct', 'target_minus_pct',
           'full_plus_pct', 'full_minus_pct']
    yield [2, 'XX XZ', *[agreement(p['target']['witness_' + s], 1) for s in SIGNS],
           *[agreement(p['retained'][s]['witness'], 1) for s in SIGNS]]
    obs = scores['four_qubit']['phase']['observables']
    for name in ('XXII_XZII', 'ZXZZ_ZZZZ'):
        o = obs[name]
        yield [4, name.replace('_', ' '),
               *[fmt(100 * o[s]['target']['agreement_same'], 1) for s in SIGNS],
               *[fmt(100 * o[s]['R']['agreement_same']['mean'], 1) for s in SIGNS]]


def pairs(scores):
    """Keep the phase score's one-sided bound separate from the pair gap interval."""
    yield ['panel', 'n', 'source', 'run', 'score', 'swapped', 'score_lower95', 'F_common',
           'gap', 'gap_lower95', 'gap_upper95', 'both_own', 'above_common']
    two, four = scores['phase_matching'], scores['four_qubit']
    for run, seed in enumerate(SEEDS):
        row = two['by_seed'][seed]
        yield ['a', 2, 'Full', run, fmt(row['phase_matching_fidelity']),
               fmt(row['phase_cross_fidelity']), fmt(row['phase_lower95']),
               fmt(two['common_ceiling']), '', '', '', '', '']
    phase = four['phase']
    yield ['a', 4, 'Full', 0, fmt(phase['R']['S']), fmt(phase['R']['swapped']),
           fmt(phase['S_R_lower95']), fmt(phase['target']['F_common']), '', '', '', '', '']

    h = scores['conjugate_pairs']['by_seed']
    f = four['pair']['R']
    ideal = scores['target_samples']['by_size']
    for n in ('2', '4'):
        if n == '2':
            for run, seed in enumerate(SEEDS):
                row = h[seed]
                yield ['b', n, 'Full', run, fmt(row['diagonal_fidelity']), '', '', '',
                       fmt(row['specificity']), *map(fmt, row['pair_bootstrap_95']),
                       row['counts']['both_own_fidelities_higher'],
                       row['counts']['fidelity_margin_positive']]
        else:
            yield ['b', n, 'Full', 0, fmt(f['S']['mean']), '', '', '', fmt(f['delta']['mean']),
                   *map(fmt, f['delta']['ci95']), f['both_own_higher_count'], f['S_above_common_count']]
        yield ['b', n, 'Target draws', '', fmt(ideal[n]['ideal_mean_score']['mean']),
               '', '', '', '', '', '', '', fmt(ideal[n]['ideal_pairs_above']['mean'], 2)]


def attention(scores):
    b, target = scores['attention'], scores['phase_agreement']['phase']['target']
    yield ['run', 'model', 'haar_fidelity', 'phase_gap', 'plus_pct', 'minus_pct', 'agreement_mae_pp']
    yield ['', 'Exact target', '', '', *[agreement(target['witness_' + s], 2) for s in SIGNS], '']
    for run, seed in enumerate((*SEEDS, 'Mean')):
        block = b['overall'] if seed == 'Mean' else b['by_seed'][seed]
        for name in ('full', 'bypass'):
            x = block[name]
            yield ['Mean' if seed == 'Mean' else run, name.title(), fmt(x['F']),
                   fmt(x['phase_gap']), *[agreement(x['mu_' + s], 2) for s in SIGNS],
                   fmt(50 * x['mu_mae'], 2)]


def thermal(scores):
    x = scores['thermal']['means']
    yield ['metric', 'bypass', 'full']
    for key in ('energy_mae', 'magnetization_x_mae', 'correlation_zz_mae', 'heat_capacity_mae',
                'matching_fidelity', 'mmd_squared', 'purity', 'mode_weight_total_variation'):
        yield [key, *[fmt(x[arm][key]['mean'], 5) for arm in ('bypass', 'full')]]


def dephasing(scores):
    x = scores['dephasing']['cohorts']['old_exploratory_test']['metrics']
    metrics = ('ramsey_x_mae', 'yy_mae', 'acceptance_probability_mae',
               'conditional_wrong_probability_mae', 'mean_state_fidelity', 'mmd_squared', 'purity')
    yield ['model', *metrics]
    for arm in ('bypass', 'full'):
        yield [arm.title(), *[fmt(x[key][arm], 5) for key in metrics]]


def readout(scores):
    yield ['seed', 'gap_full', 'gap_traced', 'score_full', 'score_traced', 'both_full', 'both_traced',
           'phase_gap_full', 'phase_gap_traced']
    records = scores['readout']['by_seed']
    for seed in SEEDS:
        x = records[seed]
        row = [seed]
        for group, key in [('haar', 'specificity'), ('haar', 'diagonal_fidelity'),
                           ('haar', 'both_own'), ('phase', 'specificity')]:
            for arm in ('retained', 'traced'):
                val = x[group][arm][key]
                row.append(val if key == 'both_own' else fmt(val))
        yield row


def proximity(scores):
    radii = ('1/8', '1/4', '1/3', '2/5')
    yield ['n', 'seed', 'nearest_tv', *[f'{r}_{key}' for r in radii for key in ('in_pct', 'missing')]]
    sizes = scores['target_samples']['by_size']
    for n in ('2', '4'):
        for seed in SEEDS if n == '2' else ('0',):
            x = sizes[n]['full'][seed]
            row = [n, seed, fmt(x['nearest_tv'])]
            for r in radii:
                radius = x['radii'][r]
                row.extend([fmt(100 * (1 - radius['outside']), 2), fmt(radius['tv'])])
            yield row


def direct(scores):
    """The paired one-copy comparison reported in the text of Section 3.4."""
    yield ["query", "full_fidelity", "direct_fidelity"]
    for key, values in scores["direct"]["pairs"].items():
        yield [key, *values]


TABLES = {1: phase, 2: pairs, 3: attention, 4: thermal, 5: dephasing}
EXTRA = {'readout': readout, 'proximity': proximity, 'direct': direct}


def exports(table=None):
    """Return UTF-8 CSV bytes for one table or all tables and supplements."""
    scores = json.loads((DATA / 'scores.json').read_text(encoding='utf-8'))
    selected = {f'table-{n:02d}.csv': fn for n, fn in TABLES.items() if table in (None, n)}
    if table is None:
        selected.update({f'supplement-{name}.csv': fn for name, fn in EXTRA.items()})
    output = {}
    for name, generate in selected.items():
        rows = list(generate(scores))
        if len(rows) < 2 or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError(f'Unexpected row count or width in {name}')
        buf = io.StringIO()
        csv.writer(buf, lineterminator='\n').writerows(rows)
        output[name] = buf.getvalue().encode('utf-8')
    return output


def verify_tables():
    """Compare distributed CSVs with the values reconstructed from scores.json."""
    payload = exports()
    for name, data in payload.items():
        if (ROOT / 'results' / name).read_bytes() != data:
            raise ValueError(f'CSV differs from the archived records: {name}')
    print(f"Checked {len(payload)} result CSVs against the recorded scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', type=int, choices=TABLES, help='Select one numbered table')
    parser.add_argument('--out', type=Path, help='Write CSV files to a new directory')
    args = parser.parse_args()
    if not args.table and not args.out:
        parser.error('Provide --table or --out')
    payload = exports(args.table)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, data in payload.items():
            (args.out / name).write_bytes(data)
    else:
        print(payload[f'table-{args.table:02d}.csv'].decode('utf-8'), end='')


if __name__ == '__main__':
    main()
