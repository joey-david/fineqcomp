"""P3: new random rank-1 draws versus the exact scalar control at gain s/r.

Fixed before scoring (results/recovery/rebuttal_projection_validation/protocol.json):
paired projection-minus-scalar accuracy per question, RMSE below versus above the
spectrum-derived RMS norm crossing stored in each lock. No accuracy fit, no retuning.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SPLITS = ('selection', 'search')  # primary, secondary
DRAWS = 10_000


def read(path):
    return json.loads(path.read_text())


def correct(cell, split):
    rows = [json.loads(line) for line in (cell / f'{split}.jsonl').read_text().splitlines()]
    return {row['example_id']: float(row['correct']) for row in rows}


def load(root):
    lock = read(root / 'lock.json')
    rank = 16
    cells = {}
    for cond in lock['conditions']:
        done = root / 'cells' / cond['key'] / 'done.json'
        if not done.exists():
            raise FileNotFoundError(f'missing cell {done}')
        cells[cond['key']] = {'cond': cond, 'done': read(done), 'dir': done.parent}
    scalar = {c['cond']['head']: k for k, c in cells.items() if c['cond']['kind'] == 'gains'}
    pairs = []
    for key, cell in cells.items():
        if cell['cond']['kind'] != 'random':
            continue
        scale = int(key.rsplit('scale', 1)[1])
        seed = key.split('_')[1].removeprefix('seed')
        pairs.append({'seed': seed, 'scale': scale, 'projection': key, 'scalar': scalar[scale / rank]})
    return lock, cells, sorted(pairs, key=lambda p: (p['seed'], p['scale']))


def analyse(root, rng):
    lock, cells, pairs = load(root)
    crossing = lock['geometry']['rms_raw_norm_crossing']
    out = {'crossing_scale': crossing, 'geometry': lock['geometry'], 'splits': {}}
    for split in SPLITS:
        ids = None
        diffs = []
        for p in pairs:
            a, b = correct(cells[p['projection']]['dir'], split), correct(cells[p['scalar']]['dir'], split)
            if set(a) != set(b) or (ids is not None and set(a) != set(ids)):
                raise ValueError(f'question sets differ: {p}')
            ids = sorted(a)
            diffs.append(np.array([a[i] - b[i] for i in ids]))
        diffs = np.stack(diffs)  # pairs × questions
        n = diffs.shape[1]
        boot = rng.integers(0, n, size=(DRAWS, n))
        means = diffs.mean(1) * 100
        boot_means = diffs[:, boot].mean(2) * 100  # pairs × draws
        low = np.array([p['scale'] <= crossing for p in pairs])
        nonzero = np.array([p['scale'] > 0 for p in pairs])  # scale 0 equals the scalar control by construction
        rmse = lambda m, mask: np.sqrt(np.mean(m[mask] ** 2, axis=0))
        rows = []
        for i, p in enumerate(pairs):
            c, s = cells[p['projection']]['done'], cells[p['scalar']]['done']
            rows.append({**p, 'regime': 'below' if low[i] else 'above',
                         'projection_acc': c[split], 'scalar_acc': s[split],
                         'diff_pp': float(means[i]),
                         'diff_ci95_pp': [float(x) for x in np.percentile(boot_means[i], [2.5, 97.5])],
                         'projection_to_scalar_norm_ratio': c['update_norm'] / s['update_norm'] if s['update_norm'] else None,
                         'preference_diff': c['corruption_preference'] - s['corruption_preference']})
        summary = {}
        for name, seed_mask in [('pooled', np.ones(len(pairs), bool))] + [
                (f'seed{seed}', np.array([p['seed'] == seed for p in pairs])) for seed in sorted({p['seed'] for p in pairs})]:
            lo, hi = low & seed_mask, ~low & seed_mask
            b_lo, b_hi = rmse(boot_means, lo), rmse(boot_means, hi)
            summary[name] = {'below_rmse_pp': float(rmse(means, lo)), 'above_rmse_pp': float(rmse(means, hi)),
                             'below_points': int(lo.sum()), 'above_points': int(hi.sum()),
                             'below_ci95': [float(x) for x in np.percentile(b_lo, [2.5, 97.5])],
                             'above_ci95': [float(x) for x in np.percentile(b_hi, [2.5, 97.5])],
                             'above_minus_below_ci95': [float(x) for x in np.percentile(b_hi - b_lo, [2.5, 97.5])],
                             'p_above_gt_below': float(np.mean(b_hi > b_lo)),
                             'below_rmse_pp_excluding_scale0': float(rmse(means, lo & nonzero))}
        out['splits'][split] = {'questions': n, 'summary': summary, 'pairs': rows}
    return out


def figure(results, path):
    fig, axes = plt.subplots(len(results), 2, figsize=(10, 3.6 * len(results)), layout='constrained', squeeze=False)
    for row, (receiver, res) in enumerate(results.items()):
        split = res['splits']['selection']
        pairs = split['pairs']
        ax = axes[row, 0]
        scales = sorted({p['scale'] for p in pairs})
        scalar = {p['scale']: p['scalar_acc'] for p in pairs}
        ax.plot(scales, [scalar[s] * 100 for s in scales], 'k-o', label='Scalar gain s/16')
        for seed, style in zip(sorted({p['seed'] for p in pairs}), ('--s', ':^')):
            ps = [p for p in pairs if p['seed'] == seed]
            ax.plot([p['scale'] for p in ps], [p['projection_acc'] * 100 for p in ps], style, label=f'Random draw {seed}')
        ax.axvline(res['crossing_scale'], color='gray', lw=.8, ls=':')
        ax.set_title(f'{receiver}: SVAMP selection ({split["questions"]} questions)')
        ax.set_xlabel('Projection scale s'); ax.set_ylabel('Accuracy (%)'); ax.legend(fontsize=8)
        ax = axes[row, 1]
        for k, seed in enumerate(sorted({p['seed'] for p in pairs})):
            ps = [p for p in pairs if p['seed'] == seed]
            x = np.array([p['scale'] for p in ps]) + (k - .5) * .35
            y = np.array([p['diff_pp'] for p in ps])
            err = np.array([[p['diff_pp'] - p['diff_ci95_pp'][0], p['diff_ci95_pp'][1] - p['diff_pp']] for p in ps]).T
            ax.errorbar(x, y, yerr=err, fmt='o', capsize=3, label=f'Draw {seed}')
        ax.axhline(0, color='black', lw=.7); ax.axvline(res['crossing_scale'], color='gray', lw=.8, ls=':')
        s = split['summary']['pooled']
        ax.set_title(f'Projection − scalar; RMSE {s["below_rmse_pp"]:.1f} pp below, {s["above_rmse_pp"]:.1f} above crossing', fontsize=10)
        ax.set_xlabel('Projection scale s'); ax.set_ylabel('Paired difference (pp, 95% CI)'); ax.legend(fontsize=8)
    fig.savefig(path.with_suffix('.pdf')); fig.savefig(path.with_suffix('.png'), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receiver', nargs=2, action='append', metavar=('NAME', 'ROOT'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(20261109)
    results = {name: analyse(Path(root), rng) for name, root in args.receiver}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'results.json').write_text(json.dumps({
        'scope': 'New random draws (seeds fixed before scoring); exact scalar control at s/16. Question panels were exposed in earlier analyses. Selection split primary.',
        'receivers': results}, indent=2) + '\n')
    figure(results, args.out / 'projection_validation')
    for name, res in results.items():
        for split in SPLITS:
            s = res['splits'][split]['summary']['pooled']
            print(f"{name} {split}: crossing s={res['crossing_scale']:.2f}; RMSE below {s['below_rmse_pp']:.2f} "
                  f"{s['below_ci95']} (n={s['below_points']}), above {s['above_rmse_pp']:.2f} {s['above_ci95']} "
                  f"(n={s['above_points']}); above−below CI {s['above_minus_below_ci95']}")


if __name__ == '__main__':
    main()
