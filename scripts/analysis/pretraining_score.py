"""Audit fresh rate targets and score the unchanged frozen forecasts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from fineqcomp.rstar import r_star


def read(path):
    return json.loads(path.read_text())


def audit_loss(loss):
    """Validate the stored native-forward batches and return their identity."""
    batches = loss['batches']
    tokens = sum(batch['tokens'] for batch in batches)
    ids = [key for batch in batches for key in batch['example_ids']]
    if tokens <= 0 or tokens != loss['nll_tokens'] or len(ids) != len(set(ids)):
        raise ValueError('Invalid scored tokens or duplicated evaluation IDs')
    bits = sum(batch['sum_nll'] for batch in batches) / tokens / math.log(2)
    if not np.isfinite(bits) or not np.isclose(bits, loss['bits_per_token'], atol=1e-12, rtol=1e-10):
        raise ValueError('Batch losses differ from aggregate loss')
    return [(tuple(batch['example_ids']), batch['tokens']) for batch in batches]


def audit_target(run, root, forecasts_hash, forecasts):
    lock, completion = read(root / 'lock.json'), read(root / 'complete.json')
    if lock['forecast_sha256'] != forecasts_hash or lock['smoke'] or completion['smoke']:
        raise ValueError(f'Forecast lock or target scope differs: {root}')
    if lock['run'] != run:
        raise ValueError(f'Training specification differs: {root}')
    baseline = read(root / 'baseline.json')
    raw = read(root / 'measurement/raw_loss.json')
    summary = read(root / 'measurement/summary.json')
    training = read(root / 'training.json')
    if (training['optimizer_updates'] != completion['optimizer_updates']
            or training['trainable_parameters'] != summary['original_values']
            or training['epochs'] != run['training']['epochs']
            or training['restored_best'] != run['training']['restore_best']):
        raise ValueError(f'Training completion differs: {root}')
    signature = audit_loss(baseline)
    if audit_loss(raw) != signature:
        raise ValueError(f'Raw evaluation cohort differs: {root}')
    points = [read(root / 'measurement/native' / (key + '.json')) for key in lock['codecs']]
    raw_gain = baseline['bits_per_token'] - raw['bits_per_token']
    if not np.isclose(raw_gain, summary['raw_gain'], atol=1e-12, rtol=0):
        raise ValueError(f'Raw gain differs: {root}')
    for point in points:
        loss = point['loss']
        valid = (audit_loss(loss) == signature
                 and loss['nll_tokens'] == baseline['nll_tokens'] == raw['nll_tokens']
                 and np.isfinite(loss['bits_per_token'])
                 and np.isclose(point['gain'], baseline['bits_per_token'] - loss['bits_per_token'], atol=1e-12, rtol=0)
                 and point['rate'] == point['file_bits'] / summary['original_values'])
        if not valid:
            raise ValueError(f'Codec measurement differs: {root}, {point["codec"]}')
    references = {'raw': raw_gain, 'best': max(raw_gain, *(p['gain'] for p in points))}
    rates = {}
    for mode, reference in references.items():
        feasible = [p['rate'] for p in points if reference > 0 and p['gain'] >= .9 * reference]
        rates[mode] = {'interpolated': r_star(points, target=.9, rate_key='rate', value_key='gain',
                                            reference=reference).get('r_star') if reference > 0 else None,
                       'first_measured_file': min(feasible) if feasible else None}
    forecast = next(r for r in forecasts['forecasts'] if (r['model_key'], r['dataset_key']) ==
                    (run['model']['key'], run['dataset_key']))
    return {'run_id': run['run_id'], 'model_key': run['model']['key'],
                    'dataset_key': run['dataset_key'], 'raw_gain': raw_gain,
                    'rates': rates, 'predictions': forecast['predictions'],
                    'codecs_audited': len(points),
                    'best_validation_replay_error': abs(raw['nll'] - training['best_validation_nll'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='frozen forecasts and manifest')
    parser.add_argument('--targets', type=Path, required=True, help='collected full target directories')
    args = parser.parse_args()
    manifest = [json.loads(line) for line in (args.root / 'manifest.jsonl').read_text().splitlines()]
    forecasts_path = args.root / 'forecasts.json'
    forecasts_hash = hashlib.sha256(forecasts_path.read_bytes()).hexdigest()
    forecasts = read(forecasts_path)
    missing = [r['run_id'] for r in manifest if not (args.targets / r['run_id'] / 'complete.json').exists()]
    if missing:
        audited = [audit_target(run, args.targets / run['run_id'], forecasts_hash, forecasts)
                   for run in manifest if run['run_id'] not in missing]
        (args.root / 'target_progress.json').write_text(json.dumps({'complete': len(manifest) - len(missing),
                                                                  'total': len(manifest), 'missing': missing, 'audited_records': audited}, indent=2) + '\n')
        print(f'{len(manifest) - len(missing)}/{len(manifest)} target records collected')
        return
    records = [audit_target(run, args.targets / run['run_id'], forecasts_hash, forecasts) for run in manifest]
    valid = [r for r in records if r['raw_gain'] > 0 and r['rates']['best']['interpolated'] is not None]
    metrics = {}
    names = list(forecasts['forecasts'][0]['predictions'])
    if any(set(r['predictions']) != set(names) for r in records):
        raise ValueError('Forecast comparator sets differ across targets')
    for name in names:
        errors = [(r['predictions'][name] - r['rates']['best']['interpolated']) ** 2 for r in valid]
        metrics[name] = {'rmse': float(np.sqrt(np.mean(errors))) if errors else None,
                         'by_receiver': {model: float(np.sqrt(np.mean([
                             (r['predictions'][name] - r['rates']['best']['interpolated']) ** 2
                             for r in valid if r['model_key'] == model])))
                                         for model in sorted({r['model_key'] for r in valid})}}
    result = {'status': 'all target records audited', 'forecast_sha256': forecasts_hash,
              'registered_targets': len(records), 'scorable_positive_gain_targets': len(valid),
              'all_cases_scorable': len(valid) == len(records), 'metrics': metrics, 'records': records,
              'scope': 'Two receivers, three source families, one training seed. Failures retained. Two receiver groups are insufficient for a precise transfer uncertainty estimate.'}
    (args.root / 'prospective_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
