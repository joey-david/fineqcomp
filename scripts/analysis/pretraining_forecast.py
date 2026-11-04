"""Freeze new-receiver forecasts from completed frozen-model measurements."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    rule_path = root / 'frozen_rule.json'
    rule = json.loads(rule_path.read_text())
    development = root / 'development_arms.csv'
    if digest(development) != rule['development_sha256']:
        raise ValueError('Development table changed')
    source = root / 'frozen_prediction_source.py'
    if digest(source) != rule['algorithm_sha256']:
        raise ValueError('Frozen prediction implementation changed')
    frozen = runpy.run_path(str(source))
    feature_names, predict = tuple(rule['features']), frozen['predict']
    if feature_names[:len(frozen['FEATURES'])] != tuple(frozen['FEATURES']):
        raise ValueError('Frozen feature definitions changed')
    capacity_mode = rule.get('feature_mode') == 'condition_capacity_v2'
    kwargs = {'feature_names': feature_names, 'balanced': rule['balanced']} if capacity_mode else {}
    architectures = {}
    if capacity_mode:
        architectures = {r['model_key']: r for r in json.loads((root / 'architecture_counts.json').read_text())['models']}
    train = list(csv.DictReader(development.open()))
    manifest = [json.loads(line) for line in (root / 'manifest.jsonl').read_text().splitlines()]
    rows, sources = [], []
    for run in manifest:
        key = run['model']['key'] + '__' + run['dataset_key']
        path = root / ('features_' + key + '.json')
        measured = json.loads(path.read_text())
        if measured['run_id'] != run['run_id'] or measured['measured_rows'] != 256:
            raise ValueError(f'Measurement identity/row count differs: {path}')
        tokenization = measured['reference_tokenization']
        if tokenization['source_rows'] != 256 or tokenization['max_length'] != 1024:
            raise ValueError(f'Token-count contract differs: {path}')
        row = {k: v for group in ('candidates', 'spectral_candidates', 'base_candidates',
                                  'derived_candidates', 'coverage_candidates', 'layer_candidates')
               for k, v in measured[group].items()}
        historical = ([float(rule['token_references'][run['dataset_key']])] if capacity_mode else
                      [float(r['corpus_tokens']) for r in train if r['dataset_key'] == run['dataset_key']])
        if not historical or np.ptp(historical) > 1e-8:
            raise ValueError('Historical corpus token reference is unavailable or inconsistent')
        row.update(model_key=run['model']['key'], dataset_key=run['dataset_key'],
                   corpus_tokens=historical[0],
                   tokenizer_fertility_relative=tokenization['nll_tokens'] / historical[0])
        if capacity_mode:
            architecture = architectures[run['model']['key']]
            if architecture['rank'] != run['adapter']['rank'] or run['adapter']['method'] != 'full_lora':
                raise ValueError('Architecture-count contract differs from the planned carrier')
            row.update(carrier_values=architecture['full_lora_values'], corpus_rows=measured['available_rows'],
                       adapter_rank=run['adapter']['rank'], planned_epochs=run['training']['epochs'],
                       learning_rate=run['training']['learning_rate'])
        if not all(np.isfinite(float(row[name])) for name in feature_names):
            raise ValueError(f'Nonfinite frozen feature: {path}')
        rows.append(row)
        sources.append({'run_id': run['run_id'], 'path': str(path), 'sha256': digest(path)})
    outputs = {'primary': predict(train, rows, tuple(rule['primary_spec']), **kwargs)}
    comparators = rule.get('comparators', {kind: (kind, 1., 1.) for kind in ('mean', 'nll', 'text')})
    if not isinstance(comparators, dict):
        if capacity_mode:
            raise ValueError('V2 comparator specifications must be a mapping')
        # V1 stored a descriptive list while its executable comparison was fixed.
        comparators = {kind: (kind, 1., 1.) for kind in ('mean', 'nll', 'text')}
    outputs.update({kind: predict(train, rows, tuple(spec), **kwargs) for kind, spec in comparators.items()})
    forecasts = [{'model_key': row['model_key'], 'dataset_key': row['dataset_key'],
                  'features': {name: float(row[name]) for name in feature_names},
                  'predictions': {kind: float(values[i]) for kind, values in outputs.items()}}
                 for i, row in enumerate(rows)]
    payload = {'scope': 'Predictions before target fine-tuning; primary and comparators fixed.',
               'rule_sha256': digest(rule_path), 'sources': sources, 'forecasts': forecasts}
    if capacity_mode:
        payload['architecture_sha256'] = digest(root / 'architecture_counts.json')
    path = root / 'forecasts.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if {k: v for k, v in previous.items() if k != 'frozen_utc'} != payload:
            raise ValueError('Existing frozen forecasts differ')
    else:
        payload['frozen_utc'] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(forecasts, indent=2))


if __name__ == '__main__':
    main()
