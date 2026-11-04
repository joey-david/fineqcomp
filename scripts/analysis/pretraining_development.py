"""Rebuild prediction development rows without mixing training conditions.

All carrier counts come from frozen architecture dimensions. Labels are read
only after run identity, utility and carrier metadata have been determined.
The completed V1 experiment remains a test of its original frozen rule.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from fineqcomp.config import RunSpec
from fineqcomp.rstar import from_run
from fineqcomp.studies.relative_info import spectral_candidates_from_record, _task_family
from pretraining_prediction import FEATURES, FROZEN_FEATURES, LORA_FEATURES


def carrier_values(architecture, adapter):
    h, q, kv, ff = (architecture[k] for k in ('hidden_size', 'attention_width', 'kv_width', 'ff_width'))
    shapes = {'q_proj': (h, q), 'k_proj': (h, kv), 'v_proj': (h, kv),
              'o_proj': (q, h), 'gate_proj': (h, ff), 'up_proj': (h, ff), 'down_proj': (ff, h)}
    if adapter.get('reference_target_modules'):
        raise ValueError('Reference-rank carrier needs a separate effective-rank audit')
    layers = min(adapter.get('last_n_layers') or architecture['layers'], architecture['layers'])
    dimensions = [shapes[name] for name in adapter['target_modules']]
    if adapter['method'] == 'full_lora':
        width = sum(a+b for a, b in dimensions)
    elif adapter['method'] == 'seeded_b':
        width = sum(b for _, b in dimensions)
    else:
        raise ValueError('Unknown carrier method')
    return layers * adapter['rank'] * width


def inputs(measured):
    return {k: v for group in ('candidates', 'spectral_candidates', 'derived_candidates',
                               'coverage_candidates', 'base_candidates', 'layer_candidates')
            for k, v in measured.get(group, {}).items()} | spectral_candidates_from_record(measured)


def condition(config):
    adapter = {k: v for k, v in config['adapter'].items() if k != 'key'}
    payload = {'adapter': adapter, 'training': config['training'], 'codecs': config['codecs']}
    serialized = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()[:12], payload


def main():
    root = Path('results/rate/rebuttal_pretraining/capacity_v2')
    root.mkdir(exist_ok=True)
    v1 = root.parent / 'prospective_receivers'
    architecture = {r['model_key']: r for r in json.loads((v1 / 'architecture_counts.json').read_text())['models']}
    candidates, excluded, duplicates = {}, [], []
    for priority, directory in enumerate([Path('.cache/reports/relative_information_channel'),
                                          Path('.cache/reports/transposed_relative')]):
        for path in sorted(directory.glob('*.json')):
            measured = json.loads(path.read_text())
            if 'run_id' not in measured:
                continue
            config_path = Path('.cache/runs') / measured['run_id'] / 'config.json'
            if not config_path.exists():
                excluded.append({'run_id': measured['run_id'], 'reason': 'missing run specification'})
                continue
            config = RunSpec.from_dict(json.loads(config_path.read_text())).to_dict()
            if config['training']['label_span'] != 'all':
                excluded.append({'run_id': measured['run_id'], 'reason': 'different utility span'})
                continue
            signature, payload = condition(config)
            key = (measured['model_key'], measured['dataset_key'], config['seed'], signature)
            if key in candidates:
                duplicates.append({'chosen': measured['run_id'], 'previous': candidates[key]['measured']['run_id'],
                                   'rule': 'transposed measurement takes priority, before labels are read'})
            candidates[key] = {'measured': measured, 'config': config, 'path': path,
                               'signature': signature, 'condition': payload}
    cells = []
    for item in candidates.values():
        measured, config = item['measured'], item['config']
        target = from_run(Path('.cache/runs') / measured['run_id'])
        value = target.get('r_star')
        if value is None or not math.isfinite(value):
            excluded.append({'run_id': measured['run_id'], 'reason': 'undefined rate target'})
            continue
        row = inputs(measured)
        missing = [k for k in FEATURES if k not in ('corpus_tokens', 'tokenizer_fertility_relative') and k not in row]
        if missing:
            excluded.append({'run_id': measured['run_id'], 'reason': 'missing frozen features', 'fields': missing})
            continue
        metric = json.loads((Path('.cache/runs') / measured['run_id'] / 'metrics.json').read_text())
        tokens = metric['raw_information']['train']['nll_tokens']
        row.update(model_key=measured['model_key'], source_dataset_key=measured['dataset_key'],
                   signature=item['signature'], run_id=measured['run_id'], seed=config['seed'],
                   r_star_bits_per_value=float(value), corpus_rows=measured['available_rows'],
                   prefix_tokens=tokens,
                   carrier_values=carrier_values(architecture[measured['model_key']], config['adapter']),
                   adapter_rank=config['adapter']['rank'], planned_epochs=config['training']['epochs'],
                   learning_rate=config['training']['learning_rate'])
        cells.append(row)
    # The six completed V1 cases are now explicitly development data for V2.
    for target in json.loads((v1 / 'prospective_results.json').read_text())['records']:
        model, dataset = target['model_key'], target['dataset_key']
        measured = json.loads((v1 / f'features_{model}__{dataset}.json').read_text())
        config = json.loads((v1 / 'target_full' / target['run_id'] / 'lock.json').read_text())['run']
        signature, payload = condition(config)
        row = inputs(measured)
        count = carrier_values(architecture[model], config['adapter'])
        actual = json.loads((v1 / 'target_full' / target['run_id'] / 'training.json').read_text())['trainable_parameters']
        assert count == actual
        row.update(model_key=model, source_dataset_key=dataset, signature=signature,
                   run_id=target['run_id'], seed=config['seed'],
                   r_star_bits_per_value=target['rates']['best']['interpolated'],
                   corpus_rows=measured['available_rows'], prefix_tokens=measured['reference_tokenization']['nll_tokens'],
                   carrier_values=count, adapter_rank=config['adapter']['rank'],
                   planned_epochs=config['training']['epochs'], learning_rate=config['training']['learning_rate'])
        cells.append(row)
    # One token-count observation per receiver/dataset/seed, regardless of rank replicas.
    token_cells = {(r['model_key'], r['source_dataset_key'], r['seed']): r['prefix_tokens'] for r in cells}
    references = {dataset: float(np.mean([v for (_, d, _), v in token_cells.items() if d == dataset]))
                  for dataset in sorted({r['source_dataset_key'] for r in cells})}
    groups = {}
    for row in cells:
        row['corpus_tokens'] = references[row['source_dataset_key']]
        row['tokenizer_fertility_relative'] = row['prefix_tokens'] / row['corpus_tokens']
        groups.setdefault((row['model_key'], row['source_dataset_key'], row['signature']), []).append(row)
    fields = list(dict.fromkeys([*FROZEN_FEATURES, 'carrier_values', 'corpus_rows', 'adapter_rank',
                                'planned_epochs', 'learning_rate']))
    arms = []
    for (model, dataset, signature), values in groups.items():
        arm = {k: float(np.mean([r[k] for r in values])) for k in fields if all(k in r for r in values)}
        arm.update(model_key=model, dataset_key=dataset+'@'+signature, source_dataset_key=dataset,
                   task_family=_task_family(dataset), seeds=len({r['seed'] for r in values}),
                   r_star_bits_per_value=float(np.mean([r['r_star_bits_per_value'] for r in values])),
                   run_ids=[r['run_id'] for r in values])
        arms.append(arm)
    with (root / 'condition_arms.csv').open('w', newline='') as handle:
        names = ['model_key', 'dataset_key', 'source_dataset_key', 'task_family', 'r_star_bits_per_value', 'seeds'] + fields
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction='ignore')
        writer.writeheader(); writer.writerows(arms)
    (root / 'condition_audit.json').write_text(json.dumps({'scope': 'V2 development, not a rescore of V1.',
        'cells': len(cells), 'condition_arms': len(arms), 'excluded': excluded,
        'duplicate_measurements': duplicates, 'token_references': references, 'arms': arms}, indent=2)+'\n')
    print(f'{len(cells)} cells -> {len(arms)} condition-specific seed means; {len(excluded)} exclusions recorded')


if __name__ == '__main__':
    main()
