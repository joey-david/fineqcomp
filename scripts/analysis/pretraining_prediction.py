"""Retrospective nested-group prediction using frozen-receiver/data features.

Run from the repository root. No adapter, achieved gain or retention-curve
quantity enters the feature matrix. Group selection by receiver and task
family prevents individual-arm random splits from standing in for transfer.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FEATURES = ('base_codelength_bits_per_token', 'dataset_fisher_log_volume',
            'correction_channel_bits', 'base_head_hidden_alignment',
            'text_cross_row_redundancy', 'corpus_tokens', 'tokenizer_fertility_relative')
FROZEN_FEATURES = FEATURES + (
    'fisher_effective_rank', 'fisher_logdet', 'fisher_trace', 'hidden_effective_rank',
    'margin_deficit_bits', 'residual_effective_rank', 'surprisal_variance_bits2',
    'unit_gain_ntk_cost', 'coherent_correction_energy', 'coherent_energy_over_entropy',
    'coherent_fraction', 'correction_coverage_fraction', 'correction_intrinsic_dimension',
    'correction_predictable_fraction', 'nearest_neighbour_cosine',
    'prequential_correction_bits_per_row', 'prequential_decay_exponent',
    'prequential_late_fraction', 'base_head_error_alignment',
    'total_correction_channel_bits', 'within_between_energy_ratio',
    'within_example_channel_bits', 'correction_energy_rank90',
    'angular_correction_energy_rank90', 'centered_correction_rd90_bits')
LORA_FEATURES = ('lora_correction_channel_bits', 'lora_correction_effective_rank',
                 'lora_layer_energy_centroid', 'lora_layer_energy_entropy')


def features(rows, names):
    values = np.array([[float(row[name]) for name in names] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError('Features must be finite')
    return np.sign(values) * np.log1p(np.abs(values))


def sample_weights(rows, balanced):
    if not balanced:
        return np.ones(len(rows))
    counts = Counter((r['model_key'], r['task_family']) for r in rows)
    families = Counter(model for model, _ in counts)
    weights = np.array([1/(families[r['model_key']] * counts[r['model_key'], r['task_family']])
                        for r in rows])
    return weights * len(rows)/weights.sum()


def predict(train, test, spec, *, clip=True, feature_names=None, balanced=False):
    kind, alpha, width = spec
    if kind.startswith('residual_'):
        baseline_spec = ('text', 1., 1.)
        baseline = predict(train, test, baseline_spec, balanced=balanced)
        crossfit = grouped(train, 'model_key', baseline_spec, balanced=balanced)
        by_id = {(r['model_key'], r['dataset_key']): r['predicted'] for r in crossfit}
        residuals = [{**row, 'r_star_bits_per_value': float(row['r_star_bits_per_value']) -
                     by_id[row['model_key'], row['dataset_key']]} for row in train]
        correction = predict(residuals, test, (kind.removeprefix('residual_'), alpha, width),
                             clip=False, feature_names=feature_names, balanced=balanced)
        return np.maximum(0, baseline + correction)
    names = FEATURES
    if kind.startswith('full'):
        names = FROZEN_FEATURES
    elif kind.startswith('carrier') or kind == 'family_carrier':
        names = FEATURES + LORA_FEATURES
    if kind.startswith('context'):
        names = FEATURES + tuple(name + suffix for suffix in ('_anchor_mean', '_anchor_relative') for name in FEATURES)
    if kind == 'nll':
        names = FEATURES[:1]
    elif kind == 'text':
        names = ('text_cross_row_redundancy',)
    if feature_names is not None and kind not in ('mean', 'text', 'nll'):
        names = names + tuple(name for name in feature_names if name not in FEATURES)
    y = np.array([float(row['r_star_bits_per_value']) for row in train])
    weights = sample_weights(train, balanced)
    y_mean = np.average(y, weights=weights)
    if kind == 'mean':
        return np.full(len(test), y_mean)
    x, z = features(train, names), features(test, names)
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1
    x, z = (x - mean) / scale, (z - mean) / scale
    if kind in ('capacity_interaction', 'capacity_power'):
        position = names.index('carrier_values')
        core = [names.index(name) for name in FEATURES]
        if kind == 'capacity_interaction':
            selected = [names.index(name) for name in ('base_codelength_bits_per_token',
                                                       'text_cross_row_redundancy', 'dataset_fisher_log_volume')]
            x = np.column_stack([x, x[:, position, None] * x[:, selected]])
            z = np.column_stack([z, z[:, position, None] * z[:, selected]])
        else:
            # width is the prespecified inverse-capacity exponent in this family.
            train_ratio = np.exp(-width*x[:, position]*scale[position])
            test_ratio = np.exp(-width*z[:, position]*scale[position])
            x = np.column_stack([x, train_ratio, x[:, core]*train_ratio[:, None]])
            z = np.column_stack([z, test_ratio, z[:, core]*test_ratio[:, None]])
    if kind.startswith('family'):
        families = sorted({row['task_family'] for row in train})
        train_family = np.array([[float(row['task_family'] == family) for family in families] for row in train])
        test_family = np.array([[float(row['task_family'] == family) for family in families] for row in test])
        if kind == 'family':
            x, z = train_family, test_family
        else:
            x = np.column_stack([x, train_family, (x[:, :, None] * train_family[:, None, :]).reshape(len(x), -1)])
            z = np.column_stack([z, test_family, (z[:, :, None] * test_family[:, None, :]).reshape(len(z), -1)])
    if kind == 'quadratic':
        pairs = [(i, j) for i in range(x.shape[1]) for j in range(i, x.shape[1])]
        x = np.column_stack([x, *[x[:, i] * x[:, j] for i, j in pairs]])
        z = np.column_stack([z, *[z[:, i] * z[:, j] for i, j in pairs]])
    if kind.endswith('rbf'):
        kernel = lambda a, b: np.exp(-width * ((a[:, None] - b[None, :]) ** 2).sum(2) / a.shape[1])
        coefficients = np.linalg.solve(kernel(x, x) + alpha * np.diag(1/weights), y - y_mean)
        result = y_mean + kernel(z, x) @ coefficients
        return np.maximum(0, result) if clip else result
    center = np.average(x, axis=0, weights=weights)
    x, z = x - center, z - center
    coefficients = np.linalg.solve(x.T @ (weights[:, None]*x) + alpha * np.eye(x.shape[1]),
                                   x.T @ (weights*(y - y_mean)))
    result = y_mean + z @ coefficients
    return np.maximum(0, result) if clip else result


def grouped(rows, group, spec, feature_names=None, balanced=False):
    records = []
    for held in sorted({row[group] for row in rows}):
        train = [row for row in rows if row[group] != held]
        test = [row for row in rows if row[group] == held]
        values = predict(train, test, spec, feature_names=feature_names, balanced=balanced)
        records.extend({'model_key': row['model_key'], 'dataset_key': row['dataset_key'],
                        'task_family': row['task_family'], 'group': held,
                        'observed': float(row['r_star_bits_per_value']), 'predicted': float(value)}
                       for row, value in zip(test, values, strict=True))
    return records


def rmse(records, group=None):
    if group is not None:
        errors = [np.mean([(r['predicted']-r['observed'])**2 for r in records if r[group] == held])
                  for held in sorted({r[group] for r in records})]
        return float(np.sqrt(np.mean(errors)))
    return float(np.sqrt(np.mean([(r['predicted'] - r['observed']) ** 2 for r in records])))


def select(rows, group, specs, feature_names=None, balanced=False):
    return min(specs, key=lambda spec: rmse(grouped(rows, group, spec, feature_names, balanced),
                                          group if balanced else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/rate/rebuttal_pretraining'))
    parser.add_argument('--panel', choices=('development', 'transposed'), default='development')
    parser.add_argument('--training-rows', action='store_true',
                        help='include the available training row count, known before optimization')
    parser.add_argument('--carrier-values', action='store_true',
                        help='include the adapter value count derived from frozen model dimensions')
    parser.add_argument('--development', type=Path, default=Path('results/rate/rate_law_audit/arms.csv'))
    parser.add_argument('--external', type=Path, default=Path('results/rate/transposed_receiver_panel/arms.csv'))
    parser.add_argument('--external-cells', type=Path, default=Path('results/rate/transposed_receiver_panel/cells.csv'))
    parser.add_argument('--balanced', action='store_true', help='equal receiver/family fitting mass and macro group selection')
    parser.add_argument('--families', nargs='+', choices=('mean', 'text', 'nll', 'linear', 'residual_linear',
                                                        'rbf', 'capacity_interaction', 'capacity_power'))
    parser.add_argument('--extra-feature', action='append', default=[],
                        choices=('planned_epochs', 'adapter_rank', 'learning_rate'))
    args = parser.parse_args()
    feature_names = FEATURES + ('corpus_rows',) if args.training_rows else FEATURES
    if args.carrier_values:
        feature_names += ('carrier_values',)
    feature_names += tuple(args.extra_feature)
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    external = args.external
    source = args.development if args.panel == 'development' else external
    specs = [('mean', 1., 1.)]
    kinds = ['nll', 'text', 'linear', 'quadratic', 'rbf', 'context', 'context_rbf',
             'full', 'full_rbf', 'residual_linear', 'residual_context', 'residual_full',
             'family', 'family_interaction']
    if args.panel == 'transposed':
        kinds += ['carrier', 'carrier_rbf', 'residual_carrier', 'family_carrier']
    if args.families is not None:
        kinds = [kind for kind in args.families if kind != 'mean']
    for kind in kinds:
        widths = [.1, 1., 10.] if kind.endswith('rbf') else [1.]
        if kind == 'capacity_power':
            widths = [.25, .5, 1., 1.5]
        for alpha in [.01, .1, 1., 10., 100.]:
            for width in widths:
                specs.append((kind, alpha, width))
    protocol = {'features': feature_names, 'candidates': specs,
                'balanced': args.balanced,
                'objective': 'equal receiver/family fitting mass; macro outer-group validation' if args.balanced else 'pooled arm MSE',
                'development_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'external_sha256': hashlib.sha256(external.read_bytes()).hexdigest(),
                'status': 'Retrospective exploration on previously exposed panels',
                'selection': 'Nested leave-receiver-out and nested leave-task-family-out; normalization fitted inside each fold',
                'external': 'Only receivers absent from the 67-arm development table; tuning uses development receiver groups only',
                'limits': 'Four development receivers. No prospective claim; this search adds model-selection flexibility.'}
    (root / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    rows = list(csv.DictReader(source.open()))
    anchor_rows = list(csv.DictReader(external.open()))
    # The compact arm export omits measurements already present in cells.csv.
    # Aggregate only the named frozen features, never target or achieved-gain columns.
    cell_path = args.external_cells
    cell_rows = list(csv.DictReader(cell_path.open()))
    for row in anchor_rows + (rows if args.panel == 'transposed' else []):
        cells = [c for c in cell_rows if (c['model_key'], c['dataset_key']) ==
                 (row['model_key'], row['dataset_key'])]
        required = FROZEN_FEATURES + (LORA_FEATURES if any('carrier' in kind for kind in kinds) else ())
        for name in required:
            if name not in row:
                row[name] = float(np.mean([float(c[name]) for c in cells]))
    protocol['frozen_feature_whitelist'] = FROZEN_FEATURES
    protocol['external_cells_sha256'] = hashlib.sha256(cell_path.read_bytes()).hexdigest()
    protocol['residual_model'] = 'Text baseline cross-fitted by receiver within training folds, then residual predicted from frozen features; residual regression permits negative corrections.'
    protocol['family_models'] = 'Known task-family categories, with family-specific frozen-feature slopes. Unseen categories receive no family-specific term. Report transfer to receivers separately from transfer to families.'
    for row in rows + anchor_rows:
        anchors = [r for r in anchor_rows if r['model_key'] == row['model_key']]
        if not anchors:
            raise ValueError('Receiver anchor features unavailable')
        for name in FEATURES:
            mean = float(np.mean([float(r[name]) for r in anchors]))
            row[name + '_anchor_mean'] = mean
            row[name + '_anchor_relative'] = float(row[name]) / max(mean, 1e-12)
    protocol['receiver_context'] = 'Mean frozen features across the available code/math/XBRL anchor panel, plus each feature relative to that receiver mean. Uses anchor features only, never rates.'
    (root / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    reports = {}
    for group in ['model_key', 'task_family']:
        nested = []
        choices = []
        for held in sorted({row[group] for row in rows}):
            train = [row for row in rows if row[group] != held]
            test = [row for row in rows if row[group] == held]
            chosen = select(train, group, specs, feature_names, args.balanced)
            predictions = predict(train, test, chosen, feature_names=feature_names, balanced=args.balanced)
            choices.append({'held': held, 'spec': chosen})
            nested.extend({'model_key': row['model_key'], 'dataset_key': row['dataset_key'],
                           'task_family': row['task_family'], 'observed': float(row['r_star_bits_per_value']),
                           'predicted': float(value)} for row, value in zip(test, predictions, strict=True))
        baselines = {name: rmse(grouped(rows, group, (name, 1., 1.), balanced=args.balanced)) for name in ['mean', 'nll', 'text']}
        macro_baselines = {name: rmse(grouped(rows, group, (name, 1., 1.), balanced=args.balanced), group) for name in ['mean', 'nll', 'text']}
        reports[group] = {'nested_rmse': rmse(nested), 'baselines': baselines,
                          'nested_macro_rmse': rmse(nested, group), 'macro_baselines': macro_baselines,
                          'fold_choices': choices, 'predictions': nested}
        print(group, reports[group]['nested_rmse'], baselines, flush=True)
    chosen = select(rows, 'model_key', specs, feature_names, args.balanced)
    # Freeze the development-only choice before computing external predictions.
    (root / 'external_rule.json').write_text(json.dumps({'spec': chosen, 'features': feature_names,
                                                       'selection': 'Development receiver CV only'}, indent=2) + '\n')
    known = {r['model_key'] for r in rows}
    test = [r for r in anchor_rows if r['model_key'] not in known]
    if not test:
        reports['external'] = {'status': 'No additional receiver held out beyond nested group validation'}
        (root / 'nested_results.json').write_text(json.dumps(reports, indent=2) + '\n')
        return
    predictions = predict(rows, test, chosen, feature_names=feature_names, balanced=args.balanced)
    records = [{'model_key': r['model_key'], 'dataset_key': r['dataset_key'],
                'observed': float(r['r_star_bits_per_value']), 'predicted': float(v)}
               for r, v in zip(test, predictions, strict=True)]
    reports['external'] = {'spec': chosen, 'rmse': rmse(records), 'predictions': records,
                           'baselines': {name: float(np.sqrt(np.mean((predict(rows, test, (name, 1., 1.), balanced=args.balanced) -
                                np.array([float(r['r_star_bits_per_value']) for r in test])) ** 2)))
                                         for name in ['mean', 'nll', 'text']}}
    (root / 'nested_results.json').write_text(json.dumps(reports, indent=2) + '\n')
    print('external', reports['external'], flush=True)


if __name__ == '__main__':
    main()
