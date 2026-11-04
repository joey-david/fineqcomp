"""Checks for target isolation in the pretraining prediction experiments."""
from pathlib import Path
import runpy

import numpy as np


analysis = runpy.run_path(str(Path(__file__).parents[1] / 'scripts/analysis/pretraining_prediction.py'))


def rows():
    records = []
    for i in range(8):
        row = {'model_key': f'm{i // 2}', 'dataset_key': f'd{i % 2}',
               'task_family': f'f{i % 2}', 'r_star_bits_per_value': .2 + i / 10,
               'corpus_rows': 8000, 'carrier_values': 20_000_000 + i*100_000}
        for j, name in enumerate(analysis['FROZEN_FEATURES'] + analysis['LORA_FEATURES']):
            row[name] = .1 + ((i + j) % 5) / 10
        for name in analysis['FEATURES']:
            row[name + '_anchor_mean'] = .3
            row[name + '_anchor_relative'] = row[name] / .3
        records.append(row)
    return records


def test_test_targets_cannot_change_predictions():
    train, test = rows()[:6], rows()[6:]
    changed = [{**row, 'r_star_bits_per_value': 1e9} for row in test]
    for kind in ['linear', 'rbf', 'context', 'full', 'carrier', 'family_interaction',
                 'family_carrier', 'residual_linear', 'residual_full']:
        a = analysis['predict'](train, test, (kind, 1., 1.))
        b = analysis['predict'](train, changed, (kind, 1., 1.))
        np.testing.assert_allclose(a, b, atol=0, rtol=0)


def test_linear_normalization_uses_training_rows_only():
    train, test = rows()[:6], rows()[6:7]
    extreme = {**test[0], **{name: 1e12 for name in analysis['FEATURES']}}
    a = analysis['predict'](train, test, ('linear', 1., 1.))
    b = analysis['predict'](train, test + [extreme], ('linear', 1., 1.))
    np.testing.assert_allclose(a, b[:1], atol=1e-12)


def test_balancing_does_not_give_a_large_receiver_more_fitting_mass():
    data = rows()
    data += [{**data[0], 'dataset_key': 'extra1'}, {**data[0], 'dataset_key': 'extra2'}]
    weights = analysis['sample_weights'](data, True)
    totals = {model: sum(w for r, w in zip(data, weights) if r['model_key'] == model)
              for model in {r['model_key'] for r in data}}
    np.testing.assert_allclose(list(totals.values()), np.full(4, len(data)/4))
    a = analysis['predict'](data[:6], data[6:8], ('linear', 1., 1.), balanced=True,
                            feature_names=analysis['FEATURES']+('carrier_values', 'corpus_rows'))
    changed = [{**r, 'r_star_bits_per_value': 1e9} for r in data[6:8]]
    b = analysis['predict'](data[:6], changed, ('linear', 1., 1.), balanced=True,
                            feature_names=analysis['FEATURES']+('carrier_values', 'corpus_rows'))
    np.testing.assert_array_equal(a, b)
    for kind in ['capacity_interaction', 'capacity_power']:
        spec = (kind, 1., .5)
        a = analysis['predict'](data[:6], data[6:8], spec, balanced=True,
                                feature_names=analysis['FEATURES']+('carrier_values',))
        b = analysis['predict'](data[:6], changed, spec, balanced=True,
                                feature_names=analysis['FEATURES']+('carrier_values',))
        np.testing.assert_array_equal(a, b)
