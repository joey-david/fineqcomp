"""Audit failures that token-count checks alone would miss."""
import copy
import math

import pytest

from scripts.analysis.pretraining_score import audit_loss


def loss():
    return {'batches': [{'example_ids': ['a', 'b'], 'tokens': 7, 'sum_nll': 3.5}],
            'nll_tokens': 7, 'bits_per_token': .5/math.log(2)}


def test_equal_token_counts_do_not_hide_different_evaluation_ids():
    a = loss()
    b = copy.deepcopy(a)
    b['batches'][0]['example_ids'] = ['c', 'd']
    assert audit_loss(a) != audit_loss(b)


def test_repeated_ids_and_inconsistent_aggregates_are_rejected():
    a = loss()
    a['batches'][0]['example_ids'] = ['a', 'a']
    with pytest.raises(ValueError, match='duplicated'):
        audit_loss(a)
    a = loss()
    a['bits_per_token'] += .1
    with pytest.raises(ValueError, match='aggregate'):
        audit_loss(a)
