"""The repaired grouping must preserve changes to carrier and utility."""
import copy
import importlib
from pathlib import Path


def test_condition_key_keeps_rank_and_utility_separate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts/analysis'))
    module = importlib.import_module('pretraining_development')
    config = {'adapter': {'key': 'name', 'rank': 16},
              'training': {'label_span': 'all', 'epochs': 4}, 'codecs': [], 'seed': 11}
    first = module.condition(config)[0]
    rank = copy.deepcopy(config)
    rank['adapter']['rank'] = 64
    span = copy.deepcopy(config)
    span['training']['label_span'] = 'answer'
    assert first != module.condition(rank)[0]
    assert first != module.condition(span)[0]
    renamed = copy.deepcopy(config)
    renamed['adapter']['key'] = 'another name'
    renamed['seed'] = 22
    assert first == module.condition(renamed)[0]
