"""Interrupted original-learner runs preserve their exact stochastic path."""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import fineqcomp.training as training
from fineqcomp.config import ModelSpec, TrainingSpec
from fineqcomp.data import Example
from test_training import TinyLM, Tokenizer


class DropoutLM(TinyLM):
    def forward(self, input_ids, labels, attention_mask=None):
        hidden = torch.nn.functional.dropout(self.embedding(input_ids), .25, self.training)
        logits = self.head(hidden)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 32),
                                                 labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(logits=logits, loss=loss)


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)


def callback(model):
    def change(step, optimizer):
        value = random.random() + float(np.random.standard_normal()) + float(torch.rand(()))
        with torch.no_grad():
            model.embedding.weight.add_(value*1e-5)
    return change


@pytest.mark.parametrize('stop', [1, 2, 5, 6])
@pytest.mark.parametrize('restore_best', [False, True])
def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch, stop, restore_best):
    # Complete public optimizer/scheduler lazy imports before controlled RNG trials.
    from transformers import get_cosine_schedule_with_warmup
    warm = torch.optim.AdamW(DropoutLM().parameters(), lr=.01)
    warm.zero_grad(set_to_none=True)
    get_cosine_schedule_with_warmup(warm, 0, 1)
    examples = [Example(str(i), 'prompt'+str(i), 'answer'*(i+1), {}) for i in range(5)]
    model_spec = ModelSpec('tiny', 'tiny', 'local', 'bf16')
    spec = TrainingSpec(epochs=3, learning_rate=.01, effective_batch_size=4,
                        micro_batch_size=2, max_length=64, eval_every_updates=2,
                        restore_best=restore_best)
    seed(37)
    full = DropoutLM()
    training.train_adapter(full, Tokenizer(), examples, examples[:2], model_spec, spec, 17,
                           tmp_path/'full.jsonl', on_update=callback(full))
    expected_rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    seed(37)
    interrupted = DropoutLM()
    save = training._save_training_checkpoint

    class Interrupted(Exception):
        pass

    def save_then_stop(path, payload):
        save(path, payload)
        if payload['update'] == stop:
            raise Interrupted()

    monkeypatch.setattr(training, '_save_training_checkpoint', save_then_stop)
    with pytest.raises(Interrupted):
        training.train_adapter(interrupted, Tokenizer(), examples, examples[:2], model_spec, spec, 17,
                               tmp_path/'resume.jsonl', on_update=callback(interrupted),
                               checkpoint_path=tmp_path/'resume.pt', checkpoint_every=1)
    monkeypatch.setattr(training, '_save_training_checkpoint', save)
    seed(999)
    resumed = DropoutLM()
    result = training.train_adapter(resumed, Tokenizer(), examples, examples[:2], model_spec, spec, 17,
                                    tmp_path/'resume.jsonl', on_update=callback(resumed),
                                    checkpoint_path=tmp_path/'resume.pt', checkpoint_every=1)
    assert result['optimizer_updates'] == 6 and result['resumed_from_update'] == stop
    for name, value in full.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], value, atol=0, rtol=0)
    assert torch.equal(torch.get_rng_state(), expected_rng[0])
    assert random.getstate() == expected_rng[1]
    np.testing.assert_array_equal(np.random.get_state()[1], expected_rng[2][1])
    assert np.random.get_state()[2:] == expected_rng[2][2:]
    assert (tmp_path/'resume.jsonl').read_text() == (tmp_path/'full.jsonl').read_text()


def test_resume_rejects_changed_training_data(tmp_path):
    examples = [Example(str(i), 'prompt', 'answer', {}) for i in range(3)]
    model_spec = ModelSpec('tiny', 'tiny', 'local', 'bf16')
    spec = TrainingSpec(epochs=1, learning_rate=.01, effective_batch_size=2,
                        micro_batch_size=1, max_length=32)
    training.train_adapter(TinyLM(), Tokenizer(), examples, examples[:1], model_spec, spec, 17,
                           tmp_path/'log', checkpoint_path=tmp_path/'resume.pt')
    with pytest.raises(ValueError, match='inputs differ'):
        training.train_adapter(TinyLM(), Tokenizer(), examples[1:], examples[:1], model_spec, spec, 17,
                               tmp_path/'log', checkpoint_path=tmp_path/'resume.pt')
