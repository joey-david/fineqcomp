import random

import numpy as np
import torch

from scripts.analysis.optimization_budget import preserve_training_state
from fineqcomp.adapters import trainable_state
from fineqcomp.config import ModelSpec, TrainingSpec
from fineqcomp.data import Example
from fineqcomp.training import causal_nll, train_adapter
from test_training import TinyLM, Tokenizer


def test_prefix_measurement_preserves_a_stochastic_training_trajectory(tmp_path):
    class DropoutLM(TinyLM):
        def __init__(self):
            super().__init__()
            self.dropout=torch.nn.Dropout(.25)
        def forward(self,input_ids,labels,attention_mask=None):
            from types import SimpleNamespace
            logits=self.head(self.dropout(self.embedding(input_ids)))
            loss=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,32),labels[:,1:].reshape(-1),ignore_index=-100)
            return SimpleNamespace(logits=logits,loss=loss)
    examples=[Example(str(i),f'prompt{i}','answer'*(i+1),{}) for i in range(6)]
    model_spec=ModelSpec('tiny','tiny','local','bf16')
    spec=TrainingSpec(epochs=3,learning_rate=.01,effective_batch_size=2,micro_batch_size=1,
                      max_length=128,max_updates=4,eval_every_updates=2,restore_best=False)
    results=[]
    for measured in [False,True]:
        torch.manual_seed(41);np.random.seed(41);random.seed(41)
        model=DropoutLM();tokenizer=Tokenizer()
        def callback(step,optimizer):
            if step not in [1,3]:return
            with preserve_training_state(model):
                with torch.no_grad():
                    for p in model.parameters():p.add_(torch.randn_like(p))
                causal_nll(model,tokenizer,examples,model_spec,128,2)
                np.random.normal(size=10);random.random()
        train_adapter(model,tokenizer,examples,examples,model_spec,spec,17,
                      tmp_path/f'{measured}.jsonl',on_update=callback if measured else None)
        results.append((trainable_state(model),torch.get_rng_state()))
    assert all(torch.equal(results[0][0][k],results[1][0][k]) for k in results[0][0])
    assert torch.equal(results[0][1],results[1][1])
