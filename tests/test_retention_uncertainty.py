import json
import math
from types import SimpleNamespace

import numpy as np
import torch

from fineqcomp.config import ModelSpec
from fineqcomp.data import Example
from fineqcomp.evaluation import completion_nll
from fineqcomp.training import causal_nll
from scripts.analysis.retention_uncertainty import bootstrap_rates, scoring_examples


def test_codec_selection_preserves_the_audited_family_without_missing_fp16():
    import pytest
    from scripts.analysis.retention_uncertainty import selected_codecs
    record = {"codecs": [{"codec_key": key} for key in ["fp16", "binary", "uniform2"]]}
    assert [r["codec_key"] for r in selected_codecs(record, ["binary", "uniform2"])] == ["binary", "uniform2"]
    with pytest.raises(ValueError):
        selected_codecs(record, ["missing"])
    with pytest.raises(ValueError):
        selected_codecs(record, ["binary", "binary"])


def test_native_batches_keep_original_loss_precision_and_ids():
    from test_training import TinyLM, Tokenizer
    class RoundedLM(TinyLM):
        def forward(self, **kwargs):
            result = super().forward(**kwargs)
            result.loss = result.loss.to(torch.bfloat16).float()
            return result
    torch.manual_seed(17)
    model, tokenizer = RoundedLM(), Tokenizer()
    examples = [Example(str(i), "question", "answer" * (i + 1), {}) for i in range(5)]
    spec = ModelSpec("tiny", "tiny", "local", "bf16")
    original = causal_nll(model, tokenizer, examples, spec, 128, 2)
    measured = causal_nll(model, tokenizer, examples, spec, 128, 2, return_batches=True)
    assert all(measured[k] == value for k, value in original.items())
    assert [key for batch in measured["batches"] for key in batch["example_ids"]] == [str(i) for i in range(5)]
    assert sum(r["sum_nll"] for r in measured["batches"]) / sum(r["tokens"] for r in measured["batches"]) == measured["nll"]
    manual = completion_nll(model, tokenizer, examples, spec, 128, 2)
    assert abs(sum(r["sum_nll"] for r in manual) / sum(r["tokens"] for r in manual) - measured["nll"]) > 1e-5


def test_question_pairing_cancels_large_shared_loss_offsets():
    def channel(name, values, rate=None):
        row = {"key": name, "example_ids": ["a", "b"], "tokens": [1, 3], "sum_nll": values}
        if rate is not None:
            row["file_bits_per_value"] = rate
        return row
    channels = [channel("base", [10., 300.]), channel("raw", [9., 297.]),
                channel("low", [9.4, 298.2], .5), channel("high", [9., 297.], 1.)]
    result = bootstrap_rates(channels, 200, 11)
    assert math.isclose(result["point"]["raw"]["interpolated"], .875)
    np.testing.assert_allclose(result["ci95_conditional_on_valid_reference_and_crossing"]["raw"]["interpolated"], [.875, .875])
    assert result["point"]["raw"]["first_measured_file"] == 1.
    for channel in channels:
        channel["expected_bits_per_token"] = -50.
        channel["reproduction_passed"] = False
    # Archival-drift flags must never recenter the actual loss samples.
    assert bootstrap_rates(channels, 200, 11) == result
    json.dumps(result)  # The exported report must contain plain JSON scalars.


def test_nonpositive_bootstrap_references_are_counted():
    channels = [{"key": name, "example_ids": ["a", "b"], "tokens": [1, 1],
                 "sum_nll": [1., 1.], **({"file_bits_per_value": 1.} if name == "codec" else {})}
                for name in ["base", "raw", "codec"]]
    result = bootstrap_rates(channels, 100, 11)
    assert result["invalid_reference_draws"] == {"raw": 100, "best_decoded": 100}
    assert result["ci95_conditional_on_valid_reference_and_crossing"]["raw"]["interpolated"] is None


def test_filtered_example_ids_and_token_weighted_loss_match_original_scorer():
    class Tokenizer:
        pad_token_id, eos_token_id = 0, 1
        def encode(self, text, add_special_tokens=False):
            return ([2] if add_special_tokens else []) + [3 + ord(c) % 10 for c in text]
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(16, 8)
            self.head = torch.nn.Linear(8, 16)
        def get_input_embeddings(self):
            return self.embedding
        def forward(self, input_ids, attention_mask=None, labels=None):
            logits = self.head(self.embedding(input_ids))
            if labels is None:
                logits = logits.clone()
                logits[..., 0] += 1.0
            loss = None if labels is None else torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 16), labels[:, 1:].reshape(-1), ignore_index=-100)
            return SimpleNamespace(logits=logits, loss=loss)
    torch.manual_seed(11)
    model, tokenizer = Model(), Tokenizer()
    spec = ModelSpec("tiny", "tiny", "local", "bf16")
    run = SimpleNamespace(model=spec, training=SimpleNamespace(label_span="all", max_length=16))
    examples = [Example("short", "p", "a", {}), Example("dropped", "x" * 30, "a", {}),
                Example("long", "p", "bbbbbb", {})]
    kept = scoring_examples(tokenizer, examples, run)
    assert [e.example_id for e in kept] == ["short", "long"]
    measured = completion_nll(model, tokenizer, kept, spec, 16, 2)
    original = causal_nll(model, tokenizer, examples, spec, 16, 2)
    pooled = sum(r["sum_nll"] for r in measured) / sum(r["tokens"] for r in measured)
    assert math.isclose(pooled, original["nll"], abs_tol=1e-6)
    assert not math.isclose(pooled, np.mean([r["mean_nll"] for r in measured]), abs_tol=.001)
