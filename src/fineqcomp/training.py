"""Small explicit SFT loop with prompt masking and validation selection."""

from __future__ import annotations

import json
import hashlib
import math
import random
import time
from dataclasses import asdict
from contextlib import nullcontext
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import numpy as np
from torch.utils.data import DataLoader

from fineqcomp.adapters import restore_trainable_state, trainable_state
from fineqcomp.config import ModelSpec, TrainingSpec
from fineqcomp.data import Example
from fineqcomp.modeling import (
    CausalExampleDataset,
    causal_collate,
    inference_autocast,
    model_device,
)


def autocast_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


@torch.no_grad()
def causal_nll(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: list[Example],
    model_spec: ModelSpec,
    max_length: int,
    batch_size: int,
    label_span: str = "all",
    answer_marker: str | None = None,
    answer_marker_from_end: bool = True,
    return_batches: bool = False,
) -> dict[str, Any]:
    """Mean NLL over the scored tokens, which `label_span` can narrow."""
    dataset = CausalExampleDataset(
        tokenizer,
        examples,
        model_spec,
        max_length,
        label_span,
        answer_marker,
        answer_marker_from_end,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda rows: causal_collate(rows, tokenizer.pad_token_id),
    )
    device = model_device(model)
    total_loss = 0.0
    total_tokens = 0
    batches = []
    offset = 0
    model.eval()
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with inference_autocast(model, device):
            output = model(**batch)
        tokens = int((batch["labels"] != -100).sum().item())
        total_loss += float(output.loss.item()) * tokens
        total_tokens += tokens
        if return_batches:
            size = batch["input_ids"].shape[0]
            batches.append({"example_ids": dataset.example_ids[offset:offset + size],
                            "sum_nll": float(output.loss.item()) * tokens, "tokens": tokens})
            offset += size
    result = {
        "nll": total_loss / max(total_tokens, 1),
        "bits_per_token": total_loss / max(total_tokens, 1) / math.log(2),
        "total_bits": total_loss / math.log(2),
        "nll_tokens": total_tokens,
    }
    if return_batches:
        result["batches"] = batches
    return result


def _training_rng_state():
    numpy_state = np.random.get_state()
    return {'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'python': random.getstate(),
            'numpy': (numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                      int(numpy_state[3]), float(numpy_state[4]))}


def _restore_training_rng(state):
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Checkpoint CUDA RNG device count differs')
        torch.cuda.set_rng_state_all(state['cuda'])
    random.setstate(state['python'])
    name, keys, position, gaussian, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))


def _training_contract(dataset, calibration_examples, model, model_spec, spec, seed,
                       answer_marker, answer_marker_from_end):
    digest = hashlib.sha256()
    for identifier, row in zip(dataset.example_ids, dataset.rows, strict=True):
        digest.update(json.dumps(identifier).encode())
        for key, value in sorted(row.items()):
            digest.update(json.dumps([key, list(value.shape), str(value.dtype)]).encode())
            digest.update(value.contiguous().numpy().tobytes())
    calibration = [(r.example_id, r.prompt, r.response) for r in calibration_examples]
    return {'format': 1, 'model': asdict(model_spec), 'training': asdict(spec), 'seed': seed,
            'runtime': {'torch': str(torch.__version__), 'numpy': str(np.__version__)},
            'train_sha256': digest.hexdigest(),
            'calibration_sha256': hashlib.sha256(json.dumps(calibration).encode()).hexdigest(),
            'answer_marker': answer_marker, 'answer_marker_from_end': answer_marker_from_end,
            'trainable_shapes': {name: [list(p.shape), str(p.dtype)] for name, p in model.named_parameters()
                                 if p.requires_grad}}


def _save_training_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    torch.save(payload, temporary)
    temporary.replace(path)


def train_adapter(
    model: torch.nn.Module,
    tokenizer: Any,
    train_examples: list[Example],
    calibration_examples: list[Example],
    model_spec: ModelSpec,
    spec: TrainingSpec,
    seed: int,
    log_path: str | Path,
    answer_marker: str | None = None,
    answer_marker_from_end: bool = True,
    on_update: Callable[[int, torch.optim.Optimizer], None] | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 100,
) -> dict[str, Any]:
    """Train only marked adapter tensors, ending on the best or the last state.

    `spec.label_span` decides which part of the response carries the loss, and
    validation is scored on the same span, so an arm that is only taught the
    final answer is also selected on the final answer. `spec.restore_best`
    decides whether the run ends on its best scored state; with it off the
    validation scores are a log and nothing more.
    """
    if spec.effective_batch_size % spec.micro_batch_size:
        raise ValueError("effective batch size must divide by micro batch size")
    if spec.attention_backend not in {"auto", "math"}:
        raise ValueError("attention_backend must be auto or math")
    if checkpoint_path is not None and checkpoint_every < 1:
        raise ValueError('Checkpoint cadence must be positive')
    accumulation = spec.effective_batch_size // spec.micro_batch_size
    dataset = CausalExampleDataset(
        tokenizer,
        train_examples,
        model_spec,
        spec.max_length,
        spec.label_span,
        answer_marker,
        answer_marker_from_end,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=spec.micro_batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=lambda rows: causal_collate(rows, tokenizer.pad_token_id),
    )
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=spec.learning_rate,
        betas=(spec.adam_beta1, spec.adam_beta2),
        weight_decay=spec.weight_decay,
    )
    updates_per_epoch = math.ceil(len(loader) / accumulation)
    total_updates = updates_per_epoch * spec.epochs
    if spec.max_updates is not None:
        total_updates = min(total_updates, int(spec.max_updates))
    if total_updates < 1:
        raise ValueError("training was asked for fewer than one optimizer update")
    warmup_steps = int(total_updates * spec.warmup_ratio)
    from transformers import get_cosine_schedule_with_warmup

    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_updates)
    device = model_device(model)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_at = time.perf_counter()
    best_nll = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    update = 0
    checkpoint_target = Path(checkpoint_path) if checkpoint_path is not None else None
    contract = (_training_contract(dataset, calibration_examples, model, model_spec, spec, seed,
                                   answer_marker, answer_marker_from_end) if checkpoint_target is not None else None)
    resumed = None
    elapsed_offset = 0.
    resumed_from = 0
    if checkpoint_target is not None and checkpoint_target.exists():
        resumed = torch.load(checkpoint_target, map_location='cpu', weights_only=True)
        if resumed['contract'] != contract:
            raise ValueError('Training checkpoint inputs differ')
        restore_trainable_state(model, resumed['weights'])
        optimizer.load_state_dict(resumed['optimizer'])
        scheduler.load_state_dict(resumed['scheduler'])
        update = resumed['update']
        resumed_from = update
        best_nll, best_state = resumed['best_nll'], resumed['best_state']
        elapsed_offset = resumed['elapsed_seconds']
        _restore_training_rng(resumed['rng'])
    log_target = Path(log_path)
    log_target.parent.mkdir(parents=True, exist_ok=True)
    def checkpoint(epoch: int, train_loss: float, log) -> None:
        """Score the held-out split and keep the best adapter state seen."""
        nonlocal best_nll, best_state
        validation = causal_nll(
            model,
            tokenizer,
            calibration_examples,
            model_spec,
            spec.max_length,
            spec.micro_batch_size,
            spec.label_span,
            answer_marker,
            answer_marker_from_end,
        )
        if not math.isfinite(float(validation["nll"])):
            raise FloatingPointError(f"nonfinite validation loss at update {update}")
        record = {
            "epoch": epoch,
            "updates": update,
            "train_loss": train_loss,
            "validation_nll": validation["nll"],
            "learning_rate": scheduler.get_last_lr()[0],
        }
        log.write(json.dumps(record, sort_keys=True) + "\n")
        log.flush()
        if float(validation["nll"]) < best_nll:
            best_nll = float(validation["nll"])
            best_state = trainable_state(model)
        model.train()

    attention = nullcontext()
    if spec.attention_backend == "math":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        attention = sdpa_kernel(SDPBackend.MATH)
    with log_target.open("a") as log, attention:
        first_epoch = resumed['epoch'] if resumed is not None else 0
        if update >= total_updates:
            first_epoch = spec.epochs
        for epoch in range(first_epoch, spec.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            micro_steps = 0
            skip_batches = 0
            if resumed is not None and epoch == first_epoch:
                generator.set_state(resumed['epoch_generator'])
                running_loss, micro_steps = resumed['running_loss'], resumed['micro_steps']
                skip_batches = resumed['next_batch']
            epoch_generator = generator.get_state() if checkpoint_target is not None else None
            for batch_index, batch in enumerate(loader):
                if batch_index < skip_batches:
                    continue
                batch = {key: value.to(device) for key, value in batch.items()}
                group_start = (batch_index // accumulation) * accumulation
                group_size = min(accumulation, len(loader) - group_start)
                amp = (
                    torch.amp.autocast("cuda", dtype=autocast_dtype(device))
                    if device.type == "cuda"
                    else nullcontext()
                )
                with amp:
                    loss = model(**batch).loss / group_size
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(
                        f"nonfinite training loss at update {update}, batch {batch_index}; "
                        f"shape={tuple(batch['input_ids'].shape)}, "
                        f"scored_tokens={int((batch['labels'][:, 1:] != -100).sum())}"
                    )
                loss.backward()
                running_loss += float(loss.item()) * group_size
                micro_steps += 1
                at_boundary = (batch_index + 1) % accumulation == 0
                at_end = batch_index + 1 == len(loader)
                if at_boundary or at_end:
                    try:
                        torch.nn.utils.clip_grad_norm_(
                            parameters, spec.max_grad_norm, error_if_nonfinite=True
                        )
                    except RuntimeError as error:
                        if "non-finite" not in str(error):
                            raise
                        bad = [name for name, parameter in model.named_parameters()
                               if parameter.grad is not None
                               and not torch.isfinite(parameter.grad).all().item()]
                        raise FloatingPointError(
                            f"nonfinite training gradient before update {update + 1}, "
                            f"batch {batch_index}; nonfinite_parameters={bad[:5]}"
                        ) from error
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    update += 1
                    if on_update is not None:
                        on_update(update, optimizer)
                    # Score on a fixed update cadence and at the very last
                    # update, never at epoch ends. Arms that reach the same
                    # update count through different epoch counts must get the
                    # same number of candidates: best-state restore is a
                    # maximum over them, so more epochs would otherwise hand
                    # the duplicated arms a better checkpoint for free, biased
                    # along the axis the experiment is testing.
                    cadence = spec.eval_every_updates
                    if (cadence and update % cadence == 0) or update >= total_updates:
                        checkpoint(
                            epoch + 1, running_loss / max(micro_steps, 1), log
                        )
                    if checkpoint_target is not None and (update % checkpoint_every == 0 or update >= total_updates):
                        _save_training_checkpoint(checkpoint_target, {
                            'contract': contract, 'weights': trainable_state(model),
                            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                            'update': update, 'epoch': epoch, 'next_batch': batch_index + 1,
                            'epoch_generator': epoch_generator, 'running_loss': running_loss,
                            'micro_steps': micro_steps, 'best_nll': best_nll, 'best_state': best_state,
                            'rng': _training_rng_state(),
                            'elapsed_seconds': elapsed_offset + time.perf_counter() - started_at,
                        })
                    # The cap is what lets arms with 128 and 10,128 rows spend
                    # the same budget. Without it the larger arm would buy both
                    # more data and more gradient steps, and the experiment
                    # could not tell the two apart.
                    if update >= total_updates:
                        break
            if update >= total_updates:
                break
    if best_state is None:
        raise RuntimeError("training did not produce a validation state")
    model.train()
    if spec.restore_best:
        restore_trainable_state(model, best_state)
    result = {
        "train_examples": len(dataset),
        "epochs": spec.epochs,
        "optimizer_updates": update,
        "best_validation_nll": best_nll,
        "restored_best": spec.restore_best,
        "attention_backend": spec.attention_backend,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "adapter_rank": next(iter(model.peft_config.values())).r
        if hasattr(model, "peft_config")
        else None,
        "elapsed_seconds": elapsed_offset + time.perf_counter() - started_at,
        "peak_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }
    if checkpoint_target is not None:
        result['resumed_from_update'] = resumed_from
    return result
