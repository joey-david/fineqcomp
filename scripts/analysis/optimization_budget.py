"""Matched optimizer-budget prefixes with native/SVD codec controls.

One fixed-horizon HF Trainer trajectory per receiver/corpus; evaluation restores
weights and RNG before training continues. HF checkpoints resume optimizer,
scheduler, RNG and data order. This is a new sensitivity study, not a replay of
the paper's original small training loop.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from importlib.metadata import version
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fineqcomp.adapters import (apply_adapter_tensors, restore_trainable_state,
                                save_adapter, trainable_state)
from fineqcomp.artifacts import claim_run, read_json, sha256, write_json
from fineqcomp.codec import decode_adapter_tensor_map, encode_tensor_map, truncate_lora_rank
from fineqcomp.config import CodecSpec, RunSpec, load_campaign
from fineqcomp.data import read_jsonl
from fineqcomp.modeling import CausalExampleDataset, ModelSession, causal_collate
from fineqcomp.rstar import r_star
from fineqcomp.training import causal_nll


@contextmanager
def preserve_training_state(model):
    """Keep measurement from changing the next training update."""
    weights, mode = trainable_state(model), model.training
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    py, numpy = random.getstate(), np.random.get_state()
    try:
        yield weights
    finally:
        restore_trainable_state(model, weights)
        model.train(mode)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        random.setstate(py)
        np.random.set_state(numpy)


def frozen_model_hash(model):
    trainable = {name for name,p in model.named_parameters() if p.requires_grad}
    digest = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        if name in trainable:
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Cannot fingerprint frozen state {name}")
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def measure_prefix(session, run, native, cal, baseline, codecs, root, step, *, include_svd=True):
    identity = {"step":step,"raw_hash":None}
    raw_path = root / "raw.pt"
    if not raw_path.exists():
        save_adapter(raw_path, native)
    else:
        saved = torch.load(raw_path, map_location="cpu", weights_only=True)
        if set(saved)!=set(native) or any(not torch.equal(saved[k],native[k]) for k in saved):
            raise ValueError("A resumed prefix differs from the saved trajectory")
    identity["raw_hash"] = sha256(raw_path)
    old = read_json(root / "input.json")
    if old is not None and old != identity:
        raise ValueError("Prefix measurement input changed")
    write_json(root / "input.json", identity)
    if (root / "summary.json").exists():
        return
    raw_loss = causal_nll(session.model,session.tokenizer,cal,run.model,run.training.max_length,
                          run.training.micro_batch_size,return_batches=True)
    if not math.isfinite(raw_loss['bits_per_token']) or raw_loss['nll_tokens']!=baseline['nll_tokens']:
        raise FloatingPointError('Invalid raw-prefix loss or changed scoring tokens')
    raw_gain = baseline["bits_per_token"]-raw_loss["bits_per_token"]
    write_json(root / "raw_loss.json",raw_loss)
    original_values = sum(t.numel() for t in native.values())
    rows=[]
    carriers={"native":native}
    if include_svd:
        carriers["svd"] = truncate_lora_rank(native,run.adapter.rank)
    for carrier,tensors in carriers.items():
        apply_adapter_tensors(session.model,tensors)
        unquantized=causal_nll(session.model,session.tokenizer,cal,run.model,run.training.max_length,
                              run.training.micro_batch_size)
        if not math.isfinite(unquantized['bits_per_token']):
            raise FloatingPointError('Nonfinite unquantized carrier loss')
        write_json(root / carrier / "unquantized.json",unquantized)
        for key,spec in codecs.items():
            path=root/carrier/(key+'.fqcb');record_path=path.with_suffix('.json')
            cached=read_json(record_path)
            if cached is None:
                storage=encode_tensor_map(tensors,path,int(spec['bits']),
                    quantizer=spec.get('quantizer','midrise'),blend=float(spec.get('blend',0.)),
                    metadata={"study":run.run_id,"step":step,"carrier":carrier})
                _,decoded=decode_adapter_tensor_map(path)
                apply_adapter_tensors(session.model,decoded)
                measured=causal_nll(session.model,session.tokenizer,cal,run.model,run.training.max_length,
                                    run.training.micro_batch_size,return_batches=True)
                if not math.isfinite(measured['bits_per_token']) or measured['nll_tokens']!=baseline['nll_tokens']:
                    raise FloatingPointError('Invalid coded loss or changed scoring tokens')
                cached={"carrier":carrier,"codec":key,"file_bits":storage['file_bits'],
                    "rate":storage['file_bits']/original_values,
                    "gain":baseline['bits_per_token']-measured['bits_per_token'],"loss":measured}
                write_json(record_path,cached)
            rows.append(cached)
            print(f"step={step} {carrier}/{key}: gain={cached['gain']:.6f}",flush=True)
    union=max(raw_gain,*[r['gain'] for r in rows]);rates=[]
    for carrier in carriers:
        points=[r for r in rows if r['carrier']==carrier]
        for tau in [.5,.75,.9,.95]:
            for mode,ref in [('raw',raw_gain),('union_best',union)]:
                result=r_star(points,target=tau,rate_key='rate',value_key='gain',reference=ref)
                feasible=[r['rate'] for r in points if ref>0 and r['gain']>=tau*ref]
                rates.append({"carrier":carrier,"tau":tau,"reference_mode":mode,
                    "reference_gain":ref,"interpolated":result.get('r_star'),
                    "first_measured_file":min(feasible) if feasible else None})
    write_json(root/'summary.json',{"step":step,"raw_gain":raw_gain,"rates":rates,
        "calibration_examples":len(cal),"original_values":original_values,
        "scope":"Held-out loss, not task accuracy. Both carriers use the same trained prefix and shared reference."})


def run_case(config, index, out, smoke):
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint, enable_full_determinism
    from torch.nn.attention import SDPBackend, sdpa_kernel

    class NativeLossTrainer(Trainer):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.model_accepts_loss_kwargs=False
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            outputs=model(**inputs)
            return (outputs.loss,outputs) if return_outputs else outputs.loss

    cell=config['cells'][index];source=Path(config['source_state']);root=out/cell['key']
    with claim_run(root) as acquired:
        if not acquired:
            raise RuntimeError('Budget cell already running')
        template_path=source/'runs'/cell['source_run_id']/'config.json'
        run=RunSpec.from_dict(read_json(template_path))
        horizon=4 if smoke else config['updates'];steps=[2,4] if smoke else config['checkpoints']
        spec=replace(run.training,epochs=4,max_updates=horizon,restore_best=False,attention_backend='math',
            learning_rate=.0002,effective_batch_size=16,micro_batch_size=4,max_length=1024,
            warmup_ratio=.03,weight_decay=0.,adam_beta1=.9,adam_beta2=.95,max_grad_norm=1.,label_span='all')
        codecs=load_campaign(Path(config['codec_config']))['codecs']
        codecs={**codecs,**config.get('extra_codecs',{})}
        if smoke:
            codecs={k:codecs[k] for k in ['fp16','binary','uniform2']}
        run=replace(run,run_id=cell['key'],study='rebuttal_budget_prefix',seed=config['optimization_seed'],training=spec,
                    codecs=tuple(CodecSpec(key=k,**v) for k,v in codecs.items()))
        if run.adapter.rank!=16 or run.adapter.dropout or run.adapter.init!='default':
            raise ValueError('Budget panel fixes rank16, default init and zero dropout')
        data=source/'prepared/natural'/run.dataset_key/f"seed{config['data_seed']}"
        train=read_jsonl(data/'train.jsonl')[:config['train_rows']];cal=read_jsonl(data/'calibration.jsonl')
        prompts={r.prompt for r in train};cal=[r for r in cal if r.prompt not in prompts]
        if smoke:
            train,cal=train[:32],cal[:4]
        if len(cal)<2:
            raise ValueError('Too few disjoint calibration rows')
        inputs={str(p):sha256(p) for p in [template_path,data/'train.jsonl',data/'calibration.jsonl']}
        inputs[config['codec_config']]=sha256(Path(config['codec_config']))
        lock={"run":run.to_dict(),"data_seed":config['data_seed'],"optimization_seed":run.seed,
            "train_rows":len(train),"calibration_rows":len(cal),"inputs":inputs,"checkpoints":steps,
            "calibration_filter":"Exact prompt overlap with the selected training rows removed.",
            "runtime_versions":{k:version(k) for k in ['torch','transformers','peft','bitsandbytes']},
            "implementation_sha256":{str(p):sha256(p) for p in Path('src/fineqcomp').rglob('*.py')},
            "config_sha256":hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            "script_sha256":sha256(Path(__file__)),"scope":"HF Trainer fixed-horizon trajectory; source data reused, new optimizer seed. Not an original-loop replay."}
        previous=read_json(root/'lock.json')
        # Compare through JSON (tuples reload as lists). A resume-only fix to this script is
        # recorded as an amendment rather than treated as changed inputs.
        current=json.loads(json.dumps(lock))
        strip=lambda d:{k:v for k,v in d.items() if k!='script_sha256'}
        if previous is not None and strip(previous)!=strip(current):
            raise ValueError('Budget cell inputs changed; use a fresh output')
        if previous is not None and previous['script_sha256']!=current['script_sha256']:
            notes=read_json(root/'amendments.json') or []
            notes.append({"from_script_sha256":previous['script_sha256'],"to_script_sha256":current['script_sha256'],
                          "reason":"resume lock comparison normalized through JSON; no input, data or method change"})
            write_json(root/'amendments.json',notes)
            lock=previous  # keep the original lock record
        write_json(root/'lock.json',lock)
        if (root/'complete.json').exists():
            return
        enable_full_determinism(run.seed)
        session=ModelSession.load(run.model)
        full=None
        try:
            session.attach(run.adapter,run.seed)
            with sdpa_kernel(SDPBackend.MATH):
                baseline=causal_nll(session.model,session.tokenizer,cal,run.model,1024,4,return_batches=True)
                if not baseline['nll_tokens']:
                    raise ValueError('No scored calibration tokens')
                base_hash=frozen_model_hash(session.model)
                old_base=read_json(root/'base.json')
                if old_base is not None and old_base['frozen_model_hash']!=base_hash:
                    raise ValueError('Frozen quantized receiver changed across resume')
                write_json(root/'base.json',{"loss":baseline,"frozen_model_hash":base_hash})

                class Measure(TrainerCallback):
                    def __init__(self,stop=None):self.stop=stop
                    def on_pre_optimizer_step(self,args,state,control,**kwargs):
                        if any(p.grad is not None and not torch.isfinite(p.grad).all().item()
                               for p in kwargs['model'].parameters() if p.requires_grad):
                            raise FloatingPointError('Nonfinite gradient before optimizer update')
                    def on_step_end(self,args,state,control,**kwargs):
                        step=state.global_step
                        if step in steps:
                            model=kwargs['model']
                            with preserve_training_state(model) as native:
                                measure_prefix(session,run,native,cal,baseline,codecs,root/'steps'/str(step),step)
                            after=trainable_state(model)
                            if any(not torch.equal(native[k],after[k]) for k in native):
                                raise ArithmeticError('Measurement changed the trained prefix')
                        if self.stop is not None and step>=self.stop:
                            control.should_save=True;control.should_training_stop=True
                        return control

                arguments=TrainingArguments(output_dir=str(root/'hf'),max_steps=horizon,num_train_epochs=4,
                    per_device_train_batch_size=4,gradient_accumulation_steps=4,learning_rate=.0002,
                    warmup_ratio=.03,weight_decay=0.,adam_beta1=.9,adam_beta2=.95,max_grad_norm=1.,
                    lr_scheduler_type='cosine',optim='adamw_torch',bf16=True,fp16=False,tf32=False,
                    gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
                    seed=run.seed,data_seed=run.seed,dataloader_num_workers=0,remove_unused_columns=False,
                    label_names=['labels'],eval_strategy='no',save_strategy='steps',save_steps=2 if smoke else 125,
                    save_total_limit=2,save_only_model=False,load_best_model_at_end=False,report_to=[],
                    push_to_hub=False,disable_tqdm=True,logging_steps=1 if smoke else 50,
                    full_determinism=True,ignore_data_skip=False)
                dataset=CausalExampleDataset(session.tokenizer,train,run.model,1024)
                def trainer(stop=None):
                    return NativeLossTrainer(model=session.model,args=arguments,train_dataset=dataset,
                        data_collator=lambda rows:causal_collate(rows,session.tokenizer.pad_token_id),callbacks=[Measure(stop)])
                latest=get_last_checkpoint(str(root/'hf')) if (root/'hf').is_dir() else None
                if smoke and latest is None:
                    partial=trainer(2);partial.train();del partial
                    latest=get_last_checkpoint(str(root/'hf'))
                    if latest is None:
                        raise RuntimeError('Smoke did not write optimizer/RNG checkpoint')
                full=trainer();result=full.train(resume_from_checkpoint=latest)
                if full.state.global_step!=horizon:
                    raise RuntimeError('Budget trajectory stopped before locked horizon')
                if not all((root/'steps'/str(s)/'summary.json').exists() for s in steps):
                    raise RuntimeError('Some declared prefix measurements are missing')
                write_json(root/'complete.json',{"optimizer_updates":horizon,"checkpoints":steps,
                    "dataset_examples_after_tokenization":len(dataset),"trainer_metrics":result.metrics,
                    "learner":"HF Trainer native LM loss; full checkpoints resume optimizer/scheduler/RNG/data order.",
                    "budget_units":"Optimizer updates; timing includes measurement callbacks."})
        finally:
            if full is not None:
                full.accelerator.free_memory()
                del full
            session.unload()


def report_completed(config, out):
    """Audit saved measurements and compare the complete four-cell budget panel."""
    records = out / 'completed_cells'
    rates, prefixes, sources = [], [], []
    checked_rates = checked_codecs = 0
    for cell in config['cells']:
        root = records / cell['key']
        completion = read_json(root / 'complete.json')
        if completion is None or completion['optimizer_updates'] != config['updates']:
            raise ValueError(f"Budget cell incomplete: {cell['key']}")
        lock = read_json(root / 'lock.json')
        if lock['optimization_seed'] != config['optimization_seed']:
            raise ValueError(f"Optimization seed differs: {cell['key']}")
        baseline = read_json(root / 'base.json')['loss']
        summaries = [read_json(root / 'steps' / str(step) / 'summary.json')
                     for step in config['checkpoints']]
        if any(summary is None for summary in summaries):
            raise ValueError(f"Missing prefix summary: {cell['key']}")
        fixed_gain = max(summary['raw_gain'] for summary in summaries)
        for step, summary in zip(config['checkpoints'], summaries, strict=True):
            directory = root / 'steps' / str(step)
            raw = read_json(directory / 'raw_loss.json')
            if not math.isclose(summary['raw_gain'], baseline['bits_per_token'] - raw['bits_per_token'], abs_tol=1e-12):
                raise ValueError(f"Raw gain differs: {directory}")
            identity = {'cell': cell['key'], 'model': cell['model'],
                        'dataset': cell['dataset'], 'step': step, 'raw_gain': summary['raw_gain']}
            prefixes.append(identity)
            points = []
            for carrier in ('native', 'svd'):
                for path in sorted((directory / carrier).glob('*.json')):
                    if path.name == 'unquantized.json':
                        continue
                    value = read_json(path)
                    gain = baseline['bits_per_token'] - value['loss']['bits_per_token']
                    valid = (math.isfinite(gain)
                             and math.isclose(gain, value['gain'], abs_tol=1e-12)
                             and value['loss']['nll_tokens'] == baseline['nll_tokens']
                             and value['rate'] == value['file_bits'] / summary['original_values'])
                    if not valid:
                        raise ValueError(f"Codec measurement differs: {path}")
                    points.append(value)
                    checked_codecs += 1
            for carrier in ('native', 'svd'):
                carrier_points = [point for point in points if point['carrier'] == carrier]
                if len(carrier_points) != len(lock['run']['codecs']):
                    raise ValueError(f"Codec ladder incomplete: {directory / carrier}")
                for tau in (.5, .75, .9, .95):
                    references = {'raw': summary['raw_gain'],
                                  'union_best': max(summary['raw_gain'], *(point['gain'] for point in points)),
                                  'fixed_max_raw': fixed_gain}
                    for mode, reference in references.items():
                        if reference <= 0:
                            raise ValueError(f"Nonpositive gain reference: {directory}")
                        crossing = r_star(carrier_points, target=tau, rate_key='rate',
                                          value_key='gain', reference=reference).get('r_star')
                        feasible = [point for point in carrier_points if point['gain'] >= tau * reference]
                        first = min(feasible, key=lambda point: (point['rate'], point['codec'])) if feasible else None
                        first_rate = first['rate'] if first else None
                        if mode != 'fixed_max_raw':
                            saved = next(row for row in summary['rates'] if
                                         (row['carrier'], row['tau'], row['reference_mode']) == (carrier, tau, mode))
                            if saved['interpolated'] != crossing or saved['first_measured_file'] != first_rate or saved['reference_gain'] != reference:
                                raise ValueError(f"Saved rate differs: {directory}, {carrier}, {tau}, {mode}")
                            checked_rates += 1
                        rates.append({**identity, 'carrier': carrier, 'tau': tau,
                                      'reference_mode': mode, 'reference_gain': reference,
                                      'interpolated': crossing, 'first_measured_file': first_rate,
                                      'first_codec': first['codec'] if first else None})
            sources.append({'path': str(directory / 'summary.json'),
                            'sha256': sha256(directory / 'summary.json')})
    lookup = {(row['model'], row['dataset'], row['step'], row['carrier'], row['tau'], row['reference_mode']): row
              for row in rates}
    comparisons = []
    for row in rates:
        if row['model'] != 'qwen25_7b_base':
            continue
        peer = lookup[('mistral_7b_base', row['dataset'], row['step'], row['carrier'], row['tau'], row['reference_mode'])]
        for metric in ('interpolated', 'first_measured_file'):
            qwen, mistral = row[metric], peer[metric]
            comparisons.append({key: row[key] for key in ('dataset', 'step', 'carrier', 'tau', 'reference_mode')} |
                               {'metric': metric, 'qwen': qwen, 'mistral': mistral,
                                'qwen_cheaper': qwen < mistral if qwen is not None and mistral is not None else None})
    result = {'status': 'complete', 'optimization_seed': config['optimization_seed'],
              'validation': {'saved_rates_recomputed': checked_rates, 'codec_records_checked': checked_codecs},
              'units': {'rate': 'bits/original LoRA value', 'raw_gain': 'bits/token'},
              'scope': 'Four fixed-data cells, one common-horizon trajectory per cell. One optimization seed.',
              'fixed_target_scope': 'Exploratory sensitivity added after collection. Maximum raw gain across the four prefixes is held fixed within each receiver/corpus.',
              'sources': sources, 'prefixes': prefixes, 'rates': rates, 'receiver_comparisons': comparisons}
    write_json(out / 'budget_report.json', result)
    with (out / 'budget_rates.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rates[0]))
        writer.writeheader()
        writer.writerows(rates)
    plot_budget(result, out)
    return result


def plot_budget(result, out):
    """Plot raw gain and the two 90% reference choices on common row scales."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 9), sharex=True,
                             sharey='row', layout='constrained')
    models = [('mistral_7b_base', 'Mistral-7B', '#b56b38'),
              ('qwen25_7b_base', 'Qwen2.5-7B', '#426c95')]
    for column, (dataset, title) in enumerate([('kind_code', 'Code'), ('panel_math', 'Math')]):
        axes[0, column].set_title(title)
        for model, label, color in models:
            prefixes = sorted([r for r in result['prefixes'] if r['model'] == model and r['dataset'] == dataset],
                              key=lambda r: r['step'])
            axes[0, column].plot([r['step'] for r in prefixes], [r['raw_gain'] for r in prefixes],
                                 '-o', color=color, label=label, ms=4)
            for row, mode in [(1, 'raw'), (2, 'fixed_max_raw')]:
                for carrier, style in [('native', '-'), ('svd', '--')]:
                    points = sorted([r for r in result['rates'] if r['model'] == model and r['dataset'] == dataset
                                     and r['carrier'] == carrier and r['reference_mode'] == mode and r['tau'] == .9],
                                    key=lambda r: r['step'])
                    axes[row, column].plot([r['step'] for r in points],
                                           [r['interpolated'] if r['interpolated'] is not None else float('nan') for r in points],
                                           style + 'o', color=color, ms=4)
        axes[2, column].set_xlabel('Optimizer updates')
    for row in range(3):
        values = [float(y) for ax in axes[row] for line in ax.lines for y in line.get_ydata() if math.isfinite(y)]
        for ax in axes[row]:
            ax.set_ylim(min(0, min(values)), max(values) * 1.07)
            ax.set_xscale('log', base=2)
            ax.set_xticks([125, 250, 500, 1000], ['125', '250', '500', '1000'])
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel('Raw fine-tuning gain\n(bits/token)')
    axes[1, 0].set_ylabel('Rate at 90% of each raw gain\n(bits/value, interpolated)')
    axes[2, 0].set_ylabel('Rate at a fixed absolute gain target\n(bits/value, interpolated)')
    handles = [Line2D([0], [0], color=color, label=label) for _, label, color in models]
    handles += [Line2D([0], [0], color='black', ls=style, label=label)
                for style, label in [('-', 'Native factors'), ('--', 'Balanced SVD factors')]]
    fig.legend(handles=handles, loc='outside upper center', ncol=4, frameon=False, fontsize=9)
    fig.savefig(out / 'budget_panel.pdf')
    fig.savefig(out / 'budget_panel.png', dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--report', action='store_true', help='Audit collected cells under OUT/completed_cells')
    parser.add_argument('--cell',type=int)
    args=parser.parse_args();torch.set_num_threads(4);config=read_json(args.config)
    if args.report:
        result = report_completed(config, args.out)
        print(json.dumps(result['validation']))
    elif args.smoke:
        for i in range(len(config['cells'])):run_case(config,i,args.out/'smoke',True)
        write_json(args.out/'smoke_passed.json',{"cells":len(config['cells']),"optimizer_resume_test":True})
    else:
        if not (args.out/'smoke_passed.json').exists():raise ValueError('Complete all-cell smoke first')
        if args.cell is None:raise ValueError('Choose one budget cell')
        run_case(config,args.cell,args.out/'full',False)


if __name__=='__main__':main()
