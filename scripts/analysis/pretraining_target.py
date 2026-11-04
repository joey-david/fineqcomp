"""Score frozen pretraining forecasts with the original four-epoch learner.

Engineering pilots use separate 32-row, four-update runs. Full targets retain
the registered training specification and validation checkpoint selection.
The saved adapter and codec records let retries reuse completed stages.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from fineqcomp.adapters import adapter_tensors, apply_adapter_tensors, save_adapter
from fineqcomp.artifacts import claim_run, read_json, sha256, write_json
from fineqcomp.config import RunSpec, load_campaign
from fineqcomp.data import read_jsonl
from fineqcomp.modeling import ModelSession
from fineqcomp.training import causal_nll, train_adapter
from optimization_budget import measure_prefix, frozen_model_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--forecasts', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cell', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    runs = [RunSpec.from_dict(json.loads(line)) for line in args.manifest.read_text().splitlines()]
    run = runs[args.cell]
    forecasts = read_json(args.forecasts)
    key = (run.model.key, run.dataset_key)
    if sum((r['model_key'], r['dataset_key']) == key for r in forecasts['forecasts']) != 1:
        raise ValueError('Missing frozen forecast for target')
    root = args.out / ('smoke' if args.smoke else 'full') / run.run_id
    campaign = load_campaign(args.config)
    directory = args.prepared / 'natural' / run.dataset_key / f'seed{run.seed}'
    train = read_jsonl(directory / 'train.jsonl')
    cal = read_jsonl(directory / 'calibration.jsonl')[:campaign.get('information_rows', 256)]
    if args.smoke:
        train, cal = train[:32], cal[:4]
        run = replace(run, training=replace(run.training, epochs=1, max_updates=4,
                                            effective_batch_size=4, micro_batch_size=1,
                                            eval_every_updates=2))
    codecs = dict(campaign['codecs'])
    codecs['fp16'] = {'method': 'uniform', 'bits': 16, 'score_task': False}
    if args.smoke:
        codecs = {name: codecs[name] for name in ('fp16', 'binary', 'uniform2')}
    lock = {'run': run.to_dict(), 'smoke': args.smoke,
            'forecast_sha256': sha256(args.forecasts), 'config_sha256': sha256(args.config),
            'source_sha256': {str(p): sha256(p) for p in (Path(__file__), Path('src/fineqcomp/training.py'),
                                                         Path('scripts/analysis/optimization_budget.py'))},
            'data_sha256': {name: sha256(directory / name) for name in ('train.jsonl', 'calibration.jsonl')},
            'codecs': codecs, 'scope': 'Original learner and best-checkpoint rule; native carrier; loss-only target. No test-accuracy claim.'}
    with claim_run(root) as acquired:
        if not acquired:
            raise RuntimeError('Target already running')
        previous = read_json(root / 'lock.json')
        if previous is not None and previous != json.loads(json.dumps(lock)):
            raise ValueError('Target inputs changed')
        write_json(root / 'lock.json', lock)
        if (root / 'complete.json').exists():
            return
        session = ModelSession.load(run.model)
        try:
            receiver = {'frozen_model_sha256': frozen_model_hash(session.model)}
            if (root / 'receiver.json').exists() and read_json(root / 'receiver.json') != receiver:
                raise ValueError('Frozen receiver changed across target resume')
            write_json(root / 'receiver.json', receiver)
            baseline = causal_nll(session.model, session.tokenizer, cal, run.model,
                                  run.training.max_length, run.training.micro_batch_size, return_batches=True)
            write_json(root / 'baseline.json', baseline)
            session.attach(run.adapter, run.seed)
            if (root / 'trained.pt').exists() and (root / 'training.json').exists():
                native = torch.load(root / 'trained.pt', map_location='cpu', weights_only=True)
                apply_adapter_tensors(session.model, native)
                training = read_json(root / 'training.json')
            else:
                started = time.monotonic()
                resume_path = root / 'resume.pt'
                resumed_pilot = None
                if args.smoke and not resume_path.exists():
                    class PilotPause(Exception):
                        pass
                    def pause(update, optimizer):
                        if update == 3:
                            raise PilotPause()
                    try:
                        train_adapter(session.model, session.tokenizer, train, cal, run.model,
                                      run.training, run.seed, root / 'training.jsonl', on_update=pause,
                                      checkpoint_path=resume_path, checkpoint_every=1)
                    except PilotPause:
                        resumed_pilot = torch.load(resume_path, map_location='cpu', weights_only=True)['update']
                        if resumed_pilot != 2:
                            raise ValueError('Pilot did not save the expected second update')
                training = train_adapter(session.model, session.tokenizer, train, cal, run.model,
                                         run.training, run.seed, root / 'training.jsonl',
                                         checkpoint_path=resume_path, checkpoint_every=1 if args.smoke else 100)
                if args.smoke:
                    training['resume_smoke_from_update'] = resumed_pilot or training['resumed_from_update']
                training['wall_seconds'] = time.monotonic() - started
                native = adapter_tensors(session.model, run.adapter.method)
                save_adapter(root / 'trained.pt', native)
                write_json(root / 'training.json', training)
            step = training['optimizer_updates']
            measure_prefix(session, run, native, cal, baseline, codecs, root / 'measurement',
                           step, include_svd=False)
            summary = read_json(root / 'measurement/summary.json')
            write_json(root / 'complete.json', {'run_id': run.run_id, 'optimizer_updates': step,
                                               'raw_gain': summary['raw_gain'],
                                               'positive_raw_gain': summary['raw_gain'] > 0,
                                               'training_complete': True, 'smoke': args.smoke})
        finally:
            session.unload()


if __name__ == '__main__':
    main()
