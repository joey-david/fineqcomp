

def test_attenuation_profile_scales_effective_update_and_restores_weights(monkeypatch):
    from types import SimpleNamespace
    import pytest
    import torch
    from fineqcomp.studies.generalisation import attenuation_profile

    raw = {"m.lora_A.default.weight": torch.tensor([[1., -2., 3.]]),
           "m.lora_B.default.weight": torch.tensor([[2.], [-1.]])}
    current, seen = {}, []

    def apply(model, tensors):
        current.clear()
        current.update({n: t.clone() for n, t in tensors.items()})

    def loss(*args):
        a, b = current["m.lora_A.default.weight"], current["m.lora_B.default.weight"]
        alpha = float(b[0, 0] / raw["m.lora_B.default.weight"][0, 0])
        assert torch.equal(a, raw["m.lora_A.default.weight"])
        seen.append(alpha)
        return {"bits_per_token": 2 - alpha, "nll_tokens": 3}

    monkeypatch.setattr("fineqcomp.studies.generalisation.apply_adapter_tensors", apply)
    monkeypatch.setattr("fineqcomp.training.causal_nll", loss)
    profile = attenuation_profile(SimpleNamespace(model=None, tokenizer=None), raw, [None], None, 8)
    assert seen == [0, 0.125, 0.25, 0.5, 1]
    # For a rank-one update, <Q(BA), BA>/||BA||^2 is kappa(A)*kappa(B).
    expected = (36 / (3 * 14)) * (9 / (2 * 5))
    assert profile["attenuation_binary_projection"] == pytest.approx(expected)
    assert profile["attenuation_binary_residual"] == pytest.approx(expected - expected ** 2)
    assert all(torch.equal(current[n], t) for n, t in raw.items())

    def fail(*args):
        raise RuntimeError("probe failed")

    monkeypatch.setattr("fineqcomp.training.causal_nll", fail)
    with pytest.raises(RuntimeError, match="probe failed"):
        attenuation_profile(SimpleNamespace(model=None, tokenizer=None), raw, [None], None, 8)
    assert all(torch.equal(current[n], t) for n, t in raw.items())


def test_spectral_profile_reads_rank_and_pair_structure():
    import torch
    from fineqcomp.studies.generalisation import spectral_profile
    torch.manual_seed(0)
    rank1 = {"m.lora_A.default.weight": torch.randn(4, 12), "m.lora_B.default.weight": torch.zeros(10, 4)}
    rank1["m.lora_B.default.weight"][:, 0] = torch.randn(10)
    p = spectral_profile(rank1)
    assert abs(p["spectrum_top1"] - 1.0) < 1e-9 and abs(p["spectrum_effective_rank"] - 1.0) < 1e-6
    q, _ = torch.linalg.qr(torch.randn(12, 4))
    u, _ = torch.linalg.qr(torch.randn(10, 4))
    orthogonal = {"m.lora_A.default.weight": q.T, "m.lora_B.default.weight": u}
    p = spectral_profile(orthogonal)
    assert abs(p["spectrum_pair_overlap"] - 1.0) < 1e-9 and abs(p["spectrum_effective_rank"] - 4.0) < 1e-6


def test_functional_profile_joins_adapter_base_and_data():
    import torch
    from types import SimpleNamespace
    from peft import LoraConfig, get_peft_model
    from fineqcomp.data import Example
    from fineqcomp.studies.generalisation import functional_profile
    from test_relative_info import _tiny_causal_session
    session = _tiny_causal_session()
    session.model = get_peft_model(session.model, LoraConfig(r=4, lora_alpha=8, target_modules=["v_proj"], layers_to_transform=[3]))
    torch.manual_seed(1)
    for name, p in session.model.named_parameters():
        if "lora_B" in name:
            p.data = torch.randn_like(p) * 0.1
    rows = [Example(f"e{i}", f"question {i}", f" answer {i} is here", {}) for i in range(4)]
    spec = SimpleNamespace(chat=False)
    first = functional_profile(session, rows, spec, 64)
    assert 1.0 <= first["functional_effective_rank"] <= 4.0
    assert 0.0 < first["functional_top1"] <= 1.0
    for name, p in session.model.named_parameters():
        if "lora_B" in name:
            p.data *= 3.0
    scaled = functional_profile(session, rows, spec, 64)
    # One site, last layer: nothing upstream moves, so tripling B multiplies the
    # update's output energy by exactly 9 and leaves its shape alone.
    assert abs(scaled["functional_log_relative_energy"] - first["functional_log_relative_energy"] - 2 * torch.log(torch.tensor(3.0)).item()) < 1e-6
    assert abs(scaled["functional_top1"] - first["functional_top1"]) < 1e-6


def test_gain_profile_scores_each_direction_on_the_data():
    import torch
    from types import SimpleNamespace
    from peft import LoraConfig, get_peft_model
    from fineqcomp.adapters import adapter_tensors
    from fineqcomp.data import Example
    from fineqcomp.studies.generalisation import gain_profile
    from test_relative_info import _tiny_causal_session
    session = _tiny_causal_session()
    session.model = get_peft_model(session.model, LoraConfig(r=4, lora_alpha=8, target_modules=["v_proj"]))
    torch.manual_seed(2)
    tensors = {n: (torch.randn_like(t) * 0.3) for n, t in adapter_tensors(session.model, "full_lora").items()}
    rows = [Example(f"e{i}", f"question {i}", f" answer {i} is here", {}) for i in range(4)]
    profile = gain_profile(session, tensors, rows, SimpleNamespace(chat=False), 64, 2)
    assert 1.0 <= profile["gain_directions_90"] <= 4.0
    assert 0.0 <= profile["gain_negative_share"] <= 1.0
    assert all(value == value for value in profile.values())


def test_arm_run_requires_an_exact_adapter_when_initializations_share_a_rank():
    import pytest
    from fineqcomp.studies.generalisation import arm_run

    arm = {"config": "configs/rate/rebuttal_prospective.yaml", "study": "init_math",
           "model": "mistral_v03_7b_base", "rank": 16, "dataset": "panel_math"}
    with pytest.raises(ValueError, match="expands to 3 runs"):
        arm_run(arm, 11)
    runs = [arm_run({**arm, "adapter": key}, 11) for key in
            ("all_linear_r16", "all_linear_r16_rotated", "all_linear_r16_conditioned")]
    assert len({run.run_id for run in runs}) == 3
    assert [run.adapter.init for run in runs] == ["default", "rotated", "conditioned"]
    with pytest.raises(ValueError, match="expands to 0 runs"):
        arm_run({**arm, "adapter": "absent"}, 11)


def test_saved_codec_task_validation_locks_inputs_and_retains_real_gains(tmp_path, monkeypatch):
    import json
    import sys
    import torch
    import yaml
    import pytest
    from types import SimpleNamespace
    from fineqcomp.studies import generalisation as study
    from fineqcomp.codec import encode_tensor_map, decode_adapter_tensor_map
    from fineqcomp.data import Example, _write_jsonl
    from fineqcomp.evaluation import write_predictions

    arm = {'config': 'configs/rate/rebuttal_prospective.yaml', 'study': 'scale_xbrl',
           'model': 'qwen25_3b_base', 'rank': 16, 'dataset': 'xbrl_tags', 'evaluator': 'xbrl_tags'}
    run = study.arm_run(arm, 11)
    a = 'm.lora_A.default.weight'
    b = a.replace('lora_A', 'lora_B')
    generator = torch.Generator().manual_seed(71)
    trained = {a: torch.randn(16, 32, generator=generator), b: torch.randn(24, 16, generator=generator)}
    source = tmp_path / 'runs' / run.run_id
    source.mkdir(parents=True)
    torch.save(trained, source / 'raw_channel.pt')
    coded = tmp_path / 'source.fqcb'
    encode_tensor_map(trained, coded, 1)
    arm['codec_files'] = {'loss90': str(coded)}
    cfg = {'seed': 11, 'arms': {'x': arm}, 'conditions': ['base', 'raw', 'loss90'],
           'test_rows': 4, 'evaluation_batch_size': 4, 'max_new_tokens': 16,
           'purpose': 'retention', 'bootstrap_draws': 100, 'analysis_seed': 11}
    data = tmp_path / 'prepared'
    _write_jsonl(data / 'natural/xbrl_tags/seed11/test.jsonl',
                 [Example(str(i), f'question {i}', 'tag', {}) for i in range(4)])
    out = tmp_path / 'out'
    lock = study.prepare(cfg, out, tmp_path / 'runs', data)
    assert str(coded) in lock['inputs']
    assert str(source / 'raw_channel.pt') in lock['inputs']
    assert lock['data_audits']['x']['rows']['test'] == 4
    session = SimpleNamespace(model=None, attach=lambda *args: None, unload=lambda: None)
    monkeypatch.setattr(study.ModelSession, 'load', lambda spec: session)
    monkeypatch.setattr(study, 'adapter_tensors', lambda *args: {a: trained[a], b: torch.zeros_like(trained[b])})
    applied = []
    monkeypatch.setattr(study, 'apply_adapter_tensors', lambda model, tensors: applied.append(tensors))
    truth = {'base': [0, 0, 1, 0], 'raw': [1, 1, 1, 1], 'loss90': [1, 0, 1, 1]}

    def score(session, run, rows, arm, config, path):
        predictions = [{'example_id': str(i), 'cluster': str(i), 'correct': bool(v)}
                       for i, v in enumerate(truth[path.stem])]
        write_predictions(path.with_suffix('.jsonl'), predictions)
        return {'exact_match': sum(truth[path.stem]) / 4}

    monkeypatch.setattr(study, 'score', score)
    study.sweep(lock, cfg, out, tmp_path / 'runs', data)
    _, decoded = decode_adapter_tensor_map(coded)
    torch.testing.assert_close(applied[-1][b] @ applied[-1][a], decoded[b] @ decoded[a])
    result = study.report(lock, out)
    assert result['status'] == 'complete'
    assert result['arms']['x']['retained_task_gain']['loss90'] == pytest.approx(2 / 3)
    assert result['arms']['x']['ci95_accuracy_difference_vs_raw']['loss90'][1] <= 0
    rows_path = out / 'x/seed11/conditions.json'
    complete_rows = json.loads(rows_path.read_text())
    rows_path.write_text(json.dumps(complete_rows[:2]))
    partial = study.report(lock, out)
    assert partial['status'] == 'partial' and partial['missing'] == ['x/loss90']
    rows_path.write_text(json.dumps(complete_rows))
    config = tmp_path / 'cfg.yaml'
    config.write_text(yaml.safe_dump(cfg))
    coded.write_bytes(b'changed')
    monkeypatch.setattr(sys, 'argv', ['generalisation', '--config', str(config), '--out', str(out), '--phase', 'check'])
    with pytest.raises(ValueError, match='input or implementation changed'):
        study.main()


def test_clustered_interval_keeps_example_weighting_when_group_sizes_differ(tmp_path):
    import json
    from fineqcomp.studies.behavioral_trajectory import paired_interval
    left, right = [], []
    for i in range(109):
        group = 'large' if i < 100 else f'small-{i}'
        left.append({'example_id': str(i), 'cluster': group, 'correct': i < 100})
        right.append({'example_id': str(i), 'cluster': group, 'correct': i >= 100})
    a, b = tmp_path / 'a.jsonl', tmp_path / 'b.jsonl'
    a.write_text(''.join(json.dumps(row) + '\n' for row in left))
    b.write_text(''.join(json.dumps(row) + '\n' for row in right))
    ci = paired_interval(a, b, 10000, 731)
    # Macro-averaging ten group means gives the wrong negative quantity here.
    assert ci[1] > 0.8
