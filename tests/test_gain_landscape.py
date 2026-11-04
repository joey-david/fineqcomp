import torch

from fineqcomp.studies import gain_landscape as gl


def _adapter(seed=0, rank=16):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for site in ("q_proj", "down_proj"):
        out[f"m.{site}.lora_A.weight"] = torch.randn(rank, 24, generator=g)
        out[f"m.{site}.lora_B.weight"] = torch.randn(20, rank, generator=g)
    return out


def _product(t, site):
    return t[f"m.{site}.lora_B.weight"] @ t[f"m.{site}.lora_A.weight"]


def test_two_gain_reconstructs_head_and_tail():
    raw = _adapter()
    tensors = {"permuted": raw, "clean": _adapter(1)}
    for site in ("q_proj", "down_proj"):
        full = _product(raw, site)
        u, s, vh = torch.linalg.svd(full, full_matrices=False)
        head = (u[:, :3] * s[:3]) @ vh[:3]
        for a, b in ((1, 1), (0.3, 0.3), (0, 1), (0.2, 0.75)):
            cond = gl.gains_condition(3, a, b) if a != b else gl.gains_condition(None, a, a)
            built, _ = gl.build(cond, tensors, {}, None)
            assert built[f"m.{site}.lora_A.weight"].shape[0] == 16
            expect = a * head + b * (full - head)
            assert torch.allclose(_product(built, site), expect, atol=1e-3, rtol=1e-4)


def test_families_and_grid():
    conds = gl.conditions()
    keys = [c["key"] for c in conds]
    assert len(keys) == len(set(keys)) == 8 + 2 * 56 + 3 + 1
    uniform0 = gl.gains_condition(None, 0.0, 0.0)
    assert {"uniform", "head_only_k1", "tail_only_k3", "two_gain_k1"} <= set(gl.families(uniform0))
    assert gl.families(gl.gains_condition(1, 0.0, 0.5)) == ["two_gain_k1", "tail_only_k1"]
    for family in gl.FAMILIES:
        assert any(family in gl.families(c) for c in conds)


def test_random_sweep_uses_new_draws_and_exact_scalar_controls():
    rows = gl.random_sweep()
    assert len(rows) == len({r['key'] for r in rows}) == 21
    controls = {r['head'] for r in rows if r['kind'] == 'gains'}
    random = [r for r in rows if r['kind'] == 'random']
    assert {r['seed'] for r in random} == {9172029, 9172030}
    assert all(r['scale']/16 in controls for r in random)
    raw = _adapter()
    tensors = {'permuted': raw, 'clean': _adapter(1)}
    cache = {}
    a, _ = gl.build(next(r for r in random if r['scale'] == 2), tensors, cache, None)
    b, _ = gl.build(next(r for r in random if r['scale'] == 4), tensors, cache, None)
    for site in ('q_proj', 'down_proj'):
        torch.testing.assert_close(_product(b, site), 2*_product(a, site))


def test_study_lock_roundtrip_is_idempotent(tmp_path):
    from fineqcomp.artifacts import write_json
    state = tmp_path/'state'
    write_json(state/'lock.json', {'config': {}, 'runs': {}})
    for arm in ['clean', 'permuted']:
        path = state/'adapters'/arm/'raw_channel.pt'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'identity-only lock fixture')
    first = gl.make_lock(state, tmp_path/'out')
    assert gl.make_lock(state, tmp_path/'out') == first


def test_profile_scales_one_band_over_a_background():
    raw = _adapter()
    tensors = {"permuted": raw, "clean": _adapter(1)}
    for site in ("q_proj", "down_proj"):
        full = _product(raw, site)
        u, s, vh = torch.linalg.svd(full, full_matrices=False)
        for background, band, gain in ((0.0, (0, 1), 1.0), (0.2, (3, 5), 0.75), (0.3, (8, 16), 0.0)):
            weights = torch.full((16,), background)
            weights[band[0]:band[1]] = gain
            built, _ = gl.build(gl.profile_condition(background, band, gain), tensors, {}, None)
            expect = (u[:, :16] * (s[:16] * weights)) @ vh[:16]
            assert torch.allclose(_product(built, site), expect, atol=1e-3, rtol=1e-4)


def test_profile_grid_is_unique_and_reuses_uniform_cells():
    conds = gl.profile_sweep(0.2)
    keys = [c["key"] for c in conds]
    assert len(keys) == len(set(keys)) == 7 + 2 * 6 * 6
    assert gl.profile_condition(0.2, (0, 1), 0.2)["key"] == "uniform_0.2"
    assert sum(c["kind"] == "profile" for c in conds) == 72
