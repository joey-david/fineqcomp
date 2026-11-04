import json
import tempfile
from pathlib import Path

import torch

from fineqcomp.codec import decode_adapter_tensor_map, encode_tensor_map
from fineqcomp.studies import gain_predictor as gp


def _adapter(seed=0, rank=16):
    g = torch.Generator().manual_seed(seed)
    return {f"m.{s}.lora_A.weight": torch.randn(rank, 40, generator=g) for s in ("q", "v")} | \
           {f"m.{s}.lora_B.weight": torch.randn(32, rank, generator=g) for s in ("q", "v")}


def _prod(t, s):
    return t[f"m.{s}.lora_B.weight"].double() @ t[f"m.{s}.lora_A.weight"].double()


def test_scaled_rebuilds_and_scales_directions():
    raw = _adapter()
    for s in ("q", "v"):
        assert torch.allclose(_prod(gp.scaled(raw, [1.0] * 16), s), _prod(raw, s), atol=1e-4)
        u, sv, v = gp.site_svd(raw[f"m.{s}.lora_A.weight"], raw[f"m.{s}.lora_B.weight"])
        g = [0.3] + [0.0] * 15
        assert torch.allclose(_prod(gp.scaled(raw, g), s), 0.3 * sv[0] * torch.outer(u[:, 0], v[:, 0]), atol=1e-4)


def test_codec_gain_is_one_at_sixteen_bits_and_below_one_at_one_bit(tmp_path):
    raw = _adapter(1)
    run = tmp_path / "run"
    run.mkdir()
    torch.save(raw, run / "raw_channel.pt")
    (run / "config.json").write_text(json.dumps({"codecs": [
        {"key": "fp16", "bits": 16, "method": "uniform"},
        {"key": "binary", "bits": 1, "method": "uniform", "quantizer": "midrise"}]}))
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"adapters": [{"id": "a", "run_dir": str(run)}]}))
    gp.codec_gains(manifest, tmp_path / "out")
    res = json.loads((tmp_path / "out/gains/a.json").read_text())
    assert all(abs(x - 1) < 1e-2 for x in res["codecs"]["fp16"]["band_gain"].values())
    assert all(0.1 < x < 0.95 for x in res["codecs"]["binary"]["band_gain"].values())
    assert abs(sum(res["band_energy"].values()) - 1) < 1e-9


def test_band_fit_recovers_quadratic():
    a, c, p, q = gp.fit_band(1.0, [(0.0, 1.0)] + [(g, 1.0 - 0.8 * (2 * 0.3 * g - g * g) / 2) for g in (0.25, 0.5, 1.0)])
    assert abs(a - 0.3) < 1e-9 and abs(c - 0.8) < 1e-9
