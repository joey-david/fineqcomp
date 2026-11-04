"""M2: decompose real factor quantization in the original update's SVD basis.

Run on a compute allocation. Keep all matrix products in low-rank form; this
pass measures update geometry, not the effect of a direction on task scores.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import tempfile
from pathlib import Path

import torch

from fineqcomp.adapters import random_rank1_moments
from fineqcomp.artifacts import read_json, sha256, write_json
from fineqcomp.codec import _balanced_svd, decode_adapter_tensor_map, encode_tensor_map
from fineqcomp.studies.generalisation import spectral_slice
from fineqcomp.studies.spectral_transfer import load_adapters


def rotate_coordinates(x, seed, inverse=False):
    """Orthogonal signed/permuted block-Hadamard transform of row coordinates."""
    n = x.shape[-1]
    block = min(256, n & -n)
    h = torch.ones(1, 1, dtype=x.dtype, device=x.device)
    while h.shape[0] < block:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    h = h / math.sqrt(block)
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(n, generator=generator).to(x.device)
    signs = (torch.randint(2, (n,), generator=generator) * 2 - 1).to(x)
    if not inverse:
        x = x[..., permutation] * signs
    y = (x.reshape(-1, n // block, block) @ h).reshape(x.shape)
    return (y * signs)[..., torch.argsort(permutation)] if inverse else y


def components(a, b, coded_a, coded_b):
    """Exact orthogonal energy split, plus diagonal/projected factor controls."""
    a0, b0, singular = _balanced_svd(a.double(), b.double())
    valid = singular > singular.max() * 1e-12
    s = singular[valid]
    u = b0[:, valid] / s.sqrt()[None, :]
    vt = a0[valid] / s.sqrt()[:, None]
    ca, cb = coded_a.double(), coded_b.double()
    core = (u.T @ cb) @ (ca @ vt.T)
    total = float(((cb.T @ cb) * (ca @ ca.T).T).sum())
    inside = float(core.square().sum())
    diagonal = float(core.diag().square().sum())
    tolerance = max(total, 1e-30) * 1e-8
    if min(total - inside, inside - diagonal) < -tolerance:
        raise ArithmeticError("SVD energy components are not orthogonal")
    shape = lambda vectors: {
        "binary_projection": (vectors.abs().sum(0).square() / vectors.shape[0]).tolist(),
        "kurtosis": (vectors.shape[0] * vectors.pow(4).sum(0)).tolist(),
        "top_1pct_energy": vectors.square().topk(max(1, math.ceil(vectors.shape[0] / 100)), dim=0).values.sum(0).tolist(),
    }
    left, right = shape(u), shape(vt.T)
    raw_energy = float(s.square().sum())
    inner = float((core.diag() * s).sum())
    row = {"singular_values": s.tolist(), "direction_gains": (core.diag() / s).tolist(),
           "raw_energy": raw_energy, "coded_energy": total,
           "diagonal_energy": diagonal, "off_diagonal_energy": max(inside - diagonal, 0.),
           "outside_span_energy": max(total - inside, 0.),
           "least_squares_scalar": inner / raw_energy,
           "left_shape": left, "right_shape": right,
           "rank1_binary_gain_formula": left["binary_projection"][0] * right["binary_projection"][0]}
    if ca.shape[0] == cb.shape[1] == 1:
        # The container stores row scales at finite precision. The ideal L1
        # projection assumes exact mean-absolute scales; use decoded scales
        # for the serialized sign-code identity, without hiding that gap.
        row["rank1_binary_serialized_scale_gain_formula"] = float(
            cb.abs().mean() * ca.abs().mean() * u[:, 0].abs().sum()
            * vt[0].abs().sum() / s[0])
    controls = {"diagonal": (vt.float(), (u * core.diag()[None, :]).float()),
                "projected": (vt.float(), (u @ core).float())}
    return row, controls


def analyze(source, out, max_sites, rotation_seeds):
    inputs = {arm: sha256(source / "adapters" / arm / "raw_channel.pt") for arm in ("clean", "permuted")}
    paths = [Path(__file__), Path("src/fineqcomp/codec.py"),
             Path("src/fineqcomp/studies/generalisation.py"), Path("src/fineqcomp/studies/spectral_transfer.py")]
    lock = {"adapter_sha256": inputs, "source_sha256": {str(p): sha256(p) for p in paths},
            "max_sites": max_sites, "rotation_seeds": rotation_seeds,
            "cases": [{"rank": r, "bits": b, "carrier": carrier} for r in (1, 16)
                      for b in (1, 2) for carrier in (["svd", "native"] if r == 16 else ["svd"])],
            "boundary": "Geometry only. Neither high coordinate energy nor an SVD gain proves harm. Activation outliers require a separate forward-pass audit. Rotations are block-Hadamard with random signs/permutations, not Haar draws."}
    previous = read_json(out / "lock.json")
    if previous is not None and previous != lock:
        raise ValueError("Inputs or protocol changed; use a new output directory")
    write_json(out / "lock.json", lock)
    tensors = load_adapters(source)
    names = sorted(n for n in tensors["permuted"] if ".lora_A." in n)
    if max_sites is not None:
        names = names[:max_sites]
    with tempfile.TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").is_dir() else None) as tmp:
        for arm, raw in tensors.items():
            for index, name in enumerate(names):
                target = out / "sites" / arm / f"{index:03d}.json"
                if target.is_file():
                    continue
                bname = name.replace(".lora_A.", ".lora_B.")
                pair = {name: raw[name], bname: raw[bname]}
                cases = []
                seed_offset = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
                for rank in (1, 16):
                    carriers = [("svd", spectral_slice(pair, 0, rank))]
                    if rank == 16:
                        carriers.append(("native", pair))
                    for carrier, band in carriers:
                        cases.extend(code_cases(pair, band, name, bname, rank, carrier,
                                                rotation_seeds, seed_offset, Path(tmp)))
                layer = re.search(r"layers\.(\d+)\.", name)
                write_json(target, {"site": name, "layer": int(layer[1]) if layer else None,
                                    "module": name.split(".lora_A.")[0].split(".")[-1], "cases": cases})
                print(f"{arm} site {index + 1}/{len(names)}: {name}", flush=True)
    rows = [read_json(out / "sites" / arm / f"{i:03d}.json") for arm in tensors for i in range(len(names))]
    write_json(out / "summary.json", {"status": "complete", "arms": len(tensors), "sites_per_arm": len(names),
        "case_count": sum(len(r["cases"]) for r in rows), "protocol": lock,
        "scope": "Per-layer/module direction gains and orthogonal energy components saved in sites/. No task performance measured."})


def code_cases(pair, band, name, bname, rank, carrier, rotation_seeds, seed_offset, directory):
    """Compare both carrier gauges against the same original update basis."""
    cases = []
    for bits in (1, 2):
        for seed in [None, *rotation_seeds]:
            a, b = band[name], band[bname]
            if seed is not None:
                a = rotate_coordinates(a, seed + seed_offset)
                b = rotate_coordinates(b.T, seed + seed_offset + 1).T
            path = directory / "adapter.fqcb"
            encode_tensor_map({name: a, bname: b}, path, bits)
            _, coded = decode_adapter_tensor_map(path)
            ca, cb = coded[name], coded[bname]
            if seed is not None:
                ca = rotate_coordinates(ca, seed + seed_offset, inverse=True)
                cb = rotate_coordinates(cb.T, seed + seed_offset + 1, inverse=True).T
            row, _ = components(pair[name], pair[bname], ca, cb)
            row.update(rank=rank, bits=bits, rotation_seed=seed, carrier=carrier)
            if rank == 1 and bits == 1 and seed is None:
                row["rank1_binary_ideal_formula_gap"] = row["direction_gains"][0] - row["rank1_binary_gain_formula"]
                error = abs(row["direction_gains"][0] - row["rank1_binary_serialized_scale_gain_formula"])
                if error > 1e-4:
                    raise ArithmeticError(f"Binary projection identity failed: {error}")
                row["rank1_binary_identity_error"] = error
            cases.append(row)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-sites", type=int)
    parser.add_argument("--rotation-seeds", type=int, nargs="*", default=[20261108])
    args = parser.parse_args()
    torch.set_num_threads(4)
    analyze(args.source_state, args.out, args.max_sites, args.rotation_seeds)


if __name__ == "__main__":
    main()
