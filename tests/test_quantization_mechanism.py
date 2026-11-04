import torch

from scripts.analysis.quantization_mechanism import components, rotate_coordinates
from fineqcomp.adapters import random_rank1_moments


def test_random_projection_moments_match_exact_fourth_moment_quadrature():
    import itertools
    s = torch.tensor([3., 1., .4, .1], dtype=torch.float64)
    r = len(s)
    axes = torch.cat([torch.eye(r), -torch.eye(r)]).double()
    corners = torch.tensor(list(itertools.product([-1., 1.], repeat=r)), dtype=torch.float64) / r**.5
    vectors = torch.cat([axes, corners])
    mixture = 2 / (r + 2)
    weights = torch.cat([torch.full((2*r,), mixture/(2*r), dtype=torch.float64),
                         torch.full((2**r,), (1-mixture)/2**r, dtype=torch.float64)])
    projected = s.sqrt()[None, :, None] * vectors[:, :, None] * vectors[:, None, :] * s.sqrt()[None, None, :]
    raw = torch.diag(s)
    mean = (weights[:, None, None] * projected).sum(0)
    torch.testing.assert_close(mean, raw/r)
    energy = raw.square().sum()
    norm2 = (weights * projected.square().sum((1, 2))).sum() / energy
    residual2 = (weights * (projected - raw/r).square().sum((1, 2))).sum() / energy
    moments = random_rank1_moments(s)
    assert abs(float(norm2) - moments['expected_norm2_ratio']) < 1e-12
    assert abs(float(residual2) - moments['expected_residual2_ratio']) < 1e-12


def test_rank_one_projection_has_no_random_residual():
    result = random_rank1_moments([7.])
    assert result['expected_aligned_gain'] == result['expected_norm2_ratio'] == 1
    assert result['expected_residual2_ratio'] == 0


def test_coordinate_rotation_roundtrips_and_preserves_gram():
    x = torch.randn(3, 24, dtype=torch.float64)
    y = rotate_coordinates(x, 51)
    torch.testing.assert_close(rotate_coordinates(y, 51, inverse=True), x)
    torch.testing.assert_close(y @ y.T, x @ x.T)
    assert not torch.allclose(y.abs().sort().values, x.abs().sort().values)


def test_low_rank_components_match_dense_orthogonal_split():
    torch.manual_seed(51)
    a, b = torch.randn(3, 11), torch.randn(9, 3)
    ca, cb = torch.randn(4, 11), torch.randn(9, 4)
    row, controls = components(a, b, ca, cb)
    q = cb.double() @ ca.double()
    da, db = controls["diagonal"]
    pa, pb = controls["projected"]
    diagonal, projected = db.double() @ da.double(), pb.double() @ pa.double()
    residual, rotation = q - projected, projected - diagonal
    for key, matrix in [("coded_energy", q), ("diagonal_energy", diagonal),
                        ("off_diagonal_energy", rotation), ("outside_span_energy", residual)]:
        assert abs(row[key] - float(matrix.square().sum())) < 2e-4
    assert abs(float((residual * projected).sum())) < 2e-5
    assert abs(float((diagonal * rotation).sum())) < 2e-5


def test_scalar_has_uniform_gains_without_rotation_or_residual():
    torch.manual_seed(21)
    a, b = torch.randn(3, 13), torch.randn(10, 3)
    row, _ = components(a, b, a, b * .3)
    torch.testing.assert_close(torch.tensor(row["direction_gains"]), torch.full((3,), .3))
    assert row["off_diagonal_energy"] < 1e-12
    assert row["outside_span_energy"] < 1e-12


def test_binary_projection_uses_serialized_scales(tmp_path):
    from fineqcomp.codec import encode_tensor_map, decode_adapter_tensor_map
    torch.manual_seed(61)
    a, b = torch.randn(1, 4096) * .00123, torch.randn(2048, 1) * .00073
    name = "m.lora_A.default.weight"
    other = name.replace(".lora_A.", ".lora_B.")
    path = tmp_path / "adapter.fqcb"
    encode_tensor_map({name: a, other: b}, path, 1)
    _, coded = decode_adapter_tensor_map(path)
    row, _ = components(a, b, coded[name], coded[other])
    assert abs(row["direction_gains"][0] - row["rank1_binary_serialized_scale_gain_formula"]) < 1e-7


def test_native_and_balanced_carriers_share_update_but_not_quantization(tmp_path):
    from scripts.analysis.quantization_mechanism import code_cases
    from fineqcomp.studies.generalisation import spectral_slice
    torch.manual_seed(11)
    name, other = "m.lora_A.default.weight", "m.lora_B.default.weight"
    a, b = torch.randn(3, 32), torch.randn(24, 3)
    q = torch.tensor([[1., 10., 0.], [0., 1., 3.], [0., 0., 1.]])
    pair = {name:q @ a, other:b @ torch.linalg.inv(q)}
    balanced = spectral_slice(pair, 0, 3)
    torch.testing.assert_close(balanced[other] @ balanced[name], pair[other] @ pair[name], atol=1e-4, rtol=1e-4)
    native = code_cases(pair, pair, name, other, 3, "native", [], 0, tmp_path)
    svd = code_cases(pair, balanced, name, other, 3, "svd", [], 0, tmp_path)
    assert all(r["carrier"]=="native" for r in native)
    assert all(r["carrier"]=="svd" for r in svd)
    assert abs(native[0]["coded_energy"] - svd[0]["coded_energy"]) > 1.


def test_ideal_rank_one_binary_projection_and_noise_energy_are_exact():
    torch.manual_seed(41)
    u, v = torch.randn(17, dtype=torch.float64), torch.randn(29, dtype=torch.float64)
    u, v = u / u.norm(), v / v.norm()
    q = lambda x: x.abs().mean() * x.sign()
    raw, coded = u[:, None] * v[None, :], q(u)[:, None] * q(v)[None, :]
    gamma = u.abs().sum().square() / len(u) * v.abs().sum().square() / len(v)
    torch.testing.assert_close((raw * coded).sum(), gamma)
    torch.testing.assert_close(coded.square().sum(), gamma)
    torch.testing.assert_close((coded-gamma*raw).square().sum(), gamma*(1-gamma))


def test_finite_spherical_binary_gain_matches_monte_carlo():
    import math
    generator = torch.Generator().manual_seed(20261108)
    coefficients = []
    expected = 1.
    for d in [17, 31]:
        vectors = torch.randn(20000, d, generator=generator, dtype=torch.float64)
        vectors = vectors / vectors.norm(dim=1, keepdim=True)
        coefficients.append(vectors.abs().sum(1).square()/d)
        rho = 2/math.pi+(1-2/math.pi)/d
        assert abs(float(coefficients[-1].mean())-rho) < .003
        expected *= rho
    assert abs(float((coefficients[0]*coefficients[1]).mean())-expected) < .003
