import pytest
import torch

from lpap.geometry import PairGeometry, PairSpec
from lpap.lpap import exact_code, lpap_tokens_torch


@pytest.mark.parametrize(("bucket_count", "k_max"), [(16, 1), (16, 4), (8, 8), (32, 3)])
def test_code_invariants(bucket_count, k_max):
    geometry = PairGeometry(PairSpec("t", bucket_count, k_max, 3), 64)
    values = torch.randn(5, 64, generator=torch.Generator().manual_seed(0))
    code = exact_code(values, geometry, use_triton=False)
    result = lpap_tokens_torch(geometry.fold(values), k_max=k_max)

    filled = code.amplitudes != 0
    assert bool((code.dibs < k_max).all())
    assert torch.equal(code.amplitudes, values.gather(1, code.sources))
    assert torch.equal(code.local_classes, code.dibs * geometry.probe_count + code.probes)
    for row in range(values.shape[0]):
        used = code.sources[row][filled[row]]
        assert used.unique().numel() == used.numel()
    kept = torch.cat((code.amplitudes.flatten(), result.remaining.flatten()))
    kept = kept[kept != 0].sort().values
    assert torch.equal(kept, values.flatten().sort().values)


def test_single_roll_takes_the_lane_maximum():
    geometry = PairGeometry(PairSpec("t", 16, 1, 3), 64)
    values = torch.randn(4, 64)
    code = exact_code(values, geometry, use_triton=False)
    tokens = geometry.fold(values)
    best = tokens.abs().argmax(-1)
    assert torch.equal(code.probes, best)
    assert bool((code.dibs == 0).all())


def test_ties_pick_the_lowest_probe():
    tokens = torch.ones(1, 4, 4)
    result = lpap_tokens_torch(tokens, k_max=1)
    assert bool((result.probes == 0).all())


def test_lossless_code_is_the_energy():
    geometry = PairGeometry(PairSpec("lossless", 64, 1), 64)
    values = torch.randn(3, 64)
    code = exact_code(values, geometry, use_triton=False)
    assert torch.equal(code.amplitudes, values)
    assert torch.equal(code.sources, torch.arange(64).expand(3, -1))


def test_batch_dimensions_are_flattened_consistently():
    tokens = torch.randn(2, 3, 8, 4)
    batched = lpap_tokens_torch(tokens, k_max=3)
    single = lpap_tokens_torch(tokens[1, 2], k_max=3)
    assert torch.equal(batched.amplitudes[1, 2], single.amplitudes)
    assert torch.equal(batched.dibs[1, 2], single.dibs)


def test_exact_code_always_evaluates_in_fp32():
    geometry = PairGeometry(PairSpec("c16_k4", 16, 4, 3), 64)
    values_bf16 = torch.randn(4, 64, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    code_from_bf16 = exact_code(values_bf16, geometry, use_triton=False)
    code_from_fp32 = exact_code(values_bf16.float(), geometry, use_triton=False)
    assert code_from_bf16.amplitudes.dtype == torch.float32
    assert torch.equal(code_from_bf16.amplitudes, code_from_fp32.amplitudes)
    assert torch.equal(code_from_bf16.dibs, code_from_fp32.dibs)
    assert torch.equal(code_from_bf16.probes, code_from_fp32.probes)
    assert torch.equal(code_from_bf16.sources, code_from_fp32.sources)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton LPAP parity test")
@pytest.mark.parametrize(
    ("name", "bucket_count", "k_max", "value_count"),
    [
        ("c128_k16", 128, 16, 1024),
        ("c256_k24", 256, 24, 1024),
        ("c512_k32", 512, 32, 1024),
        ("small_k1", 16, 1, 64),
        ("small_k4", 16, 4, 64),
    ],
)
def test_triton_matches_torch_exact(name, bucket_count, k_max, value_count):
    device = torch.device("cuda")
    geometry = PairGeometry(PairSpec(name, bucket_count, k_max, 3), value_count).to(device)
    gen = torch.Generator(device="cpu").manual_seed(123)
    values = torch.randn(16, value_count, generator=gen).to(device)
    # Also include exact ties and zeros in row 0.
    values[0] = 0.0
    values[0, :8] = 1.0
    values[0, 8:16] = -1.0

    triton_code = exact_code(values, geometry, use_triton=True)
    torch_code = exact_code(values, geometry, use_triton=False)

    assert triton_code.amplitudes.dtype == torch.float32
    assert torch.equal(triton_code.amplitudes, torch_code.amplitudes)
    assert torch.equal(triton_code.dibs, torch_code.dibs)
    assert torch.equal(triton_code.probes, torch_code.probes)
    assert torch.equal(triton_code.sources, torch_code.sources)
    assert torch.equal(triton_code.local_classes, torch_code.local_classes)
