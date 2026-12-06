"""Stage A tests for Pre-Norm ResMLPs and tapered additive LifterStack."""

from __future__ import annotations

import torch

from lpap.resmlp import LifterStack, ResMLP, ResMLPConfig


def test_identity_resmlp_is_exact_identity_at_init() -> None:
    torch.manual_seed(0)
    cfg = ResMLPConfig(d_model=32, d_ff=64)
    net = ResMLP(32, block_count=3, config=cfg)
    x = torch.randn(4, 32)
    assert torch.equal(net(x), x)


def test_zero_output_head_is_exact_zero_at_init_and_learns() -> None:
    torch.manual_seed(0)
    cfg = ResMLPConfig(d_model=32, d_ff=64)
    delta = ResMLP(12, block_count=2, config=cfg, zero_output_head=True)
    x = torch.randn(4, 12)
    y = delta(x)
    assert torch.equal(y, torch.zeros(4, 32))

    # Step 0: head receives nonzero grad; after 1 optimizer step, input_proj receives nonzero grad.
    opt = torch.optim.SGD(delta.parameters(), lr=0.1)
    target = torch.randn(4, 32)
    (delta(x) - target).square().mean().backward()
    assert delta.out_head is not None and delta.out_head.weight.grad is not None
    assert delta.out_head.weight.grad.abs().sum() > 0
    opt.step()
    opt.zero_grad()

    (delta(x) - target).square().mean().backward()
    assert delta.input_proj is not None and delta.input_proj.weight.grad is not None
    assert delta.input_proj.weight.grad.abs().sum() > 0


def test_lifter_stack_prefixes_match_base_at_init() -> None:
    torch.manual_seed(0)
    cfg = ResMLPConfig(d_model=32, d_ff=64)
    stack = LifterStack(("c8", "c16", "c24", "ll"), (8, 8, 8, 8), (3, 2, 1, 1), cfg)
    slices = [torch.randn(4, 8) for _ in range(4)]
    prefixes = stack(slices)
    assert len(prefixes) == 4
    for p in prefixes[1:]:
        assert torch.equal(p, prefixes[0])
