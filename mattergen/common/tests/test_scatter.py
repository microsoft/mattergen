# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from functools import partial

import pytest
import torch

from mattergen.common.gemnet.gemnet import get_triplet_idx_no_pyg
from mattergen.common.utils import scatter as sc
from mattergen.diffusion.lightning_module import DiffusionLightningModule


def test_scatter_empty_groups_and_args() -> None:
    src = torch.tensor([[1.0, -2.0], [3.0, 4.0], [3.0, -5.0]])
    index = torch.tensor([0, 2, 2])  # group 1 is empty

    assert torch.equal(sc.scatter_sum(src, index, dim=0)[1], torch.zeros(2))
    assert torch.equal(sc.scatter_mean(src, index, dim=0)[1], torch.zeros(2))
    assert torch.equal(sc.scatter_mul(src, index, dim=0)[1], torch.ones(2))
    for fn in (sc.scatter_max, sc.scatter_min):
        out, arg = fn(src, index, dim=0)
        assert torch.equal(out[1], torch.zeros(2))
        assert torch.equal(arg[1], torch.full((2,), 3))
    out, arg = sc.scatter_max(src, index, dim=0, dim_size=4)
    assert torch.equal(out, torch.tensor([[1.0, -2.0], [0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]))
    assert torch.equal(arg, torch.tensor([[0, 0], [3, 3], [1, 1], [3, 3]]))


@pytest.mark.parametrize("reduce", ["max", "min"])
def test_scatter_max_min_gradient_goes_to_first_arg(reduce: str) -> None:
    src = torch.tensor([2.0, 2.0, 1.0, 5.0], requires_grad=True)
    index = torch.tensor([0, 0, 0, 1])
    out = sc.scatter(src, index, dim=0, reduce=reduce)
    out.sum().backward()
    expected = [1.0, 0.0, 0.0, 1.0] if reduce == "max" else [0.0, 0.0, 1.0, 1.0]
    assert torch.equal(src.grad, torch.tensor(expected))


@pytest.mark.parametrize("dtype", [torch.long, torch.float64])
def test_segment_ops_match_scatter(dtype: torch.dtype) -> None:
    lengths = torch.tensor([3, 0, 2, 5, 0])
    indptr = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    src = torch.arange(10).to(dtype) - 4
    index = torch.repeat_interleave(torch.arange(5), lengths)
    for reduce in ("sum", "mean", "min", "max"):
        expected = sc.scatter(src, index, dim=0, dim_size=5, reduce=reduce)
        if reduce == "mean" and dtype == torch.long:
            total = sc.scatter_sum(src, index, dim=0, dim_size=5)
            expected = torch.div(total, lengths.clamp(min=1), rounding_mode="trunc")
        assert torch.equal(sc.segment_csr(src, indptr, reduce=reduce), expected)
        assert torch.equal(sc.segment_coo(src, index, dim_size=5, reduce=reduce), expected)


def test_get_triplet_idx_no_pyg_handles_asymmetric_and_tensor_num_atoms() -> None:
    # Edges: e0=(0->1), e1=(2->1), e2=(1->3); node 1 has in-degree 2, node 0 has in-degree 0.
    edge_index = torch.tensor([[0, 2, 1], [1, 1, 3]], dtype=torch.long)
    row, col, value = get_triplet_idx_no_pyg(edge_index, torch.tensor(4))
    # For target=1 (e0, e1), incoming edges are e0(src=0) and e1(src=2); for target=3 (e2), only e2(src=1).
    assert torch.equal(row, torch.tensor([0, 0, 1, 1, 2]))
    assert torch.equal(col, torch.tensor([0, 2, 0, 2, 1]))
    assert torch.equal(value, torch.tensor([0, 1, 0, 1, 2]))


def test_configure_optimizers_drops_legacy_scheduler_verbose() -> None:
    class _DummyDiffusion(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    module = DiffusionLightningModule(
        diffusion_module=_DummyDiffusion(),  # type: ignore[arg-type]
        scheduler_partials=[
            {
                "scheduler": partial(
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                    factor=0.5,
                    verbose=True,
                ),
                "monitor": "loss_train",
            }
        ],
    )
    optimizers, schedulers = module.configure_optimizers()
    assert len(optimizers) == 1
    assert isinstance(schedulers[0]["scheduler"], torch.optim.lr_scheduler.ReduceLROnPlateau)
