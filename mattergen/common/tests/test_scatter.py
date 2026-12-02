# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from mattergen.common.utils import scatter as sc


def test_scatter_empty_groups_and_tensor_dim_size() -> None:
    src = torch.tensor([[1.0, -2.0], [3.0, 4.0], [3.0, -5.0]])
    index = torch.tensor([0, 2, 2])  # group 1 is empty

    assert torch.equal(sc.scatter_sum(src, index, dim=0)[1], torch.zeros(2))
    assert torch.equal(sc.scatter_mean(src, index, dim=0)[1], torch.zeros(2))
    # 0-D Tensor dim_size matches callers passing num_atoms.sum()
    out = sc.scatter_add(src, index, dim=0, dim_size=torch.tensor(4))
    assert torch.equal(
        out, torch.tensor([[1.0, -2.0], [0.0, 0.0], [6.0, -1.0], [0.0, 0.0]])
    )


def test_scatter_negative_dim_and_empty_src() -> None:
    src = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    index = torch.tensor([0, 1, 0])
    assert torch.equal(
        sc.scatter(src, index, dim=-1, reduce="sum"), torch.tensor([[4.0, 2.0], [10.0, 5.0]])
    )
    assert torch.equal(
        sc.scatter(src, index, dim=-1, reduce="mean"), torch.tensor([[2.0, 2.0], [5.0, 5.0]])
    )
    empty_src = torch.zeros((0, 3))
    empty_idx = torch.zeros((0,), dtype=torch.long)
    assert torch.equal(
        sc.scatter_sum(empty_src, empty_idx, dim=0, dim_size=2), torch.zeros((2, 3))
    )
    assert torch.equal(
        sc.scatter_mean(empty_src, empty_idx, dim=0, dim_size=2), torch.zeros((2, 3))
    )


def test_scatter_mean_bf16_count_precision() -> None:
    # >256 items per group would lose precision if counts were accumulated in bfloat16.
    src = torch.ones(300, dtype=torch.bfloat16)
    index = torch.zeros(300, dtype=torch.long)
    torch.testing.assert_close(
        sc.scatter_mean(src, index, dim=0, dim_size=1),
        torch.ones(1, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("dtype", [torch.long, torch.float64])
def test_segment_csr_matches_scatter(dtype: torch.dtype) -> None:
    lengths = torch.tensor([3, 0, 2, 5, 0])
    indptr = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    src = torch.arange(10).to(dtype) - 4
    index = torch.repeat_interleave(torch.arange(5), lengths)
    for reduce in ("sum", "add", "mean"):
        expected = sc.scatter(src, index, dim=0, dim_size=5, reduce=reduce)
        if reduce == "mean" and dtype == torch.long:
            total = sc.scatter_sum(src, index, dim=0, dim_size=5)
            expected = torch.div(total, lengths.clamp(min=1), rounding_mode="trunc")
        assert torch.equal(sc.segment_csr(src, indptr, reduce=reduce), expected)


def test_segment_csr_nonzero_start_and_empty_segments() -> None:
    src = torch.tensor([10.0, 1.0, 2.0, 3.0, 99.0])
    indptr = torch.tensor([1, 3, 4])
    assert torch.equal(sc.segment_csr(src, indptr, reduce="sum"), torch.tensor([3.0, 3.0]))
    assert torch.equal(
        sc.segment_csr(src, torch.tensor([0]), reduce="sum"), torch.zeros((0,))
    )
    with pytest.raises(ValueError):
        sc.segment_csr(src, torch.tensor([], dtype=torch.long))
