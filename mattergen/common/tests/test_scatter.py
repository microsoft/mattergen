# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from mattergen.common.utils import scatter as sc


def test_scatter_empty_groups_and_tensor_dim_size() -> None:
    src = torch.tensor([[1.0, -2.0], [3.0, 4.0], [3.0, -5.0]])
    index = torch.tensor([0, 2, 2])  # group 1 is empty

    assert torch.equal(sc.scatter(src, index, dim=0, reduce="sum")[1], torch.zeros(2))
    assert torch.equal(sc.scatter(src, index, dim=0, reduce="mean")[1], torch.zeros(2))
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
        sc.scatter_add(empty_src, empty_idx, dim=0, dim_size=2), torch.zeros((2, 3))
    )
    assert torch.equal(
        sc.scatter(empty_src, empty_idx, dim=0, dim_size=2, reduce="mean"), torch.zeros((2, 3))
    )
    # Zero-sized non-scatter dimension with dim_size=None must preserve inferred dim_size from index
    zero_feat_src = torch.zeros((2, 0))
    assert sc.scatter_add(zero_feat_src, torch.tensor([0, 2]), dim=0).shape == (3, 0)


def test_scatter_mean_low_precision_and_complex_and_autograd() -> None:
    # Odd count >256 in bf16 (301 rounds to 300 if cast to bf16 before division).
    bf16_src = torch.ones(301, dtype=torch.bfloat16)
    torch.testing.assert_close(
        sc.scatter(bf16_src, torch.zeros(301, dtype=torch.long), dim=0, dim_size=1, reduce="mean"),
        torch.ones(1, dtype=torch.bfloat16),
    )
    # Count >65504 in fp16 would overflow to inf -> 0.0 if cast to fp16 before division.
    fp16_src = torch.full((70000,), 0.5, dtype=torch.float16)
    torch.testing.assert_close(
        sc.scatter(fp16_src, torch.zeros(70000, dtype=torch.long), dim=0, dim_size=1, reduce="mean"),
        torch.tensor([0.5], dtype=torch.float16),
    )
    # Complex tensor mean must not hit integer torch.div(rounding_mode=...).
    cplx_src = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j])
    torch.testing.assert_close(
        sc.scatter(cplx_src, torch.tensor([0, 0]), dim=0, dim_size=1, reduce="mean"),
        torch.tensor([2.0 + 3.0j]),
    )
    # Autograd backward through scatter_add / scatter(..., reduce="mean")
    grad_src = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    out = sc.scatter(grad_src, torch.tensor([0, 0, 1]), dim=0, reduce="mean")
    out.sum().backward()
    torch.testing.assert_close(grad_src.grad, torch.tensor([0.5, 0.5, 1.0]))

    with pytest.raises(ValueError, match="Unsupported reduce"):
        sc.scatter(grad_src.detach(), torch.tensor([0, 0, 1]), dim=0, reduce="max")


@pytest.mark.parametrize("dtype", [torch.long, torch.float64])
def test_segment_csr_matches_scatter(dtype: torch.dtype) -> None:
    lengths = torch.tensor([3, 0, 2, 5, 0])
    indptr = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    src = torch.arange(10).to(dtype) - 4
    index = torch.repeat_interleave(torch.arange(5), lengths)
    for reduce in ("sum", "add", "mean"):
        expected = sc.scatter(src, index, dim=0, dim_size=5, reduce=reduce)
        if reduce == "mean" and dtype == torch.long:
            total = sc.scatter_add(src, index, dim=0, dim_size=5)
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
    with pytest.raises(ValueError, match="Unsupported reduce"):
        sc.segment_csr(src, torch.tensor([0]), reduce="max")
