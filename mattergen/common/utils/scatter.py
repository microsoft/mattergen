# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Pure-PyTorch scatter and CSR segment ops replacing torch-scatter."""

import torch
from torch import Tensor


def _normalize_dim(dim: int, ndim: int) -> int:
    return dim + ndim if dim < 0 else dim


def _broadcast(index: Tensor, src: Tensor, dim: int) -> Tensor:
    if index.dim() == 1:
        for _ in range(dim):
            index = index.unsqueeze(0)
    for _ in range(index.dim(), src.dim()):
        index = index.unsqueeze(-1)
    return index.expand(src.size())


def _out_size(
    src: Tensor, index: Tensor, dim: int, dim_size: int | Tensor | None
) -> list[int]:
    size = list(src.size())
    if dim_size is None:
        size[dim] = int(index.max()) + 1 if index.numel() > 0 else 0
    else:
        size[dim] = int(dim_size)
    return size


def scatter_add(
    src: Tensor, index: Tensor, dim: int = -1, dim_size: int | Tensor | None = None
) -> Tensor:
    dim = _normalize_dim(dim, src.dim())
    size = _out_size(src, index, dim, dim_size)
    return src.new_zeros(size).scatter_add_(dim, _broadcast(index, src, dim), src)


def _scatter_mean(
    src: Tensor,
    index: Tensor,
    dim: int,
    dim_size: int | Tensor | None,
    rounding_mode: str,
) -> Tensor:
    # Match torch-scatter integer rounding: scatter_mean floors; segment_csr truncates toward zero.
    dim = _normalize_dim(dim, src.dim())
    out = scatter_add(src, index, dim, dim_size)
    count_dim = dim if index.dim() > dim else index.dim() - 1
    # Accumulate counts in int64 to avoid precision loss/overflow in fp16/bf16.
    ones = torch.ones(index.size(), dtype=torch.int64, device=src.device)
    count = scatter_add(ones, index, count_dim, out.size(dim)).clamp(min=1)
    count = _broadcast(count, out, dim)
    if out.dtype in (torch.float16, torch.bfloat16):
        return (out.float() / count.float()).to(out.dtype)
    if out.is_floating_point() or out.is_complex():
        return out / count.to(out.dtype)
    return torch.div(out, count.to(out.dtype), rounding_mode=rounding_mode)


def scatter(
    src: Tensor,
    index: Tensor,
    dim: int = -1,
    dim_size: int | Tensor | None = None,
    reduce: str = "sum",
) -> Tensor:
    """Scatter `src` along `dim` using `reduce` in {'sum', 'add', 'mean'}."""
    if reduce in ("sum", "add"):
        return scatter_add(src, index, dim, dim_size)
    if reduce == "mean":
        return _scatter_mean(src, index, dim, dim_size, "floor")
    raise ValueError(f"Unsupported reduce: {reduce!r}; expected one of 'sum', 'add', 'mean'")


def segment_csr(src: Tensor, indptr: Tensor, reduce: str = "sum") -> Tensor:
    """Reduce `src` along dim 0 over 1-D CSR `indptr` with `reduce` in {'sum', 'add', 'mean'}."""
    if indptr.dim() != 1 or indptr.numel() < 1:
        raise ValueError("segment_csr requires a non-empty 1-D indptr")
    if reduce not in ("sum", "add", "mean"):
        raise ValueError(f"Unsupported reduce: {reduce!r}; expected one of 'sum', 'add', 'mean'")
    num_segments = indptr.numel() - 1
    if num_segments == 0:
        return src.new_zeros([0] + list(src.shape[1:]))
    if reduce in ("sum", "add") and not (
        src.is_floating_point() or src.is_complex() or src.dtype == torch.bool
    ):
        cumsum = torch.cat(
            [src.new_zeros([1] + list(src.shape[1:])), src.cumsum(0, dtype=src.dtype)]
        )
        return cumsum.index_select(0, indptr[1:]) - cumsum.index_select(0, indptr[:-1])
    start, end = int(indptr[0]), int(indptr[-1])
    lengths = indptr[1:] - indptr[:-1]
    segments = torch.arange(num_segments, device=indptr.device, dtype=torch.long)
    index = torch.repeat_interleave(segments, lengths, output_size=end - start)
    sliced_src = src[start:end]
    if reduce == "mean":
        return _scatter_mean(sliced_src, index, 0, num_segments, "trunc")
    return scatter_add(sliced_src, index, 0, num_segments)
