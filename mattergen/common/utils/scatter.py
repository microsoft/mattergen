# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""TorchScript-compatible scatter and segment ops in pure PyTorch matching torch-scatter 2.1.2."""

from typing import List, Optional, Tuple

import torch
from torch import Tensor


def _broadcast(index: Tensor, src: Tensor, dim: int) -> Tensor:
    if dim < 0:
        dim = src.dim() + dim
    if index.dim() == 1:
        for _ in range(0, dim):
            index = index.unsqueeze(0)
    for _ in range(index.dim(), src.dim()):
        index = index.unsqueeze(-1)
    return index.expand(src.size())


def _out_size(src: Tensor, index: Tensor, dim: int, dim_size: Optional[int]) -> List[int]:
    size = list(src.size())
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() > 0 else 0
    size[dim] = dim_size
    return size


def scatter_sum(
    src: Tensor, index: Tensor, dim: int = -1, dim_size: Optional[int] = None
) -> Tensor:
    if dim < 0:
        dim = src.dim() + dim
    index = _broadcast(index, src, dim)
    return src.new_zeros(_out_size(src, index, dim, dim_size)).scatter_add_(dim, index, src)


def scatter_add(
    src: Tensor, index: Tensor, dim: int = -1, dim_size: Optional[int] = None
) -> Tensor:
    return scatter_sum(src, index, dim, dim_size)


def scatter_mean(
    src: Tensor, index: Tensor, dim: int = -1, dim_size: Optional[int] = None
) -> Tensor:
    return _mean(src, index, dim, dim_size, "floor")


def _mean(
    src: Tensor, index: Tensor, dim: int, dim_size: Optional[int], rounding_mode: str
) -> Tensor:
    if dim < 0:
        dim = src.dim() + dim
    out = scatter_sum(src, index, dim, dim_size)
    count_dim = dim
    if index.dim() <= count_dim:
        count_dim = index.dim() - 1
    ones = torch.ones(index.size(), dtype=src.dtype, device=src.device)
    count = scatter_sum(ones, index, count_dim, out.size(dim)).clamp(min=1)
    count = _broadcast(count, out, dim)
    if out.is_floating_point():
        return out / count
    return torch.div(out, count, rounding_mode=rounding_mode)


def _scatter_arg_reduce(
    src: Tensor, index: Tensor, dim: int, dim_size: Optional[int], reduce: str
) -> Tuple[Tensor, Tensor]:
    if dim < 0:
        dim = src.dim() + dim
    index = _broadcast(index, src, dim)
    size = _out_size(src, index, dim, dim_size)
    n = src.size(dim)
    detached = src.detach()
    value = detached.new_zeros(size).scatter_reduce_(
        dim, index, detached, reduce=reduce, include_self=False
    )
    shape = [1] * src.dim()
    shape[dim] = n
    position = torch.arange(n, device=src.device).view(shape).expand(src.size())
    candidate = torch.where(detached == value.gather(dim, index), position, n)
    arg = torch.full(size, n, dtype=torch.long, device=src.device).scatter_reduce_(
        dim, index, candidate, reduce="amin", include_self=True
    )
    if n == 0:
        return src.sum(dim, keepdim=True).expand(size).contiguous(), arg
    # Gather from the arg element so gradients flow only to the winning entry (first on ties).
    out = src.gather(dim, arg.clamp(max=n - 1)).masked_fill(arg == n, 0)
    return out, arg


def scatter_max(
    src: Tensor, index: Tensor, dim: int = -1, dim_size: Optional[int] = None
) -> Tuple[Tensor, Tensor]:
    return _scatter_arg_reduce(src, index, dim, dim_size, "amax")


def scatter_min(
    src: Tensor, index: Tensor, dim: int = -1, dim_size: Optional[int] = None
) -> Tuple[Tensor, Tensor]:
    return _scatter_arg_reduce(src, index, dim, dim_size, "amin")


def scatter_mul(
    src: Tensor, index: Tensor, dim: int = -1, dim_size: Optional[int] = None
) -> Tensor:
    if dim < 0:
        dim = src.dim() + dim
    index = _broadcast(index, src, dim)
    size = _out_size(src, index, dim, dim_size)
    if src.size(dim) == 0:
        return src.sum(dim, keepdim=True).expand(size).contiguous()
    return src.new_ones(size).scatter_reduce_(dim, index, src, reduce="prod", include_self=True)


def scatter(
    src: Tensor,
    index: Tensor,
    dim: int = -1,
    dim_size: Optional[int] = None,
    reduce: str = "sum",
) -> Tensor:
    if reduce == "sum" or reduce == "add":
        return scatter_sum(src, index, dim, dim_size)
    if reduce == "mul":
        return scatter_mul(src, index, dim, dim_size)
    if reduce == "mean":
        return scatter_mean(src, index, dim, dim_size)
    if reduce == "min":
        return scatter_min(src, index, dim, dim_size)[0]
    if reduce == "max":
        return scatter_max(src, index, dim, dim_size)[0]
    raise ValueError("Unsupported reduce: " + reduce)


def scatter_softmax(
    src: Tensor, index: Tensor, dim: int = -1, dim_size: Optional[int] = None
) -> Tensor:
    if not torch.is_floating_point(src):
        raise ValueError(
            "`scatter_softmax` can only be computed over tensors with floating point data types."
        )
    if dim < 0:
        dim = src.dim() + dim
    index = _broadcast(index, src, dim)
    max_per_index = scatter_max(src, index, dim, dim_size)[0]
    recentered = src - max_per_index.gather(dim, index)
    exp = recentered.exp()
    sum_per_index = scatter_sum(exp, index, dim, dim_size)
    return exp / sum_per_index.gather(dim, index)


def scatter_std(
    src: Tensor,
    index: Tensor,
    dim: int = -1,
    dim_size: Optional[int] = None,
    unbiased: bool = True,
) -> Tensor:
    if dim < 0:
        dim = src.dim() + dim
    count_dim = dim
    if index.dim() <= dim:
        count_dim = index.dim() - 1
    ones = torch.ones(index.size(), dtype=src.dtype, device=src.device)
    count = scatter_sum(ones, index, count_dim, dim_size)
    index = _broadcast(index, src, dim)
    tmp = scatter_sum(src, index, dim, dim_size)
    count = _broadcast(count, tmp, dim).clamp(1)
    mean = tmp / count
    var = src - mean.gather(dim, index)
    out = scatter_sum(var * var, index, dim, dim_size)
    if unbiased:
        count = (count - 1).clamp(1)
    return (out / (count + 1e-6)).sqrt()


def segment_coo(
    src: Tensor, index: Tensor, dim_size: Optional[int] = None, reduce: str = "sum"
) -> Tensor:
    """Reduce ``src`` along dim ``index.dim() - 1``."""
    if reduce == "mean":
        return _mean(src, index, index.dim() - 1, dim_size, "floor" if src.is_cuda else "trunc")
    return scatter(src, index, index.dim() - 1, dim_size, reduce)


def csr_to_index(indptr: Tensor, size: int) -> Tensor:
    """Segment id of each of the first ``size`` positions for a 1-D CSR ``indptr``."""
    lengths = indptr[1:] - indptr[:-1]
    segments = torch.arange(lengths.numel(), device=indptr.device)
    return torch.repeat_interleave(segments, lengths, output_size=size)


def segment_csr(src: Tensor, indptr: Tensor, reduce: str = "sum") -> Tensor:
    """Reduce ``src`` along dim 0 over the segments of a 1-D CSR ``indptr``."""
    if indptr.dim() != 1:
        raise ValueError("segment_csr supports a 1-D indptr only")
    num_segments = indptr.numel() - 1
    if reduce == "sum" and not (
        src.is_floating_point() or src.is_complex() or src.dtype == torch.bool
    ):
        cumsum = torch.cat(
            [src.new_zeros([1] + list(src.shape[1:])), src.cumsum(0, dtype=src.dtype)]
        )
        return cumsum.index_select(0, indptr[1:]) - cumsum.index_select(0, indptr[:-1])
    index = csr_to_index(indptr, src.size(0))
    if reduce == "mean":
        return _mean(src, index, 0, num_segments, "trunc")
    return scatter(src, index, 0, num_segments, reduce)
