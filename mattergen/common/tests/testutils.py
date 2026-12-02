# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from pathlib import Path

import torch
from torch_geometric.data import Batch


def get_mp_20_debug_batch() -> Batch:
    # Local PyG Batch test fixture requires unpickling torch_geometric objects.
    return torch.load(Path(__file__).resolve().parent / "mp_20_debug_batch.pt", weights_only=False)
