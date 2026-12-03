"""Restricted loading for PyG graph files and training checkpoints."""
from __future__ import annotations

from pathlib import Path, PosixPath, PurePosixPath, PureWindowsPath, WindowsPath
from typing import Any, Dict, List

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage


def _checkpoint_safe_globals() -> List[Any]:
    """Return explicit safe globals needed by EGNN training checkpoints."""
    allowed: List[Any] = [
        np.ndarray,
        np.dtype,
        PosixPath,
        PurePosixPath,
        PureWindowsPath,
        WindowsPath,
    ]
    for mod_name in ("numpy.core.multiarray", "numpy._core.multiarray"):
        try:
            mod = __import__(mod_name, fromlist=["_reconstruct", "scalar"])
            for attr in ("_reconstruct", "scalar"):
                obj = getattr(mod, attr, None)
                if obj is not None:
                    allowed.append(obj)
        except ImportError:
            pass
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        for attr in dir(dtypes_mod):
            obj = getattr(dtypes_mod, attr, None)
            if isinstance(obj, type):
                allowed.append(obj)
    return allowed


def load_graph(path: str | Path) -> Data:
    # These are the only non-tensor classes in this project's PyG Data format.
    # An unknown pickle global fails instead of being imported or executed.
    with torch.serialization.safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]):
        graph = torch.load(path, map_location="cpu", weights_only=True)
    if type(graph) is not Data:
        raise ValueError(f"Expected a PyG Data graph: {path}")
    return graph


def load_checkpoint_safe(path: str | Path, *, map_location: str = "cpu") -> Dict[str, Any]:
    """Load an EGNN training checkpoint with ``weights_only=True`` and an explicit allowlist."""
    with torch.serialization.safe_globals(_checkpoint_safe_globals()):
        payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a dict checkpoint payload: {path}")
    return payload
