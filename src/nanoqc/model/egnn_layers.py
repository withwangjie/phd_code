"""Equivariant GNN layers, scorer architecture, and checkpoint compatibility helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
import torch
from torch import nn


def _mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    final_activation: Optional[nn.Module] = None,
) -> nn.Sequential:
    """Construct a two-layer SiLU MLP used by the EGNN blocks."""

    layers: list[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    ]
    if final_activation is not None:
        layers.append(final_activation)
    return nn.Sequential(*layers)


class E_GCL(nn.Module):
    """Equivariant graph convolution layer for scalar features and 3D points.

    ``edge_index[0]`` stores source nodes ``j`` and ``edge_index[1]`` stores
    target nodes ``i``. For every directed edge ``j -> i`` the layer computes

    ``m_ij = phi_e(h_i, h_j, ||x_i - x_j||^2, edge_attr_ij)``.

    Messages are summed at target node ``i``. Coordinates and scalar features
    are then updated as

    ``x_i' = x_i + sum_j (x_i - x_j) * phi_x(m_ij)`` and
    ``h_i' = LayerNorm(h_i + phi_h(h_i, sum_j m_ij))``.

    Args:
        hidden_dim: Width of node features and edge messages.
        edge_attr_dim: Number of optional scalar edge features.
        mlp_hidden_dim: Internal MLP width. Defaults to ``hidden_dim``.
        coord_scale: Bounds the initial magnitude of each learned coordinate
            coefficient after the final ``tanh``.
        dropout: Dropout probability in the scalar node update.
    """

    def __init__(
        self,
        hidden_dim: int,
        edge_attr_dim: int = 0,
        mlp_hidden_dim: Optional[int] = None,
        coord_scale: float = 0.1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if edge_attr_dim < 0:
            raise ValueError("edge_attr_dim cannot be negative")
        if coord_scale <= 0:
            raise ValueError("coord_scale must be positive")

        inner_dim = mlp_hidden_dim or hidden_dim
        self.hidden_dim = hidden_dim
        self.edge_attr_dim = edge_attr_dim
        self.coord_scale = coord_scale

        self.edge_mlp = _mlp(
            2 * hidden_dim + 1 + edge_attr_dim,
            inner_dim,
            hidden_dim,
        )
        self.coord_mlp = _mlp(
            hidden_dim,
            inner_dim,
            1,
            final_activation=nn.Tanh(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, inner_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, hidden_dim),
        )
        self.node_norm = nn.LayerNorm(hidden_dim)

        # A zero initial coordinate update makes early optimization stable.
        # The weights remain trainable, so the layer learns non-zero motion.
        coordinate_output = self.coord_mlp[-2]
        if not isinstance(coordinate_output, nn.Linear):
            raise TypeError("Unexpected coordinate MLP layout")
        nn.init.zeros_(coordinate_output.weight)
        nn.init.zeros_(coordinate_output.bias)

    def _validate_inputs(
        self,
        h: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor],
    ) -> None:
        """Validate shapes early so malformed graph batches fail clearly."""

        if h.ndim != 2 or h.size(-1) != self.hidden_dim:
            raise ValueError(
                f"h must have shape [N, {self.hidden_dim}], got {tuple(h.shape)}"
            )
        if pos.ndim != 2 or pos.shape != (h.size(0), 3):
            raise ValueError(f"pos must have shape [N, 3], got {tuple(pos.shape)}")
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError(
                f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}"
            )
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must use torch.long indices")
        if edge_index.numel() and (
            int(edge_index.min()) < 0 or int(edge_index.max()) >= h.size(0)
        ):
            raise ValueError("edge_index contains an out-of-range node index")
        if edge_attr is not None:
            expected = (edge_index.size(1), self.edge_attr_dim)
            if tuple(edge_attr.shape) != expected:
                raise ValueError(
                    f"edge_attr must have shape {expected}, got {tuple(edge_attr.shape)}"
                )

    def forward(
        self,
        h: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Apply one equivariant message-passing and residual update step."""

        self._validate_inputs(h, pos, edge_index, edge_attr)
        source, target = edge_index

        relative = pos[target] - pos[source]  # x_i - x_j
        squared_distance = relative.square().sum(dim=-1, keepdim=True)

        edge_inputs = [h[target], h[source], squared_distance]
        if self.edge_attr_dim:
            if edge_attr is None:
                edge_attr = h.new_zeros((edge_index.size(1), self.edge_attr_dim))
            edge_inputs.append(edge_attr)
        messages = self.edge_mlp(torch.cat(edge_inputs, dim=-1))

        aggregated_messages = h.new_zeros((h.size(0), self.hidden_dim))
        aggregated_messages.index_add_(0, target, messages.to(dtype=aggregated_messages.dtype))

        coordinate_coefficients = self.coord_scale * self.coord_mlp(messages)
        coordinate_messages = relative * coordinate_coefficients
        coordinate_delta = pos.new_zeros(pos.shape)
        coordinate_delta.index_add_(0, target, coordinate_messages.to(dtype=coordinate_delta.dtype))
        updated_pos = pos + coordinate_delta

        node_delta = self.node_mlp(torch.cat([h, aggregated_messages], dim=-1))
        updated_h = self.node_norm(h + node_delta)
        return updated_h, updated_pos


class EGNNInterfaceScorer(nn.Module):
    """Four-layer EGNN that assigns an interface probability to every residue.

    Args:
        input_dim: Input scalar feature count. The delivered dataset uses 21.
        hidden_dim: Hidden scalar width.
        num_layers: Number of E_GCL layers; defaults to the requested four.
        edge_attr_dim: Optional scalar edge-feature count.
        dropout: Dropout probability used by node updates and the output head.
        coord_scale: Per-edge coordinate coefficient scale in each E_GCL.
    """

    def __init__(
        self,
        input_dim: int = 21,
        hidden_dim: int = 128,
        num_layers: int = 4,
        edge_attr_dim: int = 0,
        dropout: float = 0.1,
        coord_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.input_dim = input_dim
        self.edge_attr_dim = edge_attr_dim
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.layers = nn.ModuleList(
            E_GCL(
                hidden_dim=hidden_dim,
                edge_attr_dim=edge_attr_dim,
                coord_scale=coord_scale,
                dropout=dropout,
            )
            for _ in range(num_layers)
        )
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode(
        self,
        node_features: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Return learned scalar embeddings and equivariantly updated points."""

        if node_features.ndim != 2 or node_features.size(-1) != self.input_dim:
            raise ValueError(
                f"node_features must have shape [N, {self.input_dim}], "
                f"got {tuple(node_features.shape)}"
            )
        h = self.input_projection(node_features)
        coordinates = pos
        for layer in self.layers:
            h, coordinates = layer(h, coordinates, edge_index, edge_attr)
        return h, coordinates

    def forward_logits(
        self,
        node_features: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        *,
        return_coordinates: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Return node logits, optionally with the final equivariant coordinates.

        Use this method with ``BCEWithLogitsLoss`` during training for better
        numerical stability than applying binary cross entropy to probabilities.
        """

        h, updated_pos = self.encode(node_features, pos, edge_index, edge_attr)
        logits = self.output_head(h).squeeze(-1)
        if return_coordinates:
            return logits, updated_pos
        return logits

    def forward(
        self,
        node_features: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        *,
        return_coordinates: bool = False,
        return_logits: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Return probabilities by default, or raw logits for DDP training."""

        result = self.forward_logits(
            node_features,
            pos,
            edge_index,
            edge_attr,
            return_coordinates=return_coordinates,
        )
        if return_coordinates:
            logits, updated_pos = result
            return (logits if return_logits else torch.sigmoid(logits)), updated_pos
        return result if return_logits else torch.sigmoid(result)


@dataclass(frozen=True)
class ModelLoadInfo:
    """Provenance of the EGNN weights used for pruning."""

    status: str
    checkpoint_path: Path
    graph_protocol: Optional[Dict[str, Any]] = None
    homology_isolation: Optional[Dict[str, float]] = None
    warning: str = ""


def _clean_error_message(error: BaseException, limit: int = 1000) -> str:
    """Flatten an exception message for robust one-row CSV storage."""

    message = " ".join(str(error).replace("\x00", "").split())
    return message[:limit]


def _extract_state_dict(payload: Any) -> Mapping[str, torch.Tensor]:
    """Extract a model state dictionary from common checkpoint layouts."""

    if isinstance(payload, torch.nn.Module):
        return payload.state_dict()
    if not isinstance(payload, Mapping):
        raise TypeError("Checkpoint must contain a state-dict mapping")
    for key in ("model_state_dict", "state_dict", "model", "scorer_state_dict"):
        candidate = payload.get(key)
        if isinstance(candidate, torch.nn.Module):
            return candidate.state_dict()
        if isinstance(candidate, Mapping) and candidate:
            return candidate  # type: ignore[return-value]
    if payload and all(torch.is_tensor(value) for value in payload.values()):
        return payload  # type: ignore[return-value]
    raise ValueError("No model state dictionary was found in the checkpoint")


def _normalize_state_dict_keys(
    state_dict: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Strip wrapper prefixes added by DataParallel or training containers."""

    prefixes = ("module.", "model.", "scorer.")
    normalized: Dict[str, torch.Tensor] = {}
    for original_key, value in state_dict.items():
        key = str(original_key)
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        normalized[key] = value
    return normalized


def _graph_protocol_signature(data: Any) -> Dict[str, Any]:
    """Scientific graph protocol that must match the EGNN training checkpoint."""

    required = (
        "graph_version", "edge_policy", "label_policy",
        "intra_chain_ca_cutoff_angstrom", "cross_partner_knn_k",
        "interface_label_cutoff_angstrom", "interface_sensitivity_cutoffs_angstrom",
        "min_interface_residues",
    )
    missing = [name for name in required if not hasattr(data, name)]
    if missing:
        raise ValueError(f"Graph lacks v1.4 protocol metadata: {missing}")
    return {
        "graph_version": str(data.graph_version),
        "edge_policy": str(data.edge_policy),
        "label_policy": str(data.label_policy),
        "intra_chain_ca_cutoff_angstrom": float(data.intra_chain_ca_cutoff_angstrom),
        "cross_partner_knn_k": int(data.cross_partner_knn_k),
        "interface_label_cutoff_angstrom": float(data.interface_label_cutoff_angstrom),
        "interface_sensitivity_cutoffs_angstrom": [
            float(v) for v in data.interface_sensitivity_cutoffs_angstrom
        ],
        "min_interface_residues": int(data.min_interface_residues),
    }


def assert_checkpoint_graph_compatible(
    info: ModelLoadInfo, data: Any, *, homology_isolation: Optional[Mapping[str, float]] = None
) -> None:
    """Fail closed when model weights, homology protocol, and graph semantics differ."""

    if info.status != "checkpoint_loaded":
        raise ValueError("A trained checkpoint is required")
    current = _graph_protocol_signature(data)
    if info.graph_protocol is None:
        raise ValueError("Checkpoint lacks graph_protocol provenance; retrain with current pipeline")
    if dict(info.graph_protocol) != current:
        raise ValueError(
            f"Checkpoint/graph protocol mismatch: checkpoint={info.graph_protocol}, graph={current}"
        )
    if homology_isolation is not None:
        expected = {str(k): float(v) for k, v in homology_isolation.items()}
        if info.homology_isolation is None:
            raise ValueError("Checkpoint lacks homology_isolation provenance")
        saved = {str(k): float(v) for k, v in info.homology_isolation.items()}
        if saved != expected:
            raise ValueError(
                f"Checkpoint homology protocol mismatch: checkpoint={saved}, current={expected}"
            )
