"""Heterogeneous GraphSAGE with relation-specific mean aggregation (Milestone 4.4.1).

Implements exact typed message passing for Elliptic++ (``transaction`` and ``address``
nodes) without calling ``torch_geometric.nn.to_hetero()`` blindly:

1. Node-type-specific input projection into common hidden space ``H``:
   ``h_v^(0) = P_t x_v + b_t`` (independent learnable ``Linear(d_t, H, bias=True)``).
2. Relation-specific mean aggregation for each active relation ``r = (src_t, rel, dst_t)``:
   ``m_(v,r)^(l) = MEAN({h_u^(l-1) : u in N_r(v)})`` (zero vector when ``N_r(v)`` is empty),
   ``z_(v,r)^(l) = W_r^(l) m_(v,r)^(l)`` (independent bias-free ``Linear(H, H, bias=False)``).
3. Nonempty-relation mean cross-relation aggregation:
   ``m_v^(l) = (1 / max(1, |R_v|)) * SUM_{r in R_v} z_(v,r)^(l)``
   where ``R_v = {r : |N_r(v)| > 0}``.
4. Single node-type-specific root transformation and single bias per layer:
   ``h_v^(l) = Dropout(ReLU(W_root,t^(l) h_v^(l-1) + m_v^(l) + b_t^(l)))``.
5. Task-specific binary classification head:
   ``Linear(H, 1)`` returning raw logits for ``BCEWithLogitsLoss``.

Only node types, relations, and classification heads that are backward-reachable from
``target_node_type`` within ``num_layers`` layers are instantiated, preventing unused
heads or unreachable final-layer branches from silently inflating trainable parameter counts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from cryptoguard.data.elliptic_pp.schema import (
    REL_ADDR_INPUT_TO_TX,
    REL_TX_OUTPUT_TO_ADDR,
    REL_TX_SPENDS_TO_TX,
    EdgeType,
    NodeType,
)

# Canonical reverse relations (preserved separately; never merged with forward relations)
REL_TX_REV_SPENDS_TO_TX: EdgeType = ("transaction", "rev_spends_to", "transaction")
REL_TX_REV_INPUT_TO_ADDR: EdgeType = ("transaction", "rev_input_to", "address")
REL_ADDR_REV_OUTPUT_TO_TX: EdgeType = ("address", "rev_output_to", "transaction")

# Optional timestamped projected address-address relations (used ONLY for controlled A0 baseline;
# reconstructed strictly from eligible timestamped AddrTx/TxAddr, NEVER untimestamped AddrAddr)
REL_ADDR_PROJ_INTERACTS_TO_ADDR: EdgeType = ("address", "proj_interacts_to", "address")
REL_ADDR_REV_PROJ_INTERACTS_TO_ADDR: EdgeType = ("address", "rev_proj_interacts_to", "address")

BASE_HETERO_RELATIONS: tuple[EdgeType, ...] = (
    REL_TX_SPENDS_TO_TX,
    REL_ADDR_INPUT_TO_TX,
    REL_TX_OUTPUT_TO_ADDR,
)
REVERSE_HETERO_RELATIONS: tuple[EdgeType, ...] = (
    REL_TX_REV_SPENDS_TO_TX,
    REL_TX_REV_INPUT_TO_ADDR,
    REL_ADDR_REV_OUTPUT_TO_TX,
)
ALL_HETERO_RELATIONS: tuple[EdgeType, ...] = BASE_HETERO_RELATIONS + REVERSE_HETERO_RELATIONS

TX_ONLY_RELATIONS: tuple[EdgeType, ...] = (
    REL_TX_SPENDS_TO_TX,
    REL_TX_REV_SPENDS_TO_TX,
)
BIPARTITE_RELATIONS: tuple[EdgeType, ...] = (
    REL_ADDR_INPUT_TO_TX,
    REL_TX_REV_INPUT_TO_ADDR,
    REL_TX_OUTPUT_TO_ADDR,
    REL_ADDR_REV_OUTPUT_TO_TX,
)
PROJECTED_ADDR_RELATIONS: tuple[EdgeType, ...] = (
    REL_ADDR_PROJ_INTERACTS_TO_ADDR,
    REL_ADDR_REV_PROJ_INTERACTS_TO_ADDR,
)

RelationAggregationMode = Literal["nonempty_mean"]
SUPPORTED_RELATION_AGGREGATIONS: tuple[RelationAggregationMode, ...] = ("nonempty_mean",)


def canonical_edge_key(etype: EdgeType) -> str:
    """Stable string key for PyTorch ``nn.ModuleDict`` from an edge type tuple."""
    src_t, rel, dst_t = etype
    return f"{src_t}__{rel}__{dst_t}"


@dataclass(frozen=True)
class RelationReachability:
    """Exact static backward reachability of node types and relations for an L-layer model."""

    target_node_type: NodeType
    num_layers: int
    configured_relations: tuple[EdgeType, ...]
    active_dst_types_by_layer: tuple[tuple[NodeType, ...], ...]
    active_relations_by_layer: tuple[tuple[EdgeType, ...], ...]
    active_input_node_types: tuple[NodeType, ...]
    reachable_relations: tuple[EdgeType, ...]
    unreachable_relations: tuple[EdgeType, ...]
    per_layer_pruned_relations: tuple[tuple[EdgeType, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_node_type": self.target_node_type,
            "num_layers": self.num_layers,
            "configured_relations": [list(r) for r in self.configured_relations],
            "active_dst_types_by_layer": [list(ts) for ts in self.active_dst_types_by_layer],
            "active_relations_by_layer": [
                [list(r) for r in rels] for rels in self.active_relations_by_layer
            ],
            "active_input_node_types": list(self.active_input_node_types),
            "reachable_relations": [list(r) for r in self.reachable_relations],
            "unreachable_relations": [list(r) for r in self.unreachable_relations],
            "per_layer_pruned_relations": [
                [list(r) for r in rels] for rels in self.per_layer_pruned_relations
            ],
        }


def analyze_relation_reachability(
    target_node_type: NodeType,
    edge_types: Iterable[EdgeType],
    num_layers: int,
) -> RelationReachability:
    """Compute exact per-layer active node types and relations reachable from ``target_node_type``.

    Works backward from layer ``num_layers - 1`` (where only ``target_node_type`` enters the
    classification head) to layer ``0`` (input projection). Any relation whose destination type
    is not required at layer ``l`` is pruned from layer ``l`` so zero unreachable parameters
    are instantiated.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
    canonical_rels = tuple(sorted(set(edge_types)))

    dst_by_layer_rev: list[tuple[NodeType, ...]] = []
    rels_by_layer_rev: list[tuple[EdgeType, ...]] = []
    pruned_by_layer_rev: list[tuple[EdgeType, ...]] = []

    needed_dst: set[NodeType] = {target_node_type}
    for _ in range(num_layers):
        active_dst = tuple(sorted(needed_dst))
        active_rels = tuple(r for r in canonical_rels if r[2] in needed_dst)
        pruned_rels = tuple(r for r in canonical_rels if r[2] not in needed_dst)
        dst_by_layer_rev.append(active_dst)
        rels_by_layer_rev.append(active_rels)
        pruned_by_layer_rev.append(pruned_rels)
        # Next earlier layer must produce representations for both root nodes in needed_dst
        # AND source types of all active relations feeding into needed_dst.
        next_needed: set[NodeType] = set(needed_dst)
        for src_t, _rel, _dst_t in active_rels:
            next_needed.add(src_t)
        needed_dst = next_needed

    active_dst_by_layer = tuple(reversed(dst_by_layer_rev))
    active_rels_by_layer = tuple(reversed(rels_by_layer_rev))
    pruned_by_layer = tuple(reversed(pruned_by_layer_rev))
    active_inputs = tuple(sorted(needed_dst))

    reachable_set = {r for layer_rels in active_rels_by_layer for r in layer_rels}
    reachable_rels = tuple(sorted(reachable_set))
    unreachable_rels = tuple(r for r in canonical_rels if r not in reachable_set)

    return RelationReachability(
        target_node_type=target_node_type,
        num_layers=num_layers,
        configured_relations=canonical_rels,
        active_dst_types_by_layer=active_dst_by_layer,
        active_relations_by_layer=active_rels_by_layer,
        active_input_node_types=active_inputs,
        reachable_relations=reachable_rels,
        unreachable_relations=unreachable_rels,
        per_layer_pruned_relations=pruned_by_layer,
    )


class HeteroSAGEConvLayer(nn.Module):
    """Single Heterogeneous GraphSAGE layer with exact nonempty-relation mean aggregation.

    For each active destination node type ``t``:
      ``m_(v,r) = MEAN({h_u : u in N_r(v)})`` (zero if ``N_r(v)`` empty)
      ``z_(v,r) = W_r m_(v,r)`` (bias-free linear)
      ``m_v = (1 / max(1, |R_v|)) * SUM_{r in R_v} z_(v,r)``
      ``h_v_new = Dropout(ReLU(W_root,t h_v + m_v + b_t))``
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        active_dst_types: tuple[NodeType, ...],
        active_relations: tuple[EdgeType, ...],
        dropout: float = 0.3,
        activation: Literal["relu"] = "relu",
        relation_aggregation: RelationAggregationMode = "nonempty_mean",
    ) -> None:
        super().__init__()
        if activation != "relu":
            raise ValueError(
                f"Milestone 4.4.1 supports activation='relu' only, got {activation!r}."
            )
        if relation_aggregation not in SUPPORTED_RELATION_AGGREGATIONS:
            raise ValueError(
                f"Unsupported relation_aggregation={relation_aggregation!r}; "
                f"supported: {list(SUPPORTED_RELATION_AGGREGATIONS)}."
            )
        self.hidden_dim = int(hidden_dim)
        self.active_dst_types: tuple[NodeType, ...] = tuple(sorted(set(active_dst_types)))
        self.active_relations: tuple[EdgeType, ...] = tuple(sorted(set(active_relations)))
        self.dropout_p = float(dropout)
        self.activation_name = activation
        self.relation_aggregation = relation_aggregation

        # Group active relations canonically by destination node type
        self._rels_by_dst: dict[NodeType, tuple[EdgeType, ...]] = {
            dst_t: tuple(r for r in self.active_relations if r[2] == dst_t)
            for dst_t in self.active_dst_types
        }

        # Exactly one bias-free root linear and one bias vector per active destination node type
        self.root_lins = nn.ModuleDict(
            {
                dst_t: nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
                for dst_t in self.active_dst_types
            }
        )
        self.biases = nn.ParameterDict(
            {dst_t: nn.Parameter(torch.zeros(self.hidden_dim)) for dst_t in self.active_dst_types}
        )
        # Independent bias-free linear transformation per active relation
        self.rel_lins = nn.ModuleDict(
            {
                canonical_edge_key(r): nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
                for r in self.active_relations
            }
        )
        self.dropout = nn.Dropout(p=self.dropout_p)

    def forward(
        self,
        x_dict: Mapping[NodeType, torch.Tensor],
        edge_index_dict: Mapping[EdgeType, torch.Tensor],
    ) -> dict[NodeType, torch.Tensor]:
        out_dict: dict[NodeType, torch.Tensor] = {}

        for dst_t in self.active_dst_types:
            h_dst = x_dict[dst_t]
            n_dst = int(h_dst.size(0))
            dtype = h_dst.dtype
            device = h_dst.device

            if n_dst == 0:
                out_dict[dst_t] = torch.empty((0, self.hidden_dim), dtype=dtype, device=device)
                continue

            agg_sum = torch.zeros((n_dst, self.hidden_dim), dtype=dtype, device=device)
            nonempty_rel_count = torch.zeros((n_dst, 1), dtype=dtype, device=device)

            for etype in self._rels_by_dst[dst_t]:
                ei = edge_index_dict.get(etype)
                if ei is None or ei.numel() == 0:
                    continue
                src_t = etype[0]
                h_src = x_dict[src_t]
                src_idx = ei[0]
                dst_idx = ei[1]

                # Relation-specific exact neighborhood mean m_(v,r)
                deg = torch.zeros(n_dst, dtype=dtype, device=device)
                deg.index_add_(0, dst_idx, torch.ones(dst_idx.size(0), dtype=dtype, device=device))

                msg_sum = torch.zeros((n_dst, self.hidden_dim), dtype=dtype, device=device)
                msg_sum.index_add_(0, dst_idx, h_src[src_idx])

                m_r = msg_sum / deg.clamp(min=1.0).unsqueeze(1)
                # W_r has bias=False so empty neighborhoods produce exact 0 vector
                z_r = self.rel_lins[canonical_edge_key(etype)](m_r)
                agg_sum = agg_sum + z_r
                nonempty_rel_count = nonempty_rel_count + (deg > 0).to(dtype).unsqueeze(1)

            m_v = agg_sum / nonempty_rel_count.clamp(min=1.0)
            pre_act = self.root_lins[dst_t](h_dst) + m_v + self.biases[dst_t]
            out_dict[dst_t] = self.dropout(F.relu(pre_act))

        return out_dict


class HeteroGraphSAGENodeClassifier(nn.Module):
    """Task-specific Heterogeneous GraphSAGE binary node classifier returning raw logits.

    Accepts either ``(x_dict, edge_index_dict)`` or a PyG ``HeteroData`` object directly.
    Only instantiates node-type input projections, layer branches, relations, and the
    classification head that are backward-reachable from ``target_node_type``.
    """

    def __init__(
        self,
        *,
        in_channels_by_type: Mapping[NodeType, int],
        edge_types: Iterable[EdgeType],
        target_node_type: NodeType,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        activation: Literal["relu"] = "relu",
        relation_aggregation: RelationAggregationMode = "nonempty_mean",
    ) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.target_node_type: NodeType = target_node_type
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)
        self.activation_name = activation
        self.relation_aggregation = relation_aggregation

        self.reachability = analyze_relation_reachability(
            target_node_type=target_node_type,
            edge_types=edge_types,
            num_layers=self.num_layers,
        )

        # Validate input dimensions for all active input node types
        self.in_channels_by_type: dict[NodeType, int] = {}
        for nt in self.reachability.active_input_node_types:
            if nt not in in_channels_by_type:
                raise ValueError(
                    f"Missing input feature dimension for active node type {nt!r}; "
                    f"provided keys: {sorted(in_channels_by_type.keys())}."
                )
            d_nt = int(in_channels_by_type[nt])
            if d_nt < 1:
                raise ValueError(f"Input feature dimension for {nt!r} must be >= 1, got {d_nt}.")
            self.in_channels_by_type[nt] = d_nt

        # Section 6.1: Node-type-specific linear input projection h_v^(0) = P_t x_v + b_t
        self.input_projs = nn.ModuleDict(
            {
                nt: nn.Linear(self.in_channels_by_type[nt], self.hidden_dim, bias=True)
                for nt in self.reachability.active_input_node_types
            }
        )

        # Sections 6.2-6.3: L Heterogeneous GraphSAGE layers (pruned to reachable dst types)
        self.layers = nn.ModuleList(
            [
                HeteroSAGEConvLayer(
                    hidden_dim=self.hidden_dim,
                    active_dst_types=self.reachability.active_dst_types_by_layer[l_idx],
                    active_relations=self.reachability.active_relations_by_layer[l_idx],
                    dropout=self.dropout_p,
                    activation=self.activation_name,
                    relation_aggregation=self.relation_aggregation,
                )
                for l_idx in range(self.num_layers)
            ]
        )

        # Section 6.4: Single task-specific binary classification head returning raw logits
        self.head = nn.Linear(self.hidden_dim, 1, bias=True)

    def encode_nodes(
        self,
        x_dict: Mapping[NodeType, torch.Tensor],
        edge_index_dict: Mapping[EdgeType, torch.Tensor],
    ) -> dict[NodeType, torch.Tensor]:
        """Compute final-layer embeddings for the target node type."""
        h_dict: dict[NodeType, torch.Tensor] = {
            nt: self.input_projs[nt](x_dict[nt]) for nt in self.reachability.active_input_node_types
        }
        for layer in self.layers:
            h_dict = layer(h_dict, edge_index_dict)
        return h_dict

    def forward(
        self,
        x_dict_or_data: Mapping[NodeType, torch.Tensor] | Any,
        edge_index_dict: Mapping[EdgeType, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return 1D raw binary classification logits of shape ``(N_target,)``."""
        if edge_index_dict is None:
            if not (
                hasattr(x_dict_or_data, "x_dict") and hasattr(x_dict_or_data, "edge_index_dict")
            ):
                raise TypeError(
                    "Expected either (x_dict, edge_index_dict) or a PyG HeteroData object."
                )
            x_dict = x_dict_or_data.x_dict
            ei_dict = x_dict_or_data.edge_index_dict
        else:
            x_dict = x_dict_or_data
            ei_dict = edge_index_dict

        h_final = self.encode_nodes(x_dict, ei_dict)
        logits = self.head(h_final[self.target_node_type]).squeeze(-1)
        return logits

    def parameter_breakdown(self) -> dict[str, Any]:
        """Return exact total, trainable, and component-level parameter counts."""
        total = sum(int(p.numel()) for p in self.parameters())
        trainable = sum(int(p.numel()) for p in self.parameters() if p.requires_grad)
        proj_by_type = {
            nt: sum(int(p.numel()) for p in self.input_projs[nt].parameters())
            for nt in self.reachability.active_input_node_types
        }
        layer_details: list[dict[str, Any]] = []
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, HeteroSAGEConvLayer)
            l_root = sum(int(p.numel()) for p in layer.root_lins.parameters())
            l_bias = sum(int(p.numel()) for p in layer.biases.parameters())
            l_rel = sum(int(p.numel()) for p in layer.rel_lins.parameters())
            layer_details.append(
                {
                    "layer_index": idx,
                    "active_dst_types": list(layer.active_dst_types),
                    "active_relations": [list(r) for r in layer.active_relations],
                    "root_params": l_root,
                    "bias_params": l_bias,
                    "relation_params": l_rel,
                    "layer_total_params": l_root + l_bias + l_rel,
                }
            )
        head_params = sum(int(p.numel()) for p in self.head.parameters())
        return {
            "target_node_type": self.target_node_type,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "total_parameters": total,
            "trainable_parameters": trainable,
            "input_projection_params": sum(proj_by_type.values()),
            "input_projection_by_type": proj_by_type,
            "message_passing_params": sum(d["layer_total_params"] for d in layer_details),
            "per_layer_params": layer_details,
            "classification_head_params": head_params,
            "reachable_relations": [list(r) for r in self.reachability.reachable_relations],
            "unreachable_relations": [list(r) for r in self.reachability.unreachable_relations],
        }


def measure_loss_connected_parameters(
    model: HeteroGraphSAGENodeClassifier,
    x_dict: Mapping[NodeType, torch.Tensor],
    edge_index_dict: Mapping[EdgeType, torch.Tensor],
    *,
    num_seed_targets: int | None = None,
) -> dict[str, Any]:
    """Measure exact parameters that receive a valid gradient from a supervised binary loss.

    Temporarily zeroes gradients and restores model state cleanly without modifying weights.
    """
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        logits = model(x_dict, edge_index_dict)
        if num_seed_targets is not None:
            logits = logits[:num_seed_targets]
        dummy_y = torch.zeros_like(logits)
        loss = F.binary_cross_entropy_with_logits(logits, dummy_y)
        loss.backward()

        total = 0
        trainable = 0
        connected = 0
        nonzero_grad = 0
        disconnected_names: list[str] = []
        zero_grad_names: list[str] = []
        for name, param in model.named_parameters():
            n = int(param.numel())
            total += n
            if param.requires_grad:
                trainable += n
                if param.grad is not None:
                    connected += n
                    if bool(torch.any(param.grad != 0).item()):
                        nonzero_grad += n
                    else:
                        zero_grad_names.append(name)
                else:
                    disconnected_names.append(name)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "loss_connected_parameters": connected,
            "nonzero_grad_parameters": nonzero_grad,
            "disconnected_parameter_names": disconnected_names,
            "zero_grad_parameter_names": zero_grad_names,
        }
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def build_hetero_graphsage_model(
    *,
    in_channels_by_type: Mapping[NodeType, int],
    edge_types: Iterable[EdgeType],
    target_node_type: NodeType,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    activation: Literal["relu"] = "relu",
    relation_aggregation: RelationAggregationMode = "nonempty_mean",
) -> HeteroGraphSAGENodeClassifier:
    """Factory function for Milestone 4.4.1 Heterogeneous GraphSAGE binary node classifier."""
    return HeteroGraphSAGENodeClassifier(
        in_channels_by_type=in_channels_by_type,
        edge_types=edge_types,
        target_node_type=target_node_type,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        activation=activation,
        relation_aggregation=relation_aggregation,
    )


__all__ = [
    "ALL_HETERO_RELATIONS",
    "BASE_HETERO_RELATIONS",
    "BIPARTITE_RELATIONS",
    "PROJECTED_ADDR_RELATIONS",
    "REL_ADDR_INPUT_TO_TX",
    "REL_ADDR_PROJ_INTERACTS_TO_ADDR",
    "REL_ADDR_REV_OUTPUT_TO_TX",
    "REL_ADDR_REV_PROJ_INTERACTS_TO_ADDR",
    "REL_TX_OUTPUT_TO_ADDR",
    "REL_TX_REV_INPUT_TO_ADDR",
    "REL_TX_REV_SPENDS_TO_TX",
    "REL_TX_SPENDS_TO_TX",
    "REVERSE_HETERO_RELATIONS",
    "SUPPORTED_RELATION_AGGREGATIONS",
    "TX_ONLY_RELATIONS",
    "HeteroGraphSAGENodeClassifier",
    "HeteroSAGEConvLayer",
    "RelationAggregationMode",
    "RelationReachability",
    "analyze_relation_reachability",
    "build_hetero_graphsage_model",
    "canonical_edge_key",
    "measure_loss_connected_parameters",
]
