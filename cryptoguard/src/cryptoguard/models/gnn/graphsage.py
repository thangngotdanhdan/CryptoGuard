"""PyTorch Geometric GraphSAGE node classifiers (Mean, MLP-Mean, MLP-Max, and LSTM).

Implements four GraphSAGE aggregation variants:
- ``mean``: PyG's ``SAGEConv(aggr="mean", root_weight=True)`` with separate
  learnable root and neighborhood transformations.
- ``mlp_mean``: A shared two-layer neighbor MLP
  (Input -> Linear -> Activation -> Linear -> Activation) computed once per node
  followed by PyG ``MessagePassing(aggr="mean")`` element-wise mean aggregation
  and separate learnable root and neighborhood linear projections.
- ``pooling``: Identical two-layer neighbor MLP architecture followed by PyG
  ``MessagePassing(aggr="max")`` element-wise max aggregation.
- ``lstm``: PyG's ``SAGEConv`` with a single-layer unidirectional LSTM aggregator
  executed via exact packed variable-length sequences (``PackedSequence``) to
  avoid dense ``(N, max_deg, C)`` padding OOM while preserving exact GraphSAGE-LSTM
  semantics, empty-neighborhood zero handling, and reproducible neighbor ordering.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from typing import Any, Literal

from cryptoguard.graph.transforms import (
    DUAL_DIRECTION_MODES,
    LSTM_NEIGHBOR_ORDERING_POLICY,
    SUPPORTED_DIRECTION_MODES,
    DirectionMode,
    sort_edges_for_lstm,
)
from cryptoguard.models.gnn.gcn import SUPPORTED_ACTIVATIONS

GraphSAGEAggregation = Literal["mean", "mlp_mean", "pooling", "lstm"]
SUPPORTED_GRAPHSAGE_AGGREGATIONS: tuple[GraphSAGEAggregation, ...] = (
    "mean",
    "mlp_mean",
    "pooling",
    "lstm",
)
MLP_GRAPHSAGE_AGGREGATIONS: tuple[GraphSAGEAggregation, ...] = ("mlp_mean", "pooling")

DEFAULT_GRAPHSAGE_POOL_HIDDEN_DIM = 64

DEFAULT_GRAPHSAGE_PARAMS: dict[str, Any] = {
    "hidden_dim": 64,
    "num_layers": 2,
    "dropout": 0.3,
    "activation": "relu",
    "prelu_init": 0.25,
    "aggregation": "mean",
}

_ALLOWED_GRAPHSAGE_KEYS: frozenset[str] = frozenset(
    {
        "hidden_dim",
        "num_layers",
        "dropout",
        "activation",
        "prelu_init",
        "aggregation",
        "pool_hidden_dim",
        "direction_mode",
    }
)


def get_default_graphsage_params(
    aggregation: GraphSAGEAggregation = "mean",
) -> dict[str, Any]:
    """Return a fresh copy of the default GraphSAGE hyperparameters."""
    agg = str(aggregation).lower()
    if agg not in SUPPORTED_GRAPHSAGE_AGGREGATIONS:
        raise ValueError(
            f"Unsupported GraphSAGE aggregation {aggregation!r}; "
            f"expected one of {list(SUPPORTED_GRAPHSAGE_AGGREGATIONS)}."
        )
    params = dict(DEFAULT_GRAPHSAGE_PARAMS)
    params["aggregation"] = agg
    if agg in MLP_GRAPHSAGE_AGGREGATIONS:
        params["pool_hidden_dim"] = DEFAULT_GRAPHSAGE_POOL_HIDDEN_DIM
    return params


def resolve_graphsage_params(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate and resolve GraphSAGE hyperparameters against defaults."""
    raw = dict(params) if params is not None else {}
    unknown = set(raw.keys()) - _ALLOWED_GRAPHSAGE_KEYS
    if unknown:
        raise ValueError(
            f"Unsupported GraphSAGE parameter(s): {sorted(unknown)}. "
            f"Allowed keys: {sorted(_ALLOWED_GRAPHSAGE_KEYS)}."
        )

    aggregation = str(raw.get("aggregation", DEFAULT_GRAPHSAGE_PARAMS["aggregation"])).lower()
    if aggregation not in SUPPORTED_GRAPHSAGE_AGGREGATIONS:
        raise ValueError(
            f"Unsupported GraphSAGE aggregation {aggregation!r}; "
            f"expected one of {list(SUPPORTED_GRAPHSAGE_AGGREGATIONS)}."
        )

    if aggregation not in MLP_GRAPHSAGE_AGGREGATIONS and raw.get("pool_hidden_dim") is not None:
        raise ValueError(
            "pool_hidden_dim is only supported for GraphSAGE with aggregation in "
            f"{list(MLP_GRAPHSAGE_AGGREGATIONS)}, not aggregation={aggregation!r}."
        )

    merged = get_default_graphsage_params(aggregation=aggregation)  # type: ignore[arg-type]
    for key, value in raw.items():
        if key == "pool_hidden_dim" and value is None:
            continue
        merged[key] = value
    merged["aggregation"] = aggregation

    hidden_dim = int(merged["hidden_dim"])
    num_layers = int(merged["num_layers"])
    dropout = float(merged["dropout"])
    activation = str(merged["activation"]).lower()
    prelu_init = float(merged.get("prelu_init", 0.25))

    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of {list(SUPPORTED_ACTIVATIONS)}."
        )

    direction_mode = str(merged.get("direction_mode", "undirected")).lower()
    if direction_mode not in SUPPORTED_DIRECTION_MODES:
        raise ValueError(
            f"Unsupported GraphSAGE direction_mode {direction_mode!r}; "
            f"expected one of {list(SUPPORTED_DIRECTION_MODES)}."
        )
    if direction_mode in DUAL_DIRECTION_MODES and aggregation != "mean":
        raise ValueError(
            f"direction_mode={direction_mode!r} is only supported for GraphSAGE with "
            f"aggregation='mean', not aggregation={aggregation!r}."
        )

    resolved: dict[str, Any] = {
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "activation": activation,
        "prelu_init": prelu_init,
        "aggregation": aggregation,
    }
    if aggregation in MLP_GRAPHSAGE_AGGREGATIONS:
        pool_hidden_dim = int(merged.get("pool_hidden_dim", DEFAULT_GRAPHSAGE_POOL_HIDDEN_DIM))
        if pool_hidden_dim <= 0:
            raise ValueError(f"pool_hidden_dim must be positive, got {pool_hidden_dim}.")
        resolved["pool_hidden_dim"] = pool_hidden_dim
    if "direction_mode" in raw or direction_mode != "undirected":
        resolved["direction_mode"] = direction_mode

    return resolved


def _tensor_version(tensor: Any) -> int:
    """Return autograd version counter, or -1 for immutable inference-mode tensors."""
    return -1 if tensor.is_inference() else int(tensor._version)


def _build_packed_lstm_schedule(
    index: Any,
    dim_size: int,
) -> tuple[Any, Any, Any] | None:
    """Build PackedSequence edge permutation and batch_sizes from destination-sorted index."""
    import torch

    if index.numel() == 0:
        return None
    if index.numel() > 1 and bool((index[1:] < index[:-1]).any()):
        raise ValueError("PackedLSTMAggregation requires edges sorted by destination node index.")

    deg = torch.bincount(index, minlength=dim_size)
    active_nodes = torch.nonzero(deg > 0, as_tuple=False).squeeze(-1)
    if active_nodes.numel() == 0:
        return None

    active_deg = deg[active_nodes]
    order = torch.argsort(active_deg, descending=True, stable=True)
    sorted_nodes = active_nodes[order]

    rank = torch.empty(dim_size, dtype=torch.long, device=index.device)
    rank[sorted_nodes] = torch.arange(sorted_nodes.numel(), dtype=torch.long, device=index.device)
    dst_start = torch.cumsum(deg, dim=0) - deg
    step_t = torch.arange(index.numel(), dtype=torch.long, device=index.device) - dst_start[index]

    # PackedSequence layout orders edges by (time_step, descending_length_batch_rank).
    perm_rank = torch.argsort(rank[index], stable=True)
    perm_time = torch.argsort(step_t[perm_rank], stable=True)
    edge_perm = perm_rank[perm_time].contiguous()
    batch_sizes_cpu = torch.bincount(step_t).to(device="cpu", dtype=torch.long)
    return (edge_perm, batch_sizes_cpu, sorted_nodes.contiguous())


def _make_activation(activation: str, channels: int, prelu_init: float) -> Any:
    """Create an independent ReLU or channel-wise PReLU activation module."""
    from torch import nn

    if activation == "prelu":
        return nn.PReLU(num_parameters=channels, init=prelu_init)
    return nn.ReLU()


def build_graphsage_model(
    in_channels: int,
    *,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Build a GraphSAGE node classifier (Mean, MLP-Mean, MLP-Max, or LSTM) returning raw logits."""
    import torch
    from torch import nn
    from torch.nn.utils.rnn import PackedSequence
    from torch_geometric.nn import MessagePassing, SAGEConv
    from torch_geometric.nn.aggr import Aggregation

    if int(in_channels) <= 0:
        raise ValueError(f"in_channels must be a positive integer, got {in_channels!r}.")
    cfg = resolve_graphsage_params(params)
    in_dim = int(in_channels)

    class GraphSAGEMLPConv(MessagePassing):
        """Two-layer neighbor MLP computed once per node followed by mean or max aggregation."""

        def __init__(
            self,
            layer_in: int,
            layer_out: int,
            pool_hidden: int,
            activation: str,
            prelu_init: float,
            aggr: Literal["mean", "max"],
        ) -> None:
            super().__init__(aggr=aggr)
            # Shared 2-layer neighbor MLP: Input -> Linear -> Act -> Linear -> Act
            self.mlp_lin1 = nn.Linear(layer_in, pool_hidden, bias=True)
            self.mlp_act1 = _make_activation(activation, pool_hidden, prelu_init)
            self.mlp_lin2 = nn.Linear(pool_hidden, pool_hidden, bias=True)
            self.mlp_act2 = _make_activation(activation, pool_hidden, prelu_init)

            # Separate learnable transformations for root and aggregated neighbor vectors
            self.lin_neigh = nn.Linear(pool_hidden, layer_out, bias=True)
            self.lin_root = nn.Linear(layer_in, layer_out, bias=False)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            # Compute neighbor MLP once per node O(|V|), not once per edge O(|E|).
            z = self.mlp_act1(self.mlp_lin1(x))
            z = self.mlp_act2(self.mlp_lin2(z))
            # PyG mean/max aggregation reduces incoming neighbors and returns zeros for isolated nodes.
            neigh_agg = self.propagate(edge_index, x=z, size=(x.size(0), x.size(0)))
            return self.lin_root(x) + self.lin_neigh(neigh_agg)

    class PackedLSTMAggregation(Aggregation):
        """Exact variable-length LSTM neighborhood aggregation using PyTorch PackedSequence.

        Avoids materializing a dense ``(num_nodes, max_degree, in_channels)`` padded tensor
        (which would require ~35 GB on Elliptic's max-degree-473 train graph), avoids
        trailing zero-padding steps on short neighborhoods, and returns exact zero vectors
        for nodes with empty neighborhoods.
        """

        def __init__(self, layer_in: int, layer_out: int) -> None:
            super().__init__()
            self.in_channels = layer_in
            self.out_channels = layer_out
            # Single-layer unidirectional LSTM keeping native sigmoid/tanh gates intact
            self.lstm = nn.LSTM(
                input_size=layer_in,
                hidden_size=layer_out,
                num_layers=1,
                batch_first=True,
                bidirectional=False,
            )
            self._prebuilt_schedule: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            self._use_prebuilt_schedule: bool = False
            self.reset_parameters()

        def reset_parameters(self) -> None:
            self.lstm.reset_parameters()

        def forward(
            self,
            x: torch.Tensor,
            index: torch.Tensor | None = None,
            ptr: torch.Tensor | None = None,
            dim_size: int | None = None,
            dim: int = -2,
            max_num_elements: int | None = None,
        ) -> torch.Tensor:
            if index is None or dim_size is None:
                raise ValueError("PackedLSTMAggregation requires destination index and dim_size.")
            out = x.new_zeros((dim_size, self.out_channels))
            if x.size(0) == 0:
                return out

            schedule = (
                self._prebuilt_schedule
                if self._use_prebuilt_schedule
                else _build_packed_lstm_schedule(index, int(dim_size))
            )
            if schedule is None:
                return out

            edge_perm, batch_sizes_cpu, sorted_nodes = schedule
            packed = PackedSequence(
                data=x[edge_perm],
                batch_sizes=batch_sizes_cpu,
                sorted_indices=None,
                unsorted_indices=None,
            )
            _, (h_n, _) = self.lstm(packed)
            out[sorted_nodes] = h_n[-1]
            return out

    class DirectionalSAGEConv(MessagePassing):
        """Direction-aware GraphSAGE mean layer with nonempty-neighborhood (1/k) normalization.

        Supports two variants:
        - ``shared_weights=True`` (``balanced_shared``):
          ``W_root h_v + W_neigh (m_in(v) + m_out(v)) / k(v) + b``
        - ``shared_weights=False`` (``separate``):
          ``W_root h_v + (W_in m_in(v) + W_out m_out(v)) / k(v) + b``

        Here ``k(v) in {0, 1, 2}`` is the count of nonempty directional neighborhoods for
        node ``v``, with zero neighborhood contribution when ``k(v) == 0``.
        """

        def __init__(self, layer_in: int, layer_out: int, *, shared_weights: bool) -> None:
            super().__init__(aggr="mean")
            self.in_channels = layer_in
            self.out_channels = layer_out
            self.shared_weights = bool(shared_weights)
            self.lin_root = nn.Linear(layer_in, layer_out, bias=False)
            if self.shared_weights:
                self.lin_neigh: nn.Linear | None = nn.Linear(layer_in, layer_out, bias=False)
                self.lin_in: nn.Linear | None = None
                self.lin_out: nn.Linear | None = None
            else:
                self.lin_neigh = None
                self.lin_in = nn.Linear(layer_in, layer_out, bias=False)
                self.lin_out = nn.Linear(layer_in, layer_out, bias=False)
            self.bias = nn.Parameter(torch.zeros(layer_out))

        def _nonempty_inv_k(
            self,
            num_nodes: int,
            edge_index_in: torch.Tensor,
            edge_index_out: torch.Tensor,
            *,
            dtype: torch.dtype,
            device: torch.device,
        ) -> torch.Tensor:
            has_in = torch.zeros(num_nodes, dtype=torch.bool, device=device)
            has_out = torch.zeros(num_nodes, dtype=torch.bool, device=device)
            if edge_index_in.shape[1] > 0:
                has_in.index_fill_(0, edge_index_in[1], True)
            if edge_index_out.shape[1] > 0:
                has_out.index_fill_(0, edge_index_out[1], True)
            k = (has_in.to(dtype=dtype) + has_out.to(dtype=dtype)).unsqueeze(-1)
            return torch.where(k > 0.0, 1.0 / k, torch.zeros_like(k))

        def forward_components(
            self,
            x: torch.Tensor,
            edge_index_in: torch.Tensor,
            edge_index_out: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Return exact effective normalized ``(root, in_eff, out_eff, bias)`` terms."""
            num_nodes = int(x.size(0))
            m_in = self.propagate(edge_index_in, x=x, size=(num_nodes, num_nodes))
            m_out = self.propagate(edge_index_out, x=x, size=(num_nodes, num_nodes))
            inv_k = self._nonempty_inv_k(
                num_nodes,
                edge_index_in,
                edge_index_out,
                dtype=x.dtype,
                device=x.device,
            )
            root_term = self.lin_root(x)
            if self.shared_weights:
                assert self.lin_neigh is not None
                in_eff = self.lin_neigh(m_in) * inv_k
                out_eff = self.lin_neigh(m_out) * inv_k
            else:
                assert self.lin_in is not None and self.lin_out is not None
                in_eff = self.lin_in(m_in) * inv_k
                out_eff = self.lin_out(m_out) * inv_k
            return root_term, in_eff, out_eff, self.bias

        def forward(
            self,
            x: torch.Tensor,
            edge_index_in: torch.Tensor,
            edge_index_out: torch.Tensor,
        ) -> torch.Tensor:
            num_nodes = int(x.size(0))
            m_in = self.propagate(edge_index_in, x=x, size=(num_nodes, num_nodes))
            m_out = self.propagate(edge_index_out, x=x, size=(num_nodes, num_nodes))
            inv_k = self._nonempty_inv_k(
                num_nodes,
                edge_index_in,
                edge_index_out,
                dtype=x.dtype,
                device=x.device,
            )
            root_term = self.lin_root(x)
            if self.shared_weights:
                assert self.lin_neigh is not None
                neigh_term = self.lin_neigh((m_in + m_out) * inv_k)
            else:
                assert self.lin_in is not None and self.lin_out is not None
                neigh_term = (self.lin_in(m_in) + self.lin_out(m_out)) * inv_k
            return root_term + neigh_term + self.bias

    class GraphSAGENodeClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_channels: int = in_dim
            self.hidden_dim: int = cfg["hidden_dim"]
            self.num_layers: int = cfg["num_layers"]
            self.dropout_p: float = cfg["dropout"]
            self.activation_name: str = cfg["activation"]
            self.prelu_init: float = cfg["prelu_init"]
            self.aggregation: str = cfg["aggregation"]
            self.direction_mode: DirectionMode = cfg.get("direction_mode", "undirected")
            self.pool_hidden_dim: int | None = cfg.get("pool_hidden_dim")
            self.requires_node_ids: bool = self.aggregation == "lstm"
            self.requires_directional_edges: bool = self.direction_mode in DUAL_DIRECTION_MODES
            self.neighbor_ordering_policy: str | None = (
                LSTM_NEIGHBOR_ORDERING_POLICY if self.aggregation == "lstm" else None
            )
            self._sorted_edge_cache: list[tuple[Any, ...]] = []

            convs = []
            activations = []
            for layer_idx in range(self.num_layers):
                layer_in = self.in_channels if layer_idx == 0 else self.hidden_dim
                if self.aggregation == "mean" and self.direction_mode in DUAL_DIRECTION_MODES:
                    convs.append(
                        DirectionalSAGEConv(
                            layer_in=layer_in,
                            layer_out=self.hidden_dim,
                            shared_weights=(self.direction_mode == "balanced_shared"),
                        )
                    )
                elif self.aggregation == "mean":
                    convs.append(
                        SAGEConv(
                            in_channels=layer_in,
                            out_channels=self.hidden_dim,
                            aggr="mean",
                            root_weight=True,
                            project=False,
                            normalize=False,
                            bias=True,
                        )
                    )
                elif self.aggregation == "lstm":
                    convs.append(
                        SAGEConv(
                            in_channels=layer_in,
                            out_channels=self.hidden_dim,
                            aggr=PackedLSTMAggregation(layer_in, layer_in),
                            root_weight=True,
                            project=False,
                            normalize=False,
                            bias=True,
                        )
                    )
                else:
                    assert self.pool_hidden_dim is not None
                    mlp_aggr: Literal["mean", "max"] = (
                        "mean" if self.aggregation == "mlp_mean" else "max"
                    )
                    convs.append(
                        GraphSAGEMLPConv(
                            layer_in=layer_in,
                            layer_out=self.hidden_dim,
                            pool_hidden=self.pool_hidden_dim,
                            activation=self.activation_name,
                            prelu_init=self.prelu_init,
                            aggr=mlp_aggr,
                        )
                    )
                activations.append(
                    _make_activation(self.activation_name, self.hidden_dim, self.prelu_init)
                )

            self.convs = nn.ModuleList(convs)
            self.activations = nn.ModuleList(activations)
            self.dropout = nn.Dropout(p=self.dropout_p)
            self.head = nn.Linear(self.hidden_dim, 1)

        def _prepare_lstm_plan(
            self,
            edge_index: torch.Tensor,
            num_nodes: int,
            *,
            node_ids: torch.Tensor | None,
            preserve_neighbor_order: bool,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
            ei_ver = _tensor_version(edge_index)
            nid_ver = None if node_ids is None else _tensor_version(node_ids)
            live_cache: list[tuple[Any, ...]] = []
            for entry in self._sorted_edge_cache:
                ref_ei, c_ei_ver, ref_nid, c_nid_ver, c_n, c_pres, c_dev, plan = entry
                obj_ei = ref_ei()
                obj_nid = None if ref_nid is None else ref_nid()
                if obj_ei is None or (ref_nid is not None and obj_nid is None):
                    continue
                live_cache.append(entry)
                if (
                    obj_ei is edge_index
                    and c_ei_ver == ei_ver
                    and obj_nid is node_ids
                    and c_nid_ver == nid_ver
                    and c_n == num_nodes
                    and c_pres == preserve_neighbor_order
                    and c_dev == edge_index.device
                ):
                    self._sorted_edge_cache = live_cache
                    return plan
            self._sorted_edge_cache = live_cache

            if preserve_neighbor_order:
                if edge_index.shape[1] == 0:
                    sorted_ei = edge_index
                else:
                    perm_dst = torch.argsort(edge_index[1], descending=False, stable=True)
                    sorted_ei = edge_index[:, perm_dst].contiguous()
            else:
                sorted_ei = sort_edges_for_lstm(
                    edge_index,
                    num_nodes=num_nodes,
                    node_ids=node_ids,
                    order="asc",
                )
            schedule = (
                _build_packed_lstm_schedule(sorted_ei[1], num_nodes)
                if sorted_ei.shape[1] > 0
                else None
            )
            plan = (sorted_ei, schedule)

            if len(self._sorted_edge_cache) >= 4:
                self._sorted_edge_cache.pop(0)
            self._sorted_edge_cache.append(
                (
                    weakref.ref(edge_index),
                    ei_ver,
                    None if node_ids is None else weakref.ref(node_ids),
                    nid_ver,
                    num_nodes,
                    preserve_neighbor_order,
                    edge_index.device,
                    plan,
                )
            )
            return plan

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            *,
            edge_index_out: torch.Tensor | None = None,
            node_ids: torch.Tensor | None = None,
            preserve_neighbor_order: bool = False,
        ) -> torch.Tensor:
            if self.requires_directional_edges:
                if edge_index_out is None:
                    raise ValueError(
                        f"GraphSAGE with direction_mode={self.direction_mode!r} requires "
                        "precomputed edge_index_out."
                    )
                h = x
                for conv, act in zip(self.convs, self.activations, strict=True):
                    h = conv(h, edge_index, edge_index_out)
                    h = act(h)
                    h = self.dropout(h)
                return self.head(h).squeeze(-1)

            if self.aggregation == "lstm":
                mp_edges, lstm_schedule = self._prepare_lstm_plan(
                    edge_index,
                    int(x.size(0)),
                    node_ids=node_ids,
                    preserve_neighbor_order=preserve_neighbor_order,
                )
                h = x
                for conv, act in zip(self.convs, self.activations, strict=True):
                    conv.aggr_module._prebuilt_schedule = lstm_schedule
                    conv.aggr_module._use_prebuilt_schedule = True
                    try:
                        h = conv(h, mp_edges)
                    finally:
                        conv.aggr_module._use_prebuilt_schedule = False
                        conv.aggr_module._prebuilt_schedule = None
                    h = act(h)
                    h = self.dropout(h)
                return self.head(h).squeeze(-1)

            h = x
            for conv, act in zip(self.convs, self.activations, strict=True):
                h = conv(h, edge_index)
                h = act(h)
                h = self.dropout(h)
            return self.head(h).squeeze(-1)

    return GraphSAGENodeClassifier()


def diagnose_lstm_neighbor_ordering(
    model: Any,
    x: Any,
    edge_index: Any,
    *,
    node_ids: Any | None = None,
) -> dict[str, float]:
    """Compare canonical, edge-permuted, and reversed within-neighborhood orderings for LSTM."""
    import torch

    if getattr(model, "aggregation", None) != "lstm":
        raise ValueError("diagnose_lstm_neighbor_ordering requires a GraphSAGE-LSTM model.")

    was_training = bool(model.training)
    model.eval()
    num_nodes = int(x.size(0))
    n_edges = int(edge_index.shape[1])

    with torch.inference_mode():
        logits_canon = model(x, edge_index, node_ids=node_ids, preserve_neighbor_order=False)
        perm = torch.randperm(n_edges, device=edge_index.device)
        logits_perm_canon = model(
            x, edge_index[:, perm], node_ids=node_ids, preserve_neighbor_order=False
        )
        ei_desc = sort_edges_for_lstm(edge_index, num_nodes, node_ids=node_ids, order="desc")
        logits_reversed = model(x, ei_desc, preserve_neighbor_order=True)

    if was_training:
        model.train()

    perm_diff = (logits_canon - logits_perm_canon).abs()
    rev_diff = (logits_canon - logits_reversed).abs()
    return {
        "canonical_edge_perm_max_abs_diff": float(perm_diff.max().item()),
        "reversed_neighbor_order_max_abs_diff": float(rev_diff.max().item()),
        "reversed_neighbor_order_mean_abs_diff": float(rev_diff.mean().item()),
    }


def extract_directional_contribution_norms(
    model: Any,
    x: Any,
    edge_index_in: Any,
    edge_index_out: Any,
) -> list[dict[str, Any]]:
    """Extract per-layer effective normalized L2 norms for root, incoming, and outgoing terms.

    Diagnostics are descriptive only and do not establish causal feature importance.
    """
    import numpy as np
    import torch

    if not bool(getattr(model, "requires_directional_edges", False)):
        raise ValueError(
            "extract_directional_contribution_norms requires a dual-direction GraphSAGE model "
            "('balanced_shared' or 'separate')."
        )

    was_training = bool(model.training)
    model.eval()
    layer_records: list[dict[str, Any]] = []

    with torch.inference_mode():
        h = x
        for layer_idx, (conv, act) in enumerate(
            zip(model.convs, model.activations, strict=True)
        ):
            root_term, in_eff, out_eff, bias = conv.forward_components(
                h, edge_index_in, edge_index_out
            )
            root_norms = torch.linalg.vector_norm(root_term, dim=-1).detach().cpu().numpy()
            in_norms = torch.linalg.vector_norm(in_eff, dim=-1).detach().cpu().numpy()
            out_norms = torch.linalg.vector_norm(out_eff, dim=-1).detach().cpu().numpy()
            total_norms = root_norms + in_norms + out_norms
            eps = 1e-12
            denom = np.maximum(total_norms, eps)

            layer_records.append(
                {
                    "layer": layer_idx,
                    "root_norms": root_norms.astype(np.float64),
                    "in_norms": in_norms.astype(np.float64),
                    "out_norms": out_norms.astype(np.float64),
                    "root_share_mean": float(np.mean(root_norms / denom)),
                    "in_share_mean": float(np.mean(in_norms / denom)),
                    "out_share_mean": float(np.mean(out_norms / denom)),
                    "root_norm_mean": float(np.mean(root_norms)),
                    "in_norm_mean": float(np.mean(in_norms)),
                    "out_norm_mean": float(np.mean(out_norms)),
                }
            )
            h = act(root_term + in_eff + out_eff + bias)

    if was_training:
        model.train()
    return layer_records


__all__ = [
    "DEFAULT_GRAPHSAGE_PARAMS",
    "DEFAULT_GRAPHSAGE_POOL_HIDDEN_DIM",
    "DUAL_DIRECTION_MODES",
    "LSTM_NEIGHBOR_ORDERING_POLICY",
    "MLP_GRAPHSAGE_AGGREGATIONS",
    "SUPPORTED_DIRECTION_MODES",
    "SUPPORTED_GRAPHSAGE_AGGREGATIONS",
    "DirectionMode",
    "GraphSAGEAggregation",
    "build_graphsage_model",
    "diagnose_lstm_neighbor_ordering",
    "extract_directional_contribution_norms",
    "get_default_graphsage_params",
    "resolve_graphsage_params",
    "sort_edges_for_lstm",
]
