"""Multi-Aggregator GraphSAGE (concatenating SUM, MEAN, MAX) for controlled aggregator ablations.

Implements a drop-in GraphSAGE node classifier that concatenates any nonempty subset of
``("sum", "mean", "max")`` neighborhood aggregators alongside a separate learnable root
transformation:

    h_new(v) = W_root h(v) + sum_{a in A} W_a psi_a(AGGR_a(N(v))) + b

Mathematically equivalent in representational capacity to concatenating ``[psi_a(AGGR_a)]``
into a ``(|A| * d_in)`` vector and applying a single linear projection ``W_neigh``, while
allowing exact analytical inspection of per-branch L2 projected representation norms
(``root``, ``sum``, ``mean``, ``max``).

Implementation & initialization note (F05):
- Separate ``nn.Linear(..., bias=False)`` branch projections with a zero-initialized shared
  layer bias ``self.bias`` differ in parameter initialization from both PyG ``SAGEConv`` and a
  single wider concatenated linear layer. Identical random seeds therefore do NOT imply
  identical initial weights across different implementations.

Supports:
- ``sum_scaling="none"`` (raw unnormalized sum) and ``sum_scaling="log_deg"`` (dividing sum
  by ``ln(deg_supplied(v) + 2)``, where ``deg_supplied(v)`` is computed from the supplied
  ``edge_index``). Under sampled mini-batch training (e.g., A2 ``fanouts=[15, 10]``) versus
  exact full-neighborhood validation, the supplied edge indices can have different neighborhood
  sizes and degrees; ``sum_scaling="log_deg"`` is a degree-dependent attenuation heuristic,
  NOT an unbiased sampling correction, and does NOT eliminate train-validation degree
  distribution mismatch (F06).
- ``direction_mode="incoming"`` (single directed edge index) and ``direction_mode="separate"``
  (independent incoming and outgoing multi-aggregator transformations with nonempty-direction
  normalization ``1 / k(v)``, matching Milestone 3.8 ``Direction-Aware GraphSAGE``).
- Exact ``0.0`` neighborhood vectors for isolated nodes across all aggregators (never ``-inf``
  for ``max``).
- ReLU and channel-wise PReLU hidden activations (compatible with
  ``build_gnn_optimizer_param_groups`` weight-decay exclusion).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from cryptoguard.models.gnn.gcn import SUPPORTED_ACTIVATIONS

AggregatorName = Literal["sum", "mean", "max"]
SumScalingMode = Literal["none", "log_deg"]
MultiAggrDirectionMode = Literal["incoming", "separate"]

SUPPORTED_MULTI_AGGREGATORS: tuple[AggregatorName, ...] = ("sum", "mean", "max")
SUPPORTED_SUM_SCALINGS: tuple[SumScalingMode, ...] = ("none", "log_deg")
SUPPORTED_MULTI_AGGR_DIRECTIONS: tuple[MultiAggrDirectionMode, ...] = ("incoming", "separate")


def canonicalize_aggregators(aggregators: Iterable[str]) -> tuple[AggregatorName, ...]:
    """Validate and order an aggregator subset in canonical ``('sum', 'mean', 'max')`` order."""
    raw = [str(a).strip().lower() for a in aggregators]
    if not raw:
        raise ValueError("aggregators must be a nonempty subset of ('sum', 'mean', 'max').")
    invalid = [a for a in raw if a not in SUPPORTED_MULTI_AGGREGATORS]
    if invalid:
        raise ValueError(
            f"Unsupported aggregator(s): {invalid}; expected subset of "
            f"{list(SUPPORTED_MULTI_AGGREGATORS)}."
        )
    if len(set(raw)) != len(raw):
        raise ValueError(f"Duplicate aggregator(s) specified: {raw}.")
    selected = set(raw)
    return tuple(a for a in SUPPORTED_MULTI_AGGREGATORS if a in selected)


def _aggregate_branch(
    x: Any,
    edge_index: Any,
    *,
    aggr: AggregatorName,
    sum_scaling: SumScalingMode,
) -> Any:
    """Compute one permutation-invariant neighborhood aggregator with exact 0.0 on empty nodes.

    When ``aggr == "sum"`` and ``sum_scaling == "log_deg"``, divides the summed neighbor
    embeddings by ``ln(deg_supplied + 2)``, where ``deg_supplied`` is the destination degree
    measured strictly on the supplied ``edge_index`` (sampled subgraph degree during mini-batch
    training vs. complete eligible historical degree during exact validation). This is a
    degree-dependent attenuation heuristic rather than an unbiased sampling estimator.
    """
    import torch
    from torch_geometric.utils import scatter

    num_nodes = int(x.size(0))
    if edge_index.numel() == 0 or edge_index.shape[1] == 0:
        return torch.zeros_like(x)

    src = edge_index[0]
    dst = edge_index[1]
    msg = x[src]

    if aggr == "sum":
        out = scatter(msg, dst, dim=0, dim_size=num_nodes, reduce="sum")
        if sum_scaling == "log_deg":
            deg = torch.bincount(dst, minlength=num_nodes).to(dtype=x.dtype, device=x.device)
            scale = torch.log(deg + 2.0).unsqueeze(-1)
            out = out / scale
        return out

    if aggr == "mean":
        return scatter(msg, dst, dim=0, dim_size=num_nodes, reduce="mean")

    if aggr == "max":
        # PyG scatter(..., reduce="max") returns 0.0 for empty destinations by default,
        # and we also mask explicitly with deg > 0 to guarantee 0.0 even for negative features.
        out = scatter(msg, dst, dim=0, dim_size=num_nodes, reduce="max")
        has_nbr = torch.zeros(num_nodes, dtype=torch.bool, device=x.device)
        has_nbr.index_fill_(0, dst, True)
        return torch.where(has_nbr.unsqueeze(-1), out, torch.zeros_like(out))

    raise ValueError(f"Unsupported aggregator: {aggr!r}")


def build_multi_aggr_graphsage_model(
    in_channels: int,
    *,
    aggregators: Iterable[str] = ("sum", "mean", "max"),
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    activation: str = "relu",
    prelu_init: float = 0.25,
    sum_scaling: SumScalingMode = "none",
    direction_mode: MultiAggrDirectionMode = "incoming",
) -> Any:
    """Build a Multi-Aggregator GraphSAGE binary node classifier returning raw logits."""
    import torch
    from torch import nn

    in_dim = int(in_channels)
    if in_dim <= 0:
        raise ValueError(f"in_channels must be positive, got {in_dim}.")
    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
    act_name = str(activation).lower()
    if act_name not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of {list(SUPPORTED_ACTIVATIONS)}."
        )
    if sum_scaling not in SUPPORTED_SUM_SCALINGS:
        raise ValueError(
            f"Unsupported sum_scaling {sum_scaling!r}; expected one of {list(SUPPORTED_SUM_SCALINGS)}."
        )
    if direction_mode not in SUPPORTED_MULTI_AGGR_DIRECTIONS:
        raise ValueError(
            f"Unsupported direction_mode {direction_mode!r}; expected one of "
            f"{list(SUPPORTED_MULTI_AGGR_DIRECTIONS)}."
        )
    aggr_tuple = canonicalize_aggregators(aggregators)

    def _make_act(dim: int) -> nn.Module:
        if act_name == "relu":
            return nn.ReLU()
        return nn.PReLU(num_parameters=dim, init=float(prelu_init))

    class MultiAggrSAGEConv(nn.Module):
        """Single-direction or dual-direction concatenated [SUM, MEAN, MAX] GraphSAGE layer."""

        def __init__(
            self,
            layer_in: int,
            layer_out: int,
            *,
            aggrs: tuple[AggregatorName, ...],
            scaling: SumScalingMode,
            dir_mode: MultiAggrDirectionMode,
        ) -> None:
            super().__init__()
            self.in_channels = layer_in
            self.out_channels = layer_out
            self.aggregators = aggrs
            self.sum_scaling = scaling
            self.direction_mode = dir_mode

            self.lin_root = nn.Linear(layer_in, layer_out, bias=False)
            self.lin_in = nn.ModuleDict(
                {a: nn.Linear(layer_in, layer_out, bias=False) for a in aggrs}
            )
            if dir_mode == "separate":
                self.lin_out: nn.ModuleDict | None = nn.ModuleDict(
                    {a: nn.Linear(layer_in, layer_out, bias=False) for a in aggrs}
                )
            else:
                self.lin_out = None
            self.bias = nn.Parameter(torch.zeros(layer_out))

        def forward_components(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_index_out: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
            """Return ``(root_term, branch_terms_dict, bias)`` with exact effective scaling."""
            num_nodes = int(x.size(0))
            root_term = self.lin_root(x)
            branches: dict[str, torch.Tensor] = {}

            if self.direction_mode == "incoming":
                for a in self.aggregators:
                    m_a = _aggregate_branch(x, edge_index, aggr=a, sum_scaling=self.sum_scaling)
                    branches[a] = self.lin_in[a](m_a)
                return root_term, branches, self.bias

            if edge_index_out is None:
                raise ValueError("direction_mode='separate' requires edge_index_out.")
            assert self.lin_out is not None
            has_in = torch.zeros(num_nodes, dtype=torch.bool, device=x.device)
            has_out = torch.zeros(num_nodes, dtype=torch.bool, device=x.device)
            if edge_index.shape[1] > 0:
                has_in.index_fill_(0, edge_index[1], True)
            if edge_index_out.shape[1] > 0:
                has_out.index_fill_(0, edge_index_out[1], True)
            k = (has_in.to(dtype=x.dtype) + has_out.to(dtype=x.dtype)).unsqueeze(-1)
            inv_k = torch.where(k > 0.0, 1.0 / k, torch.zeros_like(k))

            for a in self.aggregators:
                m_in = _aggregate_branch(x, edge_index, aggr=a, sum_scaling=self.sum_scaling)
                m_out = _aggregate_branch(x, edge_index_out, aggr=a, sum_scaling=self.sum_scaling)
                branches[f"in_{a}"] = self.lin_in[a](m_in) * inv_k
                branches[f"out_{a}"] = self.lin_out[a](m_out) * inv_k
            return root_term, branches, self.bias

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_index_out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            root_term, branches, bias = self.forward_components(x, edge_index, edge_index_out)
            out = root_term + bias
            for term in branches.values():
                out = out + term
            return out

    class MultiAggrGraphSAGENodeClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_channels = in_dim
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.dropout_p = dropout
            self.activation_name = act_name
            self.aggregators = aggr_tuple
            self.sum_scaling = sum_scaling
            self.direction_mode = direction_mode
            self.requires_directional_edges = direction_mode == "separate"

            convs = []
            activations = []
            for layer_idx in range(num_layers):
                l_in = in_dim if layer_idx == 0 else hidden_dim
                convs.append(
                    MultiAggrSAGEConv(
                        l_in,
                        hidden_dim,
                        aggrs=aggr_tuple,
                        scaling=sum_scaling,
                        dir_mode=direction_mode,
                    )
                )
                activations.append(_make_act(hidden_dim))

            self.convs = nn.ModuleList(convs)
            self.activations = nn.ModuleList(activations)
            self.dropout = nn.Dropout(p=dropout)
            self.head = nn.Linear(hidden_dim, 1)

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            *,
            edge_index_out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            h = x
            for conv, act in zip(self.convs, self.activations, strict=True):
                h = conv(h, edge_index, edge_index_out)
                h = act(h)
                h = self.dropout(h)
            return self.head(h).squeeze(-1)

    return MultiAggrGraphSAGENodeClassifier()


def extract_multi_aggr_contribution_norms(
    model: Any,
    x: Any,
    edge_index: Any,
    *,
    edge_index_out: Any | None = None,
    node_mask: Any | None = None,
) -> list[dict[str, float]]:
    """Compute descriptive per-layer mean relative L2 projected representation norm shares.

    Measures the mean per-node ratio ``||W_a m_{v,a}||_2 / (||W_root h_v||_2 + sum_j ||W_j m_{v,j}||_2)``
    before branch summation, bias addition, and activation. Because opposing vectors can cancel
    (``||z_1 + z_2||_2 << ||z_1||_2 + ||z_2||_2``), these values measure projected representation
    magnitudes only and do NOT establish causal feature or operator importance.
    """
    import numpy as np
    import torch

    was_training = bool(model.training)
    model.eval()
    records: list[dict[str, float]] = []

    with torch.inference_mode():
        h = x
        for layer_idx, (conv, act) in enumerate(zip(model.convs, model.activations, strict=True)):
            root_term, branches, bias = conv.forward_components(h, edge_index, edge_index_out)
            term_norms: dict[str, np.ndarray] = {
                "root": torch.linalg.vector_norm(root_term, dim=-1).detach().cpu().numpy()
            }
            for bname, btensor in branches.items():
                term_norms[bname] = torch.linalg.vector_norm(btensor, dim=-1).detach().cpu().numpy()
            if node_mask is not None:
                mask_np = np.asarray(node_mask, dtype=bool)
                term_norms = {k: v[mask_np] for k, v in term_norms.items()}

            total = np.zeros_like(term_norms["root"], dtype=np.float64)
            for v in term_norms.values():
                total += v
            denom = np.maximum(total, 1e-12)

            rec: dict[str, float] = {"layer": float(layer_idx)}
            for k, v in term_norms.items():
                rec[f"{k}_share_mean"] = float(np.mean(v / denom))
                rec[f"{k}_norm_mean"] = float(np.mean(v))
            records.append(rec)

            out = root_term + bias
            for btensor in branches.values():
                out = out + btensor
            h = act(out)

    if was_training:
        model.train()
    return records


__all__ = [
    "SUPPORTED_MULTI_AGGREGATORS",
    "SUPPORTED_MULTI_AGGR_DIRECTIONS",
    "SUPPORTED_SUM_SCALINGS",
    "AggregatorName",
    "MultiAggrDirectionMode",
    "SumScalingMode",
    "build_multi_aggr_graphsage_model",
    "canonicalize_aggregators",
    "extract_multi_aggr_contribution_norms",
]
