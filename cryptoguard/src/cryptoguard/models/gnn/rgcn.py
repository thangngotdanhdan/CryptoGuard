"""Compact two-layer heterogeneous R-GCN and strict study configuration."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

EdgeType = tuple[str, str, str]

VALID_MODES: frozenset[str] = frozenset({"independent", "tied", "basis"})
VALID_STUDY_CODES: frozenset[str] = frozenset({"T0", "T1", "T2", "T2c", "A0", "A1", "A2", "A1c"})
NON_INDEPENDENT_CODES: frozenset[str] = frozenset({"T2", "A2"})
VALID_SEEDS: frozenset[int] = frozenset({42, 123, 2024})
EXPECTED_FANOUTS: tuple[int, int] = (15, 10)
STUDY_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "code",
        "mode",
        "seed",
        "hidden_dim",
        "num_bases",
        "train_end",
        "val_end",
        "fanouts",
        "dropout",
    }
)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_int(value: object, name: str) -> int:
    if not _is_strict_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_name(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty str, got {value!r}")
    return value


def _validate_mode(mode: object) -> str:
    if not isinstance(mode, str) or mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
    return mode


def _validate_dropout(dropout: object) -> float:
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not math.isfinite(dropout)
    ):
        raise ValueError(f"dropout must be a finite float, got {dropout!r}")
    value = float(dropout)
    if not (0.0 <= value < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}")
    return value


def _validate_edge_types(edge_types: object) -> tuple[EdgeType, ...]:
    if isinstance(edge_types, (str, bytes)) or not isinstance(edge_types, Iterable):
        raise TypeError("edge_types must be an iterable of 3-tuples")
    seen: set[EdgeType] = set()
    validated: list[EdgeType] = []
    for item in edge_types:
        if not isinstance(item, tuple) or len(item) != 3:
            raise ValueError(f"Each edge type must be a (src, rel, dst) tuple, got {item!r}")
        src = _validate_name(item[0], "source_type")
        rel = _validate_name(item[1], "relation")
        dst = _validate_name(item[2], "destination_type")
        et: EdgeType = (src, rel, dst)
        if et in seen:
            raise ValueError(f"Duplicate relation definition: {et!r}")
        seen.add(et)
        validated.append(et)
    return tuple(sorted(validated))


def _validate_edge_index(
    edge_index: object,
    edge_type: EdgeType,
    num_src: int,
    num_dst: int,
) -> Tensor:
    if not isinstance(edge_index, Tensor):
        raise TypeError(
            f"edge_index for {edge_type!r} must be a Tensor, got {type(edge_index).__name__}"
        )
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index for {edge_type!r} must have shape (2, E), got {tuple(edge_index.shape)}"
        )
    if edge_index.is_floating_point() or edge_index.is_complex() or edge_index.dtype == torch.bool:
        raise ValueError(
            f"edge_index for {edge_type!r} must have integer dtype, got {edge_index.dtype}"
        )
    if edge_index.shape[1] == 0:
        return edge_index
    if num_src == 0 or num_dst == 0:
        raise ValueError(
            f"Non-empty edges for {edge_type!r} with empty endpoint nodes "
            f"(num_src={num_src}, num_dst={num_dst})"
        )
    idx = edge_index if edge_index.dtype == torch.long else edge_index.to(dtype=torch.long)
    src_min = int(idx[0].min().item())
    src_max = int(idx[0].max().item())
    dst_min = int(idx[1].min().item())
    dst_max = int(idx[1].max().item())
    if src_min < 0 or src_max >= num_src:
        raise ValueError(
            f"Source indices out of bounds for {edge_type!r}: "
            f"[{src_min}, {src_max}] not in [0, {num_src})"
        )
    if dst_min < 0 or dst_max >= num_dst:
        raise ValueError(
            f"Destination indices out of bounds for {edge_type!r}: "
            f"[{dst_min}, {dst_max}] not in [0, {num_dst})"
        )
    return idx


class RGCNLayer(nn.Module):
    """Single heterogeneous R-GCN message-passing layer (pre-activation)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dst_types: Iterable[str],
        edge_types: Iterable[EdgeType],
        mode: str = "independent",
        num_bases: int = 1,
    ) -> None:
        super().__init__()
        self.in_dim = _validate_positive_int(in_dim, "in_dim")
        self.out_dim = _validate_positive_int(out_dim, "out_dim")
        self.mode = _validate_mode(mode)
        self.num_bases = _validate_positive_int(num_bases, "num_bases")

        if isinstance(dst_types, (str, bytes)) or not isinstance(dst_types, Iterable):
            raise TypeError("dst_types must be an iterable of node type names")
        dst_seen: set[str] = set()
        dst_list: list[str] = []
        for dst in dst_types:
            name = _validate_name(dst, "dst_type")
            if name in dst_seen:
                raise ValueError(f"Duplicate destination node type: {name!r}")
            dst_seen.add(name)
            dst_list.append(name)
        if not dst_list:
            raise ValueError("dst_types must not be empty")
        self.dst_types: tuple[str, ...] = tuple(sorted(dst_list))

        self.edge_types: tuple[EdgeType, ...] = _validate_edge_types(edge_types)
        for et in self.edge_types:
            if et[2] not in dst_seen:
                raise ValueError(f"Edge type {et!r} destination {et[2]!r} not in dst_types")

        self.required_input_types: tuple[str, ...] = tuple(
            sorted(dst_seen | {src for src, _, _ in self.edge_types})
        )

        self.root_linears = nn.ModuleDict(
            {dst: nn.Linear(self.in_dim, self.out_dim, bias=False) for dst in self.dst_types}
        )
        self.biases = nn.ParameterDict(
            {dst: nn.Parameter(torch.zeros(self.out_dim)) for dst in self.dst_types}
        )

        self.rel_linears: nn.ModuleList | None = None
        self.shared_linear: nn.Linear | None = None
        self.bases: nn.Parameter | None = None
        self.basis_coeffs: nn.Parameter | None = None

        num_rels = len(self.edge_types)
        if num_rels > 0:
            if self.mode == "independent":
                self.rel_linears = nn.ModuleList(
                    [nn.Linear(self.in_dim, self.out_dim, bias=False) for _ in self.edge_types]
                )
            elif self.mode == "tied":
                self.shared_linear = nn.Linear(self.in_dim, self.out_dim, bias=False)
            else:
                self.bases = nn.Parameter(torch.empty(self.num_bases, self.out_dim, self.in_dim))
                self.basis_coeffs = nn.Parameter(torch.empty(num_rels, self.num_bases))
                for b in range(self.num_bases):
                    nn.init.kaiming_uniform_(self.bases[b], a=math.sqrt(5))
                bound = 1.0 / math.sqrt(self.num_bases)
                nn.init.uniform_(self.basis_coeffs, -bound, bound)

    def get_relation_weights(self) -> dict[EdgeType, Tensor]:
        """Return effective (out_dim, in_dim) weight matrix per relation."""
        if not self.edge_types:
            return {}
        if self.mode == "independent":
            if self.rel_linears is None:
                raise RuntimeError("Missing rel_linears in independent mode")
            return {
                et: lin.weight for et, lin in zip(self.edge_types, self.rel_linears, strict=True)
            }
        if self.mode == "tied":
            if self.shared_linear is None:
                raise RuntimeError("Missing shared_linear in tied mode")
            return {et: self.shared_linear.weight for et in self.edge_types}
        if self.bases is None or self.basis_coeffs is None:
            raise RuntimeError("Missing basis parameters in basis mode")
        reconstructed = torch.einsum("rb,boi->roi", self.basis_coeffs, self.bases)
        return {et: reconstructed[idx] for idx, et in enumerate(self.edge_types)}

    def forward(
        self,
        x_dict: Mapping[str, Tensor],
        edge_index_dict: Mapping[EdgeType, Tensor],
    ) -> dict[str, Tensor]:
        if not isinstance(x_dict, Mapping):
            raise TypeError("x_dict must be a mapping")
        if not isinstance(edge_index_dict, Mapping):
            raise TypeError("edge_index_dict must be a mapping")

        for nt in self.required_input_types:
            if nt not in x_dict:
                raise ValueError(f"Missing required input node type: {nt!r}")
            feat = x_dict[nt]
            if not isinstance(feat, Tensor):
                raise TypeError(f"Features for node type {nt!r} must be a Tensor")
            if feat.ndim != 2 or feat.shape[1] != self.in_dim:
                raise ValueError(
                    f"Features for {nt!r} must have shape (N, {self.in_dim}), "
                    f"got {tuple(feat.shape)}"
                )

        rel_weights = self.get_relation_weights()
        out_dict: dict[str, Tensor] = {
            dst: self.root_linears[dst](x_dict[dst]) + self.biases[dst] for dst in self.dst_types
        }

        for edge_type in self.edge_types:
            src_type, _, dst_type = edge_type
            x_src = x_dict[src_type]
            x_dst = x_dict[dst_type]
            num_src = x_src.shape[0]
            num_dst = x_dst.shape[0]

            raw_edge_index = edge_index_dict.get(edge_type)
            if raw_edge_index is None:
                mean_src = x_dst.new_zeros((num_dst, self.in_dim))
            else:
                edge_index = _validate_edge_index(raw_edge_index, edge_type, num_src, num_dst)
                if edge_index.shape[1] == 0:
                    mean_src = x_dst.new_zeros((num_dst, self.in_dim))
                else:
                    src_idx = edge_index[0]
                    dst_idx = edge_index[1]
                    agg = x_dst.new_zeros((num_dst, self.in_dim))
                    deg = x_dst.new_zeros((num_dst, 1))
                    src_msgs = x_src.index_select(0, src_idx)
                    agg = agg.index_add(0, dst_idx, src_msgs)
                    ones = x_dst.new_ones((dst_idx.shape[0], 1))
                    deg = deg.index_add(0, dst_idx, ones)
                    mean_src = agg / deg.clamp(min=1.0)

            out_dict[dst_type] = out_dict[dst_type] + F.linear(mean_src, rel_weights[edge_type])

        return out_dict


class RGCN(nn.Module):
    """Two-layer heterogeneous R-GCN with backward pruning for binary logits."""

    def __init__(
        self,
        in_channels_by_type: dict[str, int],
        edge_types: Iterable[EdgeType],
        target_node_type: str,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        mode: str = "independent",
        num_bases: int = 1,
    ) -> None:
        super().__init__()
        if not isinstance(in_channels_by_type, Mapping) or not in_channels_by_type:
            raise ValueError("in_channels_by_type must be a non-empty mapping")
        validated_channels: dict[str, int] = {}
        for nt, dim in in_channels_by_type.items():
            name = _validate_name(nt, "node_type")
            validated_channels[name] = _validate_positive_int(dim, f"in_channels[{name!r}]")
        self.in_channels_by_type: dict[str, int] = {
            nt: validated_channels[nt] for nt in sorted(validated_channels)
        }

        self.target_node_type = _validate_name(target_node_type, "target_node_type")
        if self.target_node_type not in self.in_channels_by_type:
            raise ValueError(
                f"target_node_type {self.target_node_type!r} not in in_channels_by_type"
            )

        self.hidden_dim = _validate_positive_int(hidden_dim, "hidden_dim")
        self.dropout_rate = _validate_dropout(dropout)
        self.mode = _validate_mode(mode)
        self.num_bases = _validate_positive_int(num_bases, "num_bases")

        self.edge_types: tuple[EdgeType, ...] = _validate_edge_types(edge_types)
        for src, _, dst in self.edge_types:
            if src not in self.in_channels_by_type:
                raise ValueError(f"Unknown source node type {src!r} in edge_types")
            if dst not in self.in_channels_by_type:
                raise ValueError(f"Unknown destination node type {dst!r} in edge_types")

        # Backward reachability pruning for exactly two layers.
        self.layer2_dst_types: tuple[str, ...] = (self.target_node_type,)
        self.layer2_edge_types: tuple[EdgeType, ...] = tuple(
            et for et in self.edge_types if et[2] == self.target_node_type
        )
        layer1_dst_set = {self.target_node_type} | {src for src, _, _ in self.layer2_edge_types}
        self.layer1_dst_types: tuple[str, ...] = tuple(sorted(layer1_dst_set))
        self.layer1_edge_types: tuple[EdgeType, ...] = tuple(
            et for et in self.edge_types if et[2] in layer1_dst_set
        )
        self.reachable_input_types: tuple[str, ...] = tuple(
            sorted(layer1_dst_set | {src for src, _, _ in self.layer1_edge_types})
        )

        self.input_projections = nn.ModuleDict(
            {
                nt: nn.Linear(self.in_channels_by_type[nt], self.hidden_dim, bias=True)
                for nt in self.reachable_input_types
            }
        )
        self.layers = nn.ModuleList(
            [
                RGCNLayer(
                    in_dim=self.hidden_dim,
                    out_dim=self.hidden_dim,
                    dst_types=self.layer1_dst_types,
                    edge_types=self.layer1_edge_types,
                    mode=self.mode,
                    num_bases=self.num_bases,
                ),
                RGCNLayer(
                    in_dim=self.hidden_dim,
                    out_dim=self.hidden_dim,
                    dst_types=self.layer2_dst_types,
                    edge_types=self.layer2_edge_types,
                    mode=self.mode,
                    num_bases=self.num_bases,
                ),
            ]
        )
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.classifier = nn.Linear(self.hidden_dim, 1, bias=True)

    def forward(
        self,
        x_dict: Mapping[str, Tensor],
        edge_index_dict: Mapping[EdgeType, Tensor],
    ) -> Tensor:
        if not isinstance(x_dict, Mapping):
            raise TypeError("x_dict must be a mapping")
        if not isinstance(edge_index_dict, Mapping):
            raise TypeError("edge_index_dict must be a mapping")

        target_feat = x_dict.get(self.target_node_type)
        if not isinstance(target_feat, Tensor):
            raise TypeError(f"Missing reachable input node type: {self.target_node_type!r}")
        h_dict: dict[str, Tensor] = {}
        for nt in self.reachable_input_types:
            expected_dim = self.in_channels_by_type[nt]
            if nt not in x_dict:
                feat = target_feat.new_zeros((0, expected_dim))
            else:
                feat = x_dict[nt]
                if not isinstance(feat, Tensor):
                    raise ValueError(f"Features for node type {nt!r} must be a Tensor")
                if feat.ndim != 2 or feat.shape[1] != expected_dim:
                    raise ValueError(
                        f"Features for {nt!r} must have shape (N, {expected_dim}), "
                        f"got {tuple(feat.shape)}"
                    )
            h_dict[nt] = self.input_projections[nt](feat)

        for layer in self.layers:
            h_dict = layer(h_dict, edge_index_dict)
            h_dict = {nt: self.dropout(F.relu(feat)) for nt, feat in h_dict.items()}

        return self.classifier(h_dict[self.target_node_type]).squeeze(-1)


@dataclass(frozen=True)
class StudyConfig:
    """Strictly validated study configuration."""

    code: str
    mode: str
    seed: int
    hidden_dim: int
    num_bases: int
    train_end: int
    val_end: int
    fanouts: tuple[int, int]
    dropout: float

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or self.code not in VALID_STUDY_CODES:
            raise ValueError(f"code must be one of {sorted(VALID_STUDY_CODES)}, got {self.code!r}")
        _validate_mode(self.mode)
        if self.mode != "independent" and self.code not in NON_INDEPENDENT_CODES:
            raise ValueError(
                f"mode {self.mode!r} is only allowed for codes "
                f"{sorted(NON_INDEPENDENT_CODES)}, got {self.code!r}"
            )
        if not _is_strict_int(self.seed) or self.seed not in VALID_SEEDS:
            raise ValueError(f"seed must be one of {sorted(VALID_SEEDS)}, got {self.seed!r}")
        if not _is_strict_int(self.hidden_dim) or self.hidden_dim != 64:
            raise ValueError(f"hidden_dim must be 64, got {self.hidden_dim!r}")
        if not _is_strict_int(self.num_bases) or self.num_bases != 1:
            raise ValueError(f"num_bases must be 1, got {self.num_bases!r}")
        if not _is_strict_int(self.train_end) or self.train_end != 29:
            raise ValueError(f"train_end must be 29, got {self.train_end!r}")
        if not _is_strict_int(self.val_end) or self.val_end != 34:
            raise ValueError(f"val_end must be 34, got {self.val_end!r}")

        if not isinstance(self.fanouts, (list, tuple)) or len(self.fanouts) != 2:
            raise ValueError(f"fanouts must be [15, 10], got {self.fanouts!r}")
        if not all(_is_strict_int(v) for v in self.fanouts):
            raise ValueError(f"fanouts entries must be strict ints, got {self.fanouts!r}")
        fanouts_tuple = (self.fanouts[0], self.fanouts[1])
        if fanouts_tuple != EXPECTED_FANOUTS:
            raise ValueError(f"fanouts must be [15, 10], got {self.fanouts!r}")
        object.__setattr__(self, "fanouts", fanouts_tuple)

        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or float(self.dropout) != 0.3
        ):
            raise ValueError(f"dropout must be 0.3, got {self.dropout!r}")
        object.__setattr__(self, "dropout", float(self.dropout))

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> StudyConfig:
        """Construct and validate a StudyConfig from an exact-key mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(f"StudyConfig data must be a mapping, got {type(data).__name__}")
        keys = set(data.keys())
        unknown = sorted(repr(k) for k in keys - STUDY_CONFIG_KEYS)
        missing = sorted(STUDY_CONFIG_KEYS - keys)
        if unknown or missing:
            parts: list[str] = []
            if missing:
                parts.append(f"missing keys: {missing!r}")
            if unknown:
                parts.append(f"unknown keys: {unknown!r}")
            raise ValueError("Invalid StudyConfig keys: " + "; ".join(parts))

        return cls(
            code=data["code"],  # type: ignore[arg-type]
            mode=data["mode"],  # type: ignore[arg-type]
            seed=data["seed"],  # type: ignore[arg-type]
            hidden_dim=data["hidden_dim"],  # type: ignore[arg-type]
            num_bases=data["num_bases"],  # type: ignore[arg-type]
            train_end=data["train_end"],  # type: ignore[arg-type]
            val_end=data["val_end"],  # type: ignore[arg-type]
            fanouts=data["fanouts"],  # type: ignore[arg-type]
            dropout=data["dropout"],  # type: ignore[arg-type]
        )


__all__ = [
    "RGCN",
    "VALID_MODES",
    "VALID_SEEDS",
    "VALID_STUDY_CODES",
    "EdgeType",
    "RGCNLayer",
    "StudyConfig",
]
