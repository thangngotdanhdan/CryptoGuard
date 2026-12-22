from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn

Triple = tuple[str, str, str]


def _rel_key(triple: Triple) -> str:
    return f"{triple[0]}__{triple[1]}__{triple[2]}"


def _canonicalize_edges(edge_index: Tensor, n_dst: int) -> Tensor:
    if edge_index.numel() == 0:
        return edge_index
    src = edge_index[0].to(torch.int64)
    dst = edge_index[1].to(torch.int64)
    key = src * int(n_dst) + dst
    perm = torch.argsort(key, stable=True)
    return edge_index[:, perm]


def normalize(
    scores: Tensor,
    dst: Tensor,
    n: int,
    uniform: bool = False,
) -> Tensor:
    """Normalize edge scores per destination node across all incoming edges.

    Supports unsorted `dst` and repeated edges; returns weights in the same order
    as `scores` and `dst`. Deterministic under `torch.use_deterministic_algorithms(True)`.
    """
    e = dst.numel()
    if e == 0:
        return scores.new_empty(scores.shape)

    dst_i64 = dst.to(torch.int64)
    perm = torch.argsort(dst_i64, stable=True)
    sorted_dst = dst_i64[perm]
    _, counts = torch.unique_consecutive(sorted_dst, return_counts=True)

    if uniform:
        inv_deg = 1.0 / counts.to(scores.dtype)
        sorted_weights = torch.repeat_interleave(inv_deg, counts, dim=0)
        while sorted_weights.ndim < scores.ndim:
            sorted_weights = sorted_weights.unsqueeze(-1)
        sorted_weights = sorted_weights.expand_as(scores)
    else:
        sorted_scores = scores[perm]
        seg_max = torch.segment_reduce(sorted_scores, reduce="max", lengths=counts)
        max_expanded = torch.repeat_interleave(seg_max, counts, dim=0)
        exp_scores = torch.exp(sorted_scores - max_expanded)
        seg_sum = torch.segment_reduce(exp_scores, reduce="sum", lengths=counts)
        sum_expanded = torch.repeat_interleave(seg_sum, counts, dim=0)
        sorted_weights = exp_scores / sum_expanded

    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(e, device=perm.device, dtype=perm.dtype)
    return sorted_weights[inv_perm]


class HGTLayer(nn.Module):
    """Single Heterogeneous Graph Transformer layer."""

    def __init__(
        self,
        relations: list[Triple],
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.3,
        uniform: bool = False,
    ) -> None:
        super().__init__()
        self.relations = sorted(relations)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.uniform = uniform

        src_types = sorted({s for s, _, _ in self.relations})
        dst_types = sorted({d for _, _, d in self.relations})
        self.dst_types = dst_types

        self.v_proj = nn.ModuleDict({t: nn.Linear(hidden_dim, hidden_dim) for t in src_types})
        if not uniform:
            self.k_proj = nn.ModuleDict({t: nn.Linear(hidden_dim, hidden_dim) for t in src_types})
            self.q_proj = nn.ModuleDict({t: nn.Linear(hidden_dim, hidden_dim) for t in dst_types})

        self.r_msg = nn.ParameterDict()
        if not uniform:
            self.r_att = nn.ParameterDict()
            self.prior = nn.ParameterDict()

        for triple in self.relations:
            key = _rel_key(triple)
            msg_w = torch.empty(num_heads, self.head_dim, self.head_dim)
            for h in range(num_heads):
                nn.init.xavier_uniform_(msg_w[h])
            self.r_msg[key] = nn.Parameter(msg_w)

            if not uniform:
                att_w = torch.empty(num_heads, self.head_dim, self.head_dim)
                for h in range(num_heads):
                    nn.init.xavier_uniform_(att_w[h])
                self.r_att[key] = nn.Parameter(att_w)
                self.prior[key] = nn.Parameter(torch.ones(num_heads))

        self.out_proj = nn.ModuleDict({t: nn.Linear(hidden_dim, hidden_dim) for t in dst_types})
        self.gates = nn.ParameterDict({t: nn.Parameter(torch.zeros(1)) for t in dst_types})
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: dict[str, Tensor],
        edges: dict[Triple, Tensor],
    ) -> dict[str, Tensor]:
        out: dict[str, Tensor] = dict(h)
        scale = float(self.head_dim) ** 0.5

        for dst_type in self.dst_types:
            dst_x = h[dst_type]
            n_dst = dst_x.shape[0]
            if n_dst == 0:
                continue

            dst_rels = [r for r in self.relations if r[2] == dst_type]
            all_dst_idx: list[Tensor] = []
            all_msgs: list[Tensor] = []
            all_scores: list[Tensor] = []

            if not self.uniform:
                q_all = self.q_proj[dst_type](dst_x).view(n_dst, self.num_heads, self.head_dim)

            for triple in dst_rels:
                if triple not in edges:
                    continue
                edge_index = edges[triple]
                if edge_index.numel() == 0:
                    continue

                edge_index = _canonicalize_edges(edge_index, n_dst)
                src_idx = edge_index[0]
                dst_idx = edge_index[1]
                src_type = triple[0]
                key = _rel_key(triple)

                src_x = h[src_type]
                v = self.v_proj[src_type](src_x)[src_idx].view(-1, self.num_heads, self.head_dim)
                r_msg = self.r_msg[key]
                # [H, E, D] @ [H, D, D] -> [H, E, D] -> [E, H, D]
                msg = torch.matmul(v.transpose(0, 1), r_msg).transpose(0, 1)

                all_dst_idx.append(dst_idx)
                all_msgs.append(msg)

                if not self.uniform:
                    k = self.k_proj[src_type](src_x)[src_idx].view(
                        -1, self.num_heads, self.head_dim
                    )
                    q = q_all[dst_idx]
                    r_att = self.r_att[key]
                    k_att = torch.matmul(k.transpose(0, 1), r_att).transpose(0, 1)
                    dot = (q * k_att).sum(dim=-1)
                    score = dot * self.prior[key].unsqueeze(0) / scale
                    all_scores.append(score)

            if not all_dst_idx:
                continue

            cat_dst = torch.cat(all_dst_idx, dim=0)
            cat_msg = torch.cat(all_msgs, dim=0)

            if self.uniform:
                dummy_scores = cat_msg.new_empty((cat_dst.numel(), self.num_heads))
                weights = normalize(dummy_scores, cat_dst, n_dst, uniform=True)
            else:
                cat_scores = torch.cat(all_scores, dim=0)
                weights = normalize(cat_scores, cat_dst, n_dst, uniform=False)

            weighted_msg = cat_msg * weights.unsqueeze(-1)

            perm = torch.argsort(cat_dst.to(torch.int64), stable=True)
            sorted_dst = cat_dst.to(torch.int64)[perm]
            unique_dst, counts = torch.unique_consecutive(sorted_dst, return_counts=True)
            agg = torch.segment_reduce(weighted_msg[perm], reduce="sum", lengths=counts)
            agg = agg.reshape(unique_dst.numel(), self.hidden_dim)

            upd = self.out_proj[dst_type](agg)
            upd = self.act(upd)
            upd = self.drop(upd)
            alpha = torch.sigmoid(self.gates[dst_type])
            blended = alpha * upd + (1.0 - alpha) * dst_x[unique_dst]

            new_dst = dst_x.clone()
            new_dst[unique_dst] = blended
            out[dst_type] = new_dst

        return out


class HGT(nn.Module):
    """Two-layer Heterogeneous Graph Transformer for binary node classification."""

    def __init__(
        self,
        in_channels: dict[str, int],
        relations: Iterable[Triple],
        target: str,
        uniform: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = dict(in_channels)
        self.relations = sorted(set(relations))
        self.target = target
        self.uniform = uniform

        hidden_dim = 64
        num_heads = 4
        dropout = 0.3

        self.input_proj = nn.ModuleDict(
            {t: nn.Linear(dim, hidden_dim) for t, dim in self.in_channels.items()}
        )

        self.layer0 = HGTLayer(
            relations=self.relations,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            uniform=uniform,
        )

        target_rels = [r for r in self.relations if r[2] == target]
        self.layer1 = HGTLayer(
            relations=target_rels,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            uniform=uniform,
        )

        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: dict[str, Tensor],
        edges: dict[Triple, Tensor],
    ) -> Tensor:
        h = {t: self.input_proj[t](feat) for t, feat in x.items()}
        h = self.layer0(h, edges)
        h = self.layer1(h, edges)
        return self.classifier(h[self.target]).squeeze(-1)
