"""M4.4.4 heterogeneous DSE proposal generator (proposal only, zero launch)."""

from typing import Any

DEST = "cryptoguard/experiments/elliptic_pp/gnn/heterogeneous_dse_v1"
BBS, TASKS, SEEDS = ("GS", "HGT"), ("T1", "A1"), (42, 123, 2024)
CONDS = ("C0_BASE", "C1_DSE", "C2_NOISE")
CELLS = tuple(f"{b}_{t}_{c}" for b in BBS for t in TASKS for c in CONDS)
WITHIN = (
    ("C1-C0", "C1_DSE", "C0_BASE", "positive_complementarity"),
    ("C1-C2", "C1_DSE", "C2_NOISE", "positive_complementarity"),
    ("C2-C0", "C2_NOISE", "C0_BASE", "descriptive_capacity_control"),
)


def propose(
    pins: dict[str, str],
    preflight_metadata: dict[str, Any],
    bank_sha256: str,
    resources: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Return M4.4.4 proposal JSON dict without launching or authorizing."""
    runs = [
        {
            "run_id": f"{c}_s{s}",
            "code": c,
            "seed": s,
            "stage": "A" if s == 42 else "B",
            "dest": f"{DEST}/{c}/seed_{s}",
        }
        for s in SEEDS
        for c in CELLS
    ]
    configs = {
        b: {
            "backbone": b,
            "hidden_dim": 64,
            "num_layers": 2,
            "dropout": 0.3,
            "optimizer": "Adam",
            "lr": 0.001,
            "weight_decay": 0.0005,
            "loss": "unweighted_bce",
            "batch_size": 1024,
            "sampler": "waterfill",
            "fanouts": [15, 10],
            "checkpoint": "earliest_best_AP",
            "max_epochs": 200,
            "patience": 20,
            "max_step": 34,
            "train_steps": [1, 29],
            **({"num_heads": 4} if b == "HGT" else {}),
        }
        for b in BBS
    }
    within = [
        {
            "id": f"{b}_{t}_{n}",
            "backbone": b,
            "task": t,
            "contrast": n,
            "lhs": f"{b}_{t}_{a}",
            "rhs": f"{b}_{t}_{d}",
            "metric": "AP",
            "paired_seeds": list(SEEDS),
            "role": r,
        }
        for b in BBS
        for t in TASKS
        for n, a, d, r in WITHIN
    ]
    interactions = [
        {
            "id": f"DELTA_C1-C0_HGT_MINUS_GS_{t}",
            "task": t,
            "metric": "AP",
            "contrast": "delta(C1-C0)_HGT_minus_GS",
            "paired_seeds": list(SEEDS),
            "hgt_delta": [f"HGT_{t}_C1_DSE", f"HGT_{t}_C0_BASE"],
            "gs_delta": [f"GS_{t}_C1_DSE", f"GS_{t}_C0_BASE"],
            "role": "descriptive_interaction",
        }
        for t in TASKS
    ]
    cell_s = {
        c: round(float(resources[c]["epoch_s"]) * 200, 3)
        for c in CELLS
        if c in resources and resources[c].get("epoch_s") is not None
    }
    sa_s = round(sum(cell_s.values()), 3)
    return {
        "version": "m444-v1",
        "training_authorized": False,
        "pins": pins,
        "preflight_metadata": preflight_metadata,
        "bank_sha256": bank_sha256,
        "runs": runs,
        "design": {
            "milestone": "M4.4.4",
            "cells": list(CELLS),
            "all_fresh": True,
            "total_runs": 36,
            "proposal_only": True,
            "zero_launch": True,
            "auth_status": "pending",
            "production_results": None,
            "frozen_baselines": {"GS": "contextual_only", "HGT": "contextual_only"},
            "m442_status": "scientifically_blocked",
        },
        "stages": {
            "A": {
                "role": "pilot",
                "seeds": [42],
                "run_count": 12,
                "status": "blocked",
                "authorized": False,
            },
            "B": {
                "role": "confirmation",
                "seeds": [123, 2024],
                "run_count": 24,
                "status": "blocked",
                "authorized": False,
            },
        },
        "configs": configs,
        "walk_bank": {
            "builder": "m444_walks.build(ctx)",
            "no_participation_after_step": 34,
            "ctx": {
                "store": "HeteroTemporalGraphStore",
                "arrays": ["tx_steps", "addr_first_step"],
                "x_tx_scaled": [18, "float32"],
                "x_addr_scaled": [19, "float32"],
                "names": ["tx_feature_names", "addr_feature_names"],
            },
            "raw": "bank.raw(kind,c,ids) float64 Nx6 in123 out123",
            "extra": "bank.extra(kind,c,ids,condition,seed) float32 Nx6",
            "conditions": ["C1", "C2"],
            "kinds": ["transaction", "address"],
            "scalers": "sklearn StandardScaler log1p first-app train 1..29",
            "attrs": ["scalers", "nbytes", "digest"],
        },
        "conditions": {
            "C0_BASE": {"tx": "T4(18)", "addr": "first_app_A2(19)"},
            "C1_DSE": {
                "extra_dim": 6,
                "alternating_dse": False,
                "beyond_bipartite": True,
                "walks": "binary_loopless_directed_in123_out123_log1p",
                "tx_aux": "same_step_tx_spends_at_own_step",
                "addr_aux": "cumulative_timestamped_addr_proj_per_cutoff",
                "scaler": "type_specific_incl_unknown_1..29_fixed",
            },
            "C2_NOISE": {
                "extra_dim": 6,
                "dist": "standard_normal",
                "dtype": "float32",
                "rng": "numpy_PCG64",
                "seed_seq": "SeedSequence([444,seed,typeIndex])",
                "row_scope": "fixed_global_row_per_typed_node",
            },
        },
        "contrasts": {"within_cell": within, "interaction": interactions},
        "analysis": {
            "complementarity": "C1>C0 and C1>C2",
            "selection": False,
            "capacity_control": "C2-C0 descriptive",
            "quartiles": "train_only",
            "interaction": "delta(C1-C0) HGT minus GS by task descriptive",
            "publish_subgroup_rows": False,
            "real_time_claims": False,
        },
        "verification": {
            "cuda_reloads": {"count": 3, "match": "exact_bitwise"},
            "frozen_decisions": {
                "match": "exact_bitwise",
                "fixed_ge": 0.5,
                "pooled_f1_ge_highest_within": 1e-12,
            },
            "independent_traversal": {
                "probability_le": 1e-5,
                "metrics_le": 1e-10,
                "threshold_le": 1e-10,
            },
            "cpu_fp64": {"separate": True, "sign_reversal": "inconclusive"},
        },
        "operations": {
            "failures_stop": True,
            "partial_stages": "preserved",
            "immutable_hash_receipts": True,
            "quota": {"spec": "5/1%", "pct": [5, 1], "buffer_s": 120},
            "gpu": {"exclusive": True, "memory_mib": 6144},
        },
        "resources": resources,
        "resource_estimates": {
            "max_epochs": 200,
            "buffer_s": 120,
            "per_cell_max_s": cell_s,
            "stage_a_max_s": sa_s,
            "stage_b_max_s": round(sa_s * 2, 3),
            "total_max_s": round(sa_s * 3, 3),
        },
    }
