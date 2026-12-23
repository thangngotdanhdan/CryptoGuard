"""End-to-end checks using the existing synthetic Elliptic++ fixture only."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hgt_temporal as t
import m444_analysis as analysis
import m444_fit as fit
import m444_model as m
import m444_replay as replay
import m444_walks as w
import run_heterogeneous_graphsage as h
from test_heterogeneous_graphsage import _make_synthetic_elliptic_pp as synthetic


@pytest.fixture(scope="module")
def pair():
    ctx = h.prepare_hetero_context(dataset_override=synthetic())
    alt = h.prepare_hetero_context(
        dataset_override=synthetic(
            extra_future_tx=True,
            extra_future_addr=True,
            extra_future_edges_on_past_nodes=True,
            mutate_val_test_tx_features=True,
        )
    )
    return ctx, w.build(ctx), alt, w.build(alt)


def test_future_mutations_cannot_change_train_context(pair):
    ctx, bank, alt, new = pair
    assert not np.array_equal(ctx.tx_steps, alt.tx_steps)
    for nt, steps in [("transaction", ctx.tx_steps), ("address", ctx.addr_first_step)]:
        for c in (2, 5, 15, 29):
            g = np.flatnonzero((steps >= 1) & (steps <= c))
            for mode in ["C1", "C2"]:
                np.testing.assert_array_equal(
                    bank.extra(nt, c, g, mode, 42), new.extra(nt, c, g, mode, 42)
                )
            with pytest.raises(ValueError):
                bank.raw(nt, c, np.flatnonzero(steps > c)[:1])
        with pytest.raises(ValueError):
            bank.raw(nt, 35, [0])


@pytest.mark.parametrize("code", m.codes())
def test_synthetic_epoch_checkpoint_and_independent_traversal(pair, tmp_path, monkeypatch, code):
    import random

    ctx, bank, alt, new = pair
    old = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.get_num_threads(),
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(fit, "MAX_EPOCHS", 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    try:
        torch.set_num_threads(1)
        model, spec = m.make(code, "cpu")
        c, ids = next(t.train_batches(ctx, spec, 42, 1))
        a = t.sample(ctx, spec, c, ids, 42, 1)
        b = t.sample(alt, spec, c, ids, 42, 1)
        for rel, edge in a.edge_index_dict.items():
            np.testing.assert_array_equal(edge, b.edge_index_dict[rel])
        state = torch.get_rng_state()
        x, _ = m.loss_for(model, ctx, bank, a, ids, code, 42, "cpu")
        torch.set_rng_state(state)
        y, _ = m.loss_for(model, alt, new, b, ids, code, 42, "cpu")
        assert torch.equal(x, y)
        info = fit.fit(ctx, bank, code, 42, tmp_path, torch.device("cpu"))
        assert info["total_updates"] > 0
        assert replay.verify(ctx, bank, code, 42, tmp_path, torch.device("cpu"))["passed"]
        with np.load(tmp_path / "vectors.npz") as v:
            groups = analysis.groups(ctx, bank, spec.task, v["ids"], v["probs"])
            assert groups and all(not row["public_release_allowed"] for row in groups)
    finally:
        random.setstate(old[0])
        np.random.set_state(old[1])
        torch.set_rng_state(old[2])
        torch.set_num_threads(old[3])
        torch.use_deterministic_algorithms(old[4])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = old[5:7]
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old[7:]
