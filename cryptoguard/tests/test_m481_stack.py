"""Synthetic positive and negative tests for m481_stack (no model fitting)."""

from __future__ import annotations

import unittest

import m481_stack as ms
import numpy as np
import torch
from torch import nn


def _make_synthetic_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build small unsorted synthetic dataset spanning steps 0..35 with known and unknown labels."""
    steps = np.array(
        [19, 1, 14, 15, 15, 20, 24, 25, 29, 30, 34, 0, 35, 17, 22],
        dtype=np.int64,
    )
    y = np.array(
        [1, 0, 1, 0, -1, 1, 0, 1, 0, 1, 0, 1, 1, 1, -1],
        dtype=np.int64,
    )
    x = np.array(
        [
            [50.0, 2.0, 7.0],
            [1.0, 10.0, 7.0],
            [3.0, np.nan, 7.0],
            [np.nan, 20.0, 7.0],
            [15.0, 25.0, 7.0],
            [30.0, 30.0, 7.0],
            [40.0, 35.0, 7.0],
            [60.0, 40.0, 7.0],
            [70.0, 45.0, 7.0],
            [80.0, 50.0, 7.0],
            [90.0, 55.0, 7.0],
            [np.inf, -999.0, 7.0],
            [np.nan, np.inf, 7.0],
            [10.0, 12.0, 7.0],
            [22.0, 24.0, 7.0],
        ],
        dtype=np.float64,
    )
    return x, steps, y


class TestConstantsAndModels(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(
            ms.FOLDS,
            ((14, 15, 19), (19, 20, 24), (24, 25, 29), (29, 30, 34)),
        )
        self.assertEqual(ms.TASKS, ("transaction", "address"))
        self.assertEqual(ms.SEEDS, (42, 123, 2024))
        self.assertEqual(ms.KINDS, ("sage", "mlp"))

    def test_mlp_architecture_and_deterministic_1d_logits(self) -> None:
        torch.manual_seed(42)
        model_a = ms.MLP(5)
        torch.manual_seed(42)
        model_b = ms.MLP(5)

        linears = [m for m in model_a.modules() if isinstance(m, nn.Linear)]
        relus = [m for m in model_a.modules() if isinstance(m, nn.ReLU)]
        dropouts = [m for m in model_a.modules() if isinstance(m, nn.Dropout)]

        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in linears],
            [(5, 64), (64, 64), (64, 64), (64, 1)],
        )
        self.assertEqual(len(relus), 3)
        self.assertEqual(len(dropouts), 2)
        self.assertTrue(all(abs(d.p - 0.3) < 1e-12 for d in dropouts))

        model_a.eval()
        model_b.eval()
        x_single = torch.zeros((1, 5), dtype=torch.float32)
        x_batch = torch.linspace(-1.0, 1.0, 20, dtype=torch.float32).reshape(4, 5)
        with torch.no_grad():
            out_single = model_a(x_single)
            out_a = model_a(x_batch)
            out_b = model_b(x_batch)

        self.assertEqual(out_single.shape, (1,))
        self.assertEqual(out_a.shape, (4,))
        self.assertTrue(torch.equal(out_a, out_b))

    def test_mlp_rejects_invalid_width_and_non_raw_inputs(self) -> None:
        for bad_width in (0, -3, True, 4.5):
            with self.assertRaises(ValueError):
                ms.MLP(bad_width)  # type: ignore[arg-type]

        model = ms.MLP(3)
        model.eval()
        with self.assertRaises(ValueError):
            model({"transaction": torch.zeros((2, 3))})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            model(torch.zeros((3,), dtype=torch.float32))
        with self.assertRaises(ValueError):
            model(torch.zeros((2, 4), dtype=torch.float32))
        with self.assertRaises(ValueError):
            model(torch.zeros((2, 3), dtype=torch.int64))
        with self.assertRaises(ValueError):
            model(torch.tensor([[1.0, float("nan"), 0.0]], dtype=torch.float32))
        with self.assertRaises(ValueError):
            model(torch.tensor([[1.0, float("inf"), 0.0]], dtype=torch.float32))

    def test_sage_logits_valid_and_negative_cases(self) -> None:
        scores = torch.tensor([[0.2], [float("nan")], [-0.5], [1.25]], dtype=torch.float32)

        def mock_net(
            x_dict: dict[str, torch.Tensor], edge_dict: dict[str, torch.Tensor]
        ) -> torch.Tensor:
            return scores

        pos_valid = np.array([0, 2, 3], dtype=np.int64)
        logits = ms.sage_logits(mock_net, {}, {}, pos_valid)
        self.assertEqual(logits.shape, (3,))
        self.assertTrue(torch.allclose(logits, torch.tensor([0.2, -0.5, 1.25])))

        with self.assertRaises(ValueError):
            ms.sage_logits(mock_net, {}, {}, torch.tensor([0, 1], dtype=torch.long))

        inf_scores = torch.tensor([0.1, float("-inf")], dtype=torch.float32)
        with self.assertRaises(ValueError):
            ms.sage_logits(lambda x, e: inf_scores, {}, {}, torch.tensor([0, 1], dtype=torch.long))

        with self.assertRaises(ValueError):
            ms.sage_logits("not_callable", {}, {}, pos_valid)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ms.sage_logits(lambda x, e: {"tx": scores}, {}, {}, pos_valid)  # type: ignore[arg-type,return-value]
        with self.assertRaises(ValueError):
            ms.sage_logits(lambda x, e: torch.zeros((4, 2)), {}, {}, pos_valid)
        with self.assertRaises(ValueError):
            ms.sage_logits(mock_net, {}, {}, None)
        with self.assertRaises(ValueError):
            ms.sage_logits(mock_net, {}, {}, torch.tensor([0.0, 2.0], dtype=torch.float32))


class TestPreprocessAndFutureFeatureLeakage(unittest.TestCase):
    def test_scaled_mlp_and_unscaled_tree_matrices(self) -> None:
        x, steps, _ = _make_synthetic_dataset()

        scaled, fp_scaled = ms.preprocess(x, steps, end=14, scale=True)
        tree, fp_tree = ms.preprocess(x, steps, end=14, scale=False)

        self.assertEqual(scaled.dtype, np.float32)
        self.assertEqual(tree.dtype, np.float32)
        self.assertEqual(scaled.shape, x.shape)
        self.assertEqual(tree.shape, x.shape)
        self.assertEqual(len(fp_scaled), 64)
        self.assertEqual(len(fp_tree), 64)
        self.assertNotEqual(fp_scaled, fp_tree)

        # Fit rows in 1..14 are row 1 ([1, 10, 7]) and row 2 ([3, nan, 7]).
        # Medians: [2.0, 10.0, 7.0]; population means: [2.0, 10.0, 7.0]; stds: [1.0, 0.0, 0.0].
        np.testing.assert_allclose(scaled[1], np.array([-1.0, 0.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(scaled[2], np.array([1.0, 0.0, 0.0], dtype=np.float32))
        # Row 3 (step 15) had nan in col 0 -> imputed with 2.0 -> scaled 0.0; col 1=20 -> 20-10=10.
        np.testing.assert_allclose(scaled[3], np.array([0.0, 10.0, 0.0], dtype=np.float32))
        # Tree matrix (scale=False) performs median imputation only.
        np.testing.assert_allclose(tree[1], np.array([1.0, 10.0, 7.0], dtype=np.float32))
        np.testing.assert_allclose(tree[2], np.array([3.0, 10.0, 7.0], dtype=np.float32))
        np.testing.assert_allclose(tree[3], np.array([2.0, 20.0, 7.0], dtype=np.float32))

        # Rows outside 1..34 (step 0 at row 11, step 35 at row 12) must be zeroed despite inf/nan.
        np.testing.assert_array_equal(scaled[11], np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(scaled[12], np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(tree[11], np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(tree[12], np.zeros(3, dtype=np.float32))

        # Preprocessed scaled matrix runs cleanly through MLP (no fitting).
        torch.manual_seed(42)
        mlp = ms.MLP(scaled.shape[1]).eval()
        with torch.no_grad():
            logits = mlp(torch.from_numpy(scaled))
        self.assertEqual(logits.shape, (x.shape[0],))
        self.assertTrue(bool(torch.isfinite(logits).all().item()))

    def test_no_future_feature_leakage_and_fingerprint_tracks_end(self) -> None:
        x, steps, _ = _make_synthetic_dataset()
        x_future_mutated = x.copy()
        future_mask = steps > 14
        x_future_mutated[future_mask, 0] = 1e5
        x_future_mutated[steps == 35, 1] = -np.inf

        for scale_flag in (True, False):
            out_a, fp_a = ms.preprocess(x, steps, end=14, scale=scale_flag)
            out_b, fp_b = ms.preprocess(x_future_mutated, steps, end=14, scale=scale_flag)
            self.assertEqual(fp_a, fp_b)
            fit_mask = (steps >= 1) & (steps <= 14)
            np.testing.assert_array_equal(out_a[fit_mask], out_b[fit_mask])

        # Constant data still changes fingerprint when end changes.
        const_x = np.ones((4, 2), dtype=np.float64)
        const_steps = np.array([1, 14, 15, 19], dtype=np.int64)
        _, fp_14 = ms.preprocess(const_x, const_steps, end=14, scale=True)
        _, fp_19 = ms.preprocess(const_x, const_steps, end=19, scale=True)
        self.assertNotEqual(fp_14, fp_19)

    def test_preprocess_rejects_wrong_cutoffs_inf_all_missing_and_malformed(self) -> None:
        x, steps, _ = _make_synthetic_dataset()

        for bad_end in (0, -5, 35, 49, True):
            with self.assertRaises(ValueError):
                ms.preprocess(x, steps, end=bad_end)  # type: ignore[arg-type]

        # Inf in active fit row or active future row (1..34) must be rejected.
        x_inf_fit = x.copy()
        x_inf_fit[1, 0] = np.inf
        with self.assertRaises(ValueError):
            ms.preprocess(x_inf_fit, steps, end=14)

        x_inf_future_active = x.copy()
        x_inf_future_active[10, 0] = -np.inf  # step 34 is active
        with self.assertRaises(ValueError):
            ms.preprocess(x_inf_future_active, steps, end=14)

        # All-missing fit column in 1..14 must be rejected even if future rows are finite.
        x_missing_col = x.copy()
        x_missing_col[(steps >= 1) & (steps <= 14), 1] = np.nan
        with self.assertRaises(ValueError):
            ms.preprocess(x_missing_col, steps, end=14)

        # No rows in fit range 1..end.
        with self.assertRaises(ValueError):
            ms.preprocess(x[steps >= 15], steps[steps >= 15], end=14)

        # Malformed inputs.
        with self.assertRaises(ValueError):
            ms.preprocess(x[:, 0], steps, end=14)
        with self.assertRaises(ValueError):
            ms.preprocess(x, steps[:-1], end=14)
        with self.assertRaises(ValueError):
            ms.preprocess(x, steps.astype(np.float64), end=14)
        with self.assertRaises(ValueError):
            ms.preprocess(x, steps, end=14, scale=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ms.preprocess(
                np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int64), end=14
            )


class TestRowsAndLabelLeakage(unittest.TestCase):
    def test_rows_chronological_then_ascending_excludes_unknowns(self) -> None:
        _, steps, y = _make_synthetic_dataset()
        # Fold 1 validation steps 15..19:
        # idx 0 -> step 19, y=1; idx 3 -> step 15, y=0; idx 4 -> step 15, y=-1 (excluded);
        # idx 13 -> step 17, y=1.
        idx_f1 = ms.rows(steps, y, 15, 19)
        self.assertEqual(idx_f1.dtype, np.int64)
        np.testing.assert_array_equal(idx_f1, np.array([3, 13, 0], dtype=np.int64))

        # Tie-breaking within the same step must be ascending by index.
        tie_steps = np.array([15, 15, 15, 16, 15], dtype=np.int64)
        tie_y = np.array([1, -1, 0, 1, 1], dtype=np.int64)
        np.testing.assert_array_equal(
            ms.rows(tie_steps, tie_y, 15, 16),
            np.array([0, 2, 4, 3], dtype=np.int64),
        )

    def test_fold_splits_prevent_label_leakage(self) -> None:
        _, steps, y = _make_synthetic_dataset()
        for train_end, val_start, val_end in ms.FOLDS:
            tr = ms.rows(steps, y, 1, train_end)
            va = ms.rows(steps, y, val_start, val_end)
            self.assertEqual(np.intersect1d(tr, va).size, 0)
            self.assertTrue(np.all((y[tr] == 0) | (y[tr] == 1)))
            self.assertTrue(np.all((y[va] == 0) | (y[va] == 1)))
            self.assertTrue(np.all((steps[tr] >= 1) & (steps[tr] <= train_end)))
            self.assertTrue(np.all((steps[va] >= val_start) & (steps[va] <= val_end)))

    def test_rows_rejects_wrong_cutoffs_and_invalid_labels(self) -> None:
        _, steps, y = _make_synthetic_dataset()

        for bad_start, bad_end in ((0, 14), (15, 35), (20, 15), (-1, 10)):
            with self.assertRaises(ValueError):
                ms.rows(steps, y, bad_start, bad_end)

        bad_y = y.copy()
        bad_y[0] = 2
        with self.assertRaises(ValueError):
            ms.rows(steps, bad_y, 1, 14)

        with self.assertRaises(ValueError):
            ms.rows(steps, y[:-1], 1, 14)
        with self.assertRaises(ValueError):
            ms.rows(steps, y.astype(np.float64), 1, 14)
        with self.assertRaises(ValueError):
            ms.rows(steps, y, True, 14)  # type: ignore[arg-type]


class TestValidateBlock(unittest.TestCase):
    def _valid_block_kwargs(self) -> dict[str, object]:
        _, steps, y = _make_synthetic_dataset()
        train_end, val_start, val_end = ms.FOLDS[0]
        trained_ids = ms.rows(steps, y, 1, train_end)
        expected_ids = ms.rows(steps, y, val_start, val_end)
        return {
            "task": "transaction",
            "seed": 42,
            "kind": "sage",
            "fold": 1,
            "ids": expected_ids.copy(),
            "steps": steps[expected_ids].copy(),
            "logits": np.array([0.1, -0.2, 0.3], dtype=np.float32),
            "expected_ids": expected_ids.copy(),
            "trained_ids": trained_ids.copy(),
            "checkpoint": "ckpt_tx_42_sage_f1",
            "expected_checkpoint": "ckpt_tx_42_sage_f1",
        }

    def test_valid_block_passes(self) -> None:
        kwargs = self._valid_block_kwargs()
        ms.validate_block(**kwargs)  # type: ignore[arg-type]

    def test_wrong_cutoffs_and_fold(self) -> None:
        for bad_fold in (0, 5, -1, True):
            kw = self._valid_block_kwargs()
            kw["fold"] = bad_fold
            with self.assertRaises(ValueError):
                ms.validate_block(**kw)  # type: ignore[arg-type]

        # Step 14 leaked from train period into fold 1 (15..19).
        kw_low = self._valid_block_kwargs()
        kw_low["steps"] = np.array([14, 17, 19], dtype=np.int64)
        with self.assertRaises(ValueError):
            ms.validate_block(**kw_low)  # type: ignore[arg-type]

        # Step 20 leaked from next fold into fold 1 (15..19).
        kw_high = self._valid_block_kwargs()
        kw_high["steps"] = np.array([15, 17, 20], dtype=np.int64)
        with self.assertRaises(ValueError):
            ms.validate_block(**kw_high)  # type: ignore[arg-type]

    def test_missing_duplicate_swapped_and_overlapping_ids(self) -> None:
        # Missing ID.
        kw_missing = self._valid_block_kwargs()
        kw_missing["ids"] = np.array([3, 13], dtype=np.int64)
        kw_missing["steps"] = np.array([15, 17], dtype=np.int64)
        kw_missing["logits"] = np.array([0.1, -0.2], dtype=np.float32)
        with self.assertRaises(ValueError):
            ms.validate_block(**kw_missing)  # type: ignore[arg-type]

        # Duplicate IDs (even if expected_ids also corrupted).
        kw_dup = self._valid_block_kwargs()
        dup_ids = np.array([3, 3, 13], dtype=np.int64)
        kw_dup["ids"] = dup_ids
        kw_dup["expected_ids"] = dup_ids.copy()
        with self.assertRaises(ValueError):
            ms.validate_block(**kw_dup)  # type: ignore[arg-type]

        # Swapped ID order.
        kw_swapped = self._valid_block_kwargs()
        kw_swapped["ids"] = np.array([13, 3, 0], dtype=np.int64)
        with self.assertRaises(ValueError):
            ms.validate_block(**kw_swapped)  # type: ignore[arg-type]

        # Label/supervision leakage: emitted ID appears in trained_ids.
        kw_overlap = self._valid_block_kwargs()
        kw_overlap["trained_ids"] = np.array([1, 2, 13], dtype=np.int64)
        with self.assertRaises(ValueError):
            ms.validate_block(**kw_overlap)  # type: ignore[arg-type]

    def test_invalid_cache_metadata_and_logits(self) -> None:
        for field, bad_val in (
            ("checkpoint", "ckpt_other"),
            ("checkpoint", ""),
            ("checkpoint", "   "),
            ("expected_checkpoint", ""),
            ("task", "node"),
            ("seed", 99),
            ("seed", True),
            ("kind", "gcn"),
            ("ids", np.array([3, 13, 0], dtype=np.int32)),
            ("logits", np.array([0.1, np.nan, 0.3], dtype=np.float32)),
            ("logits", np.array([0.1, np.inf, 0.3], dtype=np.float32)),
            ("logits", np.array([1, 2, 3], dtype=np.int64)),
            ("logits", np.array([[0.1], [-0.2], [0.3]], dtype=np.float32)),
        ):
            kw = self._valid_block_kwargs()
            kw[field] = bad_val
            with self.assertRaises(ValueError):
                ms.validate_block(**kw)  # type: ignore[arg-type]


class TestAssemble(unittest.TestCase):
    def _build_oof_fixture(
        self,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        x, steps, y = _make_synthetic_dataset()
        tree_raw_full, _ = ms.preprocess(x, steps, end=14, scale=False)
        oof_ids = ms.rows(steps, y, 15, 34)
        blocks: list[tuple[np.ndarray, np.ndarray]] = []
        for fold_idx, (train_end, val_start, val_end) in enumerate(ms.FOLDS, start=1):
            tr_ids = ms.rows(steps, y, 1, train_end)
            va_ids = ms.rows(steps, y, val_start, val_end)
            va_logits = np.linspace(-0.5, 0.5, va_ids.size, dtype=np.float32) + float(fold_idx)
            ckpt = f"ckpt_tx_42_mlp_f{fold_idx}"
            ms.validate_block(
                task="transaction",
                seed=42,
                kind="mlp",
                fold=fold_idx,
                ids=va_ids,
                steps=steps[va_ids],
                logits=va_logits,
                expected_ids=va_ids,
                trained_ids=tr_ids,
                checkpoint=ckpt,
                expected_checkpoint=ckpt,
            )
            blocks.append((va_ids, va_logits))
        return tree_raw_full[oof_ids], oof_ids, blocks

    def test_assemble_all_arms(self) -> None:
        raw, oof_ids, blocks = self._build_oof_fixture()
        expected_logits = np.concatenate([b_logits for _, b_logits in blocks]).astype(np.float32)

        mat_b, names_b = ms.assemble("B", raw, oof_ids, [])
        self.assertEqual(mat_b.dtype, np.float32)
        self.assertEqual(mat_b.shape, raw.shape)
        self.assertEqual(names_b, ["X00", "X01", "X02"])
        np.testing.assert_array_equal(mat_b, raw)

        mat_d, names_d = ms.assemble("D", raw, oof_ids, blocks)
        self.assertEqual(mat_d.dtype, np.float32)
        self.assertEqual(mat_d.shape, (oof_ids.size, 1))
        self.assertEqual(names_d, ["L"])
        np.testing.assert_array_equal(mat_d[:, 0], expected_logits)

        for arm in ("E", "G", "H"):
            mat, names = ms.assemble(arm, raw, oof_ids, blocks)
            self.assertEqual(mat.dtype, np.float32)
            self.assertEqual(mat.shape, (oof_ids.size, raw.shape[1] + 1))
            self.assertEqual(names, ["X00", "X01", "X02", "L"])
            np.testing.assert_array_equal(mat[:, : raw.shape[1]], raw)
            np.testing.assert_array_equal(mat[:, -1], expected_logits)

    def test_assemble_rejects_bad_arm_missing_duplicate_swapped_overlapping_and_invalid(
        self,
    ) -> None:
        raw, oof_ids, blocks = self._build_oof_fixture()

        with self.assertRaises(ValueError):
            ms.assemble("C", raw, oof_ids, blocks)
        with self.assertRaises(ValueError):
            ms.assemble("B", raw, oof_ids, blocks)
        for arm in ("D", "E", "G", "H"):
            with self.assertRaises(ValueError):
                ms.assemble(arm, raw, oof_ids, [])

        # Missing block.
        with self.assertRaises(ValueError):
            ms.assemble("E", raw, oof_ids, blocks[:-1])

        # Swapped block order.
        swapped_blocks = [blocks[1], blocks[0], blocks[2], blocks[3]]
        with self.assertRaises(ValueError):
            ms.assemble("E", raw, oof_ids, swapped_blocks)

        # Swapped IDs within a block.
        b0_ids, b0_logits = blocks[0]
        swapped_inner = [(b0_ids[::-1].copy(), b0_logits.copy()), *blocks[1:]]
        with self.assertRaises(ValueError):
            ms.assemble("G", raw, oof_ids, swapped_inner)

        # Overlapping IDs across blocks.
        b1_ids, b1_logits = blocks[1]
        overlap_b1_ids = np.concatenate([b0_ids[:1], b1_ids[1:]])
        overlapping_blocks = [blocks[0], (overlap_b1_ids, b1_logits), blocks[2], blocks[3]]
        with self.assertRaises(ValueError):
            ms.assemble("H", raw, oof_ids, overlapping_blocks)

        # Duplicate IDs inside a single block.
        dup_b0_ids = np.array([b0_ids[0], b0_ids[0], b0_ids[2]], dtype=np.int64)
        with self.assertRaises(ValueError):
            ms.assemble("D", raw, oof_ids, [(dup_b0_ids, b0_logits), *blocks[1:]])

        # Duplicate IDs in top-level ids.
        dup_ids = oof_ids.copy()
        dup_ids[1] = dup_ids[0]
        with self.assertRaises(ValueError):
            ms.assemble("B", raw, dup_ids, [])

        # Invalid raw dtype / non-finite raw / non-finite or overflowing logits.
        with self.assertRaises(ValueError):
            ms.assemble("B", raw.astype(np.float64), oof_ids, [])
        bad_raw = raw.copy()
        bad_raw[0, 0] = np.nan
        with self.assertRaises(ValueError):
            ms.assemble("B", bad_raw, oof_ids, [])

        nan_blocks = [(b0_ids, np.array([np.nan, 0.0, 0.1], dtype=np.float32)), *blocks[1:]]
        with self.assertRaises(ValueError):
            ms.assemble("E", raw, oof_ids, nan_blocks)

        overflow_blocks = [
            (b0_ids, np.array([1e300, 0.0, 0.1], dtype=np.float64)),
            *blocks[1:],
        ]
        with self.assertRaises(ValueError):
            ms.assemble("E", raw, oof_ids, overflow_blocks)


if __name__ == "__main__":
    unittest.main()
