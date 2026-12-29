"""Standalone synthetic sign and pairing regression tests."""

from statistics import fmean

import pytest


def sign(x: float, tol: float = 1e-12) -> int:
    return (x > tol) - (x < -tol)


def _index(rows, refs):
    table, seen = {}, set()
    for task, seed, score in rows:
        if task in refs:
            seen.add(task)
        elif (key := (task, seed)) in table:
            raise ValueError(f"Duplicate {key}")
        else:
            table[key] = score
    return table, seen


def pair_deltas(base, cand, refs=()):
    r = set(refs)
    bm, br = _index(base, r)
    cm, cr = _index(cand, r)
    keys = sorted(bm.keys() & cm.keys())
    return {k: cm[k] - bm[k] for k in keys}, bm.keys() ^ cm.keys(), br | cr


def test_sign_and_antisymmetry():
    base = [("t1", 1, 0.4), ("t1", 2, 0.6), ("t1", 3, 0.5)]
    cand = [("t1", 1, 0.5), ("t1", 2, 0.4), ("t1", 3, 0.5)]
    fwd, dropped, refs = pair_deltas(base, cand)
    rev, _, _ = pair_deltas(cand, base)
    assert not dropped and not refs
    assert [sign(v) for v in fwd.values()] == [1, -1, 0]
    assert all(rev[k] == pytest.approx(-v) and sign(rev[k]) == -sign(v) for k, v in fwd.items())
    with pytest.raises(ValueError):
        pair_deltas([base[0], ("t1", 1, 0.9)], cand)


def test_permuted_rows_remediation():
    base = [("t1", 1, 0.1), ("t2", 2, 0.8)]
    cand = [("t1", 1, 0.2), ("t2", 2, 0.9)]
    perm = cand[::-1]
    assert any(sign(c[2] - b[2]) < 0 for b, c in zip(base, perm))
    expected, _, _ = pair_deltas(base, cand)
    fixed, dropped, _ = pair_deltas(base[::-1], perm)
    assert not dropped and fixed == expected and all(sign(v) == 1 for v in fixed.values())


def test_reference_tasks_remediation():
    base = [("ref", 1, 0.8), ("t1", 1, 0.5)]
    cand = [("ref", 1, 0.5), ("t1", 1, 0.6)]
    pooled, _, _ = pair_deltas(base, cand)
    assert sign(fmean(pooled.values())) == -1
    clean, dropped, refs = pair_deltas(base, cand, {"ref"})
    assert not dropped and refs == {"ref"} and set(clean) == {("t1", 1)}
    assert clean[("t1", 1)] == pytest.approx(0.1) and sign(clean[("t1", 1)]) == 1


def test_missing_seeds_remediation():
    base = [("t1", 1, 0.2), ("t1", 2, 0.8)]
    cand = [("t1", 1, 0.3), ("t1", 3, 0.1)]
    assert sign(fmean(r[2] for r in cand) - fmean(r[2] for r in base)) == -1
    deltas, dropped, _ = pair_deltas(base, cand)
    assert dropped == {("t1", 2), ("t1", 3)} and set(deltas) == {("t1", 1)}
    assert deltas[("t1", 1)] == pytest.approx(0.1) and sign(deltas[("t1", 1)]) == 1
