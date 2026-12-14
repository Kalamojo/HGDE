"""Unit tests for src/utils/eval.py's simulated user (the feedback every method gets): TripletEval.sample_triplets
and ContrastiveEval.sample_pair never use held-out items, the same seed gives the same feedback, and a perfect
clustering gets none. Uses a toy benchmark, no database.

Run:  python -m pytest tests/llm_experimentation/unit/test_shared_eval.py
"""

import numpy as np

from helpers import make_toy_benchmark
from src.utils.eval import ContrastiveEval, TripletEval

LABELS = np.array(["red", "blue", "green", "pink"] * 25, dtype=object)
PRED = np.random.default_rng(1).integers(0, 4, 100)       # a random clustering with plenty to fix


def make_eval(cls, seed=0, **kw):
    """An eval told the toy benchmark's test items, as ClusterEval.update would."""
    ev = cls(seed=seed, **kw)
    ev.test_items = make_toy_benchmark(LABELS, 0.2).test_items
    return ev


def test_test_items_never_in_feedback():
    triplet, contrastive = make_eval(TripletEval), make_eval(ContrastiveEval)
    for _ in range(20):
        assert not {i for t in triplet.sample_triplets(PRED, LABELS) for i in t} & triplet.test_items
        assert not set(contrastive.sample_pair(PRED, LABELS)[:2]) & contrastive.test_items


def test_triplets_move_one_item():
    triplets = make_eval(TripletEval, triplets_per_round=8).sample_triplets(PRED, LABELS)
    a = triplets[0][0]
    # one anchor A, clustered with an item of N's class; P is from A's true class, N from that other class
    assert 0 < len(triplets) <= 8 and all(t[0] == a and LABELS[t[1]] == LABELS[a] != LABELS[t[2]] for t in triplets)
    assert {LABELS[t[2]] for t in triplets} <= set(LABELS[PRED == PRED[a]])


def test_same_seed_same_feedback():
    a, b = make_eval(TripletEval, seed=3), make_eval(TripletEval, seed=3)
    assert [a.sample_triplets(PRED, LABELS) for _ in range(5)] == [b.sample_triplets(PRED, LABELS) for _ in range(5)]


def test_nothing_to_fix_gives_no_feedback():
    perfect = np.unique(LABELS, return_inverse=True)[1]
    assert make_eval(TripletEval).sample_triplets(perfect, LABELS) == []
    assert make_eval(ContrastiveEval).sample_pair(perfect, LABELS) is None
