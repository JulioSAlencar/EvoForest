"""Invariants of the TPE baseline (tpe / tpe_joint).

As for GA-PSO, these tests check the protocol, not predictive performance:
budget, starting point, conditional decoding, feature handling and
reproducibility.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

pytest.importorskip("optuna")

from evoforest import Budget, FitnessFunction, get_space  # noqa: E402
from evoforest.data import load_sklearn, make_split  # noqa: E402
from evoforest.optimizers import REGISTRY, TPESearch  # noqa: E402


class RecordingFitness(FitnessFunction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.submitted: list[tuple[np.ndarray, np.ndarray]] = []

    def __call__(self, mask, h):
        self.submitted.append((np.asarray(mask, bool).copy(), np.asarray(h, float).copy()))
        return super().__call__(mask, h)


def _fitness(budget, seed=0, dataset="breast_cancer"):
    split = make_split(load_sklearn(dataset), seed=seed)
    return RecordingFitness(split.X_train, split.y_train, get_space("cash"),
                            Budget(budget), seed=seed)


def test_registered_and_named():
    assert REGISTRY["tpe"] is TPESearch
    f = _fitness(2)
    assert TPESearch(f, seed=0).name == "tpe"
    assert TPESearch(f, seed=0, optimize_features=True).name == "tpe_joint"


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("budget", [5, 13])
def test_budget_never_exceeded(joint, budget):
    f = _fitness(budget)
    result = TPESearch(f, seed=0, optimize_features=joint).run()
    assert f.budget.used == budget
    assert result.evaluations_used == budget


@pytest.mark.parametrize("joint", [False, True])
def test_first_submission_is_the_common_starting_point(joint):
    f = _fitness(3)
    TPESearch(f, seed=0, optimize_features=joint).run()
    mask, h = f.submitted[0]
    assert mask.all()
    np.testing.assert_allclose(h, f.space.center())


def test_non_joint_always_uses_all_features():
    f = _fitness(14)
    TPESearch(f, seed=1).run()
    assert all(m.all() for m, _ in f.submitted)


def test_joint_varies_the_mask_and_never_submits_an_empty_one():
    f = _fitness(14)
    TPESearch(f, seed=1, optimize_features=True).run()
    masks = [m for m, _ in f.submitted]
    assert all(m.any() for m in masks)
    assert any(not m.all() for m in masks[1:])


def test_gene_is_a_band_centre_and_inactive_dims_stay_at_half():
    f = _fitness(14)
    TPESearch(f, seed=2).run()
    space = f.space
    centres = {space.gene_for_model(m) for m in space.models}
    for _, h in f.submitted:
        assert any(np.isclose(h[0], c) for c in centres)
        assert np.all((h >= 0) & (h <= 1))
        model = space.model_of(h)
        k = len(space.spaces[model])
        assert np.all(h[1 + k:] == 0.5)


def test_same_seed_same_trajectory_and_different_seeds_differ():
    a, b, c = _fitness(8, seed=0), _fitness(8, seed=0), _fitness(8, seed=0)
    TPESearch(a, seed=0, optimize_features=True).run()
    TPESearch(b, seed=0, optimize_features=True).run()
    TPESearch(c, seed=1, optimize_features=True).run()
    hist = lambda f: [(e["fitness"], e["n_features"], e["model"]) for e in f.history]  # noqa: E731
    assert hist(a) == hist(b)
    assert hist(a) != hist(c)
