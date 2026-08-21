"""Multiple-comparison correction."""

import random

import pytest

from tangle.stats.multiple import (
    benjamini_hochberg,
    correct,
    holm_bonferroni,
)


def test_bh_known_example():
    # Benjamini & Hochberg's own worked example.
    p = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344]
    adjusted = benjamini_hochberg(p)
    assert adjusted[0] == pytest.approx(0.0008)
    assert adjusted[1] == pytest.approx(0.0016)
    assert adjusted[2] == pytest.approx(0.0050666, rel=1e-4)
    assert adjusted[7] == pytest.approx(0.0344)


def test_holm_known_example():
    p = [0.01, 0.02, 0.03, 0.04]
    adjusted = holm_bonferroni(p)
    assert adjusted[0] == pytest.approx(0.04)
    assert adjusted[1] == pytest.approx(0.06)
    assert adjusted[2] == pytest.approx(0.06)
    assert adjusted[3] == pytest.approx(0.06)


def test_adjusted_values_come_back_in_input_order():
    """The caller hands us a report's comparisons in report order, not
    sorted by p-value; a correction that returns sorted output silently
    attaches every q-value to the wrong metric."""
    p = [0.9, 0.001, 0.5, 0.02]
    adjusted = benjamini_hochberg(p)
    assert adjusted[1] < adjusted[3] < adjusted[2] <= adjusted[0]

    shuffled_index = [1, 3, 2, 0]
    reshuffled = benjamini_hochberg([p[i] for i in shuffled_index])
    for position, original in enumerate(shuffled_index):
        assert reshuffled[position] == pytest.approx(adjusted[original])


def test_both_procedures_are_monotone_in_the_raw_p_value():
    """A larger raw p-value must never receive a smaller adjusted one —
    the naive step-up/step-down recursions violate this."""
    rng = random.Random(4)
    p = sorted(rng.random() for _ in range(200))
    for adjusted in (benjamini_hochberg(p), holm_bonferroni(p)):
        assert all(a <= b + 1e-12 for a, b in zip(adjusted, adjusted[1:]))


def test_bh_is_never_stricter_than_holm():
    rng = random.Random(8)
    p = [rng.random() for _ in range(50)]
    for bh, holm in zip(benjamini_hochberg(p), holm_bonferroni(p)):
        assert bh <= holm + 1e-12


def test_ties_are_handled_consistently():
    """Tied p-values must all receive the same q-value. Under BH that is
    the value from the *largest* rank (m/m * p = p here), not m * p —
    tied results do not each pay the full Bonferroni penalty."""
    adjusted = benjamini_hochberg([0.02, 0.02, 0.02, 0.02])
    assert all(a == pytest.approx(adjusted[0]) for a in adjusted)
    assert adjusted[0] == pytest.approx(0.02)

    # Holm is the stricter procedure and does charge the full penalty.
    assert holm_bonferroni([0.02, 0.02, 0.02, 0.02])[0] == pytest.approx(0.08)


def test_boundary_p_values():
    assert benjamini_hochberg([0.0, 1.0]) == [0.0, 1.0]
    assert holm_bonferroni([0.0, 1.0]) == [0.0, 1.0]


def test_single_test_is_unchanged():
    assert benjamini_hochberg([0.03]) == [0.03]
    assert holm_bonferroni([0.03]) == [0.03]


def test_empty_family():
    assert benjamini_hochberg([]) == []
    assert holm_bonferroni([]) == []


def test_adjusted_values_never_exceed_one():
    adjusted = holm_bonferroni([0.6, 0.7, 0.8])
    assert all(a <= 1.0 for a in adjusted)


def test_invalid_p_values_rejected():
    with pytest.raises(ValueError):
        benjamini_hochberg([0.5, 1.5])
    with pytest.raises(ValueError):
        holm_bonferroni([-0.1])


def test_correction_suppresses_the_aa_false_positives():
    """60 tests on data with no effect anywhere: under a uniform null a
    handful clear 0.05 by luck, and correction is what stops them being
    reported as wins."""
    rng = random.Random(2024)
    p = [rng.random() for _ in range(60)]
    _, summary = correct(p, method="bh")
    assert summary.tests == 60
    assert summary.raw_significant >= 1
    assert summary.adjusted_significant == 0
    assert summary.suppressed == summary.raw_significant


def test_correction_keeps_a_genuinely_strong_result():
    p = [1e-9, 0.4, 0.6, 0.8, 0.9]
    adjusted, summary = correct(p, method="bh")
    assert adjusted[0] < 0.05
    assert summary.adjusted_significant == 1
    assert summary.suppressed == 0


def test_method_none_passes_through():
    p = [0.01, 0.6]
    adjusted, summary = correct(p, method="none")
    assert adjusted == p
    assert summary.suppressed == 0


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="unknown correction"):
        correct([0.1], method="bonferroni-ish")
