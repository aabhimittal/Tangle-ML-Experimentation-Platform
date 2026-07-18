"""mSPRT: peeking safety under the null, detection under an effect."""

import random

from tangle.stats.sequential import MixtureSPRT


def _stream(rng, effect, n_total, batch=100):
    """Yield (theta_hat, sigma_sq, n) looks from a growing two-sample stream."""
    control, treatment = [], []
    while len(control) < n_total:
        control.extend(rng.gauss(0, 1) for _ in range(batch))
        treatment.extend(rng.gauss(effect, 1) for _ in range(batch))
        n = len(control)
        m_c = sum(control) / n
        m_t = sum(treatment) / n
        pooled = control + treatment
        mean_all = sum(pooled) / len(pooled)
        var = sum((v - mean_all) ** 2 for v in pooled) / (len(pooled) - 1)
        yield m_t - m_c, var, n


def test_p_value_monotone_non_increasing():
    rng = random.Random(1)
    sprt = MixtureSPRT(tau=0.2)
    last = 1.0
    for theta, var, n in _stream(rng, 0.3, 2000):
        p = sprt.update(theta, var, n).p_value
        assert p <= last
        last = p


def test_null_rarely_rejects_despite_peeking():
    # 40 A/A streams, peeked at every 100 units: with alpha=0.05 the
    # always-valid guarantee bounds false positives at 5%; allow a little
    # simulation slack. A naive fixed-horizon test peeked this way would
    # reject ~20%+ of the time.
    rng = random.Random(123)
    rejections = 0
    for _ in range(40):
        sprt = MixtureSPRT(tau=0.2)
        if any(
            sprt.update(theta, var, n).significant()
            for theta, var, n in _stream(rng, 0.0, 3000)
        ):
            rejections += 1
    assert rejections <= 4


def test_detects_real_effect():
    rng = random.Random(5)
    sprt = MixtureSPRT(tau=0.2)
    detected_at = None
    for theta, var, n in _stream(rng, 0.3, 5000):
        if sprt.update(theta, var, n).significant():
            detected_at = n
            break
    assert detected_at is not None and detected_at < 5000


def test_invalid_tau():
    import pytest

    with pytest.raises(ValueError):
        MixtureSPRT(tau=0.0)


def test_degenerate_inputs_are_safe():
    sprt = MixtureSPRT(tau=0.1)
    assert sprt.update(0.5, 0.0, 100).p_value == 1.0
    assert sprt.update(0.5, 1.0, 0).p_value == 1.0
