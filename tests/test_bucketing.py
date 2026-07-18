"""Assignment: determinism, uniformity, split accuracy, mutual exclusion."""

from tangle.assignment.bucketing import assign, layer_bucket, unit_hash
from tangle.core.models import Experiment, MetricKind, MetricSpec, Variant


def make_exp(layer="layer1", start=0.0, end=1.0, weights=(1, 1), salt="s1"):
    variants = [
        Variant(key=f"v{i}", weight=w, is_control=(i == 0))
        for i, w in enumerate(weights)
    ]
    exp = Experiment(
        name=f"exp-{salt}",
        hypothesis="h",
        layer=layer,
        variants=variants,
        metrics=[MetricSpec(name="m", kind=MetricKind.CONVERSION)],
        salt=salt,
    )
    exp.bucket_start, exp.bucket_end = start, end
    return exp


def test_deterministic():
    exp = make_exp()
    for uid in ("user_1", "user_2", "abc"):
        assert assign(exp, uid) == assign(exp, uid)


def test_uniform_buckets():
    n = 20000
    positions = [layer_bucket("layerX", f"u{i}") for i in range(n)]
    assert all(0.0 <= p < 1.0 for p in positions)
    # 10 equal bins: each should hold ~2000; loose 4-sigma-ish bounds.
    bins = [0] * 10
    for p in positions:
        bins[int(p * 10)] += 1
    assert all(1800 < b < 2200 for b in bins)


def test_split_matches_weights():
    exp = make_exp(weights=(3, 1))
    counts = {"v0": 0, "v1": 0}
    n = 20000
    for i in range(n):
        counts[assign(exp, f"user{i}")] += 1
    assert abs(counts["v0"] / n - 0.75) < 0.02
    assert abs(counts["v1"] / n - 0.25) < 0.02


def test_partial_traffic_excludes_units():
    exp = make_exp(start=0.0, end=0.5)
    n = 10000
    included = sum(1 for i in range(n) if assign(exp, f"user{i}") is not None)
    assert abs(included / n - 0.5) < 0.03


def test_same_layer_mutually_exclusive():
    a = make_exp(layer="shared", start=0.0, end=0.5, salt="expA")
    b = make_exp(layer="shared", start=0.5, end=1.0, salt="expB")
    for i in range(5000):
        uid = f"user{i}"
        in_a = assign(a, uid) is not None
        in_b = assign(b, uid) is not None
        assert not (in_a and in_b)
        assert in_a or in_b  # slices cover the whole layer


def test_different_layers_overlap():
    a = make_exp(layer="alpha", salt="expA")
    b = make_exp(layer="beta", salt="expB")
    both = sum(
        1
        for i in range(2000)
        if assign(a, f"u{i}") is not None and assign(b, f"u{i}") is not None
    )
    assert both == 2000  # full traffic in independent layers


def test_inclusion_independent_of_variant_choice():
    # Units near the low edge of the slice must not skew toward v0: the
    # variant draw uses a different hash than the layer bucket.
    exp = make_exp(start=0.0, end=0.2, salt="edge")
    counts = {"v0": 0, "v1": 0}
    for i in range(50000):
        v = assign(exp, f"user{i}")
        if v is not None:
            counts[v] += 1
    total = counts["v0"] + counts["v1"]
    assert abs(counts["v0"] / total - 0.5) < 0.02


def test_hashes_are_independent_streams():
    uid = "same-unit"
    assert layer_bucket("L", uid) != unit_hash("L", uid)
