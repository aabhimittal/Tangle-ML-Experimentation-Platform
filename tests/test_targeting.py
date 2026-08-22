"""Targeting rule evaluation and validation."""

import pytest

from tangle.exceptions import ValidationError
from tangle.assignment.targeting import describe, evaluate, validate_rule


def test_no_rule_targets_everyone():
    assert evaluate(None, {}) is True
    assert evaluate(None, {"country": "CA"}) is True


def test_basic_comparisons():
    attributes = {"country": "CA", "age": 42, "plan": "pro"}
    assert evaluate({"op": "eq", "attribute": "country", "value": "CA"}, attributes)
    assert not evaluate({"op": "eq", "attribute": "country", "value": "US"}, attributes)
    assert evaluate({"op": "ne", "attribute": "country", "value": "US"}, attributes)
    assert evaluate({"op": "gt", "attribute": "age", "value": 18}, attributes)
    assert evaluate({"op": "lte", "attribute": "age", "value": 42}, attributes)
    assert evaluate(
        {"op": "in", "attribute": "plan", "value": ["pro", "enterprise"]}, attributes
    )
    assert evaluate(
        {"op": "not_in", "attribute": "plan", "value": ["free"]}, attributes
    )


def test_and_or_not_composition():
    rule = {
        "op": "and",
        "rules": [
            {"op": "eq", "attribute": "country", "value": "CA"},
            {
                "op": "or",
                "rules": [
                    {"op": "eq", "attribute": "platform", "value": "ios"},
                    {"op": "eq", "attribute": "platform", "value": "android"},
                ],
            },
            {"op": "not", "rule": {"op": "eq", "attribute": "internal", "value": True}},
        ],
    }
    assert evaluate(rule, {"country": "CA", "platform": "ios", "internal": False})
    assert not evaluate(rule, {"country": "US", "platform": "ios"})
    assert not evaluate(rule, {"country": "CA", "platform": "web"})
    assert not evaluate(rule, {"country": "CA", "platform": "ios", "internal": True})


def test_missing_attribute_excludes_rather_than_raising():
    """A serving path must never 500 because an SDK omitted a field."""
    for rule in [
        {"op": "eq", "attribute": "country", "value": "CA"},
        {"op": "gt", "attribute": "age", "value": 18},
        {"op": "in", "attribute": "plan", "value": ["pro"]},
        {"op": "not_in", "attribute": "plan", "value": ["free"]},
    ]:
        assert evaluate(rule, {}) is False


def test_exists_operators():
    assert evaluate({"op": "exists", "attribute": "country"}, {"country": "CA"})
    assert not evaluate({"op": "exists", "attribute": "country"}, {})
    assert evaluate({"op": "not_exists", "attribute": "country"}, {})
    assert not evaluate({"op": "not_exists", "attribute": "country"}, {"country": "CA"})


def test_a_present_but_null_attribute_counts_as_present():
    """JSON null is a value the client chose to send, not an omission."""
    assert evaluate({"op": "exists", "attribute": "country"}, {"country": None})
    assert evaluate({"op": "eq", "attribute": "country", "value": None}, {"country": None})


def test_negating_a_comparison_admits_units_missing_the_attribute():
    """Documented consequence of 'missing means false'. Anyone who wants
    strict semantics has to say so with `exists`."""
    loose = {"op": "not", "rule": {"op": "eq", "attribute": "country", "value": "CA"}}
    assert evaluate(loose, {}) is True

    strict = {
        "op": "and",
        "rules": [
            {"op": "exists", "attribute": "country"},
            loose,
        ],
    }
    assert evaluate(strict, {}) is False
    assert evaluate(strict, {"country": "US"}) is True


def test_types_are_never_coerced():
    """A client sending age as a string must not silently compare as a
    number, and must not raise either."""
    assert evaluate({"op": "gt", "attribute": "age", "value": 18}, {"age": "42"}) is False
    assert evaluate({"op": "eq", "attribute": "age", "value": 42}, {"age": "42"}) is False
    assert evaluate({"op": "lt", "attribute": "age", "value": 18}, {"age": None}) is False


def test_booleans_are_not_treated_as_numbers():
    """bool subclasses int in Python, so `True > 0` is otherwise true and
    a boolean flag would satisfy a numeric threshold."""
    assert (
        evaluate({"op": "gt", "attribute": "flag", "value": 0}, {"flag": True}) is False
    )
    assert evaluate({"op": "eq", "attribute": "flag", "value": True}, {"flag": True})


def test_string_ordering_works():
    assert evaluate(
        {"op": "gte", "attribute": "version", "value": "2.0"}, {"version": "3.1"}
    )


def test_empty_group_targets_everyone():
    assert evaluate({"op": "and", "rules": []}, {}) is True
    assert evaluate({"op": "or", "rules": []}, {}) is True


def test_malformed_rules_evaluate_false_at_serving_time():
    assert evaluate({"op": "nonsense", "attribute": "a", "value": 1}, {"a": 1}) is False
    assert evaluate({"attribute": "a"}, {"a": 1}) is False
    assert evaluate("not-a-rule", {"a": 1}) is False
    assert evaluate({"op": "eq", "attribute": 7, "value": 1}, {}) is False


def test_deeply_nested_rules_evaluate():
    rule = {"op": "eq", "attribute": "x", "value": 1}
    for _ in range(8):
        rule = {"op": "and", "rules": [rule]}
    assert evaluate(rule, {"x": 1}) is True


# ---------------------------- validation ------------------------------


def test_validate_accepts_good_rules():
    validate_rule(None)
    validate_rule(
        {
            "op": "and",
            "rules": [
                {"op": "eq", "attribute": "country", "value": "CA"},
                {"op": "in", "attribute": "platform", "value": ["ios"]},
                {"op": "gte", "attribute": "age", "value": 30},
                {"op": "exists", "attribute": "email"},
                {"op": "not", "rule": {"op": "eq", "attribute": "bot", "value": True}},
            ],
        }
    )


def test_validate_rejects_unknown_operator():
    with pytest.raises(ValidationError, match="unknown targeting operator"):
        validate_rule({"op": "matches", "attribute": "a", "value": "x"})


def test_validate_rejects_missing_pieces():
    with pytest.raises(ValidationError, match="string 'op'"):
        validate_rule({"attribute": "a", "value": 1})
    with pytest.raises(ValidationError, match="'attribute'"):
        validate_rule({"op": "eq", "value": 1})
    with pytest.raises(ValidationError, match="'value'"):
        validate_rule({"op": "eq", "attribute": "a"})
    with pytest.raises(ValidationError, match="list of 'rules'"):
        validate_rule({"op": "and"})
    with pytest.raises(ValidationError, match="nested 'rule'"):
        validate_rule({"op": "not"})


def test_validate_rejects_empty_membership_lists():
    """`in: []` matches nobody and `not_in: []` matches everybody; both
    are almost always a serialization bug rather than an intent."""
    with pytest.raises(ValidationError, match="non-empty list"):
        validate_rule({"op": "in", "attribute": "plan", "value": []})
    with pytest.raises(ValidationError, match="list 'value'"):
        validate_rule({"op": "in", "attribute": "plan", "value": "pro"})


def test_validate_rejects_non_numeric_ordered_comparisons():
    with pytest.raises(ValidationError, match="numeric 'value'"):
        validate_rule({"op": "gt", "attribute": "age", "value": "18"})


def test_validate_rejects_pathological_nesting():
    rule = {"op": "eq", "attribute": "x", "value": 1}
    for _ in range(20):
        rule = {"op": "not", "rule": rule}
    with pytest.raises(ValidationError, match="nested deeper"):
        validate_rule(rule)


def test_validate_recurses_into_children():
    with pytest.raises(ValidationError, match="unknown targeting operator"):
        validate_rule(
            {"op": "and", "rules": [{"op": "regex", "attribute": "a", "value": "x"}]}
        )


def test_describe_renders_a_rule():
    assert describe(None) == "everyone"
    text = describe(
        {
            "op": "and",
            "rules": [
                {"op": "eq", "attribute": "country", "value": "CA"},
                {"op": "gte", "attribute": "age", "value": 30},
            ],
        }
    )
    assert "country == 'CA'" in text
    assert "age >= 30" in text
    assert " AND " in text
    assert describe({"op": "exists", "attribute": "email"}) == "email is set"
