"""Declarative targeting rules.

Most experiments do not run on everyone: "iOS users in Canada", "sellers
with more than 30 days of history", "anyone not already in the beta". The
rule is data, not code — it is stored with the experiment, sent over the
API, and evaluated identically on every server.

Two decisions here matter more than the operator list.

**Eligibility is evaluated before exposure is logged.** An ineligible
unit is not "in control"; it was never in the experiment. Logging it
anyway dilutes both arms with users who could not have responded to the
treatment, which shrinks the measured effect toward zero and quietly
costs the experiment its power. The endpoint therefore checks targeting
first and only records an exposure for units that pass.

**Serving never raises.** A missing attribute makes a comparison false, a
type mismatch makes a comparison false, and neither one takes down the
assignment path — an experiment config must not be able to 500 the
serving tier. The cost of that leniency is that config mistakes would
otherwise fail silently, so `validate_rule` is strict and runs once at
experiment-creation time: unknown operators, missing keys, wrong value
types, and over-deep nesting are all rejected up front.

A consequence worth knowing: with `country` absent, `{"op": "not", ...}`
around an `eq` evaluates to true, because the inner comparison is false.
Combine with `exists` when that is not what you want.

    {"op": "and", "rules": [
        {"op": "eq", "attribute": "country", "value": "CA"},
        {"op": "in", "attribute": "platform", "value": ["ios", "android"]},
        {"op": "gte", "attribute": "account_age_days", "value": 30}
    ]}
"""

from __future__ import annotations

from typing import Any

from tangle.exceptions import ValidationError

_COMPARISON_OPS = {"eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte"}
_PRESENCE_OPS = {"exists", "not_exists"}
_GROUP_OPS = {"and", "or"}
_ORDERED_OPS = {"gt", "gte", "lt", "lte"}

MAX_DEPTH = 10

_MISSING = object()


def _ordered_compare(op: str, left: Any, right: Any) -> bool:
    """Ordered comparison that refuses to coerce across types.

    A string "30" and an integer 30 are different values. Python 3 would
    raise on `"30" > 30`; we return False instead, because a serving path
    must not crash on a malformed attribute, and silently coercing would
    let a client's type bug change who is in the experiment.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        # bool is an int subclass; comparing it as a number is never what
        # a rule author meant.
        return False
    numeric = (int, float)
    if isinstance(left, numeric) and isinstance(right, numeric):
        pass
    elif isinstance(left, str) and isinstance(right, str):
        pass
    else:
        return False
    if op == "gt":
        return left > right
    if op == "gte":
        return left >= right
    if op == "lt":
        return left < right
    return left <= right


def evaluate(rule: dict[str, Any] | None, attributes: dict[str, Any]) -> bool:
    """Is a unit with these attributes eligible?

    `None` (no rule) targets everyone. Never raises on attribute data.
    """
    if rule is None:
        return True
    if not isinstance(rule, dict):
        return False

    op = rule.get("op")

    if op in _GROUP_OPS:
        sub_rules = rule.get("rules") or []
        if not sub_rules:
            # An empty and/or has no opinion; treat it as "everyone",
            # matching the None case rather than excluding all traffic.
            return True
        results = (evaluate(r, attributes) for r in sub_rules)
        return all(results) if op == "and" else any(results)

    if op == "not":
        return not evaluate(rule.get("rule"), attributes)

    attribute = rule.get("attribute")
    if not isinstance(attribute, str):
        return False
    value = attributes.get(attribute, _MISSING)

    if op == "exists":
        return value is not _MISSING
    if op == "not_exists":
        return value is _MISSING
    if value is _MISSING:
        # Every comparison against an absent attribute is false.
        return False

    expected = rule.get("value")
    if op == "eq":
        return value == expected
    if op == "ne":
        return value != expected
    if op == "in":
        return isinstance(expected, (list, tuple)) and value in expected
    if op == "not_in":
        return isinstance(expected, (list, tuple)) and value not in expected
    if op in _ORDERED_OPS:
        return _ordered_compare(op, value, expected)
    return False


def validate_rule(rule: dict[str, Any] | None, _depth: int = 0) -> None:
    """Reject a malformed rule at config time.

    Raises ValidationError. Serving is lenient precisely because this is
    strict: a rule that reaches the assignment path has already been
    checked for structure.
    """
    if rule is None:
        return
    if _depth > MAX_DEPTH:
        raise ValidationError(f"targeting rule nested deeper than {MAX_DEPTH}")
    if not isinstance(rule, dict):
        raise ValidationError("each targeting rule must be an object")

    op = rule.get("op")
    if not isinstance(op, str):
        raise ValidationError("targeting rule needs a string 'op'")

    if op in _GROUP_OPS:
        sub_rules = rule.get("rules")
        if not isinstance(sub_rules, list):
            raise ValidationError(f"'{op}' needs a list of 'rules'")
        for sub in sub_rules:
            validate_rule(sub, _depth + 1)
        return

    if op == "not":
        if "rule" not in rule:
            raise ValidationError("'not' needs a nested 'rule'")
        validate_rule(rule["rule"], _depth + 1)
        return

    if op not in _COMPARISON_OPS and op not in _PRESENCE_OPS:
        raise ValidationError(f"unknown targeting operator '{op}'")

    if not isinstance(rule.get("attribute"), str) or not rule["attribute"]:
        raise ValidationError(f"'{op}' needs a non-empty 'attribute'")

    if op in _PRESENCE_OPS:
        return

    if "value" not in rule:
        raise ValidationError(f"'{op}' needs a 'value'")
    value = rule["value"]
    if op in {"in", "not_in"}:
        if not isinstance(value, list):
            raise ValidationError(f"'{op}' needs a list 'value'")
        if not value:
            # An empty list means "match nothing" / "match everything",
            # which is never what anyone typed on purpose.
            raise ValidationError(f"'{op}' needs a non-empty list 'value'")
    elif op in _ORDERED_OPS and not isinstance(value, (int, float)):
        raise ValidationError(f"'{op}' needs a numeric 'value'")


def describe(rule: dict[str, Any] | None) -> str:
    """Human-readable rendering, for reports and audit entries."""
    if rule is None:
        return "everyone"
    op = rule.get("op")
    if op in _GROUP_OPS:
        joiner = " AND " if op == "and" else " OR "
        parts = [describe(r) for r in rule.get("rules") or []]
        return "(" + joiner.join(parts) + ")" if parts else "everyone"
    if op == "not":
        return f"NOT {describe(rule.get('rule'))}"
    attribute = rule.get("attribute")
    if op in _PRESENCE_OPS:
        return f"{attribute} {'is set' if op == 'exists' else 'is not set'}"
    symbols = {
        "eq": "==",
        "ne": "!=",
        "in": "in",
        "not_in": "not in",
        "gt": ">",
        "gte": ">=",
        "lt": "<",
        "lte": "<=",
    }
    return f"{attribute} {symbols.get(op, op)} {rule.get('value')!r}"
