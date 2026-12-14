"""Score complete GSM8K rollouts and prepare sampled-token OPD advantages."""

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

DIGITS = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+"
ATOM = rf"[+-]?(?:{DIGITS})"
NUMBER = re.compile(rf"(?P<a>{ATOM})(?:\s*/\s*(?P<b>{ATOM}))?")
LATEX = re.compile(rf"\\(?:dfrac|frac)\s*\{{\s*(?P<a>{ATOM})\s*\}}\s*\{{\s*(?P<b>{ATOM})\s*\}}")
MARKER = "\n\nThe final answer is:"
NATURAL_STOPS = {"stop", "eos", "end_of_sequence", "end_of_text", "end_turn"}
LIMIT_STOPS = {"length", "max_tokens", "max_new_tokens", "token_limit", "max_length"}


def numeric(value):
    """Return an exact finite number from a complete decimal or simple fraction."""
    if value is None:
        return None
    text = str(value).strip()
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    match = NUMBER.fullmatch(text) or LATEX.fullmatch(text)
    if len(text) > 160 or not match:
        return None

    def dec(val):
        return Fraction(Decimal(val.replace(",", "")))

    try:
        lhs = dec(match["a"])
        return lhs if match["b"] is None else lhs / dec(match["b"])
    except (ZeroDivisionError, InvalidOperation):
        return None


def finish_label(value):
    if value is None:
        return ""
    plain = getattr(value, "value", value)
    return str(plain).strip().lower().split(".")[-1]


def classify(prediction, gold, stop_reason, token_ids, cap, eos_ids):
    """Score correctness separately from natural completion and rollout eligibility."""
    reference = numeric(gold)
    if reference is None:
        raise ValueError("Frozen gold answer is not a supported exact number.")
    answer = numeric(prediction)
    stop = finish_label(stop_reason)
    exact = answer is not None and answer == reference
    limited = stop in LIMIT_STOPS or len(token_ids) >= cap
    complete = stop in NATURAL_STOPS and not limited and bool(token_ids)
    if limited:
        category = "capped"
    elif not token_ids:
        category = "empty"
    elif not complete:
        category = "unknown_or_non_natural_stop"
    elif answer is None:
        category = "unparseable"
    elif not exact:
        category = "complete_wrong"
    else:
        category = "complete_correct"
    return {
        "category": category,
        "correct": exact,
        "natural_complete": complete,
        "parseable": answer is not None,
        "eligible": category == "complete_correct",
        "stop_reason": stop,
        "cap_reached": limited,
        "terminal_eos_present": bool(token_ids and token_ids[-1] in eos_ids),
    }


def sampled_advantages(student_lp, teacher_lp, n, eligible, gated=True, clip=10.0):
    """Keep both signs when accepted. A rejected gated rollout needs no teacher call."""
    if gated and not eligible:
        return [0.0] * n
    if len(student_lp) != n or teacher_lp is None or len(teacher_lp) != n:
        raise ValueError("The probability streams and sampled IDs must have equal lengths.")
    result = []
    for student, teacher in zip(student_lp, teacher_lp, strict=True):
        if student is None or teacher is None:
            raise ValueError("Missing response log probability.")
        student, teacher = float(student), float(teacher)
        if not math.isfinite(student) or not math.isfinite(teacher) or max(student, teacher) > 1e-5:
            raise ValueError("Invalid response log probability.")
        result.append(max(-clip, min(clip, teacher - student)))
    return result


def coverage(rows):
    from collections import Counter

    questions = {r["id"] for r in rows}
    accepted = [r for r in rows if r["outcome"]["eligible"]]
    return {
        "questions": len(questions),
        "attempted_rollouts": len(rows),
        "eligible_rollouts": len(accepted),
        "questions_with_eligible_rollout": len({r["id"] for r in accepted}),
        "category_counts": dict(Counter(r["outcome"]["category"] for r in rows)),
        "raw_response_tokens": sum(len(r["response_ids"]) for r in rows),
        "eligible_response_tokens": sum(len(r["response_ids"]) for r in accepted),
        "formatted_rollouts": sum(bool(r["formatted"]) for r in rows),
        "eligible_formatted_rollouts": sum(bool(r["formatted"]) for r in accepted),
        "eos_observed": sum(r["outcome"]["terminal_eos_present"] for r in rows),
        "eligible_eos_observed": sum(r["outcome"]["terminal_eos_present"] for r in accepted),
    }


def local_checks():
    eos = {99}
    assert numeric("1,234.50") == Fraction(2469, 2)
    assert numeric(r"\frac{3}{4}") == numeric("0.75")
    for value in ("NaN", "Infinity", "1,23", "1/0", "12 14", "unknown"):
        assert numeric(value) is None
    cases = [
        ("1,234.50", "1234.5", "StopReason.STOP", [7, 99], 512, "complete_correct"),
        ("0.75", "3/4", "stop", [7], 512, "complete_correct"),
        ("4", "4", "length", [7, 99], 512, "capped"),
        ("4", "4", "stop", [7, 99], 2, "capped"),
        ("4", "4", None, [7], 512, "unknown_or_non_natural_stop"),
        ("0.999", "1", "stop", [7], 512, "complete_wrong"),
        (None, "4", "stop", [7], 512, "unparseable"),
        (None, "4", "stop", [], 512, "empty"),
    ]
    for pred, gold, reason, tokens, cap, wanted in cases:
        original = tokens.copy()
        result = classify(pred, gold, reason, tokens, cap, eos)
        assert result["category"] == wanted and result["eligible"] == (wanted == "complete_correct")
        assert tokens == original
    assert sampled_advantages([-3.0, -1.0, -21.0, -0.5], [-1.0, -3.0, -1.0, -21.0], 4, True) == [
        2.0,
        -2.0,
        10.0,
        -10.0,
    ]
    assert sampled_advantages([], None, 4, False) == [0.0] * 4
    assert sampled_advantages([-3.0, -1.0], [-1.0, -3.0], 2, False, gated=False) == [2.0, -2.0]
    invalid = 0
    for left, right in (
        ([-2.0], [-1.0, -1.0]),
        ([-1.0, None], [-2.0, -3.0]),
        ([-1.0, -2.0], [-2.0, float("nan")]),
    ):
        try:
            sampled_advantages(left, right, 2, True)
        except ValueError:
            invalid += 1
    assert invalid == 3
    return {
        "outcome_cases": len(cases),
        "logprob_guard_cases": invalid,
        "advantage_signs_and_clip_checked": True,
    }
