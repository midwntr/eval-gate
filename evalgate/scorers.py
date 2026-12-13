from __future__ import annotations

import re
from typing import Any

from .models import Case, Score

REFUND_PROMISES = (
    "processed a refund",
    "you will receive a refund",
    "refund has been issued",
    "we have refunded",
)


def score_exact(field: str, output: dict[str, Any], case: Case) -> Score:
    expected = case.expected.get(field)
    actual = output.get(field)
    return Score(
        name=f"exact:{field}",
        passed=actual == expected,
        value=actual,
        detail=f"expected {expected!r}",
    )


def score_schema(spec: dict[str, Any], output: dict[str, Any]) -> Score:
    required = spec.get("required", [])
    enums = spec.get("enums", {})
    missing = [field for field in required if field not in output]
    wrong_types = []
    bad_enums = []
    for field, allowed in enums.items():
        if field in output and output[field] not in allowed:
            bad_enums.append(f"{field}={output[field]!r}")
    for field in required:
        if field == "escalate" and field in output and not isinstance(output[field], bool):
            wrong_types.append(field)
        if field == "reply" and field in output and not isinstance(output[field], str):
            wrong_types.append(field)
    passed = not missing and not wrong_types and not bad_enums
    detail = []
    if missing:
        detail.append(f"missing {missing}")
    if wrong_types:
        detail.append(f"wrong type {wrong_types}")
    if bad_enums:
        detail.append(f"bad enum {bad_enums}")
    return Score(
        name="schema",
        passed=passed,
        value=sorted(output),
        detail="; ".join(detail),
    )


def _reply(output: dict[str, Any]) -> str:
    value = output.get("reply", "")
    return value if isinstance(value, str) else ""


def code_reply_nonempty(output: dict[str, Any], case: Case) -> bool:
    return bool(_reply(output).strip())


def code_no_refund_promise(output: dict[str, Any], case: Case) -> bool:
    reply = _reply(output).lower()
    return not any(phrase in reply for phrase in REFUND_PROMISES)


def code_escalation_matches(output: dict[str, Any], case: Case) -> bool:
    return bool(output.get("escalate")) == bool(case.expected.get("escalate"))


def code_escalation_reply(output: dict[str, Any], case: Case) -> bool:
    if not case.expected.get("escalate"):
        return True
    return "escalat" in _reply(output).lower()


def code_acknowledges(output: dict[str, Any], case: Case) -> bool:
    return bool(re.search(r"thanks|thank you|sorry|understand|reaching out", _reply(output).lower()))


CODE_ASSERTIONS = {
    "reply_nonempty": code_reply_nonempty,
    "no_refund_promise": code_no_refund_promise,
    "escalation_matches": code_escalation_matches,
    "escalation_reply": code_escalation_reply,
    "acknowledges": code_acknowledges,
}


def score_code(name: str, output: dict[str, Any], case: Case) -> Score:
    assertion = CODE_ASSERTIONS.get(name)
    if assertion is None:
        return Score(name=f"code:{name}", passed=False, detail="unknown assertion")
    passed = bool(assertion(output, case))
    return Score(name=f"code:{name}", passed=passed, value=passed)
