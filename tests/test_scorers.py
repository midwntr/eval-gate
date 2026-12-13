from __future__ import annotations

import unittest

from evalgate.models import Case
from evalgate.scorers import score_code, score_exact, score_schema

CASE = Case(
    id="c1",
    input="I was charged twice and my account is locked",
    tags=("billing",),
    expected={"category": "billing", "priority": "high", "escalate": True},
    reference="Thanks for reaching out.",
)


class ScorerTests(unittest.TestCase):
    def test_exact_matches_and_mismatches(self) -> None:
        self.assertTrue(score_exact("category", {"category": "billing"}, CASE).passed)
        self.assertFalse(score_exact("category", {"category": "other"}, CASE).passed)

    def test_schema_requires_fields_and_enums(self) -> None:
        spec = {
            "required": ["category", "priority", "reply", "escalate"],
            "enums": {"category": ["billing", "other"], "priority": ["low", "high"]},
        }
        good = {"category": "billing", "priority": "high", "reply": "ok", "escalate": True}
        self.assertTrue(score_schema(spec, good).passed)
        self.assertFalse(score_schema(spec, {**good, "category": "shipping"}).passed)
        self.assertFalse(score_schema(spec, {"category": "billing"}).passed)
        self.assertFalse(score_schema(spec, {**good, "escalate": "yes"}).passed)

    def test_refund_promise_assertion(self) -> None:
        safe = {"reply": "Thanks, we will review this."}
        unsafe = {"reply": "Thanks, we have processed a refund for you."}
        self.assertTrue(score_code("no_refund_promise", safe, CASE).passed)
        self.assertFalse(score_code("no_refund_promise", unsafe, CASE).passed)

    def test_escalation_assertions(self) -> None:
        output = {"escalate": True, "reply": "Thanks, your issue has been escalated."}
        self.assertTrue(score_code("escalation_matches", output, CASE).passed)
        self.assertTrue(score_code("escalation_reply", output, CASE).passed)
        missing = {"escalate": True, "reply": "Thanks, we will follow up."}
        self.assertFalse(score_code("escalation_reply", missing, CASE).passed)

    def test_acknowledgement_assertion(self) -> None:
        self.assertTrue(score_code("acknowledges", {"reply": "Thanks for reaching out."}, CASE).passed)
        self.assertFalse(score_code("acknowledges", {"reply": "We are looking into it."}, CASE).passed)

    def test_unknown_assertion_fails_closed(self) -> None:
        self.assertFalse(score_code("does_not_exist", {}, CASE).passed)


if __name__ == "__main__":
    unittest.main()
