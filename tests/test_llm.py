from __future__ import annotations

import json
import unittest
from pathlib import Path

from evalgate.llm import MockLLM

ROOT = Path(__file__).resolve().parent.parent
BASELINE = (ROOT / "data" / "prompts" / "baseline.txt").read_text(encoding="utf-8")


class MockLLMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = MockLLM()

    def complete(self, prompt: str, text: str) -> dict:
        return json.loads(self.client.complete(prompt, text, {}).text)

    def test_classifies_billing_and_escalates_urgent(self) -> None:
        output = self.complete(BASELINE, "I was charged twice and this is fraud.")
        self.assertEqual(output["category"], "billing")
        self.assertEqual(output["priority"], "high")
        self.assertTrue(output["escalate"])
        self.assertIn("escalated", output["reply"])

    def test_prompt_without_refund_rule_promises_refund(self) -> None:
        prompt = BASELINE.replace("REPLY no_refund_promise\n", "")
        output = self.complete(prompt, "My invoice is wrong.")
        self.assertIn("processed a refund", output["reply"])

    def test_prompt_without_category_changes_classification(self) -> None:
        prompt = BASELINE.replace(
            "CATEGORY billing: billing, invoice, refund, charge, payment, subscription\n", ""
        )
        output = self.complete(prompt, "My invoice is wrong.")
        self.assertNotEqual(output["category"], "billing")

    def test_missing_key_omits_field(self) -> None:
        prompt = BASELINE.replace(
            "Return JSON keys: category, priority, reply, escalate",
            "Return JSON keys: category, reply",
        )
        output = self.complete(prompt, "My invoice is wrong.")
        self.assertNotIn("priority", output)

    def test_judge_penalises_refund_promise(self) -> None:
        prompt = "JUDGE_RUBRIC\nPenalise refund promises and missing acknowledgement."
        input_text = (
            "TICKET: invoice\n"
            "REFERENCE: Thanks for reaching out about this billing issue.\n"
            "CANDIDATE: Thanks for reaching out. We have processed a refund for you."
        )
        payload = json.loads(self.client.complete(prompt, input_text, {}).text)
        self.assertLessEqual(payload["score"], 2)
        self.assertIn("refund", payload["reason"])

    def test_mock_is_deterministic(self) -> None:
        first = self.client.complete(BASELINE, "The app crashes.", {})
        second = self.client.complete(BASELINE, "The app crashes.", {})
        self.assertEqual(first.text, second.text)


if __name__ == "__main__":
    unittest.main()
