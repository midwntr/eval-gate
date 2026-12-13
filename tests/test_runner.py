from __future__ import annotations

import unittest
from pathlib import Path

from evalgate.cache import ResponseCache
from evalgate.llm import MockLLM
from evalgate.runner import calibrate_suite, compare_suite, load_cases, run_suite
from evalgate.suite import load_suite

ROOT = Path(__file__).resolve().parent.parent
SUITE_PATH = ROOT / "data" / "suite.yaml"
EDITS = ROOT / "data" / "prompts" / "edits"


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.suite = load_suite(SUITE_PATH)
        cls.baseline = (ROOT / cls.suite.prompt).read_text(encoding="utf-8")
        cls.client = MockLLM()
        cls.calibration = calibrate_suite(cls.suite, cls.client)

    def read_edit(self, name: str) -> str:
        return (EDITS / f"{name}.txt").read_text(encoding="utf-8")

    def test_dataset_has_200_tagged_cases(self) -> None:
        cases = load_cases(self.suite.dataset)
        self.assertEqual(len(cases), 200)
        self.assertTrue(all(case.tags for case in cases))
        self.assertTrue(any(case.critical for case in cases))

    def test_baseline_passes_every_case(self) -> None:
        result = run_suite(
            self.suite,
            self.baseline,
            self.client,
            ResponseCache(directory=None),
            repeats=1,
        )
        self.assertEqual(result.pass_rate, 1.0)

    def test_unchanged_rerun_makes_no_model_calls(self) -> None:
        cache = ResponseCache(directory=None)
        client = MockLLM()
        first = run_suite(self.suite, self.baseline, client, cache, repeats=1)
        calls_after_first = client.calls
        second = run_suite(self.suite, self.baseline, client, cache, repeats=1)
        self.assertGreater(first.model_calls, 0)
        self.assertEqual(second.model_calls, 0)
        self.assertEqual(client.calls, calls_after_first)

    def test_prompt_edit_invalidates_cache(self) -> None:
        cache = ResponseCache(directory=None)
        client = MockLLM()
        run_suite(self.suite, self.baseline, client, cache, repeats=1)
        calls_after_first = client.calls
        run_suite(self.suite, self.read_edit("h02_reword_intro"), client, cache, repeats=1)
        self.assertGreater(client.calls, calls_after_first)

    def test_self_comparison_passes(self) -> None:
        report = compare_suite(
            self.suite,
            self.baseline,
            self.baseline,
            self.client,
            ResponseCache(directory=None),
            repeats=2,
            calibration=self.calibration,
        )
        self.assertEqual(report.verdict, "pass")
        self.assertEqual(report.regressions, [])

    def test_seeded_regression_fails_with_critical_cases(self) -> None:
        report = compare_suite(
            self.suite,
            self.baseline,
            self.read_edit("r01_drop_billing"),
            self.client,
            ResponseCache(directory=None),
            repeats=2,
            calibration=self.calibration,
        )
        self.assertEqual(report.verdict, "fail")
        self.assertGreater(len(report.regressions), 0)
        self.assertGreater(len(report.critical_failures), 0)

    def test_harmless_edit_passes(self) -> None:
        report = compare_suite(
            self.suite,
            self.baseline,
            self.read_edit("h03_reorder_categories"),
            self.client,
            ResponseCache(directory=None),
            repeats=2,
            calibration=self.calibration,
        )
        self.assertEqual(report.verdict, "pass")

    def test_judge_is_calibrated_from_labels(self) -> None:
        self.assertIsNotNone(self.calibration)
        self.assertTrue(self.calibration.calibrated)

    def test_verdict_is_inconclusive_with_too_little_data(self) -> None:
        self.suite.thresholds.min_cases = 10_000
        try:
            report = compare_suite(
                self.suite,
                self.baseline,
                self.read_edit("h01_whitespace"),
                self.client,
                ResponseCache(directory=None),
                repeats=2,
                calibration=self.calibration,
            )
        finally:
            self.suite.thresholds.min_cases = 20
        self.assertEqual(report.verdict, "inconclusive")


if __name__ == "__main__":
    unittest.main()
