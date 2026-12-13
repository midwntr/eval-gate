from __future__ import annotations

import unittest

from evalgate.stats import bootstrap_ci, cohens_kappa, confusion, paired_verdict


class StatsTests(unittest.TestCase):
    def test_kappa_perfect_agreement(self) -> None:
        self.assertEqual(cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)

    def test_kappa_chance_agreement_is_zero(self) -> None:
        self.assertEqual(cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)

    def test_confusion_counts(self) -> None:
        self.assertEqual(
            confusion([1, 1, 0, 0], [1, 0, 1, 0]),
            {"tp": 1, "tn": 1, "fp": 1, "fn": 1},
        )

    def test_bootstrap_constant_values(self) -> None:
        low, high = bootstrap_ci([0.5] * 20)
        self.assertAlmostEqual(low, 0.5)
        self.assertAlmostEqual(high, 0.5)

    def test_verdict_fails_on_clear_regression(self) -> None:
        verdict, avg, low, high, _ = paired_verdict([-0.4] * 30, min_cases=20)
        self.assertEqual(verdict, "fail")
        self.assertLess(high, 0.0)

    def test_verdict_passes_when_identical(self) -> None:
        verdict, _, low, high, _ = paired_verdict([0.0] * 30, min_cases=20)
        self.assertEqual(verdict, "pass")
        self.assertEqual((low, high), (0.0, 0.0))

    def test_verdict_inconclusive_when_ci_straddles(self) -> None:
        diffs = [-1.0, 1.0] * 15
        verdict, _, low, high, _ = paired_verdict(diffs, min_cases=20, seed=3)
        self.assertEqual(verdict, "inconclusive")
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_verdict_inconclusive_with_too_few_cases(self) -> None:
        verdict, _, _, _, reasons = paired_verdict([-1.0, -1.0], min_cases=20)
        self.assertEqual(verdict, "inconclusive")
        self.assertTrue(reasons)

    def test_verdict_inconclusive_with_too_few_repeats(self) -> None:
        verdict, _, _, _, _ = paired_verdict(
            [-1.0] * 30, min_cases=20, repeats=1, min_repeats=2
        )
        self.assertEqual(verdict, "inconclusive")


if __name__ == "__main__":
    unittest.main()
