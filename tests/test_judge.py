from __future__ import annotations

import unittest
from pathlib import Path

from evalgate.judge import Judge, calibrate, load_labels
from evalgate.llm import MockLLM

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "judge_labels.jsonl"
RUBRIC = (
    "Score replies for acknowledgement, escalation correctness and refund promises. "
    "Penalise missing acknowledgement, wrong escalation and unsupported refund promises."
)


class JudgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.judge = Judge(MockLLM(), RUBRIC, min_score=3)
        self.labels = load_labels(LABELS)

    def test_label_file_has_100_examples(self) -> None:
        self.assertEqual(len(self.labels), 100)

    def test_calibration_split_is_disjoint_and_complete(self) -> None:
        report = calibrate(self.judge, self.labels, calibration_fraction=0.6)
        self.assertEqual(report.calibration.n, 60)
        self.assertEqual(report.test.n, 40)
        self.assertEqual(report.calibration.n + report.test.n, len(self.labels))

    def test_calibration_reports_agreement(self) -> None:
        report = calibrate(self.judge, self.labels)
        self.assertTrue(report.calibrated)
        self.assertGreaterEqual(report.calibration.accuracy, 0.7)
        self.assertGreaterEqual(report.calibration.kappa, 0.4)

    def test_impossible_kappa_threshold_blocks_calibration(self) -> None:
        report = calibrate(self.judge, self.labels, min_kappa=1.01)
        self.assertFalse(report.calibrated)

    def test_judge_score_is_bounded(self) -> None:
        case = type(
            "CaseLike",
            (),
            {"input": "ticket", "reference": "Thanks for reaching out about billing."},
        )()
        value, reason = self.judge.score(case, "Thanks for reaching out about billing.")
        self.assertGreaterEqual(value, 1)
        self.assertLessEqual(value, 5)
        self.assertTrue(reason)


if __name__ == "__main__":
    unittest.main()
