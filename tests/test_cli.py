from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from evalgate.cli import main

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "data" / "suite.yaml"
EDITS = ROOT / "data" / "prompts" / "edits"


class CliTests(unittest.TestCase):
    def test_run_command(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["run", "--suite", str(SUITE), "--no-cache", "--repeats", "1"])
        self.assertEqual(code, 0)
        self.assertIn("pass_rate: 1.0", buffer.getvalue())

    def test_compare_blocks_regression(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(
                [
                    "compare",
                    "--suite",
                    str(SUITE),
                    "--candidate",
                    str(EDITS / "r01_drop_billing.txt"),
                    "--repeats",
                    "2",
                    "--no-cache",
                    "--fail-on-regression",
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("verdict: FAIL", buffer.getvalue())

    def test_compare_allows_harmless_edit(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(
                [
                    "compare",
                    "--suite",
                    str(SUITE),
                    "--candidate",
                    str(EDITS / "h01_whitespace.txt"),
                    "--repeats",
                    "2",
                    "--no-cache",
                    "--fail-on-regression",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("verdict: PASS", buffer.getvalue())

    def test_calibrate_command(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["calibrate", "--suite", str(SUITE)])
        self.assertEqual(code, 0)
        self.assertIn('"calibrated": true', buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
