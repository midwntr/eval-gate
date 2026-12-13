"""Locally verify the Action's compare step without GitHub access.

The composite action runs `evalgate compare --format github`. This script runs
the same command for one seeded regression and one harmless edit, checks the
exit codes, and inspects the generated pull request comment.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "data" / "suite.yaml"
BASELINE = ROOT / "data" / "prompts" / "baseline.txt"
EDITS = ROOT / "data" / "prompts" / "edits"


def run(candidate: Path, comment: Path, fail_on_regression: bool) -> subprocess.CompletedProcess:
    command = [
        sys.executable,
        "-m",
        "evalgate.cli",
        "compare",
        "--suite",
        str(SUITE),
        "--baseline",
        str(BASELINE),
        "--candidate",
        str(candidate),
        "--format",
        "github",
        "--comment-file",
        str(comment),
        "--repeats",
        "2",
        "--no-cache",
    ]
    if fail_on_regression:
        command.append("--fail-on-regression")
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True)


def main() -> int:
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        regression_comment = directory / "regression.md"
        harmless_comment = directory / "harmless.md"

        regression = run(EDITS / "r01_drop_billing.txt", regression_comment, True)
        harmless = run(EDITS / "h01_whitespace.txt", harmless_comment, True)

        regression_text = regression_comment.read_text(encoding="utf-8")
        harmless_text = harmless_comment.read_text(encoding="utf-8")

        print(f"seeded regression exit: {regression.returncode}")
        print(f"harmless edit exit: {harmless.returncode}")
        print("regression comment excerpt:")
        for line in regression_text.splitlines():
            if line.startswith("## EvalGate") or line.startswith("| regressions") or "`T" in line:
                print(f"  {line}")
                break

        checks = {
            "regression blocks": regression.returncode == 1,
            "harmless passes": harmless.returncode == 0,
            "regression comment says FAIL": "EvalGate: FAIL" in regression_text,
            "harmless comment says PASS": "EvalGate: PASS" in harmless_text,
            "comment lists a changed case": "| `T" in regression_text,
        }
        for name, passed in checks.items():
            print(f"{'ok' if passed else 'FAILED'}: {name}")
        return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
