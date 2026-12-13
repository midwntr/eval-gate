from __future__ import annotations

import json
from typing import Any

from .models import ComparisonReport, RunResult


def format_run_text(result: RunResult) -> str:
    lines = [
        f"suite: {result.suite}",
        f"repeats: {result.repeats}",
        f"cases: {len(result.summaries)}",
        f"pass_rate: {result.pass_rate}",
        f"model_calls: {result.model_calls}",
        f"cache: {result.cache}",
        f"elapsed_seconds: {result.elapsed_seconds}",
    ]
    failing = [summary for summary in result.summaries if summary.pass_rate < 1.0]
    if failing:
        lines.append("failing cases:")
        for summary in failing:
            lines.append(
                f"  {summary.case_id}: rate={summary.pass_rate} "
                f"failed={','.join(summary.failed_scorers)} tags={','.join(summary.tags)}"
            )
    return "\n".join(lines)


def format_run_json(result: RunResult) -> str:
    return json.dumps(
        {
            "suite": result.suite,
            "repeats": result.repeats,
            "pass_rate": result.pass_rate,
            "model_calls": result.model_calls,
            "cache": result.cache,
            "elapsed_seconds": result.elapsed_seconds,
            "cases": [summary.to_dict() for summary in result.summaries],
        },
        indent=2,
    )


def format_comparison_text(report: ComparisonReport) -> str:
    lines = [
        f"suite: {report.suite}",
        f"verdict: {report.verdict.upper()}",
        f"cases: {report.cases}  repeats: {report.repeats}",
        f"baseline_pass_rate: {report.baseline_pass_rate}",
        f"candidate_pass_rate: {report.candidate_pass_rate}",
        f"mean_diff: {report.mean_diff}  ci: [{report.ci_low}, {report.ci_high}] "
        f"({int(report.confidence * 100)}%, margin {report.margin})",
        f"regressions: {len(report.regressions)}  improvements: {len(report.improvements)} "
        f"flaky: {len(report.flaky)}  critical_failures: {len(report.critical_failures)}",
        f"judge_calibrated: {bool(report.judge.get('calibrated', False))}",
        f"cache: {report.cache}",
        f"elapsed_seconds: {report.elapsed_seconds}",
        "reasons:",
    ]
    lines.extend(f"  - {reason}" for reason in report.reasons)
    if report.regressions:
        lines.append("changed cases (regressions):")
        for delta in report.regressions:
            lines.append(
                f"  {delta.case_id}: {delta.baseline_rate} -> {delta.candidate_rate} "
                f"failed={','.join(delta.failed_scorers)}"
            )
    if report.flaky:
        lines.append("changed cases (flaky):")
        for delta in report.flaky:
            lines.append(
                f"  {delta.case_id}: {delta.baseline_rate} -> {delta.candidate_rate}"
            )
    return "\n".join(lines)


def format_comparison_json(report: ComparisonReport) -> str:
    return json.dumps(report.to_dict(), indent=2)


def _changed_table(report: ComparisonReport) -> list[str]:
    changed = report.regressions + report.improvements + report.flaky
    if not changed:
        return ["No changed cases."]
    lines = [
        "| case | kind | baseline | candidate | failed scorers | tags |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for delta in changed:
        failed = ", ".join(delta.failed_scorers) or "-"
        tags = ", ".join(delta.tags) or "-"
        critical = " **critical**" if delta.critical else ""
        lines.append(
            f"| `{delta.case_id}`{critical} | {delta.kind} | {delta.baseline_rate} | "
            f"{delta.candidate_rate} | {failed} | {tags} |"
        )
    return lines


def format_github_comment(report: ComparisonReport) -> str:
    verdict = report.verdict.upper()
    icon = {"PASS": "PASS", "FAIL": "FAIL", "INCONCLUSIVE": "INCONCLUSIVE"}[verdict]
    lines = [
        f"## EvalGate: {icon}",
        "",
        f"Suite `{report.suite}` with {report.cases} cases x {report.repeats} repeats.",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| baseline pass rate | {report.baseline_pass_rate} |",
        f"| candidate pass rate | {report.candidate_pass_rate} |",
        f"| mean paired diff | {report.mean_diff} |",
        f"| {int(report.confidence * 100)}% CI | [{report.ci_low}, {report.ci_high}] |",
        f"| regressions | {len(report.regressions)} |",
        f"| critical failures | {len(report.critical_failures)} |",
        f"| judge calibrated | {bool(report.judge.get('calibrated', False))} |",
        f"| cache | {report.cache.get('hits', 0)} hits / {report.cache.get('misses', 0)} misses |",
        f"| elapsed | {report.elapsed_seconds}s |",
        "",
        "### Reasons",
        "",
    ]
    lines.extend(f"- {reason}" for reason in report.reasons)
    lines.extend(["", "### Changed cases", ""])
    lines.extend(_changed_table(report))
    return "\n".join(lines) + "\n"


def format_comparison(report: ComparisonReport, fmt: str) -> str:
    if fmt == "json":
        return format_comparison_json(report)
    if fmt == "github":
        return format_github_comment(report)
    return format_comparison_text(report)
