from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .app import SupportTicketApp
from .cache import ResponseCache
from .judge import CalibrationReport, Judge, calibrate, load_labels
from .models import (
    Case,
    CaseDelta,
    CaseRun,
    CaseSummary,
    ComparisonReport,
    RunResult,
    Score,
)
from .scorers import score_code, score_exact, score_schema
from .stats import mean, paired_verdict
from .suite import Suite

STABLE_HIGH = 0.8
STABLE_LOW = 0.2


def load_cases(path: str | Path) -> list[Case]:
    cases: list[Case] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        tags = tuple(raw.get("tags", ()))
        cases.append(
            Case(
                id=raw["id"],
                input=raw["input"],
                tags=tags,
                expected=dict(raw.get("expected", {})),
                reference=raw.get("reference", ""),
                critical=bool(raw.get("critical", "critical" in tags)),
            )
        )
    return cases


def make_judge(suite: Suite, client: Any) -> Judge | None:
    config = suite.judge
    if not config.enabled:
        return None
    return Judge(client, config.rubric, min_score=config.min_score)


def calibrate_suite(suite: Suite, client: Any) -> CalibrationReport | None:
    config = suite.judge
    if not config.enabled or not config.labels:
        return None
    judge = Judge(client, config.rubric, min_score=config.min_score)
    return calibrate(
        judge,
        load_labels(config.labels),
        calibration_fraction=config.calibration_fraction,
        min_agreement=config.min_agreement,
        min_kappa=config.min_kappa,
    )


def _score_case(
    suite: Suite,
    case: Case,
    output: dict[str, Any],
    judge: Judge | None,
    calibrated: bool,
    params: dict[str, Any],
) -> list[Score]:
    scores: list[Score] = []
    for field in suite.scorers.exact:
        scores.append(score_exact(field, output, case))
    if suite.scorers.schema:
        scores.append(score_schema(suite.scorers.schema, output))
    for name in suite.scorers.code:
        scores.append(score_code(name, output, case))
    if judge is not None:
        scores.append(judge.score_case(case, output, calibrated=calibrated, params=params))
    return scores


def run_suite(
    suite: Suite,
    prompt_text: str,
    client: Any,
    cache: ResponseCache,
    repeats: int | None = None,
    judge: Judge | None = None,
    calibrated: bool = False,
) -> RunResult:
    start = time.perf_counter()
    cases = load_cases(suite.dataset)
    app = SupportTicketApp()
    repeats = repeats or suite.repeats
    calls_before = getattr(client, "calls", 0)
    runs: list[CaseRun] = []

    for case in cases:
        for repeat in range(repeats):
            params = dict(suite.model.params)
            if float(params.get("temperature", 0.0) or 0.0) > 0:
                params["repeat"] = repeat
            output, raw, _ = app.respond(prompt_text, case, client, params, cache)
            scores = _score_case(suite, case, output, judge, calibrated, params)
            blocking = [score for score in scores if score.blocking]
            runs.append(
                CaseRun(
                    case_id=case.id,
                    repeat=repeat,
                    output=output,
                    raw=raw,
                    scores=scores,
                    passed=all(score.passed for score in blocking),
                    blocking_passed=all(score.passed for score in blocking),
                )
            )

    summaries: list[CaseSummary] = []
    for case in cases:
        case_runs = [run for run in runs if run.case_id == case.id]
        passes = sum(1 for run in case_runs if run.blocking_passed)
        failed = sorted(
            {
                score.name
                for run in case_runs
                for score in run.scores
                if score.blocking and not score.passed
            }
        )
        summaries.append(
            CaseSummary(
                case_id=case.id,
                tags=case.tags,
                critical=case.critical,
                repeats=len(case_runs),
                passes=passes,
                pass_rate=round(passes / len(case_runs), 4) if case_runs else 0.0,
                failed_scorers=tuple(failed),
            )
        )

    elapsed = time.perf_counter() - start
    return RunResult(
        suite=suite.name,
        prompt=prompt_text,
        repeats=repeats,
        summaries=summaries,
        pass_rate=round(mean([summary.pass_rate for summary in summaries]), 4),
        elapsed_seconds=round(elapsed, 4),
        cache=cache.stats(),
        model_calls=getattr(client, "calls", 0) - calls_before,
    )


def _classify_case(
    case: Case,
    baseline: CaseSummary,
    candidate: CaseSummary,
) -> CaseDelta | None:
    delta = round(candidate.pass_rate - baseline.pass_rate, 4)
    if delta == 0:
        return None
    if baseline.pass_rate >= STABLE_HIGH and candidate.pass_rate <= STABLE_LOW:
        kind = "regression"
    elif baseline.pass_rate <= STABLE_LOW and candidate.pass_rate >= STABLE_HIGH:
        kind = "improvement"
    else:
        kind = "flaky"
    return CaseDelta(
        case_id=case.id,
        tags=case.tags,
        critical=case.critical,
        baseline_rate=baseline.pass_rate,
        candidate_rate=candidate.pass_rate,
        delta=delta,
        kind=kind,
        failed_scorers=candidate.failed_scorers,
    )


def compare_suite(
    suite: Suite,
    baseline_prompt: str,
    candidate_prompt: str,
    client: Any,
    cache: ResponseCache,
    repeats: int | None = None,
    calibration: CalibrationReport | None = None,
) -> ComparisonReport:
    start = time.perf_counter()
    cases = load_cases(suite.dataset)
    by_id = {case.id: case for case in cases}
    judge = make_judge(suite, client)
    if calibration is None and judge is not None:
        calibration = calibrate_suite(suite, client)
    calibrated = bool(calibration and calibration.calibrated)

    baseline = run_suite(suite, baseline_prompt, client, cache, repeats, judge, calibrated)
    candidate = run_suite(suite, candidate_prompt, client, cache, repeats, judge, calibrated)

    baseline_map = baseline.summary_by_id()
    candidate_map = candidate.summary_by_id()
    deltas: list[CaseDelta] = []
    diffs: list[float] = []
    for case in cases:
        base_summary = baseline_map[case.id]
        cand_summary = candidate_map[case.id]
        diffs.append(cand_summary.pass_rate - base_summary.pass_rate)
        delta = _classify_case(case, base_summary, cand_summary)
        if delta is not None:
            deltas.append(delta)

    regressions = [delta for delta in deltas if delta.kind == "regression"]
    improvements = [delta for delta in deltas if delta.kind == "improvement"]
    flaky = [delta for delta in deltas if delta.kind == "flaky"]
    critical_failures = [
        delta.case_id for delta in regressions if delta.critical or any(tag in suite.critical_tags for tag in delta.tags)
    ]

    threshold = suite.thresholds
    verdict, avg, low, high, reasons = paired_verdict(
        diffs,
        margin=threshold.max_mean_regression,
        confidence=threshold.confidence,
        min_cases=threshold.min_cases,
        repeats=baseline.repeats,
        min_repeats=threshold.min_repeats,
        seed=threshold.seed,
    )
    if critical_failures and verdict != "fail":
        verdict = "fail"
        reasons.append(f"critical case failure: {', '.join(sorted(critical_failures))}")
    elif critical_failures:
        reasons.append(f"critical case failure: {', '.join(sorted(critical_failures))}")

    elapsed = time.perf_counter() - start
    cache_stats = dict(cache.stats())
    return ComparisonReport(
        suite=suite.name,
        baseline=str(suite.path),
        candidate="candidate",
        verdict=verdict,
        reasons=reasons,
        repeats=baseline.repeats,
        cases=len(cases),
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        mean_diff=round(avg, 4),
        ci_low=round(low, 4),
        ci_high=round(high, 4),
        margin=threshold.max_mean_regression,
        confidence=threshold.confidence,
        regressions=regressions,
        improvements=improvements,
        flaky=flaky,
        critical_failures=sorted(critical_failures),
        judge=calibration.to_dict() if calibration else {"enabled": False},
        cache=cache_stats,
        elapsed_seconds=round(elapsed, 4),
    )
