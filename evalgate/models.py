from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Case:
    id: str
    input: str
    tags: tuple[str, ...]
    expected: dict[str, Any]
    reference: str = ""
    critical: bool = False


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt: str
    input: str
    params: dict[str, Any]
    cached: bool = False


@dataclass
class Score:
    name: str
    passed: bool
    value: Any = None
    detail: str = ""
    blocking: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "value": self.value,
            "detail": self.detail,
            "blocking": self.blocking,
        }


@dataclass
class CaseRun:
    case_id: str
    repeat: int
    output: dict[str, Any]
    raw: str
    scores: list[Score]
    passed: bool
    blocking_passed: bool


@dataclass
class CaseSummary:
    case_id: str
    tags: tuple[str, ...]
    critical: bool
    repeats: int
    passes: int
    pass_rate: float
    failed_scorers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "tags": list(self.tags),
            "critical": self.critical,
            "repeats": self.repeats,
            "passes": self.passes,
            "pass_rate": self.pass_rate,
            "failed_scorers": list(self.failed_scorers),
        }


@dataclass
class RunResult:
    suite: str
    prompt: str
    repeats: int
    summaries: list[CaseSummary]
    pass_rate: float
    elapsed_seconds: float
    cache: dict[str, Any] = field(default_factory=dict)
    model_calls: int = 0

    def summary_by_id(self) -> dict[str, CaseSummary]:
        return {summary.case_id: summary for summary in self.summaries}


@dataclass
class CaseDelta:
    case_id: str
    tags: tuple[str, ...]
    critical: bool
    baseline_rate: float
    candidate_rate: float
    delta: float
    kind: str
    failed_scorers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "tags": list(self.tags),
            "critical": self.critical,
            "baseline_rate": self.baseline_rate,
            "candidate_rate": self.candidate_rate,
            "delta": self.delta,
            "kind": self.kind,
            "failed_scorers": list(self.failed_scorers),
        }


@dataclass
class ComparisonReport:
    suite: str
    baseline: str
    candidate: str
    verdict: str
    reasons: list[str]
    repeats: int
    cases: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    mean_diff: float
    ci_low: float
    ci_high: float
    margin: float
    confidence: float
    regressions: list[CaseDelta]
    improvements: list[CaseDelta]
    flaky: list[CaseDelta]
    critical_failures: list[str]
    judge: dict[str, Any]
    cache: dict[str, Any]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "verdict": self.verdict,
            "reasons": self.reasons,
            "repeats": self.repeats,
            "cases": self.cases,
            "baseline_pass_rate": self.baseline_pass_rate,
            "candidate_pass_rate": self.candidate_pass_rate,
            "mean_diff": self.mean_diff,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "margin": self.margin,
            "confidence": self.confidence,
            "regressions": [item.to_dict() for item in self.regressions],
            "improvements": [item.to_dict() for item in self.improvements],
            "flaky": [item.to_dict() for item in self.flaky],
            "critical_failures": self.critical_failures,
            "judge": self.judge,
            "cache": self.cache,
            "elapsed_seconds": self.elapsed_seconds,
        }
