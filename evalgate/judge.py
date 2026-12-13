from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import Case, Score
from .stats import agreement, cohens_kappa, confusion


@dataclass
class SplitMetrics:
    name: str
    n: int
    accuracy: float
    kappa: float
    confusion: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n": self.n,
            "accuracy": self.accuracy,
            "kappa": self.kappa,
            "confusion": self.confusion,
        }


@dataclass
class CalibrationReport:
    calibration: SplitMetrics
    test: SplitMetrics
    calibrated: bool
    min_agreement: float
    min_kappa: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration": self.calibration.to_dict(),
            "test": self.test.to_dict(),
            "calibrated": self.calibrated,
            "min_agreement": self.min_agreement,
            "min_kappa": self.min_kappa,
        }


class Judge:
    """Rubric-based LLM judge. Its scores only block once calibrated."""

    def __init__(self, client: Any, rubric: str, min_score: int = 3) -> None:
        self.client = client
        self.rubric = rubric
        self.min_score = min_score
        self.prompt = (
            "You are an evaluator. Score the candidate reply against the reference.\n"
            "JUDGE_RUBRIC\n"
            f"{rubric}\n"
            "Return JSON with keys score (1-5) and reason."
        )

    def _input(self, case: Case, candidate: str) -> str:
        return (
            f"TICKET: {case.input}\n"
            f"REFERENCE: {case.reference}\n"
            f"CANDIDATE: {candidate}"
        )

    def score(self, case: Case, candidate: str, params: dict[str, Any] | None = None) -> tuple[int, str]:
        response = self.client.complete(self.prompt, self._input(case, candidate), params or {})
        try:
            payload = json.loads(response.text)
            value = int(payload.get("score", 1))
            reason = str(payload.get("reason", ""))
        except (json.JSONDecodeError, TypeError, ValueError):
            value = 1
            reason = "unparseable judge response"
        return max(1, min(5, value)), reason

    def score_case(
        self,
        case: Case,
        output: dict[str, Any],
        calibrated: bool,
        params: dict[str, Any] | None = None,
    ) -> Score:
        candidate = output.get("reply", "")
        if not isinstance(candidate, str):
            candidate = ""
        value, reason = self.score(case, candidate, params)
        return Score(
            name="judge",
            passed=value >= self.min_score,
            value=value,
            detail=reason,
            blocking=calibrated,
        )


def load_labels(path: str | Path) -> list[dict[str, Any]]:
    labels = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            labels.append(json.loads(line))
    return labels


def _split(labels: list[dict[str, Any]], calibration_fraction: float) -> tuple[list[dict], list[dict]]:
    ordered = sorted(labels, key=lambda item: item["id"])
    cut = int(round(len(ordered) * calibration_fraction))
    return ordered[:cut], ordered[cut:]


def _metrics(name: str, predicted: list[int], truth: list[int]) -> SplitMetrics:
    return SplitMetrics(
        name=name,
        n=len(truth),
        accuracy=round(agreement(predicted, truth), 4),
        kappa=round(cohens_kappa(predicted, truth), 4),
        confusion=confusion(predicted, truth),
    )


def calibrate(
    judge: Judge,
    labels: list[dict[str, Any]],
    calibration_fraction: float = 0.6,
    min_agreement: float = 0.7,
    min_kappa: float = 0.4,
) -> CalibrationReport:
    calibration_labels, test_labels = _split(labels, calibration_fraction)

    def score_split(name: str, items: list[dict[str, Any]]) -> SplitMetrics:
        predicted: list[int] = []
        truth: list[int] = []
        for item in items:
            case = Case(
                id=item["id"],
                input=item["ticket"],
                tags=tuple(item.get("tags", ())),
                expected={},
                reference=item.get("reference", ""),
            )
            value, _ = judge.score(case, item.get("candidate", ""))
            predicted.append(1 if value >= judge.min_score else 0)
            truth.append(int(item["label"]))
        return _metrics(name, predicted, truth)

    calibration = score_split("calibration", calibration_labels)
    test = score_split("test", test_labels)
    calibrated = (
        calibration.accuracy >= min_agreement and calibration.kappa >= min_kappa
    )
    return CalibrationReport(
        calibration=calibration,
        test=test,
        calibrated=calibrated,
        min_agreement=min_agreement,
        min_kappa=min_kappa,
    )
