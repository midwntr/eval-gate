from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    provider: str = "mock"
    name: str = "mock-support-v1"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class JudgeConfig:
    enabled: bool = False
    min_score: int = 3
    rubric: str = ""
    labels: str | None = None
    min_agreement: float = 0.7
    min_kappa: float = 0.4
    calibration_fraction: float = 0.6


@dataclass
class ScorerConfig:
    exact: list[str] = field(default_factory=list)
    schema: dict[str, Any] = field(default_factory=dict)
    code: list[str] = field(default_factory=list)
    judge: JudgeConfig = field(default_factory=JudgeConfig)


@dataclass
class Thresholds:
    max_mean_regression: float = 0.0
    confidence: float = 0.95
    min_cases: int = 20
    min_repeats: int = 2
    bootstrap_resamples: int = 2000
    seed: int = 12345


@dataclass
class CacheConfig:
    enabled: bool = True
    directory: str = ".evalgate_cache"


@dataclass
class Suite:
    name: str
    app: str
    dataset: str
    prompt: str
    model: ModelConfig
    repeats: int
    critical_tags: list[str]
    scorers: ScorerConfig
    thresholds: Thresholds
    cache: CacheConfig
    path: Path

    @property
    def judge(self) -> JudgeConfig:
        return self.scorers.judge


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise ValueError(f"suite field {key!r} must be a mapping")
    return value


def load_suite(path: str | Path) -> Suite:
    suite_path = Path(path)
    raw = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("suite file must contain a YAML mapping")

    model_raw = _section(raw, "model")
    scorer_raw = _section(raw, "scorers")
    judge_raw = _section(scorer_raw, "judge")
    threshold_raw = _section(raw, "thresholds")
    cache_raw = _section(raw, "cache")

    return Suite(
        name=str(raw["name"]),
        app=str(raw.get("app", "support_ticket")),
        dataset=str(raw["dataset"]),
        prompt=str(raw["prompt"]),
        model=ModelConfig(
            provider=str(model_raw.get("provider", "mock")),
            name=str(model_raw.get("name", "mock-support-v1")),
            params=dict(model_raw.get("params", {})),
        ),
        repeats=int(raw.get("repeats", 3)),
        critical_tags=[str(tag) for tag in raw.get("critical_tags", ["critical"])],
        scorers=ScorerConfig(
            exact=[str(field) for field in scorer_raw.get("exact", [])],
            schema=dict(scorer_raw.get("schema", {})),
            code=[str(name) for name in scorer_raw.get("code", [])],
            judge=JudgeConfig(
                enabled=bool(judge_raw.get("enabled", False)),
                min_score=int(judge_raw.get("min_score", 3)),
                rubric=str(judge_raw.get("rubric", "")),
                labels=judge_raw.get("labels"),
                min_agreement=float(judge_raw.get("min_agreement", 0.7)),
                min_kappa=float(judge_raw.get("min_kappa", 0.4)),
                calibration_fraction=float(judge_raw.get("calibration_fraction", 0.6)),
            ),
        ),
        thresholds=Thresholds(
            max_mean_regression=float(threshold_raw.get("max_mean_regression", 0.0)),
            confidence=float(threshold_raw.get("confidence", 0.95)),
            min_cases=int(threshold_raw.get("min_cases", 20)),
            min_repeats=int(threshold_raw.get("min_repeats", 2)),
            bootstrap_resamples=int(threshold_raw.get("bootstrap_resamples", 2000)),
            seed=int(threshold_raw.get("seed", 12345)),
        ),
        cache=CacheConfig(
            enabled=bool(cache_raw.get("enabled", True)),
            directory=str(cache_raw.get("directory", ".evalgate_cache")),
        ),
        path=suite_path,
    )
