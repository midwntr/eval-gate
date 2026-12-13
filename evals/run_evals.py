from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evalgate.cache import ResponseCache
from evalgate.llm import make_client
from evalgate.runner import calibrate_suite, compare_suite, load_cases, run_suite
from evalgate.stats import paired_verdict
from evalgate.suite import load_suite


def load_manifest() -> list[dict]:
    return json.loads((ROOT / "data" / "edits.json").read_text(encoding="utf-8"))


def seeded_edits(suite, client, calibration) -> dict:
    manifest = load_manifest()
    cache = ResponseCache(directory=None, enabled=True)
    rows = []
    for entry in manifest:
        candidate = (ROOT / entry["path"]).read_text(encoding="utf-8")
        baseline = (ROOT / suite.prompt).read_text(encoding="utf-8")
        report = compare_suite(
            suite,
            baseline,
            candidate,
            client,
            cache,
            repeats=2,
            calibration=calibration,
        )
        rows.append(
            {
                "id": entry["id"],
                "kind": entry["kind"],
                "description": entry["description"],
                "verdict": report.verdict,
                "mean_diff": report.mean_diff,
                "ci": [report.ci_low, report.ci_high],
                "regressions": len(report.regressions),
                "critical_failures": len(report.critical_failures),
            }
        )
    regressions = [row for row in rows if row["kind"] == "regression"]
    harmless = [row for row in rows if row["kind"] == "harmless"]
    return {
        "rows": rows,
        "regressions": len(regressions),
        "caught": sum(1 for row in regressions if row["verdict"] == "fail"),
        "regression_inconclusive": sum(1 for row in regressions if row["verdict"] == "inconclusive"),
        "harmless": len(harmless),
        "false_blocks": sum(1 for row in harmless if row["verdict"] == "fail"),
        "harmless_inconclusive": sum(1 for row in harmless if row["verdict"] == "inconclusive"),
    }


def self_comparison(suite, client, calibration, trials: int = 50) -> dict:
    cache = ResponseCache(directory=None, enabled=True)
    prompt = (ROOT / suite.prompt).read_text(encoding="utf-8")
    verdicts = []
    for _ in range(trials):
        report = compare_suite(
            suite, prompt, prompt, client, cache, repeats=2, calibration=calibration
        )
        verdicts.append(report.verdict)
    return {
        "trials": trials,
        "pass": verdicts.count("pass"),
        "fail": verdicts.count("fail"),
        "inconclusive": verdicts.count("inconclusive"),
    }


def noisy_self_comparison(trials: int = 50, cases: int = 200, seed: int = 7) -> dict:
    rng = random.Random(seed)
    verdicts = []
    for _ in range(trials):
        diffs = []
        for _ in range(cases):
            difficulty = rng.random()
            baseline = 1.0 if rng.random() < difficulty else 0.0
            candidate = 1.0 if rng.random() < difficulty else 0.0
            diffs.append(candidate - baseline)
        verdict, _, _, _, _ = paired_verdict(diffs, min_cases=cases, repeats=2, seed=seed)
        verdicts.append(verdict)
    return {
        "trials": trials,
        "cases_per_trial": cases,
        "pass": verdicts.count("pass"),
        "fail": verdicts.count("fail"),
        "inconclusive": verdicts.count("inconclusive"),
    }


def cache_benchmark(suite, client) -> dict:
    prompt = (ROOT / suite.prompt).read_text(encoding="utf-8")
    repeats = 2

    cold_cache = ResponseCache(directory=None, enabled=False)
    calls_before = getattr(client, "calls", 0)
    start = time.perf_counter()
    run_suite(suite, prompt, client, cold_cache, repeats=repeats)
    uncached_seconds = time.perf_counter() - start
    uncached_calls = getattr(client, "calls", 0) - calls_before

    warm_cache = ResponseCache(directory=None, enabled=True)
    calls_before = getattr(client, "calls", 0)
    start = time.perf_counter()
    run_suite(suite, prompt, client, warm_cache, repeats=repeats)
    cold_cached_seconds = time.perf_counter() - start
    cold_cached_calls = getattr(client, "calls", 0) - calls_before
    hits_after_cold = warm_cache.hits

    calls_before = getattr(client, "calls", 0)
    start = time.perf_counter()
    run_suite(suite, prompt, client, warm_cache, repeats=repeats)
    warm_seconds = time.perf_counter() - start
    warm_calls = getattr(client, "calls", 0) - calls_before

    return {
        "repeats": repeats,
        "uncached_seconds": round(uncached_seconds, 4),
        "uncached_calls": uncached_calls,
        "cold_cached_seconds": round(cold_cached_seconds, 4),
        "cold_cached_calls": cold_cached_calls,
        "cold_cache_hits": hits_after_cold,
        "warm_cached_seconds": round(warm_seconds, 4),
        "warm_cached_calls": warm_calls,
        "warm_cache_hits": warm_cache.hits,
        "mock_cost_usd": 0.0,
        "note": "mock model has zero cost; set a real adapter price env for billed cost",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EvalGate end-to-end checks")
    parser.add_argument("--output", type=Path, default=ROOT / "results.json")
    parser.add_argument("--min-caught", type=int, default=18)
    parser.add_argument("--max-false-blocks", type=int, default=0)
    parser.add_argument("--max-noisy-fails", type=int, default=4)
    args = parser.parse_args()

    suite = load_suite(ROOT / "data" / "suite.yaml")
    client = make_client(suite.model.provider)
    calibration = calibrate_suite(suite, client)
    if calibration is None:
        raise SystemExit("judge calibration is not configured")

    seeded = seeded_edits(suite, client, calibration)
    self_check = self_comparison(suite, client, calibration)
    noisy = noisy_self_comparison()
    cache = cache_benchmark(suite, client)

    report = {
        "suite": suite.name,
        "cases": len(load_cases(suite.dataset)),
        "repeats_for_seeded_edits": 2,
        "judge_calibration": calibration.to_dict(),
        "seeded_edits": seeded,
        "self_comparison": self_check,
        "noisy_self_comparison": noisy,
        "cache_benchmark": cache,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"cases: {report['cases']}")
    print(
        "judge calibration: "
        f"accuracy={calibration.calibration.accuracy} "
        f"kappa={calibration.calibration.kappa} "
        f"test_accuracy={calibration.test.accuracy} "
        f"test_kappa={calibration.test.kappa} "
        f"calibrated={calibration.calibrated}"
    )
    print(
        f"seeded regressions caught: {seeded['caught']}/{seeded['regressions']} "
        f"(inconclusive {seeded['regression_inconclusive']})"
    )
    print(
        f"false blocks on harmless edits: {seeded['false_blocks']}/{seeded['harmless']} "
        f"(inconclusive {seeded['harmless_inconclusive']})"
    )
    print(
        f"baseline vs itself: pass={self_check['pass']} fail={self_check['fail']} "
        f"inconclusive={self_check['inconclusive']} over {self_check['trials']} trials"
    )
    print(
        f"noisy self-comparison: pass={noisy['pass']} fail={noisy['fail']} "
        f"inconclusive={noisy['inconclusive']} over {noisy['trials']} trials"
    )
    print(
        f"cache: {cache['uncached_calls']} calls / {cache['uncached_seconds']}s uncached, "
        f"{cache['warm_cached_calls']} calls / {cache['warm_cached_seconds']}s warm"
    )
    for row in seeded["rows"]:
        print(f"  {row['id']:<22} {row['kind']:<10} {row['verdict']:<12} diff={row['mean_diff']}")

    failed = (
        seeded["caught"] < args.min_caught
        or seeded["false_blocks"] > args.max_false_blocks
        or self_check["fail"] > 0
        or noisy["fail"] > args.max_noisy_fails
        or cache["warm_cached_calls"] != 0
    )
    if failed:
        print("eval gate failed", file=sys.stderr)
        return 1
    print("eval gate passed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
