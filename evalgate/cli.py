from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cache import ResponseCache
from .llm import make_client
from .report import (
    format_comparison,
    format_run_json,
    format_run_text,
)
from .runner import calibrate_suite, compare_suite, load_cases, run_suite
from .suite import load_suite

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "data" / "suite.yaml"


def _read_prompt(path: str | None, fallback: str) -> str:
    if path:
        return Path(path).read_text(encoding="utf-8")
    return Path(fallback).read_text(encoding="utf-8")


def _cache_for(suite, disabled: bool = False) -> ResponseCache:
    return ResponseCache(
        directory=suite.cache.directory,
        enabled=suite.cache.enabled and not disabled,
    )


def run_command(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    prompt = _read_prompt(args.prompt, suite.prompt)
    client = make_client(suite.model.provider)
    cache = _cache_for(suite, args.no_cache)
    result = run_suite(suite, prompt, client, cache, repeats=args.repeats)
    output = format_run_json(result) if args.format == "json" else format_run_text(result)
    print(output)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    return 0


def compare_command(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    baseline = _read_prompt(args.baseline, suite.prompt)
    candidate = _read_prompt(args.candidate, suite.prompt)
    client = make_client(suite.model.provider)
    cache = _cache_for(suite, args.no_cache)
    report = compare_suite(suite, baseline, candidate, client, cache, repeats=args.repeats)
    output = format_comparison(report, args.format)
    print(output)
    if args.comment_file:
        Path(args.comment_file).write_text(output, encoding="utf-8")
    if args.output:
        Path(args.output).write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
    if args.fail_on_regression and report.verdict == "fail":
        return 1
    return 0


def calibrate_command(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    client = make_client(suite.model.provider)
    report = calibrate_suite(suite, client)
    if report is None:
        print("judge is not enabled or no labels are configured", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.calibrated else 1


def cases_command(args: argparse.Namespace) -> int:
    cases = load_cases(args.dataset)
    print(json.dumps({"cases": len(cases), "ids": [case.id for case in cases]}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalgate", description="Prompt and model regression gate")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run a suite against one prompt")
    run_parser.add_argument("--suite", default=str(SUITE))
    run_parser.add_argument("--prompt", default=None)
    run_parser.add_argument("--repeats", type=int, default=None)
    run_parser.add_argument("--format", choices=["text", "json"], default="text")
    run_parser.add_argument("--output", default=None)
    run_parser.add_argument("--no-cache", action="store_true")
    run_parser.set_defaults(func=run_command)

    compare_parser = subparsers.add_parser("compare", help="compare a candidate prompt with a baseline")
    compare_parser.add_argument("--suite", default=str(SUITE))
    compare_parser.add_argument("--baseline", default=None)
    compare_parser.add_argument("--candidate", default=None)
    compare_parser.add_argument("--repeats", type=int, default=None)
    compare_parser.add_argument("--format", choices=["text", "json", "github"], default="text")
    compare_parser.add_argument("--comment-file", default=None)
    compare_parser.add_argument("--output", default=None)
    compare_parser.add_argument("--fail-on-regression", action="store_true")
    compare_parser.add_argument("--no-cache", action="store_true")
    compare_parser.set_defaults(func=compare_command)

    calibrate_parser = subparsers.add_parser("calibrate", help="calibrate the judge against human labels")
    calibrate_parser.add_argument("--suite", default=str(SUITE))
    calibrate_parser.set_defaults(func=calibrate_command)

    cases_parser = subparsers.add_parser("cases", help="list cases in a dataset")
    cases_parser.add_argument("--dataset", default=str(ROOT / "data" / "tickets.jsonl"))
    cases_parser.set_defaults(func=cases_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
