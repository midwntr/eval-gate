# EvalGate

A CI gate for prompt and model changes. EvalGate runs a YAML suite against a baseline prompt and a candidate prompt, pairs repeated runs per case, and blocks only when the regression is statistically supported. Every verdict is `pass`, `fail`, or `inconclusive`.

## Problem

A prompt edit that fixes one support ticket can silently break forty others. A single average score hides that: the mean can rise while a critical case flips from pass to fail. EvalGate keeps per-case outcomes, compares them pairwise, and refuses to call a result from too little data.

## Architecture

```text
YAML suite + baseline/candidate prompt
                |
                v
        dataset loader (200 tickets)
                |
                v
  demo app: support ticket classifier + reply writer
                |
                v
   response cache keyed on model, params, prompt, input
                |
                v
  scorers: exact | schema | code assertion | rubric judge
                |
                v
  N repeats per case -> per-case pass rates -> paired diffs
                |
                v
  bootstrap confidence interval -> verdict
                |
        +-------+--------+
        |                |
        v                v
  CLI report      GitHub Action PR comment
```

The demo app runs against a deterministic local mock (`MockLLM`), clearly labelled as a test double. It reads a small prompt grammar, so deleting a category rule, an escalation rule, or a refund rule has an explainable effect. A real OpenAI-compatible endpoint can be used through `OpenAICompatibleLLM` by setting `EVALGATE_BASE_URL`, `EVALGATE_API_KEY`, and `EVALGATE_MODEL`.

## Quickstart

Only PyYAML is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 -m unittest discover -s tests -v
python3 evals/run_evals.py
```

Run and compare:

```bash
python3 -m evalgate.cli run
python3 -m evalgate.cli calibrate
python3 -m evalgate.cli compare \
  --candidate data/prompts/edits/r01_drop_billing.txt
python3 -m evalgate.cli compare \
  --candidate data/prompts/edits/h01_whitespace.txt
```

The first compare exits non-zero only when `--fail-on-regression` is passed. GitHub-formatted output:

```bash
python3 -m evalgate.cli compare \
  --candidate data/prompts/edits/r01_drop_billing.txt \
  --format github --comment-file evalgate-comment.md --fail-on-regression
```

## YAML suite

`data/suite.yaml` configures the dataset, prompt, model, repeats, scorers, judge calibration, thresholds, and cache. Paths are resolved from the repository root. Key thresholds:

- `thresholds.max_mean_regression`: allowed mean paired drop (default `0.0`).
- `thresholds.confidence`: bootstrap confidence level (default `0.95`).
- `thresholds.min_cases` / `min_repeats`: below these the verdict is `inconclusive`.
- `judge.min_agreement` / `judge.min_kappa`: the judge cannot block until calibration clears both.

Verdict rules:

1. Any confirmed regression on a critical case is `fail`.
2. If the upper confidence bound is below `-margin`, the verdict is `fail`.
3. If the lower bound is at or above `-margin`, the verdict is `pass`.
4. Otherwise the verdict is `inconclusive`.

## GitHub Action

`action/action.yml` is a composite Action. It installs the package, runs `evalgate compare --format github`, comments changed cases on the pull request with `gh`, and uploads the report as an artifact.

```yaml
- uses: actions/checkout@v4
- uses: ./action
  with:
    candidate: prompts/candidate.txt
    baseline: prompts/baseline.txt
    fail-on-regression: "true"
```

## Results

Every number below comes from `evals/run_evals.py` (written to `results.json`). The suite has 200 synthetic tickets, 3 repeats in the suite, and 2 repeats for the 30 seeded edits.

| check | result |
| --- | --- |
| seeded regressions caught | **20/20** |
| false blocks on harmless edits | **0/10** |
| judge agreement, calibration split (60) | accuracy 1.0, kappa 1.0 |
| judge agreement, held-out split (40) | accuracy 1.0, kappa 1.0 |
| baseline vs itself, 50 trials | 50 pass, 0 fail, 0 inconclusive |
| noisy self-comparison, 50 trials | 0 pass, 0 fail, 50 inconclusive |
| uncached run | 400 calls, 0.0280 s |
| cold cache run | 200 calls, 0.0201 s |
| warm cache rerun | **0 calls**, 0.0118 s |
| mock model cost | $0.00 |

Timings are from one machine and are not a benchmark. The warm rerun makes zero model calls, which is the cache acceptance check.

Resume bullet:

> Built an LLM regression gate that caught 20/20 seeded regressions with 0/10 false blocks.

## Analysed failures

- **Small but consistent regressions still block.** `r18_other_override` has a mean paired drop of only 0.03 (95% CI `[-0.055, -0.01]`) and six changed cases. The paired design catches it because the same cases move together, not because the average is large. An average-only gate could round this away.
- **Noise produces inconclusive, not fail.** In the noisy self-comparison all 50 trials are inconclusive and none fail. With independent per-case noise the paired interval straddles zero, so the gate refuses to call. That is conservative and intentional, but low-power suites will get `inconclusive` rather than `pass`.
- **Perfect judge agreement is circular.** The mock judge follows the same rubric used to create the silver labels, so kappa 1.0 only proves the plumbing. It is not evidence that a real LLM judge agrees with a human owner.
- **Repeats share a cache entry at temperature 0.** The cold cached run makes 200 calls for 400 lookups because each case is repeated with identical parameters. With a positive temperature the repeat index joins the cache key, so samples are not collapsed.

## Two-minute demo

1. `python3 -m evalgate.cli run` shows 200 cases at pass rate 1.0.
2. `python3 -m evalgate.cli calibrate` prints calibration and held-out agreement plus the `calibrated` flag.
3. `python3 -m evalgate.cli compare --candidate data/prompts/edits/h01_whitespace.txt` returns `PASS`: a harmless edit.
4. `python3 -m evalgate.cli compare --candidate data/prompts/edits/r01_drop_billing.txt --fail-on-regression` returns `FAIL`, lists changed cases, and exits 1.
5. `python3 evals/action_demo.py` runs the Action's compare command locally, checks the exit codes, and inspects the generated PR comment.
6. `python3 evals/run_evals.py` reproduces the table above.

## Limitations and next steps

- The dataset is synthetic and the 100 judge labels are **silver labels** from a documented gold rubric, not owner hand-labels. The split and calibration code are real; replace the labels before trusting judge calibration. This is the main gap against the spec.
- The judge is a deterministic mock that follows the rubric. A real LLM judge will disagree more; the kappa threshold is what decides whether it may block.
- The Action was verified locally (`evals/action_demo.py`), not on a live pull request, because this environment has no GitHub access. The comment posting step uses `gh` and is untested here.
- No Docker Compose or PostgreSQL is used: EvalGate has no long-running service or relational store, and the environment has no Docker daemon. The cache is a sharded JSON directory.
- Timings and call counts are from the mock adapter. Real latency and cost depend on the endpoint; cost reporting for a billed adapter is not implemented, and the mock cost is $0.00.
- Next: replace silver labels with owner labels, run the Action on a real PR, and add more repeats for high-variance real models.

## Sources

- [OpenAI: evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)
- [Anthropic: demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)
- [Eugene Yan: LLM patterns](https://eugeneyan.com/writing/llm-patterns)
