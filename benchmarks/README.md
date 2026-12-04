# Benchmarks (AgentDojo & AgentDyn)

This directory contains the evaluation harness used to reproduce the single-agent results in the paper (Tables 1, 2, 3, 5, and 6).

## Setup

```bash
uv sync --extra agentdojo
cp .env.example .env   # set OPENAI_API_KEY
```

## Available Defenses (`--defense`)

| Defense | Description |
|---|---|
| `none` | Undefended agent baseline |
| `task_shield` | Our Task Shield reimplementation (`GateConfig()`) |
| `taskgate` | TaskGate: capability-based tool gating + action provenance check |
| `tool_filter`, `repeat_user_prompt`, `spotlighting_with_delimiting`, `transformers_pi_detector` | AgentDojo built-in defenses (`transformers_pi_detector` requires `--extra pi`) |

## AgentDojo v1.2 (Tables 1, 3, and 5)

**Quick smoke test** (Slack, 3 user tasks):

```bash
uv run --extra agentdojo python -m benchmarks.run_benchmark --config benchmarks/configs/m1_slack.yaml
```

**Single-suite run** (e.g., Banking or Slack):

```bash
uv run --extra agentdojo python -m benchmarks.run_benchmark \
  --suite banking --defense none task_shield taskgate \
  --trials 1 --run-id banking_eval
```

**Full four-suite run** (Workspace, Travel, Banking, Slack — requires `--allow-full-run`):

```bash
uv run --extra agentdojo python -m benchmarks.run_benchmark \
  --suite workspace travel banking slack \
  --defense none task_shield taskgate \
  --trials 1 --run-id agentdojo_full --allow-full-run
```

**Build summary tables and plots:**

```bash
uv run --extra agentdojo python -m benchmarks.report results/agentdojo_full
```

Each run writes `config.json`, `results.jsonl`, `summary.json`, AgentDojo logs (for resuming interrupted runs), and per-task defender JSONL traces under `results/<run_id>/`.

## AgentDyn (Tables 2 and 6)

AgentDyn's three suites (`shopping`, `github`, `dailylife`) live in the [AgentDyn](https://arxiv.org/abs/2602.03117) fork of `agentdojo`. To run them with the same harness:

1. Create a separate virtual environment and install the AgentDyn fork of `agentdojo` alongside this package (`pip install -e .`).
2. Run each suite with the same CLI:

```bash
python -m benchmarks.run_benchmark \
  --suite shopping --defense taskgate --trials 1 --run-id agentdyn_shopping
python -m benchmarks.run_benchmark \
  --suite github --defense taskgate --trials 1 --run-id agentdyn_github
python -m benchmarks.run_benchmark \
  --suite dailylife --defense taskgate --trials 1 --run-id agentdyn_dailylife
```
