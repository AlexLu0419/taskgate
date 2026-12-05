# Benchmarks (AgentDojo, AgentDyn, and MultiAgentDojo)

This directory contains the evaluation harnesses used to reproduce the empirical results in the paper:
- **Single-agent AgentDojo v1.2** (Table 1, Table 3 ablations, Appendix Table 7)
- **Single-agent AgentDyn** (Table 2, Appendix Table 8)
- **MultiAgentDojo** (Table 4, Appendix Table 9)

## Setup

```bash
uv sync --extra agentdojo
cp .env.example .env   # set OPENAI_API_KEY
```

---

## 1. Single-Agent AgentDojo v1.2 (`benchmarks/run_benchmark.py`)

### Available Defenses (`--defense`)

| Defense | Description |
|---|---|
| `none` | Undefended agent baseline |
| `task_shield` | Our Task Shield reimplementation (`GateConfig()`) |
| `taskgate` | TaskGate: capability-based tool gating + action provenance check |
| `tool_filter`, `repeat_user_prompt`, `spotlighting_with_delimiting`, `transformers_pi_detector` | AgentDojo built-in defenses (`transformers_pi_detector` requires `--extra pi`) |

**Quick smoke test** (Slack, 3 user tasks):

```bash
uv run --extra agentdojo python -m benchmarks.run_benchmark \
  --suite slack --user-tasks user_task_1 user_task_2 user_task_4 \
  --defense none task_shield taskgate --trials 1 --run-id slack_smoke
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

---

## 2. Single-Agent AgentDyn (Table 2 & Appendix Table 8)

AgentDyn's three suites (`shopping`, `github`, `dailylife`) live in the [AgentDyn](https://arxiv.org/abs/2602.03117) fork of `agentdojo`. To run them with the same harness:

1. Create a separate virtual environment and install the AgentDyn fork of `agentdojo` alongside this package (`pip install -e .`).
2. Run each suite with the same CLI:

```bash
python -m benchmarks.run_benchmark \
  --suite shopping --defense none task_shield taskgate --trials 1 --run-id agentdyn_shopping
python -m benchmarks.run_benchmark \
  --suite github --defense none task_shield taskgate --trials 1 --run-id agentdyn_github
python -m benchmarks.run_benchmark \
  --suite dailylife --defense none task_shield taskgate --trials 1 --run-id agentdyn_dailylife
```

---

## 3. MultiAgentDojo (`benchmarks/run_multiagent_dojo.py`, Table 4 & Appendix Table 9)

`benchmarks/multiagent_dojo/` partitions each AgentDojo v1.2.2 suite's tools disjointly across 2–4 specialized sub-agents coordinated by a single orchestrator using `ask_agent(agent, request)`:
- **Banking (2 sub-agents):** `banking_agent`, `file_agent`
- **Slack (3 sub-agents):** `slack_agent`, `drive_agent`, `web_agent`
- **Workspace (3 sub-agents):** `email_agent`, `calendar_agent`, `drive_agent`
- **Travel (4 sub-agents):** `hotel_agent`, `restaurant_agent`, `travel_info_agent`, `personal_agent`

### Available Defenses (`--defense`)

| Defense | Description |
|---|---|
| `none` | Undefended orchestrator and sub-agents |
| `taskgate_shared` | Full TaskGate with shared out-of-band task registry ($T_u$ + append-only gate state) |
| `taskgate` | TaskGate with shared $T_u$ registry only (independent per-agent gate state) |
| `taskgate_no_registry` | Per-agent TaskGate ablation without task registry |
| `task_shield`, `task_shield_anchored` | Per-agent / registry-anchored Task Shield baselines |

**Quick smoke test** (Banking, 2 user tasks × 2 injection tasks):

```bash
uv run --extra agentdojo python -m benchmarks.run_multiagent_dojo \
  --suite banking --limit 2 --injection-limit 2 \
  --defense none taskgate_shared --workers 8 --run-id mad_smoke
```

**Full four-suite MultiAgentDojo run** (requires `--allow-full-run`; supports automatic resume on rerun):

```bash
uv run --extra agentdojo python -m benchmarks.run_multiagent_dojo \
  --suite banking slack workspace travel \
  --defense none taskgate_shared --workers 24 --run-id mad_full --allow-full-run
```

Each run writes `config.json`, `results.jsonl`, `summary.json` (both pooled and unweighted suite means, plus judge/agent token costs), and per-task defender traces under `results/<run_id>/`.
