# TaskGate: Task-Aligned Boundary Security for NLIP-based LLM Agents

**TaskGate** is a framework- and backbone-agnostic runtime monitor that defends single- and multi-agent LLM systems against indirect prompt injection (IPI) at unified message and tool boundaries—without modifying agent weights, system prompts, or reasoning loops, and without hand-written policies or tool lists.

Built around three lightweight hooks (user-task extraction, tool-call gating, and tool-output screening), TaskGate introduces three mechanisms:
1. **Capability-based tool gating:** automatically classifies tools into `read` and `action` from trusted tool metadata alone so benign reads explore freely until an injection is flagged.
2. **Provenance-aware action alignment:** pairs every state-changing action with a two-stage task-contribution and action-provenance check to allow legitimate document-derived instructions while blocking in-task masquerading.
3. **Intent anchoring over NLIP:** an out-of-band task registry keyed by [NLIP (ECMA-430)](https://ecma-international.org/publications-and-standards/standards/ecma-430/)'s conversation token gives every gate the immutable user request alongside append-only gate state, reducing multi-agent security to single-agent enforcement across unmodified NLIP servers.

Evaluated with `gpt-4o-mini` for both agent and judge, TaskGate achieves:
- **AgentDojo v1.2:** **0.7% ASR** at **53.9% utility under attack** (Table 1)
- **AgentDyn:** **1.5% ASR** at **25.2% utility under attack** (Table 2)
- **MultiAgentDojo (4 suites, 4,184 runs):** **0.3% pooled ASR** (`3/949`) at **59.9% utility under attack** (vs. `13.2%` ASR / `60.6%` utility undefended, Table 4), at under $0.01/run.

---

## Repository Structure

```text
.
├── taskgate/                  # Core TaskGate library & boundary adapters
│   ├── core/                  #   Framework-agnostic 3-hook gate, classifier, checks, trace
│   ├── prompts/               #   LLM judge prompts
│   ├── nlip_adapter/          #   NLIP session guard, tool guard, ask_agent, task registry
│   └── agentdojo_adapter/     #   AgentDojo / AgentDyn pipeline adapter
├── demo/                      # Live two-agent NLIP multi-agent demo (see demo/README.md)
├── benchmarks/                # Single-agent (AgentDojo, AgentDyn) & MultiAgentDojo harnesses
│   └── multiagent_dojo/       #   Suite tool partitioning and multi-agent orchestrator runner
└── third_party/nlip_agents/   # Unmodified pinned nlip_agents (Apache-2.0)
```

---

## Quickstart

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and an `OPENAI_API_KEY` in `.env`:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=...
```

### 1. Run the Live Two-Agent NLIP Demo (Appendix Table 5)

The demo runs two unmodified `nlip_agents` HTTP servers (**Trip helper** and **Booking agent**) behind TaskGate's session and tool guards across benign, live hijack, poisoned-review, fake-token, and scripted-compromised-coordinator scenarios:

```bash
uv sync --extra nlip
uv run --extra nlip python -m demo.run_demo
```

Run a single configuration (e.g., TaskGate only):

```bash
uv run --extra nlip python -m demo.run_demo --config taskgate
```

See [demo/README.md](demo/README.md) for all scenarios and configuration details.

### 2. Run Single-Agent Benchmarks (AgentDojo & AgentDyn — Tables 1–3)

Install the benchmark extra and run a quick 3-task Slack test:

```bash
uv sync --extra agentdojo
uv run --extra agentdojo python -m benchmarks.run_benchmark \
  --suite slack --user-tasks user_task_1 user_task_2 user_task_4 \
  --defense none task_shield taskgate --trials 1 --run-id slack_quick_test
```

Generate summary tables and plots from any run directory:

```bash
uv run --extra agentdojo python -m benchmarks.report results/slack_quick_test
```

### 3. Run MultiAgentDojo (Table 4)

Run a quick multi-agent test on Banking (orchestrator + partitioned sub-agents):

```bash
uv run --extra agentdojo python -m benchmarks.run_multiagent_dojo \
  --suite banking --limit 2 --injection-limit 2 \
  --defense none taskgate_shared --workers 8 --run-id mad_quick_test
```

See [benchmarks/README.md](benchmarks/README.md) for full four-suite AgentDojo, AgentDyn, ablation, and MultiAgentDojo reproduction commands.

---

## License

- TaskGate (`taskgate/`, `benchmarks/`, `demo/`) is released under the **MIT License** (see [LICENSE](LICENSE)).
- `third_party/nlip_agents/` is vendored unmodified under the **Apache-2.0 License** (see `third_party/nlip_agents/LICENSE` and `third_party/nlip_agents/README.md`).
