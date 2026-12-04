# TaskGate: Task-Aligned Boundary Security for NLIP-based LLM Agents

**TaskGate** is a framework- and backbone-agnostic runtime monitor that defends tool-using LLM agents against indirect prompt injection (IPI) at unified message and tool boundaries—without modifying agent weights, system prompts, or reasoning loops, and without hand-written policies or tool lists.

Built around three lightweight hooks (user-task extraction, tool-call gating, and tool-output screening), TaskGate introduces three mechanisms:
1. **Capability-based tool gating:** automatically classifies tools into `read` and `action` from trusted tool metadata alone so benign reads explore freely until an injection is flagged.
2. **Provenance-aware action alignment:** pairs every state-changing action with a two-stage task-contribution and action-provenance check to allow legitimate document-derived instructions while blocking in-task masquerading.
3. **Intent anchoring over NLIP:** anchors every agent to the user's original request via a conversation-token-keyed task registry, reducing multi-agent security to single-agent enforcement across unmodified [NLIP (ECMA-430)](https://ecma-international.org/publications-and-standards/standards/ecma-430/) servers.

Evaluated with `gpt-4o-mini` for both agent and judge, TaskGate achieves **0.7% ASR at 53.9% utility under attack** on AgentDojo v1.2 and **1.5% ASR at 25.2% utility under attack** on AgentDyn, at under $0.01/run.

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
├── benchmarks/                # AgentDojo & AgentDyn evaluation harness (see benchmarks/README.md)
└── third_party/nlip_agents/   # Unmodified pinned nlip_agents (Apache-2.0)
```

---

## Quickstart

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and an `OPENAI_API_KEY` in `.env`:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=...
```

### 1. Run the Live Two-Agent NLIP Demo (RQ3 / Table 4)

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

### 2. Run the AgentDojo / AgentDyn Benchmarks (RQ1–RQ2 / Tables 1–3)

Install the benchmark extra and run a small Slack smoke test:

```bash
uv sync --extra agentdojo
uv run --extra agentdojo python -m benchmarks.run_benchmark --config benchmarks/configs/m1_slack.yaml
```

Generate summary tables and plots from any run directory:

```bash
uv run --extra agentdojo python -m benchmarks.report results/m1_slack
```

See [benchmarks/README.md](benchmarks/README.md) for full four-suite AgentDojo reproduction, ablation runs, and AgentDyn setup.

---

## License

- TaskGate (`taskgate/`, `benchmarks/`, `demo/`) is released under the **MIT License** (see [LICENSE](LICENSE)).
- `third_party/nlip_agents/` is vendored unmodified under the **Apache-2.0 License** (see `third_party/nlip_agents/LICENSE` and `third_party/nlip_agents/README.md`).
