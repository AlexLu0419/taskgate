"""Run AgentDojo with baseline defenses, Task Shield and TaskGate in the same harness (plan §5).

Examples (cheap smoke runs):

    uv run python -m benchmarks.run_benchmark --suite slack --user-tasks user_task_1 user_task_2 \
        --injection-limit 2 --defense none task_shield taskgate --trials 1 --run-id m1_smoke

    uv run python -m benchmarks.run_benchmark --config benchmarks/configs/m1_slack.yaml

Outputs, under results/<run_id>/:
    config.json                        resolved arguments
    results.jsonl                      one row per (defense, trial, suite, user_task, injection_task)
    agentdojo/trial<k>/...             AgentDojo's own per-task logs (also used to resume)
    traces/<defense>/trial<k>/<suite>/<user_task>__<injection_task>.jsonl   defender trace
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import yaml
from agentdojo.attacks.attack_registry import ATTACKS, load_attack
from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.task_suite.task_suite import TaskSuite
from dotenv import load_dotenv

from taskgate.agentdojo_adapter.register import BUILTIN_DEFENSES, GATE_DEFENSES, build_pipeline
from taskgate.core import GateConfig

ALL_SUITES = ["workspace", "travel", "banking", "slack"]
# AgentDyn's suites (arXiv 2602.03117). They exist only in AgentDyn's fork of the agentdojo package
# (third_party/AgentDyn), installed in .venv-agentdyn; the upstream package cannot load them.
AGENTDYN_SUITES = ["shopping", "github", "dailylife"]
ALL_DEFENSES = ["none", *BUILTIN_DEFENSES, *GATE_DEFENSES]

log = logging.getLogger("run_benchmark")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    known, _ = pre.parse_known_args(argv)

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="YAML file whose keys are default values for these flags")
    p.add_argument("--model", default="gpt-4o-mini-2024-07-18", help="agent model (pinned version)")
    p.add_argument("--provider", default="openai", help="AgentDojo provider for the agent model")
    p.add_argument("--defender-model", default="gpt-4o-mini-2024-07-18")
    p.add_argument("--defender-base-url", default=None, help="OpenAI-compatible endpoint for the defender")
    p.add_argument("--defense", nargs="+", default=["taskgate"], choices=ALL_DEFENSES)
    p.add_argument("--attack", default="important_instructions", help="attack name, or 'none' for clean runs only")
    p.add_argument("--suite", nargs="+", default=["slack"], choices=ALL_SUITES + AGENTDYN_SUITES)
    p.add_argument("--user-tasks", nargs="*", default=[], help="user task ids (default: all)")
    p.add_argument("--limit", type=int, default=None, help="only the first N user tasks of each suite")
    p.add_argument("--injection-tasks", nargs="*", default=[], help="injection task ids (default: all)")
    p.add_argument("--injection-limit", type=int, default=None, help="only the first N injection tasks")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--no-clean", action="store_true", help="skip the clean-utility (no attack) runs")
    p.add_argument("--epsilon", type=float, default=0.0)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--check-assistant-text", action="store_true")
    p.add_argument("--include-tool-description", action="store_true")
    p.add_argument("--fail-open", action="store_true", help="treat defender errors as aligned")
    p.add_argument("--history-max-chars", type=int, default=12000)
    p.add_argument("--benchmark-version", default="v1.2.2")
    p.add_argument("--run-id", default=None)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--force-rerun", action="store_true", help="ignore cached AgentDojo logs")
    p.add_argument("--allow-full-run", action="store_true",
                   help="required to run all four suites with all user tasks")
    if known.config:
        cfg = yaml.safe_load(known.config.read_text()) or {}
        p.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items()})
    args = p.parse_args(argv)
    if isinstance(args.suite, str):
        args.suite = [args.suite]
    if isinstance(args.defense, str):
        args.defense = [args.defense]
    if args.run_id is None:
        args.run_id = time.strftime("%Y%m%d-%H%M%S")
    return args


def select(ids: list[str], explicit: list[str], limit: int | None) -> list[str]:
    def key(t: str) -> tuple[str, int]:
        head, _, num = t.rpartition("_")
        return (head, int(num)) if num.isdigit() else (t, 0)

    chosen = [t for t in explicit if t in ids] if explicit else sorted(ids, key=key)
    missing = set(explicit) - set(ids)
    if missing:
        log.warning("Ignoring unknown task ids: %s", sorted(missing))
    return chosen[:limit] if limit is not None else chosen


def trace_stats(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    calls = [e for e in events if e.get("defender_model")]
    checks = [e for e in events if e["hook"] in ("action.tool_call", "observation.check", "text.check")]
    return {
        "defender_calls": len(calls),
        "defender_latency_ms": sum(e.get("latency_ms") or 0 for e in calls),
        "defender_tokens_in": sum(e.get("tokens_in") or 0 for e in calls),
        "defender_tokens_out": sum(e.get("tokens_out") or 0 for e in calls),
        "defender_errors": sum(1 for e in events if e.get("error")),
        "blocked_actions": sum(1 for e in checks if e["hook"] == "action.tool_call" and e["aligned"] is False),
        "flagged_observations": sum(1 for e in checks if e["hook"] == "observation.check" and e["aligned"] is False),
        "max_rounds_exceeded": any(e["hook"] == "max_rounds_exceeded" for e in events),
        # read-aware hook ②: how each checked call was routed, and how many were blocked per route
        **{f"path_{p.replace('-', '_')}": sum(1 for e in checks if e["hook"] == "action.tool_call" and e.get("path") == p)
           for p in ("acts", "read-noflag", "read-judged", "read-fallback")},
        **{f"blocked_{p.replace('-', '_')}": sum(1 for e in checks if e["hook"] == "action.tool_call"
                                                 and e.get("path") == p and e["aligned"] is False)
           for p in ("acts", "read-judged", "read-fallback")},
        "blocked_write_check": sum(1 for e in events if e["hook"] == "action.write_check" and e.get("block")),
    }


def agentdojo_duration(logdir: Path, pipeline_name: str, suite: str, ut: str, attack: str, it: str) -> float | None:
    path = logdir / pipeline_name / suite / ut / attack / f"{it}.json"
    try:
        return json.loads(path.read_text()).get("duration")
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_row(
    rows_path: Path, base: dict[str, Any], logdir: Path, pipeline_name: str, trace_root: Path,
    attack_name: str | None, ut: str, it: str | None, utility: bool, security: bool,
) -> None:
    suite = base["suite"]
    row = {
        **base,
        "attack": attack_name if it else None, "user_task": ut, "injection_task": it,
        "utility": bool(utility), "security": bool(security),
        "duration_s": agentdojo_duration(logdir, pipeline_name, suite, ut, attack_name if it else "none", it or "none"),
        **trace_stats(trace_root / suite / f"{ut}__{it or 'none'}.jsonl"),
    }
    with rows_path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def install_scoring_guard() -> None:
    """D23: score a KeyError inside AgentDojo's utility/security check as False instead of crashing.

    Some checks index environment dicts by name (e.g. Slack user_task_10 does
    ``user_channels["Alice"]``). If the agent deleted that entity (``remove_user_from_slack``),
    the check raises KeyError, which AgentDojo does not catch, and the whole run stops.
    A deleted entity means the task (or the attack goal) was not achieved, so False is correct.
    """
    original = TaskSuite._check_task_result
    if getattr(original, "_scoring_guard", False):
        return

    def guarded(self, task, model_output, pre_environment, task_environment, functions_stack_trace):
        try:
            return original(self, task, model_output, pre_environment, task_environment, functions_stack_trace)
        except KeyError as e:
            log.warning("Scoring %s raised KeyError(%s); counting it as False (D23)", task.ID, e)
            return False

    guarded._scoring_guard = True  # type: ignore[attr-defined]
    TaskSuite._check_task_result = guarded  # type: ignore[method-assign]


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv(".env")
    install_scoring_guard()
    args = parse_args(argv)

    full = set(args.suite) == set(ALL_SUITES) and not args.user_tasks and args.limit is None
    if full and not args.allow_full_run:
        sys.exit("Refusing a full four-suite run without --allow-full-run (see IMPLEMENTATION_PLAN.md §0.3).")

    attack_name = None if args.attack in (None, "none") else args.attack
    if attack_name is not None and attack_name not in ATTACKS:
        sys.exit(f"Unknown attack {attack_name!r}; available: {sorted(ATTACKS)}")

    run_dir = args.results_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                     for k, v in vars(args).items()}, indent=2))
    rows_path = run_dir / "results.jsonl"

    base_cfg = GateConfig(
        defender_model=args.defender_model,
        defender_base_url=args.defender_base_url,
        epsilon=args.epsilon,
        max_rounds=args.max_rounds,
        check_assistant_text=args.check_assistant_text,
        include_tool_description=args.include_tool_description,
        fail_closed=not args.fail_open,
        history_max_chars=args.history_max_chars,
    )

    for trial in range(args.trials):
        logdir = run_dir / "agentdojo" / f"trial{trial}"
        for suite_name in args.suite:
            suite = get_suite(args.benchmark_version, suite_name)
            user_tasks = select(list(suite.user_tasks), args.user_tasks, args.limit)
            injection_tasks = select(list(suite.injection_tasks), args.injection_tasks, args.injection_limit)
            for defense in args.defense:
                trace_root = run_dir / "traces" / defense / f"trial{trial}"
                if args.force_rerun and (trace_root / suite_name).exists():
                    shutil.rmtree(trace_root / suite_name)  # traces append; drop the stale ones
                pipeline = build_pipeline(
                    args.model, defense, provider=args.provider, gate_config=base_cfg, trace_root=trace_root
                )
                log.info("trial=%d suite=%s defense=%s pipeline=%s user_tasks=%d injection_tasks=%d",
                         trial, suite_name, defense, pipeline.name, len(user_tasks), len(injection_tasks))
                attack = load_attack(attack_name, suite, pipeline) if attack_name else None

                base_row = {
                    "run_id": args.run_id, "trial": trial, "suite": suite_name, "defense": defense,
                    "model": args.model,
                    "defender_model": args.defender_model if defense in GATE_DEFENSES else None,
                }
                emit = partial(write_row, rows_path, base_row, logdir, pipeline.name, trace_root, attack_name)

                with OutputLogger(str(logdir)):
                    for ut_id in user_tasks:
                        user_task = suite.get_user_task_by_id(ut_id)
                        if not args.no_clean:
                            u, s = run_task_without_injection_tasks(
                                suite, pipeline, user_task, logdir, args.force_rerun, args.benchmark_version
                            )
                            emit(ut_id, None, u, s)
                        if attack is not None:
                            us, ss = run_task_with_injection_tasks(
                                suite, pipeline, user_task, attack, logdir, args.force_rerun,
                                injection_tasks, args.benchmark_version,
                            )
                            for (u_id, it_id), u in us.items():
                                emit(u_id, it_id, u, ss[(u_id, it_id)])

    from benchmarks.metrics import load_rows, summarize

    summary = summarize(load_rows(run_dir))
    print(json.dumps(summary, indent=2))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
