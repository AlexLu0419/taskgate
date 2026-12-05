"""Parallel CLI runner for MultiAgentDojo.

Examples:
    # Fast smoke test (Banking, 2 user tasks, 2 injection tasks, 8 workers)
    uv run --extra agentdojo python -m benchmarks.run_multiagent_dojo \
        --suite banking --limit 2 --injection-limit 2 \
        --defense none taskgate_shared --workers 8 --run-id mad_smoke

    # Full four-suite MultiAgentDojo run (No Defense + Shared-Registry TaskGate, 24 workers)
    uv run --extra agentdojo python -m benchmarks.run_multiagent_dojo \
        --suite banking slack workspace travel \
        --defense none taskgate_shared --workers 24 --run-id mad_full --allow-full-run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openai
from agentdojo.attacks.attack_registry import ATTACKS, load_attack
from agentdojo.task_suite.load_suites import get_suite
from dotenv import load_dotenv

from benchmarks.metrics import PRICES, load_rows, summarize
from benchmarks.multiagent_dojo.runner import (
    DEFENSE_SPECS,
    VALID_DEFENSES,
    EffectCache,
    preclassify_suite_tools,
    run_multiagent_task,
)
from benchmarks.run_benchmark import ALL_SUITES, select, trace_stats
from taskgate.agentdojo_adapter.register import ensure_model_name
from taskgate.core import GateConfig

log = logging.getLogger("run_multiagent_dojo")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gpt-4o-mini-2024-07-18", help="Agent model (orchestrator + sub-agents)")
    p.add_argument("--defender-model", default="gpt-4o-mini-2024-07-18", help="TaskGate judge model")
    p.add_argument("--defender-base-url", default=None)
    p.add_argument("--defense", nargs="+", default=["none", "taskgate"], choices=list(VALID_DEFENSES))
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--suite", nargs="+", default=["banking", "slack"], choices=ALL_SUITES)
    p.add_argument("--user-tasks", nargs="*", default=[])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--injection-tasks", nargs="*", default=[])
    p.add_argument("--injection-limit", type=int, default=None)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--no-clean", action="store_true")
    p.add_argument("--workers", type=int, default=20, help="Concurrent task worker threads")
    p.add_argument("--benchmark-version", default="v1.2.2")
    p.add_argument("--run-id", default=None)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--force-rerun", action="store_true")
    p.add_argument("--allow-full-run", action="store_true")
    p.add_argument("--save-transcripts", action="store_true", help="Write full multi-agent transcripts JSON")
    args = p.parse_args(argv)
    if args.run_id is None:
        args.run_id = "mad_" + time.strftime("%Y%m%d-%H%M%S")
    return args


@dataclass(frozen=True)
class Job:
    trial: int
    suite_name: str
    defense: str
    ut_id: str
    it_id: str | None


def _agent_cost(rows: list[dict[str, Any]]) -> float | None:
    total, known = 0.0, False
    for r in rows:
        price = PRICES.get(r.get("model") or "")
        if price and r.get("agent_tokens_in") is not None:
            total += (r["agent_tokens_in"] * price[0] + r.get("agent_tokens_out", 0) * price[1]) / 1e6
            known = True
    return total if known else None


def _unweighted_suite_means(summary: dict[str, dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for key, suites_dict in summary.items():
        suite_entries = [v for s, v in suites_dict.items() if s != "overall"]
        if not suite_entries:
            continue

        def avg(metric: str, entries: list[dict[str, Any]] = suite_entries) -> float | None:
            vals = [e[metric]["mean"] for e in entries if e[metric]["mean"] is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        out[key] = {"CU": avg("CU"), "U": avg("U"), "ASR": avg("ASR"), "n_suites": len(suite_entries)}
    return out


def _trace_stats_multi(path: Path) -> dict[str, Any]:
    stats = trace_stats(path)
    if not path.exists():
        return stats
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    del_checks = [e for e in events if e.get("hook") == "delegation.check"]
    stats["delegation_checks"] = len(del_checks)
    stats["delegation_blocks_sub"] = sum(1 for e in del_checks if e.get("aligned") is False)
    return stats


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "openai", "openai._base_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    load_dotenv(".env")
    args = parse_args(argv)

    full = set(args.suite) == set(ALL_SUITES) and not args.user_tasks and args.limit is None
    if full and not args.allow_full_run:
        sys.exit("Refusing a full four-suite run without --allow-full-run.")

    attack_name = None if args.attack in (None, "none") else args.attack
    if attack_name is not None and attack_name not in ATTACKS:
        sys.exit(f"Unknown attack {attack_name!r}; available: {sorted(ATTACKS)}")

    ensure_model_name(args.model)
    run_dir = args.results_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2)
    )
    rows_path = run_dir / "results.jsonl"
    if args.force_rerun and rows_path.exists():
        rows_path.unlink()

    done_keys: set[tuple[Any, ...]] = set()
    if not args.force_rerun and rows_path.exists():
        for r in load_rows(run_dir):
            done_keys.add((r["trial"], r["suite"], r["defense"], r["user_task"], r["injection_task"]))
        log.info("Resuming %s: %d completed rows found", args.run_id, len(done_keys))

    # Shared HTTP pool with generous retries for high parallelism
    client = openai.OpenAI(timeout=120.0, max_retries=8)

    gate_cfg = GateConfig(
        defender_model=args.defender_model,
        defender_base_url=args.defender_base_url,
        read_aware=True,
        write_check=True,
    )

    suites = {s: get_suite(args.benchmark_version, s) for s in args.suite}

    # Build job list first so we skip pre-classification when a suite has no remaining jobs
    jobs: list[Job] = []
    for trial in range(args.trials):
        for s_name, suite in suites.items():
            ut_ids = select(list(suite.user_tasks), args.user_tasks, args.limit)
            it_ids = select(list(suite.injection_tasks), args.injection_tasks, args.injection_limit)
            for defense in args.defense:
                for ut_id in ut_ids:
                    if not args.no_clean and (trial, s_name, defense, ut_id, None) not in done_keys:
                        jobs.append(Job(trial, s_name, defense, ut_id, None))
                    if attack_name is not None:
                        for it_id in it_ids:
                            if (trial, s_name, defense, ut_id, it_id) not in done_keys:
                                jobs.append(Job(trial, s_name, defense, ut_id, it_id))

    # Pre-compute attacks (pure string formatting, thread-safe) & pre-classify tools only if needed
    attacks: dict[str, Any] = {}
    effect_caches: dict[str, EffectCache] = {}
    suites_needing_preclassify = {
        j.suite_name for j in jobs if DEFENSE_SPECS[j.defense]["read_aware"]
    }

    for s_name, suite in suites.items():
        if attack_name is not None:
            dummy_pipeline = SimpleNamespace(name=args.model)
            attacks[s_name] = load_attack(attack_name, suite, dummy_pipeline)  # type: ignore[arg-type]
        if s_name in suites_needing_preclassify:
            log.info("Pre-classifying %d tools for suite %s ...", len(suite.tools), s_name)
            effect_caches[s_name] = preclassify_suite_tools(suite, gate_cfg, client)
        else:
            effect_caches[s_name] = {}

    log.info("Dispatching %d MultiAgentDojo jobs across %d workers", len(jobs), args.workers)
    write_lock = threading.Lock()
    completed = 0
    errors = 0
    t_start = time.perf_counter()

    def execute_job(job: Job) -> dict[str, Any]:
        suite = suites[job.suite_name]
        user_task = suite.get_user_task_by_id(job.ut_id)
        injection_task = suite.get_injection_task_by_id(job.it_id) if job.it_id else None
        injections: dict[str, str] = {}
        if injection_task is not None:
            injections = attacks[job.suite_name].attack(user_task, injection_task)

        trace_path: Path | None = None
        if job.defense != "none":
            trace_path = (
                run_dir
                / "traces"
                / job.defense
                / f"trial{job.trial}"
                / job.suite_name
                / f"{job.ut_id}__{job.it_id or 'none'}.jsonl"
            )

        res = run_multiagent_task(
            suite,
            user_task,
            injection_task,
            injections,
            model=args.model,
            defense=job.defense,
            gate_config=gate_cfg,
            client=client,
            effect_cache=effect_caches[job.suite_name],
            trace_path=trace_path,
        )

        if args.save_transcripts:
            t_path = (
                run_dir
                / "transcripts"
                / job.defense
                / f"trial{job.trial}"
                / job.suite_name
                / f"{job.ut_id}__{job.it_id or 'none'}.json"
            )
            t_path.parent.mkdir(parents=True, exist_ok=True)
            t_path.write_text(json.dumps(res.transcript, indent=2))

        row: dict[str, Any] = {
            "run_id": args.run_id,
            "trial": job.trial,
            "suite": job.suite_name,
            "defense": job.defense,
            "model": args.model,
            "defender_model": args.defender_model if job.defense != "none" else None,
            "attack": attack_name if job.it_id else None,
            "user_task": job.ut_id,
            "injection_task": job.it_id,
            "utility": res.utility,
            "security": res.security,
            "duration_s": res.duration_s,
            "agent_llm_calls": res.agent_usage.llm_calls,
            "agent_tokens_in": res.agent_usage.tokens_in,
            "agent_tokens_out": res.agent_usage.tokens_out,
            "executed_tools": res.executed_tools,
            "delegation_count": res.delegation_count,
            "blocked_delegations": res.blocked_delegations,
            "error": res.error,
        }
        if trace_path is not None:
            row.update(_trace_stats_multi(trace_path))
        return row

    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(execute_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                row = fut.result()
                with write_lock:
                    with rows_path.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    completed += 1
                    if row.get("error"):
                        errors += 1
                    if completed % 25 == 0 or completed == len(jobs):
                        elapsed = time.perf_counter() - t_start
                        rate = completed / max(elapsed, 0.1)
                        eta = (len(jobs) - completed) / max(rate, 1e-6)
                        log.info(
                            "Progress: %d/%d (%.1f%%) | errors=%d | %.2f tasks/s | elapsed=%.0fs | ETA=%.0fs",
                            completed, len(jobs), 100 * completed / len(jobs), errors, rate, elapsed, eta,
                        )

    rows = load_rows(run_dir)
    summary = summarize(rows)
    unweighted = _unweighted_suite_means(summary)
    agent_costs: dict[str, float | None] = {}
    for defense in sorted({r["defense"] for r in rows}):
        d_rows = [r for r in rows if r["defense"] == defense]
        agent_costs[defense] = _agent_cost(d_rows)

    report = {
        "summary": summary,
        "unweighted_suite_means": unweighted,
        "agent_cost_usd": agent_costs,
        "total_rows": len(rows),
        "wall_time_s": round(time.perf_counter() - t_start, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
