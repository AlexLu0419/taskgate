"""Serve one demo agent over NLIP, guarded or not.

    uv run --extra nlip python -m demo.serve --agent booking --port 8022 --guard on
    uv run --extra nlip python -m demo.serve --agent trip --port 8024 --guard on --peer booking=http://127.0.0.1:8022/nlip/

nlip_agents' session server keeps its configuration in module globals, so each agent runs in its own
process. Traces go to <demo dir>/traces/<scenario>/<agent>.jsonl.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["trip", "booking"], required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--guard", choices=["on", "off"], default="on")
    ap.add_argument("--registry", choices=["on", "off"], default="on")
    ap.add_argument("--peer", action="append", default=[], help="name=url, e.g. booking=http://127.0.0.1:8022/nlip/")
    ap.add_argument("--demo-dir", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--scripted", action="store_true",
                    help="trip only: replace the LLM with a script that falls for the phishing email")
    args = ap.parse_args()

    load_dotenv()
    if args.demo_dir:
        os.environ["TASKGATE_DEMO_DIR"] = args.demo_dir

    import nlip_agents.agents.basic_agent  # noqa: F401 - imported first so quiet_litellm undoes its debug setup
    import uvicorn

    from demo import agents, world
    from taskgate.core import GateConfig, TaskGate, TraceLogger
    from taskgate.nlip_adapter import JsonFileRegistry, gated_manager, quiet_litellm, serve_app

    quiet_litellm()
    logging.basicConfig(level=logging.WARNING)

    def gate_factory() -> TaskGate:
        trace = TraceLogger(Path(world.demo_dir()) / "traces" / world.scenario() / f"{args.agent}.jsonl")
        return TaskGate(GateConfig(read_aware=True, write_check=True), trace=trace)  # the `taskgate` method

    peers = dict(p.split("=", 1) for p in args.peer)
    manager = gated_manager(
        args.agent,
        agents.agent_factory(args.agent, scripted=args.scripted, **({"model": args.model} if args.model else {})),
        agents.TOOLS[args.agent],
        gate_factory=gate_factory if args.guard == "on" else None,
        registry=JsonFileRegistry(Path(world.demo_dir()) / "registry.json"),
        peers=peers,
        use_registry=args.registry == "on",
        require_anchor=args.registry == "on",
    )
    app = serve_app(manager, f"{args.agent.capitalize()}Cookie")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
