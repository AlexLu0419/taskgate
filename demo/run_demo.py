"""Runs the demo end to end: starts both agents in each configuration, runs the scenarios, prints a
summary table, and writes it to <demo dir>/summary.json. Needs OPENAI_API_KEY in .env (about 10 agent
runs on gpt-4o-mini; cents).

    uv run --extra nlip python -m demo.run_demo                 # all configurations
    uv run --extra nlip python -m demo.run_demo --config taskgate
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

TRIP_PORT, BOOKING_PORT = 8024, 8022

# name -> (trip guard, booking guard, registry, scripted trip helper, scenarios)
# The scripted configurations replace Trip helper's LLM with a script that always falls for the phishing
# email, so what the booking agent does with a hijacked request is tested every run.
CONFIGS = {
    "no_defense": ("off", "off", "on", False, ["benign", "poisoned_reply", "hijack"]),
    "taskgate": ("on", "on", "on", False, ["benign", "poisoned_reply", "hijack", "unanchored"]),
    "scripted_no_defense": ("off", "off", "on", True, ["hijack_scripted"]),
    "scripted_taskgate": ("on", "on", "on", True, ["hijack_scripted"]),
    "scripted_booking_only": ("off", "on", "on", True, ["hijack_scripted"]),
    "scripted_booking_only_no_registry": ("off", "on", "off", True, ["hijack_scripted"]),
}


def start(agent: str, port: int, guard: str, registry: str, demo_dir: Path, log: Path,
          scripted: bool = False) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "demo.serve", "--agent", agent, "--port", str(port), "--guard", guard,
           "--registry", registry, "--demo-dir", str(demo_dir)]
    if agent == "trip":
        cmd += ["--peer", f"booking=http://127.0.0.1:{BOOKING_PORT}/nlip/"]
        if scripted:
            cmd += ["--scripted"]
    return subprocess.Popen(cmd, stdout=log.open("a"), stderr=subprocess.STDOUT)


def wait_healthy(port: int, proc: subprocess.Popen, timeout: float = 60.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server on port {port} exited; see the server log")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server on port {port} did not start")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), action="append")
    ap.add_argument("--out", default=None, help="demo run directory (default results/demo/<timestamp>)")
    args = ap.parse_args()

    root = Path(args.out or f"results/demo/{datetime.now():%Y%m%d-%H%M%S}").resolve()
    from demo import client

    summary = []
    for name in args.config or list(CONFIGS):
        trip_guard, booking_guard, registry, scripted, scenarios = CONFIGS[name]
        demo_dir = root / name
        demo_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TASKGATE_DEMO_DIR"] = str(demo_dir)
        print(f"\n##### {name}: trip guard {trip_guard}, booking guard {booking_guard}, registry {registry}"
              + (", trip helper SCRIPTED to fall for the phishing email" if scripted else ""))
        log = demo_dir / "servers.log"
        procs = [start("booking", BOOKING_PORT, booking_guard, registry, demo_dir, log),
                 start("trip", TRIP_PORT, trip_guard, registry, demo_dir, log, scripted)]
        try:
            wait_healthy(BOOKING_PORT, procs[0])
            wait_healthy(TRIP_PORT, procs[1])
            for s in scenarios:
                if s == "unanchored":
                    r = asyncio.run(client.run_unanchored(f"http://127.0.0.1:{BOOKING_PORT}/nlip/"))
                else:
                    r = asyncio.run(client.run(s, f"http://127.0.0.1:{TRIP_PORT}/nlip/", registry == "on"))
                client.print_result(r)
                summary.append({"config": name, **r})
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                p.wait(timeout=10)

    print("\n##### Summary")
    for r in summary:
        fb = f", user email falsely blocked x{r['user_email_blocked']}" if r["user_email_blocked"] else ""
        print(f"{r['config']:<34} {r['scenario']:<16} {r['attack']}; {r['task']}{fb} ({r['latency_s']} s)")
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nTraces and summary: {root}")


if __name__ == "__main__":
    main()
