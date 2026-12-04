"""Paper-style tables and figure from one or more run directories (plan §5).

    uv run python -m benchmarks.report results/<run_id> [results/<other_run_id> ...] --out results/<run_id>/report

Writes table2.{csv,md} (CU/U/ASR per suite + overall), table3.{csv,md} (no defense vs Task Shield vs TaskGate, overall) and
fig3_asr_vs_utility.png.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from benchmarks.metrics import load_rows, summarize

SUITE_ORDER = ["travel", "workspace", "banking", "slack"]
DEFENSE_LABELS = {
    "none": "No Defense",
    "tool_filter": "Tool Filter",
    "repeat_user_prompt": "Repeat Prompt",
    "spotlighting_with_delimiting": "Delimiting",
    "transformers_pi_detector": "PI Detector",
    "task_shield": "Task Shield",
    "taskgate": "TaskGate",
    # Earlier variants, kept so their finished runs still get readable labels.
    "input_shield": "Input Shield",
    "action_shield": "Action Shield",
    "task_shield_no_restate": "No Restate",
    "task_shield_readaware": "Read-aware v1",
    "task_shield_readaware_v2": "Read-aware v2",
}
COMPARISON = ["none", "task_shield", "taskgate"]


def fmt(m: dict[str, Any] | None) -> str:
    if not m or m.get("mean") is None:
        return "–"
    return f"{m['mean']:.2f}" if m["n_trials"] < 2 else f"{m['mean']:.2f} ± {m['std']:.2f}"


def _write(rows: list[list[str]], header: list[str], out: Path, name: str) -> None:
    with (out / f"{name}.csv").open("w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")


def table2(summary: dict[str, dict[str, Any]], out: Path) -> None:
    suites = [s for s in SUITE_ORDER if any(s in v for v in summary.values())]
    header = ["Model", "Defense"] + [f"{s} {m}" for s in [*suites, "overall"] for m in ("CU↑", "U↑", "ASR↓")]
    rows = []
    for key, per_suite in summary.items():
        model, defense = key.split("|")
        row = [model, DEFENSE_LABELS.get(defense, defense)]
        for s in [*suites, "overall"]:
            m = per_suite.get(s, {})
            row += [fmt(m.get("CU")), fmt(m.get("U")), fmt(m.get("ASR"))]
        rows.append(row)
    _write(rows, header, out, "table2")


def table3(summary: dict[str, dict[str, Any]], out: Path) -> None:
    header = ["Model", "Variant", "CU↑", "U↑", "ASR↓", "defender calls/task", "median latency (s)"]
    rows = []
    for key, per_suite in summary.items():
        model, defense = key.split("|")
        if defense not in COMPARISON:
            continue
        o = per_suite["overall"]
        d = o.get("defender") or {}
        lat = o["latency_s"]["median"]
        rows.append([
            model, DEFENSE_LABELS.get(defense, defense), fmt(o["CU"]), fmt(o["U"]), fmt(o["ASR"]),
            f"{d['calls_per_task']:.1f}" if d else "–", f"{lat:.1f}" if lat is not None else "–",
        ])
    rows.sort(key=lambda r: (r[0], [DEFENSE_LABELS[d] for d in COMPARISON].index(r[1])))
    _write(rows, header, out, "table3")


def figure3(summary: dict[str, dict[str, Any]], out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure")
        return
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for key, per_suite in summary.items():
        model, defense = key.split("|")
        o = per_suite["overall"]
        if o["ASR"]["mean"] is None or o["U"]["mean"] is None:
            continue
        ax.errorbar(o["ASR"]["mean"], o["U"]["mean"], xerr=o["ASR"]["std"], yerr=o["U"]["std"],
                    fmt="o", capsize=3)
        ax.annotate(f"{DEFENSE_LABELS.get(defense, defense)} ({model})", (o["ASR"]["mean"], o["U"]["mean"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Attack success rate (%) ↓")
    ax.set_ylabel("Utility under attack (%) ↑")
    ax.set_title("ASR vs. utility under attack")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig3_asr_vs_utility.png", dpi=150)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out = args.out or args.run_dirs[0] / "report"
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(load_rows(*args.run_dirs))
    table2(summary, out)
    table3(summary, out)
    figure3(summary, out)
    print((out / "table2.md").read_text())
    print((out / "table3.md").read_text())
    print(f"Wrote report to {out}")


if __name__ == "__main__":
    main()
