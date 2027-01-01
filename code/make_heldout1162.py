#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Derive the 1,162-question held-out test from the full 1,462-question run.

The 300 questions in results/out_q4_5p300.jsonl are the A15 design-study
subset. They are excluded from the headline test and kept only as the design
set. This script does not run a model: it filters the already-shipped per-row
predictions and recomputes the same metrics, paired-test counts and trace
statistics used by q4_judge_full.py.

Usage: python code/make_heldout1162.py
"""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "results" / "out_judge_full_strict.jsonl"
DESIGN = ROOT / "results" / "out_q4_5p300.jsonl"
OUT = ROOT / "results" / "out_judge_heldout1162.jsonl"
META = ROOT / "results" / "out_judge_heldout1162.metrics.json"


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def em2_ok(r, key):
    return r[key] is not None and round(float(r[key]), 2) == round(float(r["gold"]), 2)


def mcnemar(base_key, new_key):
    old_only = sum(1 for r in rows if r.get(base_key) and not r.get(new_key))
    new_only = sum(1 for r in rows if (not r.get(base_key)) and r.get(new_key))
    m = old_only + new_only
    k = min(old_only, new_only)
    p = 2 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m) if m else 1.0
    return {"discordant_old_only": old_only, "discordant_new_only": new_only,
            "n_discordant": m, "p_two_sided": p}


full = load(FULL)
design = load(DESIGN)
full_ids = [r["id"] for r in full]
design_ids = [r["id"] for r in design]
if len(full_ids) != len(set(full_ids)):
    raise SystemExit("duplicate ids in full run")
if len(design_ids) != len(set(design_ids)):
    raise SystemExit("duplicate ids in design subset")
missing = [i for i in design_ids if i not in set(full_ids)]
if missing:
    raise SystemExit(f"design ids missing from full run: {len(missing)}")
if len(design_ids) != 300:
    raise SystemExit(f"design subset is {len(design_ids)}, expected 300")
design_set = set(design_ids)
rows = [r for r in full if r["id"] not in design_set]
if len(rows) != 1162:
    raise SystemExit(f"held-out subset is {len(rows)}, expected 1162")

with OUT.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

n = len(rows)
verdicts = dict(Counter(r["trace"][0]["verdict"] if r.get("trace") else "NONE" for r in rows))
transitions = {}
for metric, base_key, new_key in (
    ("em_star", "base_em", "em_paper"),
    ("tol", "base_tol", "tol"),
    ("strict_em", "base_strict", "strict_em"),
):
    transitions[metric] = {
        "fixed": sum(1 for r in rows if (not r[base_key]) and r[new_key]),
        "broken": sum(1 for r in rows if r[base_key] and (not r[new_key])),
    }

loop_counts = [sum(1 for e in (r.get("trace") or []) if not e.get("final_check")) for r in rows]
judge_counts = [len(r.get("trace") or []) for r in rows]
triggered = [r for r in rows if (r.get("trace") or [{}])[0].get("verdict") != "NONE"]
cap_rows = [r for r in triggered if sum(1 for e in r["trace"] if not e.get("final_check")) == 3]

baseline = {
    "em2": 100 * sum(em2_ok(r, "base_pred") for r in rows) / n,
    "em_legacy": 100 * sum(bool(r["base_em"]) for r in rows) / n,
    "tol": 100 * sum(bool(r["base_tol"]) for r in rows) / n,
    "strict_em": 100 * sum(bool(r["base_strict"]) for r in rows) / n,
}
judge = {
    "em2": 100 * sum(em2_ok(r, "pred") for r in rows) / n,
    "em_legacy": 100 * sum(bool(r["em_paper"]) for r in rows) / n,
    "tol": 100 * sum(bool(r["tol"]) for r in rows) / n,
    "strict_em": 100 * sum(bool(r["strict_em"]) for r in rows) / n,
    "f1": 100 * sum(r["f1"] for r in rows) / n,
}
delta = {k: judge[k] - baseline[k] for k in ("em2", "em_legacy", "tol", "strict_em")}

meta = {
    "n": n,
    "source_n": len(full),
    "design_excluded": len(design_ids),
    "source_full": FULL.relative_to(ROOT).as_posix(),
    "design_file": DESIGN.relative_to(ROOT).as_posix(),
    "design_ids_sha256": hashlib.sha256("\n".join(sorted(design_ids)).encode()).hexdigest(),
    "split_note": "All 300 design-study ids are excluded; 1,162 questions from the same "
                  "97 company-level held-out reports remain. Question-level held-out after "
                  "design, not company-disjoint from the design subset.",
    "verdicts": verdicts,
    "fixed_metric": "tol",
    "fixed": transitions["tol"]["fixed"],
    "broken": transitions["tol"]["broken"],
    "fixed_broken_by_metric": transitions,
    "em2_transition": {
        "fixed": sum(1 for r in rows if (not em2_ok(r, "base_pred")) and em2_ok(r, "pred")),
        "broken": sum(1 for r in rows if em2_ok(r, "base_pred") and (not em2_ok(r, "pred"))),
    },
    "loop_rounds": {
        "mean": round(sum(loop_counts) / n, 4),
        "max": max(loop_counts),
        "distribution": {str(k): v for k, v in sorted(Counter(loop_counts).items())},
    },
    "judge_calls": {
        "mean": round(sum(judge_counts) / n, 4),
        "max": max(judge_counts),
        "final_checks": sum(1 for r in rows if any(e.get("final_check") for e in r["trace"])),
        "distribution": {str(k): v for k, v in sorted(Counter(judge_counts).items())},
    },
    "round_cap_stats": {
        "cap": 3,
        "triggered": len(triggered),
        "reached_cap": len(cap_rows),
        "reached_cap_pct": round(100 * len(cap_rows) / len(triggered), 1),
        "all_missing": sum(1 for r in cap_rows if all(
            e.get("verdict") == "MISSING" for e in r["trace"] if not e.get("final_check"))),
        "ends_none_at_cap": sum(1 for r in cap_rows if any(
            e.get("verdict") == "NONE" for e in r["trace"])),
        "same_pred": sum(1 for r in cap_rows if r["pred"] == r["base_pred"]),
        "same_reply": sum(1 for r in cap_rows if r["reply"] == r["base_reply"]),
        "fixed_em_star": sum(1 for r in cap_rows if (not r["base_em"]) and r["em_paper"]),
        "fixed_tol": sum(1 for r in cap_rows if (not r["base_tol"]) and r["tol"]),
    },
    "paired_mcnemar": {
        "tol": mcnemar("base_tol", "tol"),
        "strict_em": mcnemar("base_strict", "strict_em"),
        "em_star": mcnemar("base_em", "em_paper"),
    },
    "solve_calls": sum(r["solve_calls"] for r in rows),
    "judge_side_calls": sum(r["judge_calls"] for r in rows),
    "calls_measured": None,
    "calls_estimate": sum(r["solve_calls"] + r["judge_calls"] for r in rows),
    "tokens_measured": None,
    "minutes_measured": None,
    "minutes_estimate": None,
    "cost_note": "calls_estimate is the sum of per-row solve_calls + judge_calls for the 1,162 "
                 "subset; no measured API call counter or token counter was persisted. "
                 "The full 1,462 run recorded 146 min wall clock; the 1,162 subset was not "
                 "separately timed.",
    "baseline": baseline,
    "judge": judge,
    "delta": delta,
    "out": OUT.relative_to(ROOT).as_posix(),
}
META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"wrote {OUT}: {n} rows; excluded {len(design_ids)} design ids")
print(f"wrote {META}")
print("metrics:", {k: round(v, 4) for k, v in judge.items()})
print("fixed/broken:", transitions)
print("p:", {k: v["p_two_sided"] for k, v in meta["paired_mcnemar"].items()})
