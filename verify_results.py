#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline verification of the 1,162-question held-out result and design study.

Checks:
  * out_judge_heldout1162.jsonl is exactly the full 1,462 rows minus the 300 A15
    design-study ids; its sidecar matches recomputed metrics, paired transitions,
    exact McNemar p-values, round/call statistics and cost provenance;
  * out_judge_full_strict.jsonl / its sidecar preserve the exploratory 1,462 run;
  * the 300-question A15 design-study JSONLs reproduce their metrics and 3-arm vote;
  * README contains the held-out headline anchors and design-study caveats.

Usage: python verify_results.py
"""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
from em_paper import answer_string, strict_em  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(name):
    return [json.loads(line) for line in (RES / name).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def em2_ok(r, key):
    return r[key] is not None and round(float(r[key]), 2) == round(float(r["gold"]), 2)


def mcnemar(rows, base_key, new_key):
    old_only = sum(1 for r in rows if r[base_key] and not r[new_key])
    new_only = sum(1 for r in rows if (not r[base_key]) and r[new_key])
    m = old_only + new_only
    k = min(old_only, new_only)
    p = 2 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m) if m else 1.0
    return {"discordant_old_only": old_only, "discordant_new_only": new_only,
            "n_discordant": m, "p_two_sided": p}


def metric_calc(rows):
    n = len(rows)
    out = {"baseline": {}, "judge": {}}
    for arm, pre in (("baseline", "base_"), ("judge", "")):
        out[arm] = {
            "em2": 100 * sum(em2_ok(r, pre + "pred") for r in rows) / n,
            "em_legacy": 100 * sum(bool(r[pre + "em"] if arm == "baseline" else r["em_paper"]) for r in rows) / n,
            "tol": 100 * sum(bool(r[pre + "tol"] if arm == "baseline" else r["tol"]) for r in rows) / n,
            "strict_em": 100 * sum(bool(r[pre + "strict"] if arm == "baseline" else r["strict_em"]) for r in rows) / n,
        }
    out["judge"]["f1"] = 100 * sum(r["f1"] for r in rows) / n
    return out


def main():
    checks = 0

    def ok(cond, msg):
        nonlocal checks
        assert cond, msg
        checks += 1

    full = load("out_judge_full_strict.jsonl")
    design = load("out_q4_5p300.jsonl")
    held = load("out_judge_heldout1162.jsonl")
    full_ids = [r["id"] for r in full]
    design_ids = [r["id"] for r in design]
    held_ids = [r["id"] for r in held]
    ok(len(full) == 1462 and len(design) == 300 and len(held) == 1162,
       f"counts full={len(full)} design={len(design)} held={len(held)}")
    ok(len(set(full_ids)) == len(full_ids) and len(set(design_ids)) == len(design_ids)
       and len(set(held_ids)) == len(held_ids), "duplicate ids")
    ok(set(design_ids).issubset(set(full_ids)) and len(set(design_ids) & set(full_ids)) == 300,
       "design ids not all in full run")
    ok(set(held_ids).isdisjoint(set(design_ids)), "design ids leaked into held-out subset")
    ok(set(held_ids) | set(design_ids) == set(full_ids), "held-out + design != full ids")
    full_by_id = {r["id"]: r for r in full}
    ok(all(full_by_id[r["id"]] == r for r in held), "held-out rows differ from full rows")

    n = len(held)
    verdicts = dict(Counter((r.get("trace") or [{}])[0].get("verdict") for r in held))
    ok(verdicts == {"NONE": 973, "MISSING": 189}, f"held verdicts {verdicts}")

    transitions = {}
    for metric, bk, nk in (("em_star", "base_em", "em_paper"),
                           ("tol", "base_tol", "tol"),
                           ("strict_em", "base_strict", "strict_em")):
        transitions[metric] = {
            "fixed": sum(1 for r in held if (not r[bk]) and r[nk]),
            "broken": sum(1 for r in held if r[bk] and (not r[nk])),
        }
    ok(transitions == {
        "em_star": {"fixed": 30, "broken": 0},
        "tol": {"fixed": 30, "broken": 1},
        "strict_em": {"fixed": 23, "broken": 0},
    }, f"held transitions {transitions}")

    calc = metric_calc(held)
    meta = json.loads((RES / "out_judge_heldout1162.metrics.json").read_text(encoding="utf-8"))
    ok(meta["n"] == 1162 and meta["source_n"] == 1462 and meta["design_excluded"] == 300,
       "held sidecar header")
    ok(meta["split_note"].startswith("All 300 design-study ids are excluded"), "split note")
    ok(meta["verdicts"] == verdicts, "held sidecar verdicts")
    ok(meta["fixed_broken_by_metric"] == transitions, f"held fixed/broken {meta.get('fixed_broken_by_metric')}")
    ok(meta["fixed_metric"] == "tol" and meta["fixed"] == 30 and meta["broken"] == 1,
       "held top-level fixed/broken")
    for arm in ("baseline", "judge"):
        for key, val in calc[arm].items():
            ok(abs(meta[arm][key] - val) < 1e-6, f"held {arm}.{key}: {meta[arm][key]} vs {val}")
    for key in ("em2", "em_legacy", "tol", "strict_em"):
        ok(abs(meta["delta"][key] - (calc["judge"][key] - calc["baseline"][key])) < 1e-6,
           f"held delta {key}")
    ok(abs(calc["judge"]["tol"] - 50.3442) < 0.01 and abs(calc["judge"]["strict_em"] - 39.9312) < 0.01
       and abs(calc["judge"]["em_legacy"] - 52.5818) < 0.01, "held headline values changed")
    ok(meta["design_ids_sha256"] == hashlib.sha256("\n".join(sorted(design_ids)).encode()).hexdigest(),
       "design id hash")

    ok(all(k in held[0] for k in ("rounds", "loop_rounds", "judge_calls", "final_check", "solve_calls")),
       "held rows missing canonical fields")
    loop_counts = [sum(1 for e in (r.get("trace") or []) if not e.get("final_check")) for r in held]
    judge_counts = [len(r.get("trace") or []) for r in held]
    ok(all(r["rounds"] == r["loop_rounds"] == lc for r, lc in zip(held, loop_counts)),
       "held rounds mismatch")
    ok(all(r["judge_calls"] == jc for r, jc in zip(held, judge_counts)), "held judge_calls mismatch")
    ok(all(bool(r["final_check"]) == any(e.get("final_check") for e in r.get("trace") or [])
           for r in held), "held final_check mismatch")
    ok(meta["loop_rounds"] == {
        "mean": round(sum(loop_counts) / n, 4),
        "max": max(loop_counts),
        "distribution": {str(k): v for k, v in sorted(Counter(loop_counts).items())},
    }, f"held loop_rounds {meta.get('loop_rounds')}")
    ok(meta["judge_calls"] == {
        "mean": round(sum(judge_counts) / n, 4),
        "max": max(judge_counts),
        "final_checks": sum(1 for r in held if r.get("final_check")),
        "distribution": {str(k): v for k, v in sorted(Counter(judge_counts).items())},
    }, f"held judge_calls {meta.get('judge_calls')}")
    triggered = [r for r in held if (r.get("trace") or [{}])[0].get("verdict") != "NONE"]
    cap_rows = [r for r in triggered if r["loop_rounds"] == 3]
    cap_stats = {
        "cap": 3,
        "triggered": len(triggered),
        "reached_cap": len(cap_rows),
        "reached_cap_pct": round(100 * len(cap_rows) / len(triggered), 1),
        "all_missing": sum(1 for r in cap_rows if all(
            e.get("verdict") == "MISSING" for e in r.get("trace") or [] if not e.get("final_check"))),
        "ends_none_at_cap": sum(1 for r in cap_rows if any(
            e.get("verdict") == "NONE" for e in r.get("trace") or [])),
        "same_pred": sum(1 for r in cap_rows if r["pred"] == r["base_pred"]),
        "same_reply": sum(1 for r in cap_rows if r["reply"] == r["base_reply"]),
        "fixed_em_star": sum(1 for r in cap_rows if (not r["base_em"]) and r["em_paper"]),
        "fixed_tol": sum(1 for r in cap_rows if (not r["base_tol"]) and r["tol"]),
    }
    ok(meta.get("round_cap_stats") == cap_stats, f"held cap stats {meta.get('round_cap_stats')}")
    ok(cap_stats == {"cap": 3, "triggered": 189, "reached_cap": 117, "reached_cap_pct": 61.9,
                     "all_missing": 113, "ends_none_at_cap": 4, "same_pred": 82,
                     "same_reply": 80, "fixed_em_star": 3, "fixed_tol": 4},
       f"held cap stats changed: {cap_stats}")
    ok(meta["calls_measured"] is None and meta["calls_estimate"] == 3162
       and meta["solve_calls"] == 1581 and meta["judge_side_calls"] == 1581,
       "held calls provenance")
    ok(meta["tokens_measured"] is None and meta["minutes_estimate"] is None
       and meta["minutes_measured"] is None and "1,162" in meta["cost_note"],
       "held tokens/minutes provenance")

    for key, exp in (("tol", mcnemar(held, "base_tol", "tol")),
                     ("strict_em", mcnemar(held, "base_strict", "strict_em")),
                     ("em_star", mcnemar(held, "base_em", "em_paper"))):
        got = (meta.get("paired_mcnemar") or {}).get(key, {})
        ok(got.get("discordant_old_only") == exp["discordant_old_only"] and
           got.get("discordant_new_only") == exp["discordant_new_only"] and
           got.get("n_discordant") == exp["n_discordant"] and
           abs(got.get("p_two_sided", 0.0) - exp["p_two_sided"]) <= 1e-15 + 1e-9 * abs(exp["p_two_sided"]),
           f"held McNemar {key}: {got}")
    ok(abs(meta["paired_mcnemar"]["tol"]["p_two_sided"] - 2.9802322387695312e-08) < 1e-15 and
       abs(meta["paired_mcnemar"]["strict_em"]["p_two_sided"] - 2.384185791015625e-07) < 1e-15 and
       abs(meta["paired_mcnemar"]["em_star"]["p_two_sided"] - 1.862645149230957e-09) < 1e-15,
       "held McNemar exact values changed")

    full_meta = json.loads((RES / "out_judge_full_strict.metrics.json").read_text(encoding="utf-8"))
    ok(full_meta["n"] == 1462 and full_meta["rounds_cap"] == 3 and full_meta["safe_final"] is True,
       "full sidecar header")
    ok(full_meta["verdicts"] == {"NONE": 1217, "MISSING": 245}, "full sidecar verdicts")
    ok(full_meta["fixed_broken_by_metric"] == {
        "em_star": {"fixed": 42, "broken": 0},
        "tol": {"fixed": 42, "broken": 1},
        "strict_em": {"fixed": 32, "broken": 1},
    }, "full sidecar fixed/broken")
    ok(full_meta["calls_estimate"] == 3988 and full_meta["minutes_estimate"] == 146.0,
       "full sidecar cost provenance")

    for s in ("1,162 held-out questions", "47.85", "50.34", "37.95", "39.93",
              "30 fixed / 0 broken", "30 fixed / 1 broken", "23 fixed / 0 broken",
              "NONE 973 | MISSING 189", "1.26 main-loop rounds", "1.36 judge calls",
              "117 of 189 triggered questions", "113 all-MISSING", "82 retained",
              "p = 3.0e-8", "p = 2.4e-7", "p = 1.9e-9", "not measured / not persisted",
              "1,162-question held-out test", "300-question A15 subset",
              "results/out_judge_heldout1162.jsonl"):
        ok(s in README, f"README missing {s}")
    ok("1,462-question" in README and "exploratory" in README, "README missing full-run exploratory disclosure")

    expected = {
        "out_all97.jsonl": (1462, 27.36, 29.69, 35.77),
        "out_q4_5p300.jsonl": (300, 50.33, 51.67, 47.00),
        "out_q4_30p300.jsonl": (300, 53.33, 54.33, 50.67),
        "out_ds_flash_5p.jsonl": (300, 48.67, 49.00, 48.00),
        "out_ds_flash_30p.jsonl": (300, 54.33, 55.00, 53.00),
        "out_judge3.jsonl": (300, 53.33, 54.67, 50.33),
        "out_q4_5p_all97.jsonl": (1462, 49.11, 50.34, 47.67),
    }
    for fname, (en, e_em2, e_star, e_tol) in expected.items():
        st_rows = load(fname)
        st = {
            "n": len(st_rows),
            "em2": 100 * sum(em2_ok(r, "pred") for r in st_rows) / len(st_rows),
            "em_star": 100 * sum(bool(r["em_paper"]) for r in st_rows) / len(st_rows),
            "tol": 100 * sum(bool(r["tol_paper"] if "tol_paper" in r else r["tol"]) for r in st_rows) / len(st_rows),
        }
        ok(st["n"] == en, f"{fname}: n {st['n']}")
        ok(abs(st["em2"] - e_em2) < 0.005, f"{fname}: em2 {st['em2']}")
        ok(abs(st["em_star"] - e_star) < 0.005, f"{fname}: em* {st['em_star']}")
        ok(abs(st["tol"] - e_tol) < 0.005, f"{fname}: tol {st['tol']}")

    j3 = load("out_judge3.jsonl")
    j3v = Counter((r.get("trace") or [{}])[0].get("verdict") for r in j3)
    ok(dict(j3v) == {"NONE": 234, "MISSING": 57, "WORDING": 9}, f"out_judge3 verdicts {dict(j3v)}")
    ok("historical three-state run" in README and
       "No 300-question two-state artifact" in README,
       "README missing historical three-state caveat")
    ok("300-question table is a design-study artifact only" in README,
       "README missing 300 design-study caveat")

    arms = [load("out_q4_5p300.jsonl"), load("out_q4_30p300.jsonl"), load("out_ds_flash_30p.jsonl")]
    A = {r["id"]: r for r in arms[0]}
    a30 = {r["id"]: r for r in arms[1]}
    d30 = {r["id"]: r for r in arms[2]}
    ids = [r["id"] for r in arms[0]]
    ok(len(ids) == 300 and all(i in a30 and i in d30 for i in ids), "300 ids not aligned")

    def gold_decimals(g):
        t = f"{float(g):.6f}".rstrip("0").rstrip(".")
        return len(t.split(".")[1]) if "." in t else 0

    em_star_ok = drop_ok = ties = 0
    for i in ids:
        g = float(A[i]["gold"])
        ga = lambda x: round(float(x), min(gold_decimals(g), 6)) == round(g, min(gold_decimals(g), 6))
        vals = [A[i]["pred"], a30[i]["pred"], d30[i]["pred"]]
        nn = [v for v in vals if v is not None]
        cnt = Counter(round(float(v), 6) for v in nn)
        top = max(cnt.values()) if cnt else 0
        distinct = len(cnt) == 3 and top == 1
        if distinct:
            ties += 1
            pick = vals[0]
            pick_drop = None
        else:
            pick = next((v for v in nn if cnt[round(float(v), 6)] == top), None) if nn else None
            pick_drop = pick
        if pick is not None and ga(pick):
            em_star_ok += 1
        if pick_drop is not None and ga(pick_drop):
            drop_ok += 1
    ok(ties == 49, f"vote ties {ties}")
    ok(abs(100 * em_star_ok / 300 - 57.67) < 0.01, f"vote em* {100 * em_star_ok / 300:.2f}")
    ok(abs(100 * drop_ok / 300 - 55.00) < 0.01, f"drop-tie em* {100 * drop_ok / 300:.2f}")
    for s in ("57.67", "49/300", "55.00", "reports.zip", "not PDF"):
        ok(s in README, f"README missing {s}")

    ok((ROOT / "code" / "make_heldout1162.py").exists() and
       (ROOT / "code" / "make_test_ids.py").exists() and
       (ROOT / "code" / "select_pages_a15.py").exists(),
       "missing reproduction scripts")
    ok("--ids-file" in (ROOT / "code" / "build_cands_all97.py").read_text(encoding="utf-8"),
       "build_cands_all97.py missing --ids-file")
    schema_txt = (ROOT / "samples" / "schema.md").read_text(encoding="utf-8")
    ok("lora/test_ids.json" in schema_txt and "out_A15.jsonl" in schema_txt,
       "schema missing test_ids / out_A15")
    ok("no producer in repo" not in README, "README still says A15 artifacts have no producer")

    print(f"OK: {checks} checks passed (1,162 held-out + full 1,462 provenance + 300 design study + README anchors)")


if __name__ == "__main__":
    main()
