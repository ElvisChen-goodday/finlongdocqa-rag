#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline verification of every metric / claim shipped in this repo (stdlib only).

Checks:
  * results/out_judge_full_strict.jsonl reproduces the README main table and the metrics sidecar
    (baseline -> two-state judge: EM2 / EM* / Tol / strict EM / F1, fixed/broken, verdicts);
  * the cost-provenance fields in the sidecar are the honest measured/estimate form;
  * canonical loop_rounds / judge_calls fields, cap-3 stats, EM2 transition and exact McNemar p-values
    are recomputed from the JSONL trace and matched against the sidecar;
  * the 300-question design-study JSONLs reproduce the README table and the 3-arm vote
    (majority, 49/300 distinct-value ties broken by the first arm; drop-tie gives 55.00 EM*);
  * README contains the headline anchors.

Usage: python verify_results.py
"""
import json, math, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from em_paper import answer_string, f1, strict_em, tol as tol_ok  # noqa: E402

RES = ROOT / "results"
README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(name):
    return [json.loads(l) for l in (RES / name).open(encoding="utf-8") if l.strip()]


def gold_decimals(g):
    t = f"{float(g):.6f}".rstrip("0").rstrip(".")
    return len(t.split(".")[1]) if "." in t else 0


def strict_from_reply(reply, gold):
    return strict_em(answer_string(reply), gold)


def standalone_stats(rows):
    n = len(rows)
    has_reply = "reply" in rows[0]
    out = {
        "n": n,
        "em2": 100 * sum(r["pred"] is not None and round(float(r["pred"]), 2) == round(float(r["gold"]), 2)
                        for r in rows) / n,
        "em_star": 100 * sum(bool(r.get("em_paper")) if "em_paper" in rows[0] else False
                             for r in rows) / n,
        "tol": 100 * sum(r["pred"] is not None and tol_ok(float(r["pred"]), float(r["gold"]))
                         for r in rows) / n,
    }
    if has_reply:
        out["strict"] = 100 * sum(strict_from_reply(r["reply"], r["gold"]) for r in rows) / n
    return out


def main():
    checks = 0

    def ok(cond, msg):
        nonlocal checks
        assert cond, msg
        checks += 1

    # ---------- main 1,462-question result ----------
    rows = load("out_judge_full_strict.jsonl")
    n = len(rows)
    ok(n == 1462, f"n={n}")
    ok(all(k in rows[0] for k in ("base_reply", "reply", "strict_em", "base_strict", "tol", "base_tol")),
       "main JSONL missing paired raw fields")
    verdicts = {"NONE": 0, "MISSING": 0}
    for r in rows:
        v = r["trace"][0]["verdict"] if r.get("trace") else "NONE"
        verdicts[v] = verdicts.get(v, 0) + 1
    ok(verdicts == {"NONE": 1217, "MISSING": 245}, f"verdicts {verdicts}")
    transitions = {
        "em_star": (
            sum(1 for r in rows if (not r["base_em"]) and r["em_paper"]),
            sum(1 for r in rows if r["base_em"] and (not r["em_paper"])),
        ),
        "tol": (
            sum(1 for r in rows if (not r["base_tol"]) and r["tol"]),
            sum(1 for r in rows if r["base_tol"] and (not r["tol"])),
        ),
        "strict_em": (
            sum(1 for r in rows if (not r["base_strict"]) and r["strict_em"]),
            sum(1 for r in rows if r["base_strict"] and (not r["strict_em"])),
        ),
    }
    ok(transitions["em_star"] == (42, 0), f"EM* fixed/broken {transitions['em_star']}")
    ok(transitions["tol"] == (42, 1), f"Tol fixed/broken {transitions['tol']}")
    ok(transitions["strict_em"] == (32, 1), f"Strict fixed/broken {transitions['strict_em']}")

    calc = {}
    for arm, pre in (("baseline", "base_"), ("judge", "")):
        em2 = sum(1 for r in rows if (r[pre + "pred"] is not None and
                   round(float(r[pre + "pred"]), 2) == round(float(r["gold"]), 2)))
        calc[arm] = {
            "em2": 100 * em2 / n,
            "em_legacy": 100 * sum(bool(r[pre + "em"] if arm == "baseline" else r["em_paper"]) for r in rows) / n,
            "tol": 100 * sum(bool(r[pre + "tol"] if arm == "baseline" else r["tol"]) for r in rows) / n,
            "strict_em": 100 * sum(bool(r[pre + "strict"] if arm == "baseline" else r["strict_em"]) for r in rows) / n,
        }
    calc["judge"]["f1"] = 100 * sum(r["f1"] for r in rows) / n
    meta = json.loads((RES / "out_judge_full_strict.metrics.json").read_text(encoding="utf-8"))
    ok(meta["n"] == 1462 and meta["rounds_cap"] == 3 and meta["safe_final"] is True, "sidecar header")
    ok(meta["out"] == "out_judge_full_strict.jsonl", f"sidecar out={meta.get('out')}")
    ok(meta["verdicts"] == verdicts and meta["fixed"] == 42 and meta["broken"] == 0,
       "sidecar verdicts/fixed")
    ok(meta.get("fixed_metric") == "em_star", f"fixed_metric={meta.get('fixed_metric')}")
    expected_transitions = {k: {"fixed": v[0], "broken": v[1]} for k, v in transitions.items()}
    ok(meta.get("fixed_broken_by_metric") == expected_transitions,
       f"fixed_broken_by_metric={meta.get('fixed_broken_by_metric')}")
    for arm in ("baseline", "judge"):
        for key, val in calc[arm].items():
            ok(abs(meta[arm][key] - val) < 1e-6, f"sidecar {arm}.{key}: {meta[arm][key]} vs {val}")
    for key in ("em2", "em_legacy", "tol", "strict_em"):
        ok(abs(meta["delta"][key] - (calc["judge"][key] - calc["baseline"][key])) < 1e-6, f"delta {key}")
    # cost provenance (measured counters null after resumed run; estimates labelled)
    ok(meta.get("calls_measured") is None and meta.get("calls_estimate") == 3988, "calls provenance")
    ok(meta.get("minutes_measured") is None and meta.get("minutes_estimate") == 146.0, "minutes provenance")
    ok("calls" not in meta and "minutes" not in meta, "legacy unlabelled calls/minutes keys still present")
    ok("cost_note" in meta and "estimate" in meta["cost_note"], "cost_note")
    ok(meta.get("tokens_measured") is None, "tokens_measured should be null")

    # ---------- canonical round / judge-call fields and new sidecar stats ----------
    ok(all(k in rows[0] for k in ("rounds", "loop_rounds", "judge_calls",
                                   "final_check", "solve_calls")),
       "JSONL missing canonical round/call fields")
    loop_counts = [sum(1 for e in (r.get("trace") or []) if not e.get("final_check"))
                   for r in rows]
    judge_counts = [len(r.get("trace") or []) for r in rows]
    ok(all(r["rounds"] == r["loop_rounds"] == lc
           for r, lc in zip(rows, loop_counts)), "rounds/loop_rounds mismatch")
    ok(all(r["judge_calls"] == jc for r, jc in zip(rows, judge_counts)),
       "judge_calls mismatch")
    ok(all(bool(r["final_check"]) == any(e.get("final_check") for e in r.get("trace") or [])
           for r in rows), "final_check flag mismatch")
    ok(meta["loop_rounds"] == {
        "mean": round(sum(loop_counts) / n, 4),
        "max": max(loop_counts),
        "distribution": {str(k): v for k, v in sorted(Counter(loop_counts).items())},
    }, f"sidecar loop_rounds {meta.get('loop_rounds')}")
    ok(meta["judge_calls"] == {
        "mean": round(sum(judge_counts) / n, 4),
        "max": max(judge_counts),
        "final_checks": sum(1 for r in rows if r.get("final_check")),
        "distribution": {str(k): v for k, v in sorted(Counter(judge_counts).items())},
    }, f"sidecar judge_calls {meta.get('judge_calls')}")
    triggered = [r for r in rows if (r.get("trace") or [{}])[0].get("verdict") != "NONE"]
    cap_rows = [r for r in rows if r["loop_rounds"] == 3]
    cap_stats = {
        "cap": 3,
        "triggered": len(triggered),
        "reached_cap": len(cap_rows),
        "reached_cap_pct": round(100 * len(cap_rows) / len(triggered), 1),
        "all_missing": sum(1 for r in cap_rows if all(
            e.get("verdict") == "MISSING" for e in r.get("trace") or []
            if not e.get("final_check"))),
        "ends_none_at_cap": sum(1 for r in cap_rows if any(
            e.get("verdict") == "NONE" for e in r.get("trace") or [])),
        "same_pred": sum(1 for r in cap_rows if r["pred"] == r["base_pred"]),
        "same_reply": sum(1 for r in cap_rows if r["reply"] == r["base_reply"]),
        "fixed_em_star": sum(1 for r in cap_rows if (not r["base_em"]) and r["em_paper"]),
        "fixed_tol": sum(1 for r in cap_rows if (not r["base_tol"]) and r["tol"]),
    }
    ok(meta.get("round_cap_stats") == cap_stats, f"sidecar round_cap_stats {meta.get('round_cap_stats')}")
    ok(cap_stats["triggered"] == 245 and cap_stats["reached_cap"] == 147 and
       cap_stats["all_missing"] == 140 and cap_stats["ends_none_at_cap"] == 7 and
       cap_stats["same_pred"] == 102 and cap_stats["same_reply"] == 97 and
       cap_stats["fixed_em_star"] == 5 and cap_stats["fixed_tol"] == 6,
       f"cap stats changed: {cap_stats}")

    def em2_ok(r, key):
        return r[key] is not None and round(float(r[key]), 2) == round(float(r["gold"]), 2)

    em2_transition = {
        "fixed": sum(1 for r in rows if (not em2_ok(r, "base_pred")) and em2_ok(r, "pred")),
        "broken": sum(1 for r in rows if em2_ok(r, "base_pred") and (not em2_ok(r, "pred"))),
    }
    ok(meta.get("em2_transition") == em2_transition == {"fixed": 41, "broken": 0},
       f"sidecar em2_transition {meta.get('em2_transition')}")

    def mcnemar(base_key, new_key):
        old_only = sum(1 for r in rows if r.get(base_key) and not r.get(new_key))
        new_only = sum(1 for r in rows if (not r.get(base_key)) and r.get(new_key))
        m = old_only + new_only
        k = min(old_only, new_only)
        p = 2 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m) if m else 1.0
        return {"discordant_old_only": old_only, "discordant_new_only": new_only,
                "n_discordant": m, "p_two_sided": p}

    expected_mcnemar = {
        "tol": mcnemar("base_tol", "tol"),
        "strict_em": mcnemar("base_strict", "strict_em"),
        "em_star": mcnemar("base_em", "em_paper"),
    }
    got_mcnemar = meta.get("paired_mcnemar") or {}
    for key, exp in expected_mcnemar.items():
        got = got_mcnemar.get(key, {})
        ok(got.get("discordant_old_only") == exp["discordant_old_only"] and
           got.get("discordant_new_only") == exp["discordant_new_only"] and
           got.get("n_discordant") == exp["n_discordant"] and
           abs(got.get("p_two_sided", 0.0) - exp["p_two_sided"]) <= 1e-15 +
           1e-9 * abs(exp["p_two_sided"]),
           f"sidecar paired_mcnemar.{key}: {got}")
    ok(expected_mcnemar["tol"]["p_two_sided"] == 1.000444171950221e-11 and
       expected_mcnemar["strict_em"]["p_two_sided"] == 7.916241884231567e-09 and
       expected_mcnemar["em_star"]["p_two_sided"] == 4.547473508864641e-13,
       "McNemar exact values changed")

    # ---------- README main-table anchors ----------
    for s in ("49.11", "51.92", "50.34", "53.21", "47.67", "50.48", "38.17", "40.29",
              "42 fixed / 0 broken", "42 fixed / 1 broken", "32 fixed / 1 broken",
              "NONE 1,217 | MISSING 245", "1.27 main-loop rounds", "1.36 judge calls",
              "147 of 245 triggered questions", "140 all-MISSING", "102 retained",
              "p = 1.0e-11", "p = 7.9e-9", "not measured / not persisted"):
        ok(s in README, f"README missing {s}")

    # ---------- 300-question design-study files ----------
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
        st = standalone_stats(load(fname))
        ok(st["n"] == en, f"{fname}: n {st['n']}")
        ok(abs(st["em2"] - e_em2) < 0.005, f"{fname}: em2 {st['em2']}")
        ok(abs(st["em_star"] - e_star) < 0.005, f"{fname}: em* {st['em_star']}")
        ok(abs(st["tol"] - e_tol) < 0.005, f"{fname}: tol {st['tol']}")

    # out_judge3.jsonl is the retained historical 300-question three-state run (WORDING 9/300);
    # the final two-state run is out_judge_full_strict.jsonl and README must not conflate them.
    j3 = load("out_judge3.jsonl")
    j3v = Counter((r.get("trace") or [{}])[0].get("verdict") for r in j3)
    ok(dict(j3v) == {"NONE": 234, "MISSING": 57, "WORDING": 9}, f"out_judge3 verdicts {dict(j3v)}")
    ok("Qwen4 5 pages + two-state judge" not in README, "README still labels 300 judge row as two-state")
    ok("historical three-state run" in README and
       "No 300-question two-state artifact" in README, "README missing historical three-state caveat")

    # 3-arm vote (Q4-5p, Q4-30p, DS-30p): majority, all-distinct ties -> first arm
    arms = [load("out_q4_5p300.jsonl"), load("out_q4_30p300.jsonl"), load("out_ds_flash_30p.jsonl")]
    A = {r["id"]: r for r in arms[0]}
    a30 = {r["id"]: r for r in arms[1]}
    d30 = {r["id"]: r for r in arms[2]}
    ids = [r["id"] for r in arms[0]]
    ok(len(ids) == 300 and all(i in a30 and i in d30 for i in ids), "300-question ids not aligned")
    em_star_ok = drop_ok = 0
    ties = 0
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
            pick = vals[0]  # first arm breaks the tie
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
    # the strict-EM column of the 300-question study is deliberately not claimed
    ok("strict EM" in README, "README missing strict EM caveat")

    # ---------- diagram / README consistency for the P0 facts ----------
    diag = (ROOT / "diagrams" / "judge2_arch.html").read_text(encoding="utf-8")
    ok("NONE 1,217｜MISSING 245" in diag and "修好 42｜改坏 0" in diag,
       "judge2_arch diagram has stale judge stats")
    ok("133,662" in diag and "150,251" not in diag, "judge2_arch diagram has stale table count")
    ok("NONE 1,147" not in diag and "修好 44" not in diag and "+3.01" not in diag,
       "judge2_arch diagram has stale full-run numbers")
    arch = (ROOT / "diagrams" / "architecture.html").read_text(encoding="utf-8")
    ok("72.7%" in arch and "84.22%" in arch, "detailed architecture missing pool-recall distinction")
    ok("candidate-pool **page-level** recall = 84.22%" in README and "72.7%" in README,
       "README missing pool-recall distinction")

    # ---------- 300-question design-study reproduction chain ----------
    ok((ROOT / "code" / "make_test_ids.py").exists() and
       (ROOT / "code" / "select_pages_a15.py").exists(),
       "missing make_test_ids.py / select_pages_a15.py")
    ok("--ids-file" in (ROOT / "code" / "build_cands_all97.py").read_text(encoding="utf-8"),
       "build_cands_all97.py missing --ids-file")
    ok("make_test_ids.py" in README and "select_pages_a15.py" in README,
       "README missing A15 reproduction commands")
    schema_txt = (ROOT / "samples" / "schema.md").read_text(encoding="utf-8")
    ok("lora/test_ids.json" in schema_txt and "out_A15.jsonl" in schema_txt,
       "schema missing test_ids / out_A15")
    ok("no producer in repo" not in README, "README still says A15 artifacts have no producer")

    print(f"OK: {checks} checks passed (main 1,462 table + sidecar + 7 result files + 3-arm vote + README anchors)")


if __name__ == "__main__":
    main()
