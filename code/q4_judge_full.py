#!/usr/bin/env python3
"""全量 1,462：Qwen4 单轮（基线）+ 两态判官（NONE 放行 / MISSING→并集重检，≤3 轮）。

- 第 1 轮 = 单轮基线（同 prompt、同 5 页），所以基线分数在脚本内一并算出
- 可续跑：输出文件已存在的 id 会跳过
- cands_all97.jsonl 154MB：用字节偏移索引，不整体载入内存
用法：Q4_KEY=... python q4_judge_full.py [--limit N] [--rounds 3]
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).parent))
import agent_multiround as am      # noqa: E402
import agent_local as al           # noqa: E402
from q4_agent_a15 import Q4LLM, SYS, SHOT  # noqa: E402
from q4_judge3 import ask_judge, JUDGE_SYS  # noqa: E402
from q4_loopB import CORPUS        # noqa: E402
from em_paper import answer_string, strict_em, f1  # noqa: E402

CANDS = os.environ.get("CANDS_ALL97", "lora/cands_all97.jsonl")
BASE = os.environ.get("BASE_ALL97", "out_all97.jsonl")
RERANK = os.environ.get("RERANK_MODEL",
                        str(Path(__file__).resolve().parent / "models" / "qwen3_reranker_unified"))
META = "results_meta.json"


class CandStore:
    def __init__(self, path):
        self.path = path
        self.off = {}
        with open(path, "rb") as f:
            pos = 0
            for line in f:
                if line.strip():
                    try:
                        self.off[json.loads(line)["id"]] = pos
                    except Exception:
                        pass
                pos += len(line)

    def get(self, qid):
        p = self.off.get(qid)
        if p is None:
            return None
        with open(self.path, "rb") as f:
            f.seek(p)
            return json.loads(f.readline())


class FullCorpusCap:
    """整份报告的页；分报告处理 + 缓存上限，避免 1.4GB 全驻留。"""

    def __init__(self, root, cap=30):
        self.root = Path(root)
        self.cap = cap
        self.cache = {}

    def pages(self, company, year):
        key = (company, str(year))
        if key not in self.cache:
            if len(self.cache) >= self.cap:
                self.cache.clear()
            out = {}
            p = self.root / company / f"{year}.json"
            if p.exists():
                d = json.load(open(p, encoding="utf-8"))
                for pg in d["pages"]:
                    rows, vals, units = [], {}, {}
                    for t in pg.get("tables") or []:
                        scale = t.get("unit_scale") or 1
                        for r in t.get("rows") or []:
                            lab = (r.get("label") or "").strip()
                            if not lab:
                                continue
                            nums = [float(c["num"]) for c in (r.get("cells") or [])
                                    if c.get("num") is not None]
                            if not nums:
                                continue
                            if lab not in vals:
                                rows.append(lab)
                            vals.setdefault(lab, []).extend(nums)
                            units.setdefault(lab, scale)
                    out[int(pg["page"])] = am.Page(page=int(pg["page"]), text=pg.get("text") or "",
                                                   rows=rows, row_vals=vals, row_units=units)
            self.cache[key] = out
        return self.cache[key]


def build_prompt(texts, pages, question):
    body = "\n\n".join("[page %s]\n%s" % (p, texts.get(str(p), texts.get(p, ""))) for p in pages)[:30000]
    return (SYS + "\n\n" + SHOT + "\n\n--- Document ---\n" + body +
            "\n--- End ---\n\nQ: " + question + "\nA:")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1462)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="out_judge_full.jsonl")
    ap.add_argument("--safe-final", action="store_true",
                    help="judge the last round's answer too, so no unjudged answer is emitted")
    args = ap.parse_args()

    qa = {q["id"]: q for q in (json.loads(l) for l in open(am.QA_PATH, encoding="utf-8") if l.strip())}
    base = {}
    for line in open(BASE, encoding="utf-8"):
        r = json.loads(line)
        base[r["id"]] = r
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    ids = [i for i in base if i in qa and i not in done]
    # 按报告分组，减少语料反复加载
    ids.sort(key=lambda i: (qa[i]["company"], str(qa[i]["year"]), i))
    ids = ids[: args.limit]
    print(f"待跑 {len(ids)}（已完成 {len(done)}）｜rounds≤{args.rounds}", flush=True)

    store = CandStore(CANDS)
    llm = Q4LLM()
    corpus = FullCorpusCap(CORPUS)
    bge = am.Retriever(am.INDEX)
    ce = al.CERetriever(RERANK)

    f = open(args.out, "a", encoding="utf-8")
    t0 = time.time()
    st = [0, 0, 0]      # 基线 em2/em_paper/tol
    st2 = [0, 0, 0]     # 判官后
    st_s = [0, 0, 0.0]  # strict EM（判官）/ strict EM（基线）/ F1
    cnt = {"NONE": 0, "MISSING": 0}
    fix = brk = 0

    for n, qid in enumerate(ids, 1):
        q = qa[qid]
        rec = store.get(qid)
        if not rec:
            continue
        texts, cand = rec["texts"], rec["cand"]
        pages = base[qid]["pages"]
        # ── 第 1 轮：单轮基线 ──
        out = llm.chat("", build_prompt(texts, pages, q["question"]), 512)
        pred = am.parse_answer(out)
        s = am.score(pred, float(q["answer"]))
        st[0] += s["em2"]; st[1] += s["em_paper"]; st[2] += s["tol"]
        ans51 = out
        # ── 两态判官循环 ──
        cur_pages, cur_pred = list(pages), pred
        trace = []
        loop_rounds = 0
        solve_calls = 1  # the baseline solve above
        for rnd in range(1, args.rounds + 1):
            loop_rounds += 1
            v, comps = ask_judge(llm, q["question"], ans51)
            trace.append({"round": rnd, "verdict": v, "components": comps[:4],
                          "pred": cur_pred})
            if v == "NONE":
                break
            query = " ".join(comps) or q["question"]
            coarse = bge.search(q["company"], str(q["year"]), query, 30)
            pm = corpus.pages(q["company"], str(q["year"]))
            cand_all = list(dict.fromkeys(list(cur_pages) + [p for p, _ in coarse]))
            hits = ce.search(q["company"], str(q["year"]), q["question"], 5, cand_all, corpus)
            np_ = sorted(p for p, _ in hits)
            if not np_:
                break
            cur_pages = np_
            body = "\n\n".join(f"[page {p}]\n{pm[p].text}" for p in cur_pages if p in pm)[:30000]
            o2 = llm.chat("", SYS + "\n\n" + SHOT + "\n\n--- Document ---\n" + body +
                          "\n--- End ---\n\nQ: " + q["question"] + "\nA:", 512)
            solve_calls += 1
            p2 = am.parse_answer(o2)
            if p2 is not None:
                cur_pred, ans51 = p2, o2

        # ── 末轮保险：最后一轮重解后没有再复判，这里补一次，保证输出的答案都被判过 ──
        if args.safe_final and trace and trace[-1]["verdict"] != "NONE" and len(trace) >= 1:
            v, comps = ask_judge(llm, q["question"], ans51)
            trace.append({"round": len(trace) + 1, "verdict": v, "components": comps[:4],
                          "pred": cur_pred, "final_check": True})

        judge_calls = len(trace)
        has_final_check = any(e.get("final_check") for e in trace)

        s2 = am.score(cur_pred, float(q["answer"]))
        st2[0] += s2["em2"]; st2[1] += s2["em_paper"]; st2[2] += s2["tol"]
        raw_pred = answer_string(ans51)
        raw_base = answer_string(out)
        st_s[0] += strict_em(raw_pred, float(q["answer"]))
        st_s[1] += strict_em(raw_base, float(q["answer"]))
        st_s[2] += f1(raw_pred, float(q["answer"]))
        v1 = trace[0]["verdict"] if trace else "NONE"
        cnt[v1] = cnt.get(v1, 0) + 1
        fix += (not s["em_paper"]) and s2["em_paper"]
        brk += s["em_paper"] and (not s2["em_paper"])
        f.write(json.dumps({"id": qid, "gold": float(q["answer"]), "pred": cur_pred,
                            "rounds": loop_rounds, "loop_rounds": loop_rounds,
                            "judge_calls": judge_calls,
                            "final_check": has_final_check, "solve_calls": solve_calls,
                            "trace": trace,
                            "base_pred": pred, "base_em": s["em_paper"], **s2,
                            "base_tol": s["tol"],
                            "reply": raw_pred, "base_reply": raw_base,
                            "strict_em": strict_em(raw_pred, float(q["answer"])),
                            "base_strict": strict_em(raw_base, float(q["answer"])),
                            "f1": f1(raw_pred, float(q["answer"]))},
                           ensure_ascii=False) + "\n")
        f.flush()
        if n % 25 == 0:
            el = time.time() - t0
            print(f"  {n}/{len(ids)}  基线 EM {100*st[1]/n:.1f} Tol {100*st[2]/n:.1f}"
                  f" → 判官 EM {100*st2[1]/n:.1f} Tol {100*st2[2]/n:.1f}"
                  f"｜MISS {cnt['MISSING']}"
                  f"｜{el/n:.1f}s/题 eta {el/n*(len(ids)-n)/60:.0f}min", flush=True)
    f.close()

    # ── 汇总一律从输出文件重算：续跑时 n 也是全量，不会只统计本次那批 ──
    rows_all = [json.loads(l) for l in open(args.out, encoding="utf-8") if l.strip()]
    n = len(rows_all)
    agg = lambda key: sum(1 for r in rows_all if r.get(key))
    base_em2 = sum(1 for r in rows_all if r.get("base_pred") is not None
                   and round(float(r["base_pred"]), 2) == round(float(r["gold"]), 2))
    judge_em2 = sum(1 for r in rows_all if r.get("pred") is not None
                    and round(float(r["pred"]), 2) == round(float(r["gold"]), 2))
    def transitions(base_key, new_key):
        return {
            "fixed": sum(1 for r in rows_all if (not r[base_key]) and r[new_key]),
            "broken": sum(1 for r in rows_all if r[base_key] and (not r[new_key])),
        }

    fixed_broken_by_metric = {
        "em_star": transitions("base_em", "em_paper"),
        "tol": transitions("base_tol", "tol"),
        "strict_em": transitions("base_strict", "strict_em"),
    }
    fixed = fixed_broken_by_metric["em_star"]["fixed"]
    broken = fixed_broken_by_metric["em_star"]["broken"]
    verdicts = {"NONE": 0, "MISSING": 0}
    for r in rows_all:
        v = r["trace"][0]["verdict"] if r["trace"] else "NONE"
        verdicts[v] = verdicts.get(v, 0) + 1

    print(f"\n===== 全量 {n} 题 =====")
    print(f"基线      EM2 {100*base_em2/n:.2f}%  EM(论) {100*agg('base_em')/n:.2f}%"
          f"  Tol {100*agg('base_tol')/n:.2f}%  strict {100*agg('base_strict')/n:.2f}%")
    print(f"两态判官  EM2 {100*judge_em2/n:.2f}%  EM(论) {100*agg('em_paper')/n:.2f}%"
          f"  Tol {100*agg('tol')/n:.2f}%  strict {100*agg('strict_em')/n:.2f}%"
          f"  F1 {100*sum(r['f1'] for r in rows_all)/n:.2f}%")
    print(f"Δ EM2 {100*(judge_em2-base_em2)/n:+.2f}pp"
          f"｜Δ EM(论) {100*(agg('em_paper')-agg('base_em'))/n:+.2f}pp"
          f"｜Δ Tol {100*(agg('tol')-agg('base_tol'))/n:+.2f}pp"
          f"｜Δ strict {100*(agg('strict_em')-agg('base_strict'))/n:+.2f}pp")
    print(f"判官分布: {verdicts}｜EM* 修好 {fixed}｜改坏 {broken}"
          f"｜调用 {llm.calls}｜{(time.time()-t0)/60:.1f} 分钟")
    print("修好/改坏（按指标）: "
          + "；".join(f"{k} {v['fixed']}/{v['broken']}"
                     for k, v in fixed_broken_by_metric.items()))

    calls_est = 0
    for r in rows_all:
        tr = r.get("trace") or []
        # Prefer the persisted solve_calls (actual re-solve count); fall back to the
        # trace-only formula for older rows that predate the field.
        solve_calls = r.get("solve_calls")
        if solve_calls is None:
            solve_calls = 1 + sum(
                1 for e in tr if e.get("verdict") == "MISSING" and not e.get("final_check"))
        calls_est += solve_calls + len(tr)

    # 轮次口径必须分开：loop_rounds 是主循环轮次（≤rounds），judge_calls 含 safe-final 补判。
    loop_counts = [sum(1 for e in (r.get("trace") or []) if not e.get("final_check"))
                   for r in rows_all]
    judge_counts = [len(r.get("trace") or []) for r in rows_all]
    triggered = [r for r in rows_all if (r.get("trace") or [{}])[0].get("verdict") != "NONE"]
    cap_rows = [r for r in triggered
                if sum(1 for e in (r.get("trace") or []) if not e.get("final_check")) == args.rounds]
    cap_all_missing = sum(
        1 for r in cap_rows
        if all(e.get("verdict") == "MISSING" for e in (r.get("trace") or [])
               if not e.get("final_check"))
    )
    cap_ends_none = sum(1 for r in cap_rows
                        if any(e.get("verdict") == "NONE" for e in (r.get("trace") or [])))
    cap_same_pred = sum(1 for r in cap_rows if r.get("pred") == r.get("base_pred"))
    cap_same_reply = sum(1 for r in cap_rows if r.get("reply") == r.get("base_reply"))
    cap_fixed_em = sum(1 for r in cap_rows if (not r.get("base_em")) and r.get("em_paper"))
    cap_fixed_tol = sum(1 for r in cap_rows if (not r.get("base_tol")) and r.get("tol"))
    final_checks = sum(1 for r in rows_all
                       if any(e.get("final_check") for e in (r.get("trace") or [])))

    def _mcnemar(base_key, new_key):
        old_only = sum(1 for r in rows_all if r.get(base_key) and not r.get(new_key))
        new_only = sum(1 for r in rows_all if (not r.get(base_key)) and r.get(new_key))
        m = old_only + new_only
        k = min(old_only, new_only)
        p = 2 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m) if m else 1.0
        return {"discordant_old_only": old_only, "discordant_new_only": new_only,
                "n_discordant": m, "p_two_sided": p}

    def _em2_ok(pred, gold):
        return pred is not None and round(float(pred), 2) == round(float(gold), 2)

    em2_fixed = sum(1 for r in rows_all
                    if (not _em2_ok(r.get("base_pred"), r.get("gold")))
                    and _em2_ok(r.get("pred"), r.get("gold")))
    em2_broken = sum(1 for r in rows_all
                     if _em2_ok(r.get("base_pred"), r.get("gold"))
                     and (not _em2_ok(r.get("pred"), r.get("gold"))))

    # 机器生成的指标 sidecar：下游脚本只读这个文件，杜绝手填数字
    meta = {
        "n": n, "rounds_cap": args.rounds, "safe_final": args.safe_final,
        "verdicts": verdicts,
        "fixed": fixed, "broken": broken,
        "fixed_metric": "em_star",
        "fixed_broken_by_metric": fixed_broken_by_metric,
        "fixed_note": "top-level fixed/broken are defined on em_star (em_paper); "
                      "see fixed_broken_by_metric for tol and strict_em",
        "em2_transition": {"fixed": em2_fixed, "broken": em2_broken},
        "loop_rounds": {
            "mean": round(sum(loop_counts) / n, 4) if n else None,
            "max": max(loop_counts) if loop_counts else None,
            "distribution": {str(k): v for k, v in sorted(Counter(loop_counts).items())},
        },
        "judge_calls": {
            "mean": round(sum(judge_counts) / n, 4) if n else None,
            "max": max(judge_counts) if judge_counts else None,
            "final_checks": final_checks,
            "distribution": {str(k): v for k, v in sorted(Counter(judge_counts).items())},
        },
        "round_cap_stats": {
            "cap": args.rounds,
            "triggered": len(triggered),
            "reached_cap": len(cap_rows),
            "reached_cap_pct": round(100 * len(cap_rows) / len(triggered), 1) if triggered else 0.0,
            "all_missing": cap_all_missing,
            "ends_none_at_cap": cap_ends_none,
            "same_pred": cap_same_pred,
            "same_reply": cap_same_reply,
            "fixed_em_star": cap_fixed_em,
            "fixed_tol": cap_fixed_tol,
        },
        "paired_mcnemar": {
            "tol": _mcnemar("base_tol", "tol"),
            "strict_em": _mcnemar("base_strict", "strict_em"),
            "em_star": _mcnemar("base_em", "em_paper"),
        },
        "calls_measured": llm.calls, "calls_estimate": calls_est,
        "tokens_measured": None,
        "minutes_measured": round((time.time() - t0) / 60, 2),
        "minutes_estimate": None,
        "cost_note": "measured counters cover the current process only (0 after a fully resumed run); "
                     "calls_estimate is reconstructed from the per-question trace; "
                     "token counts were not persisted",
        "baseline": {"em2": 100 * base_em2 / n, "em_legacy": 100 * agg("base_em") / n,
                     "tol": 100 * agg("base_tol") / n, "strict_em": 100 * agg("base_strict") / n},
        "judge": {"em2": 100 * judge_em2 / n, "em_legacy": 100 * agg("em_paper") / n,
                  "tol": 100 * agg("tol") / n, "strict_em": 100 * agg("strict_em") / n,
                  "f1": 100 * sum(r["f1"] for r in rows_all) / n},
        "delta": {"em2": 100 * (judge_em2 - base_em2) / n,
                  "em_legacy": 100 * (agg("em_paper") - agg("base_em")) / n,
                  "tol": 100 * (agg("tol") - agg("base_tol")) / n,
                  "strict_em": 100 * (agg("strict_em") - agg("base_strict")) / n},
        "out": args.out,
    }
    side = os.path.splitext(args.out)[0] + ".metrics.json"
    with open(side, "w", encoding="utf-8") as g:
        json.dump(meta, g, ensure_ascii=False, indent=2)
    print(f"指标已写入 {side}")


if __name__ == "__main__":
    main()
