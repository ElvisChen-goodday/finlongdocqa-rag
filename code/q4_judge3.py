#!/usr/bin/env python3
"""两态答案判官（Qwen4）：NONE 放行 / MISSING → 并集重检（≤3 轮）。

历史命名说明：文件名 q4_judge3.py 与 results/out_judge3.jsonl 来自早期三态版本
（当时还有 WORDING 支路）；当前 JUDGE_SYS / ask_judge 只返回 NONE / MISSING，
WORDING 已删除。第 1 轮复用基线答案（与 out_q4_5p300 逐字一致），只有被判
MISSING 才动作。
用法：Q4_KEY=... python q4_judge3.py --limit 300
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).parent))
import agent_multiround as am      # noqa: E402
import agent_local as al           # noqa: E402
from q4_agent_a15 import Q4LLM, SYS, SHOT  # noqa: E402
from q4_loopB import FullCorpus, CORPUS     # noqa: E402
from em_paper import answer_string, strict_em, f1  # noqa: E402

JUDGE_SYS = ("You audit a financial QA answer against its question. Return ONLY compact JSON:\n"
             '{"verdict": "NONE" | "MISSING",\n'
             ' "components": ["<operand names the answer never computes or mentions>"]}\n'
             "Rules:\n"
             "- MISSING: the answer lacks a number/step for an operand required to compute the result.\n"
             "- NONE: every required operand is present and used (wording differences do not matter).\n"
             "Exactly one verdict. No prose, no markdown fences.")


def ask_judge(llm, question, answer):
    raw = llm.chat(JUDGE_SYS, f"# Question\n{question}\n\n# Proposed Answer\n{answer}", 300)
    v, comps = "NONE", []
    try:
        m = re.search(r"\{.*\}", raw or "", re.S)
        o = json.loads(m.group(0)) if m else {}
        v = str(o.get("verdict", "NONE")).strip().upper()
        comps = [str(x) for x in (o.get("components") or [])][:6]
    except Exception:
        if am.is_none_verdict(raw):
            v = "NONE"
    if v != "MISSING":            # 只认 MISSING，其余一律当 NONE：不动作
        v = "NONE"
    return v, comps


class Agent3:
    def __init__(self, llm, corpus, bge, ce, rounds=3, topk=5, coarse=30, max_new=512):
        self.llm, self.corpus, self.bge, self.ce = llm, corpus, bge, ce
        self.rounds, self.topk, self.coarse, self.max_new = rounds, topk, coarse, max_new

    def solve(self, question, company, year, pages, hint=""):
        pm = self.corpus.pages(company, year)
        body = "\n\n".join(f"[page {p}]\n{pm[p].text}" for p in pages if p in pm)[:30000]
        q = question + (f"\n\n{hint}" if hint else "")
        prompt = (SYS + "\n\n" + SHOT + "\n\n--- Document ---\n" + body +
                  "\n--- End ---\n\nQ: " + q + "\nA:")
        return self.llm.chat("", prompt, self.max_new)

    def run_one(self, q, base_pages, base_pred, base_reply=""):
        co, yr, ques = q["company"], q["year"], q["question"]
        pages = list(base_pages)
        pred = base_pred
        ans = base_reply or f"ANSWER: {base_pred}"
        trace = []
        for rnd in range(1, self.rounds + 1):
            v, comps = ask_judge(self.llm, ques, ans)
            trace.append({"round": rnd, "verdict": v, "components": comps[:4],
                          "pred": pred, "pages": pages[:8]})
            if v == "NONE":
                break
            # MISSING：合并 + CE 重排，换/补页
            query = " ".join(comps) or ques
            coarse = self.bge.search(co, yr, query, self.coarse)
            cand = list(dict.fromkeys(list(pages) + [p for p, _ in coarse]))
            hits = self.ce.search(co, yr, ques, self.topk, cand, self.corpus)
            pages = sorted(p for p, _ in hits) or pages
            out = self.solve(ques, co, yr, pages)
            p2 = am.parse_answer(out)
            if p2 is not None:
                pred, ans = p2, out

        s = am.score(pred, float(q["answer"]))
        raw = answer_string(ans)
        return {"id": q["id"], "gold": float(q["answer"]), "pred": pred,
                "rounds": len(trace), "trace": trace, "reply": ans or "",
                "strict_em": strict_em(raw, float(q["answer"])),
                "strict_f1": f1(raw, float(q["answer"])), **s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="out_judge3.jsonl")
    args = ap.parse_args()

    qa = {q["id"]: q for q in (json.loads(l) for l in open(am.QA_PATH, encoding="utf-8") if l.strip())}
    base = {json.loads(l)["id"]: json.loads(l) for l in open("out_A15.jsonl", encoding="utf-8")}
    solver = {json.loads(l)["id"]: json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")}
    ids = [i for i in solver if i in base and i in qa][: args.limit]

    llm = Q4LLM()
    corpus = FullCorpus(CORPUS)
    bge = am.Retriever(am.INDEX)
    ce = al.CERetriever(os.environ.get("RERANK_MODEL", "models/qwen3_reranker_unified"))
    agent = Agent3(llm, corpus, bge, ce, rounds=args.rounds)

    f = open(args.out, "w", encoding="utf-8")
    t0 = time.time()
    st = [0, 0, 0]
    st_s = [0, 0.0, 0.0]   # strict EM / F1 / 基线 strict EM
    cnt = {"NONE": 0, "MISSING": 0}
    fix = brk = 0
    for i, qid in enumerate(ids, 1):
        q = qa[qid]
        r = agent.run_one(q, base[qid]["pages"], solver[qid]["pred"], solver[qid].get("reply", ""))
        st[0] += r["em2"]; st[1] += r["em_paper"]; st[2] += r["tol"]
        st_s[0] += r["strict_em"]; st_s[1] += r["strict_f1"]
        st_s[2] += strict_em(answer_string(solver[qid].get("reply", "")), float(q["answer"]))
        if r["trace"]:
            cnt[r["trace"][0]["verdict"]] = cnt.get(r["trace"][0]["verdict"], 0) + 1
        b = solver[qid]["em_paper"]
        fix += (not b) and r["em_paper"]
        brk += b and (not r["em_paper"])
        # 基线侧的完整记录，供 em_three_ways.py 离线复算（不再依赖手填数字）
        r.update({"base_em": b, "base_pred": solver[qid].get("pred"),
                  "base_tol": solver[qid].get("tol", False),
                  "base_reply": solver[qid].get("reply", ""),
                  "base_strict": strict_em(answer_string(solver[qid].get("reply", "")),
                                           float(q["answer"]))})
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
        if i % 20 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(ids)}  EM {100*st[1]/i:.1f}  Tol {100*st[2]/i:.1f}"
                  f"  NONE {cnt['NONE']} MISS {cnt['MISSING']}"
                  f"  {el/i:.1f}s/题  eta {el/i*(len(ids)-i)/60:.0f}min", flush=True)
    f.close()

    n = len(ids)
    b_em = sum(1 for i in ids if solver[i]["em_paper"])
    b_tol = sum(1 for i in ids if solver[i]["tol"])
    print(f"\n===== 两态判官（Qwen4）{n} 题 =====")
    print(f"基线      EM {100*b_em/n:.2f}%  Tol {100*b_tol/n:.2f}%")
    print(f"两态判官  EM {100*st[1]/n:.2f}%  Tol {100*st[2]/n:.2f}%"
          f"｜Δ EM {100*(st[1]-b_em)/n:+.2f}pp  Δ Tol {100*(st[2]-b_tol)/n:+.2f}pp")
    print(f"第1轮判官分布: NONE {cnt['NONE']}｜MISSING {cnt['MISSING']}")
    print(f"严格口径（论文 §A.3）：基线 EM {100*st_s[2]/n:.2f}% → 判官 {100*st_s[0]/n:.2f}%"
          f"（{100*(st_s[0]-st_s[2])/n:+.2f}pp）｜F1 {100*st_s[1]/n:.2f}%")
    print(f"修好 {fix}｜改坏 {brk}｜调用 {llm.calls} 次｜{(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
