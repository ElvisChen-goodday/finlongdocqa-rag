#!/usr/bin/env python3
"""干净版 corrective：第 1 轮 == 单轮基线，逐字相同；只有被判"不完整"才进第 2 轮。

与 q4_agent_a15.py 的区别（这是关键）：
  第 1 轮    query=原问题、baseline SYS、无 CITE 要求、512 token  ← 与基线完全一致
  第 1 轮后  只调答案判官（1 次），NONE 就结束
  第 2 轮    Expansion 用判官的缺失清单改写 query → 重检（页池累加，cap 10）
             仍用 baseline SYS（不引入 CITE 格式税）

这样"架构"的影响才可分离：基线 = 第 1 轮，corrective = 第 1 轮 + 条件重试。

用法：Q4_KEY=... python q4_clean.py --limit 60
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).parent))
import agent_multiround as am      # noqa: E402
import agent_local as al           # noqa: E402
from q4_agent_a15 import Q4LLM, A15Retriever, build_prompt, SYS, PACK, CANDS, RR  # noqa: E402


class CleanAgent:
    def __init__(self, retriever, corpus, llm, judge, expansion,
                 topk=5, cum_cap=10, max_new=512):
        self.r = retriever
        self.c = corpus
        self.llm = llm
        self.judge = judge
        self.exp = expansion
        self.topk = topk
        self.cap = cum_cap
        self.max_new = max_new

    def run_one(self, q):
        co, yr, ques = q["company"], q["year"], q["question"]
        trace = []
        # ── 第 1 轮：与单轮基线完全一致 ──
        hits = self.r.search(co, yr, ques, self.topk, q["_cand"])
        pages = sorted(p for p, _ in hits)
        out = self.llm.chat(SYS, build_prompt(self.c, co, yr, pages, ques), self.max_new)
        pred = am.parse_answer(out)
        verdict = self.judge.check(ques, out).strip()
        trace.append({"round": 1, "pages": pages, "pred": pred, "verdict": verdict[:160]})
        pool = list(hits)

        if not am.is_none_verdict(verdict):
            # ── 第 2 轮：用缺失清单改写 query 重检 ──
            formula, accounts = self.exp.expand(ques, verdict)
            hits2 = self.r.search(co, yr, formula, self.topk + 5, q["_cand"])
            merged = []
            for p, _ in hits2 + pool:
                if p not in merged:
                    merged.append(p)
            pages2 = sorted(merged)[: self.cap]
            out2 = self.llm.chat(SYS, build_prompt(self.c, co, yr, pages2, ques), self.max_new)
            pred2 = am.parse_answer(out2)
            v2 = self.judge.check(ques, out2).strip()
            trace.append({"round": 2, "pages": pages2, "pred": pred2, "verdict": v2[:160],
                          "formula": formula[:120], "accounts": accounts[:6]})
            # 两轮都产出数就取第 2 轮（它看到了更多页）；第 2 轮没数则保留第 1 轮
            if pred2 is not None:
                pred = pred2
            out = out2

        s = am.score(pred, float(q["answer"]))
        return {"id": q["id"], "gold": float(q["answer"]), "pred": pred, "rounds": len(trace),
                "trace": trace, "reply": (out or "")[-400:], **s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--cum-cap", type=int, default=10)
    ap.add_argument("--ids", default="outB1_cite60.jsonl")
    ap.add_argument("--out", default="out_q4_clean60.jsonl")
    args = ap.parse_args()

    cands, qmeta = {}, {}
    for line in open(CANDS, encoding="utf-8"):
        r = json.loads(line)
        cands[r["id"]] = r["cand"]
        qmeta[r["id"]] = r

    ids = []
    for line in open(args.ids, encoding="utf-8"):
        line = line.strip()
        if line:
            o = json.loads(line)
            ids.append(o["id"] if isinstance(o, dict) else o)
    ids = [i for i in ids if i in qmeta][: args.limit]

    qa = {q["id"]: q for q in (json.loads(l) for l in open(am.QA_PATH, encoding="utf-8") if l.strip())}
    qs = []
    for i in ids:
        q = dict(qa[i])
        q["_cand"] = cands[i]
        qs.append(q)

    llm = Q4LLM()
    corpus = al.PackCorpus(PACK)
    retriever = A15Retriever(RR, corpus)
    agent = CleanAgent(retriever, corpus, llm, am.AnswerJudge(llm), am.ExpansionAgent(llm),
                       topk=args.topk, cum_cap=args.cum_cap)

    f = open(args.out, "w", encoding="utf-8")
    t0 = time.time()
    st = [0, 0, 0]
    n2 = 0

    for i, q in enumerate(qs, 1):
        r = agent.run_one(q)
        st[0] += r["em2"]; st[1] += r["em_paper"]; st[2] += r["tol"]
        n2 += r["rounds"] >= 2
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
        if i % 10 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(qs)}  EM2 {100*st[0]/i:.1f}  EM论文 {100*st[1]/i:.1f}"
                  f"  Tol {100*st[2]/i:.1f}  进2轮 {n2}/{i}  {el/i:.1f}s/题"
                  f"  eta {el/i*(len(qs)-i)/60:.0f}min", flush=True)

    f.close()
    n = len(qs)
    print(f"\n===== 干净版 corrective（{n} 题）=====")
    print(f"EM2 {100*st[0]/n:.2f}%  EM论文 {100*st[1]/n:.2f}%  Tol {100*st[2]/n:.2f}%")
    print(f"进第 2 轮 {n2}/{n}｜调用 {llm.calls} 次｜{(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
