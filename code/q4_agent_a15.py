#!/usr/bin/env python3
"""Qwen4 版 A15 agent：单轮基线 vs corrective 循环（同一候选池、同一 CE、同一批题）。

两臂共用 A15 的检索链路（候选 15+15 并集 → rr_fl CE → RRF α=0.5 → top-5），
差异只来自架构：
  臂 A  单轮：问题 → top-5 → 一次生成
  臂 B  corrective：Expansion → CE→top-5 → L1/L1.5 → Solving → L2 + 答案判官 → 可能第 2 轮

用法：Q4_KEY=... python q4_agent_a15.py --limit 60 --rounds 2 --topk 5 --cum-cap 10
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import requests

sys.path.insert(0, str(Path(__file__).parent))
import agent_multiround as am      # noqa: E402
import agent_local as al           # noqa: E402
import fdl_paths as P

BASE = os.environ.get("Q4_BASE", "http://localhost:8001/v1")
MODEL = os.environ.get("Q4_MODEL", "Qwen4-35B-A3B-NVFP4")
KEY = os.environ["Q4_KEY"]
MAXC = 30000
_HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.environ.get("PACK_A15", os.path.join(_HERE, "lora", "pack_reports.jsonl"))
CANDS = os.environ.get("CANDS_A15", os.path.join(_HERE, "lora", "cands_A15.jsonl"))
RR = os.environ.get("RERANK_MODEL", os.path.join(_HERE, "models", "qwen3_reranker_unified"))

SYS = ("You are a financial analyst. You are given pages from a company's annual report (10-K) in "
       "markdown. Answer the question with a single numeric answer. If the question asks for a "
       "percentage, answer in percent (e.g. 12.77 not 0.1277). Be brief: at most one short "
       "calculation, then the final line: ANSWER: <number>")
SHOT = ("Q: A company reported net sales of $1,200 million in 2023 and $1,000 million in 2022. "
        "What was the percentage increase in net sales?\n"
        "A: (1200 - 1000) / 1000 * 100 = 20.0\nANSWER: 20.0")


class Q4LLM:
    """OpenAI 兼容端点，关 thinking，限速（服务端串行）。"""

    def __init__(self, rpm: int = 28):
        self.interval = 60.0 / rpm
        self.lock = threading.Lock()
        self.next_t = 0.0
        self.calls = 0
        self.tin = 0
        self.tout = 0

    def _wait(self):
        with self.lock:
            now = time.time()
            if now < self.next_t:
                time.sleep(self.next_t - now)
                now = time.time()
            self.next_t = now + self.interval

    def chat(self, system: str, user: str, max_tokens: int = 512) -> str:
        body = {"model": MODEL,
                "messages": ([{"role": "system", "content": system}] if system else [])
                            + [{"role": "user", "content": user}],
                "temperature": 0, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}}
        last = ""
        for k in range(5):
            self._wait()
            try:
                r = requests.post(f"{BASE}/chat/completions", json=body, timeout=300,
                                  headers={"Authorization": "Bearer " + KEY})
                if r.status_code == 200:
                    j = r.json()
                    u = j.get("usage") or {}
                    with self.lock:
                        self.calls += 1
                        self.tin += u.get("prompt_tokens", 0)
                        self.tout += u.get("completion_tokens", 0)
                    return j["choices"][0]["message"].get("content") or ""
                last = f"HTTP {r.status_code}: {r.text[:120]}"
                if r.status_code == 429:
                    time.sleep(10)
            except Exception as e:                        # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
            time.sleep(1.5 * (k + 1))
        raise RuntimeError(f"Qwen4 调用失败：{last}")


class A15Retriever(al.CERetriever):
    """A15Agent 调 5 参数 search，这里把 corpus 绑进去。"""

    def __init__(self, rr_path, corpus):
        super().__init__(rr_path)
        self.corpus = corpus

    def search(self, company, year, query, k, cand=None):   # noqa: D401
        return super().search(company, year, query, k, cand, self.corpus)


def build_prompt(corpus, company, year, pages, question):
    pm = corpus.pages(company, year)
    body = "\n\n".join("[page %d]\n%s" % (p, pm[p].text) for p in pages if p in pm)[:MAXC]
    return SYS + "\n\n" + SHOT + "\n\n--- Document ---\n" + body + \
           "\n--- End ---\n\nQ: " + question + "\nA:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--cum-cap", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--ids", default="", help="只跑这些 id")
    ap.add_argument("--out-base", default="out_q4_base60.jsonl")
    ap.add_argument("--out-agent", default="out_q4_agent60.jsonl")
    args = ap.parse_args()

    cands, qmeta = {}, {}
    for line in open(CANDS, encoding="utf-8"):
        r = json.loads(line)
        cands[r["id"]] = r["cand"]
        qmeta[r["id"]] = r

    if args.ids:
        ids = []
        for line in open(args.ids, encoding="utf-8"):
            line = line.strip()
            if line:
                o = json.loads(line)
                ids.append(o["id"] if isinstance(o, dict) else o)
        ids = [i for i in ids if i in qmeta][: args.limit]
    else:
        ids = list(qmeta)[: args.limit]

    qa = {q["id"]: q for q in (json.loads(l) for l in open(am.QA_PATH, encoding="utf-8") if l.strip())}
    qs = []
    for i in ids:
        q = dict(qa[i])
        q["_cand"] = cands[i]
        qs.append(q)

    print(f"题 {len(qs)}｜rounds {args.rounds}｜topk {args.topk}｜cum_cap {args.cum_cap}", flush=True)
    llm = Q4LLM()
    corpus = al.PackCorpus(PACK)
    retriever = A15Retriever(RR, corpus)
    doc_judge = am.DocJudge(corpus, ce=None)
    agent = am.A15Agent(retriever=retriever, corpus=corpus, llm=llm, doc_judge=doc_judge,
                        answer_judge=am.AnswerJudge(llm), expansion=am.ExpansionAgent(llm),
                        solver=am.SolvingAgent(llm), rounds=args.rounds, topk=args.topk,
                        cum_cap=args.cum_cap)

    fb = open(args.out_base, "w", encoding="utf-8")
    fa = open(args.out_agent, "w", encoding="utf-8")
    t0 = time.time()
    nb = [0, 0, 0]
    na = [0, 0, 0]
    nrounds = 0
    nskip = 0

    for i, q in enumerate(qs, 1):
        # ── 臂 A：单轮基线（A15 选页 top-5，无判官）──
        hits = retriever.search(q["company"], q["year"], q["question"], args.topk, q["_cand"])
        bp = sorted(p for p, _ in hits)
        out_b = llm.chat(SYS, build_prompt(corpus, q["company"], q["year"], bp, q["question"]),
                         args.max_new)
        pb = am.parse_answer(out_b)
        sb = am.score(pb, float(q["answer"]))
        rb = {"id": q["id"], "gold": float(q["answer"]), "pred": pb, "pages": bp,
              "reply": out_b[-400:], **sb}
        nb[0] += sb["em2"]; nb[1] += sb["em_paper"]; nb[2] += sb["tol"]
        fb.write(json.dumps(rb, ensure_ascii=False) + "\n"); fb.flush()

        # ── 臂 B：corrective ──
        try:
            ra = agent.run_one(q)
        except Exception as e:                          # noqa: BLE001
            print(f"  [{q['id']}] agent ERR {type(e).__name__}: {e}", flush=True)
            ra = {"id": q["id"], "gold": float(q["answer"]), "pred": None, "em2": False,
                  "em_paper": False, "tol": False, "error": str(e)[:200], "rounds": 0, "trace": []}
        na[0] += ra["em2"]; na[1] += ra["em_paper"]; na[2] += ra["tol"]
        nrounds += ra.get("rounds", 0)
        nskip += sum(1 for t in ra.get("trace", [])
                     if str(t.get("answer_verdict", "")).startswith("SKIPPED"))
        fa.write(json.dumps(ra, ensure_ascii=False) + "\n"); fa.flush()

        if i % 5 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(qs)}  基线 EM2 {100*nb[0]/i:.1f} EM {100*nb[1]/i:.1f} Tol {100*nb[2]/i:.1f}"
                  f"｜agent EM2 {100*na[0]/i:.1f} EM {100*na[1]/i:.1f} Tol {100*na[2]/i:.1f}"
                  f"｜均轮 {nrounds/i:.2f}｜{el/i:.1f}s/题  eta {el/i*(len(qs)-i)/60:.0f}min", flush=True)

    fb.close(); fa.close()
    n = len(qs)
    print(f"\n===== {n} 题 =====")
    print(f"臂A 单轮       EM2 {100*nb[0]/n:.2f}%  EM论文 {100*nb[1]/n:.2f}%  Tol {100*nb[2]/n:.2f}%")
    print(f"臂B corrective EM2 {100*na[0]/n:.2f}%  EM论文 {100*na[1]/n:.2f}%  Tol {100*na[2]/n:.2f}%")
    print(f"差（B−A）      EM2 {100*(na[0]-nb[0])/n:+.2f}pp  EM论文 {100*(na[1]-nb[1])/n:+.2f}pp"
          f"  Tol {100*(na[2]-nb[2])/n:+.2f}pp")
    print(f"平均轮数 {nrounds/n:.2f}｜L1 跳过 {nskip} 次｜调用 {llm.calls} 次"
          f"｜token 入 {llm.tin:,} 出 {llm.tout:,}｜{(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
