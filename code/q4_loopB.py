#!/usr/bin/env python3
"""B 方案：我们的检索 + 论文的循环（第 1 轮 = 基线，逐字一致）。

差异只在"第 2 轮之后"：
  第 1 轮   页 = out_A15.jsonl 里那 5 页（基线原样）；query 就是原问题；baseline SYS（无 CITE）
  判官     L1（Expansion 抽的 accounts 在不在页里）——纯规则
  第 2 轮   **不冻结**：全报告 BGE top-30 → CE 精排 → top-5 → 重答
            query 两种模式：
              expand = Expansion(问题 + 缺失清单) 生成的公式   ← 论文原样
              rule   = 缺失科目名直接拼接                      ← 不用模型改写
  轮数     ≤3，最终答案取最后一轮（论文行为）

用法：Q4_KEY=... python q4_loopB.py --limit 300 --mode rule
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
from q4_agent_a15 import Q4LLM, SYS, SHOT  # noqa: E402  (SYS/SHOT = 基线提示，逐字一致)

CORPUS = Path(r"D:/RAG/finlongdoc_corpus")


class FullCorpus:
    """整份报告的所有页（第 2 轮不冻结候选池，需要任意页都能取到）。"""

    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}

    def pages(self, company, year):
        key = (company, str(year))
        if key in self.cache:
            return self.cache[key]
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
        return out


class BAgent:
    def __init__(self, llm, corpus, bge, ce, judge, expansion, mode="rule",
                 rounds=3, topk=5, coarse=30, max_new=512):
        self.llm, self.corpus, self.bge, self.ce = llm, corpus, bge, ce
        self.judge, self.exp = judge, expansion
        self.mode, self.rounds, self.topk, self.coarse = mode, rounds, topk, coarse
        self.max_new = max_new

    def _pages_text(self, company, year, pages):
        pm = self.corpus.pages(company, year)
        return "\n\n".join(f"[page {p}]\n{pm[p].text}" for p in pages if p in pm)

    def _solve(self, question, company, year, pages):
        pm = self.corpus.pages(company, year)
        body = "\n\n".join(f"[page {p}]\n{pm[p].text}" for p in pages if p in pm)[:30000]
        prompt = (SYS + "\n\n--- Document ---\n" + body + "\n--- End ---\n\nQ: " +
                  question + "\nA:")
        return self.llm.chat(SYS, prompt, self.max_new)

    def run_one(self, q, base_pages, base_pred=None):
        co, yr, ques = q["company"], q["year"], q["question"]
        trace = []
        # ── 第 1 轮：完全复用基线结果（同一 5 页、同一 prompt、同一次生成）──
        pages = list(base_pages)
        pred = base_pred
        formula, accounts = self.exp.expand(ques)
        dv = self.judge.check_accounts(co, yr, pages, accounts)
        trace.append({"round": 1, "pages": pages, "pred": pred, "missing": dv.missing[:6],
                      "accounts": len(accounts)})

        prev = pred
        while dv.missing and len(trace) < self.rounds:
            # ── 第 2..N 轮：全报告检索（不冻结）──
            if self.mode == "expand":
                query, _ = self.exp.expand(ques, ", ".join(dv.missing))
            else:
                query = " ".join(dv.missing)
            coarse = self.bge.search(co, yr, query, self.coarse)
            if self.mode == "merge":
                # 关键差异：新旧页**合并**后，用原问题做 CE 重排（不再整批替换）
                cand = list(dict.fromkeys(list(pages) + [p for p, _ in coarse]))
                hits = self.ce.search(co, yr, ques, self.topk, cand, self.corpus)
            else:
                hits = self.ce.search(co, yr, query, self.topk, [p for p, _ in coarse], self.corpus)
            pages = sorted(p for p, _ in hits) or [p for p, _ in coarse[: self.topk]]
            out = self._solve(ques, co, yr, pages)
            pred = am.parse_answer(out)
            dv = self.judge.check_accounts(co, yr, pages, accounts)
            trace.append({"round": len(trace) + 1, "pages": pages, "pred": pred,
                          "missing": dv.missing[:6], "query": query[:80]})
            prev = pred

        s = am.score(pred, float(q["answer"]))
        return {"id": q["id"], "gold": float(q["answer"]), "pred": pred,
                "rounds": len(trace), "trace": trace, **s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--mode", choices=["rule", "expand", "merge"], default="merge")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out_path = args.out or f"out_loopB_{args.mode}.jsonl"

    qa = {q["id"]: q for q in (json.loads(l) for l in open(am.QA_PATH, encoding="utf-8") if l.strip())}
    base = {json.loads(l)["id"]: json.loads(l) for l in open("out_A15.jsonl", encoding="utf-8")}
    solver = {json.loads(l)["id"]: json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")}
    ids = [i for i in solver if i in base and i in qa][: args.limit]
    print(f"题 {len(ids)}｜mode {args.mode}｜rounds≤{args.rounds}｜topk {args.topk}", flush=True)

    llm = Q4LLM()
    corpus = FullCorpus(CORPUS)
    bge = am.Retriever(am.INDEX)
    ce = al.CERetriever(r"D:/RAG/table_qa/models/qwen3_reranker_unified")
    judge = am.DocJudge(corpus, ce=None)
    agent = BAgent(llm, corpus, bge, ce, judge, am.ExpansionAgent(llm),
                   mode=args.mode, rounds=args.rounds, topk=args.topk)

    f = open(out_path, "w", encoding="utf-8")
    t0 = time.time()
    st = [0, 0, 0]
    trig = 0
    rounds_sum = 0
    improved = broke = 0

    for i, qid in enumerate(ids, 1):
        q = qa[qid]
        r = agent.run_one(q, base[qid]["pages"], solver[qid]["pred"])
        st[0] += r["em2"]; st[1] += r["em_paper"]; st[2] += r["tol"]
        trig += r["rounds"] > 1
        rounds_sum += r["rounds"]
        b = solver[qid]["em_paper"]
        if (not b) and r["em_paper"]:
            improved += 1
        if b and (not r["em_paper"]):
            broke += 1
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
        if i % 20 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(ids)}  EM2 {100*st[0]/i:.1f}  EM论文 {100*st[1]/i:.1f}"
                  f"  Tol {100*st[2]/i:.1f}  触发 {trig}/{i}  均轮 {rounds_sum/i:.2f}"
                  f"  {el/i:.1f}s/题  eta {el/i*(len(ids)-i)/60:.0f}min", flush=True)
    f.close()

    n = len(ids)
    s_em = sum(1 for i in ids if solver[i]["em_paper"])
    s_tol = sum(1 for i in ids if solver[i]["tol"])
    print(f"\n===== B（{args.mode}）{n} 题 =====")
    print(f"基线（同 300 题）EM {100*s_em/n:.2f}%  Tol {100*s_tol/n:.2f}%")
    print(f"循环        EM {100*st[1]/n:.2f}%  Tol {100*st[2]/n:.2f}%"
          f"｜Δ EM {100*(st[1]-s_em)/n:+.2f}pp  Δ Tol {100*(st[2]-s_tol)/n:+.2f}pp")
    print(f"触发第 2 轮 {trig}/{n} = {100*trig/n:.1f}%｜平均轮数 {rounds_sum/n:.2f}"
          f"｜修好 {improved}｜改坏 {broke}")
    print(f"调用 {llm.calls} 次｜{(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
