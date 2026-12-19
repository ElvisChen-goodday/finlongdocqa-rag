#!/usr/bin/env python3
"""agent_local.py — 用本地/远端 GPU 的 4B 驱动 A15 的 corrective 循环（验证架构是否有效）

与 agent_multiround.py 的区别
  · Corpus    → PackCorpus（只读 build_facts_pack.py 打的包，不需要 1.4GB 语料）
  · Retriever → CERetriever（用 rr_fl 在 20.6 页候选内精排，复现 27.00 的取页方式）
  · LLM       → LocalLLM（Qwen3-4B + LoRA，可选 adapter）

用法（远端）
  python3 agent_local.py --limit 300 --rounds 1 --topk 5 --out out_r1.jsonl
  python3 agent_local.py --limit 300 --rounds 2 --topk 5 --cum-cap 8 --out out_r2.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import agent_multiround as am
import fdl_paths as P


# ─────────────────────────── 打包语料 ───────────────────────────
class PackCorpus:
    """读 build_facts_pack.py 的产物，接口与 am.Corpus 一致。"""

    def __init__(self, path: str):
        self.data: Dict[Tuple[str, str], Dict[int, am.Page]] = {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            pages = {}
            for pstr, d in r["pages"].items():
                pages[int(pstr)] = am.Page(page=int(pstr), text=d["text"], rows=d["rows"],
                                           row_vals={k: v for k, v in d["vals"].items()},
                                           row_units={k: float(v) for k, v in d["units"].items()})
            self.data[(r["company"], r["year"])] = pages
        print(f"[pack] 报告 {len(self.data)}｜页 {sum(len(v) for v in self.data.values()):,}", flush=True)

    def pages(self, company: str, year: str) -> Dict[int, am.Page]:
        return self.data.get((company, year), {})


# ─────────────────────────── 候选内精排（rr_fl） ───────────────────────────
class CERetriever:
    """在给定候选页内用 Qwen3-Reranker 打分（与 rerank_and_gen 同口径：2 段取 max）。"""

    TPL = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
           "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
           "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
           "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    INS = "Given a financial question, retrieve the report page that contains the answer"
    YES, NO = 9693, 2152

    def __init__(self, rr_path: str, max_len: int = 1024, batch: int = 16):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(rr_path)
        self.mdl = AutoModelForCausalLM.from_pretrained(
            rr_path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
        self.max_len, self.batch = max_len, batch
        print(f"[CE] {rr_path} loaded", flush=True)

    @staticmethod
    def _chunks(text: str, cap: int = 3200) -> List[str]:
        if len(text) <= cap:
            return [text]
        lines = text.split("\n")
        half, acc = len(text) / 2, 0
        parts = [[], []]
        for l in lines:
            parts[0 if acc < half else 1].append(l)
            acc += len(l) + 1
        return ["\n".join(p)[:cap] for p in parts if p]

    def search(self, company: str, year: str, query: str, k: int,
               cand_pages: Optional[List[int]] = None,
               corpus: Optional[PackCorpus] = None) -> List[Tuple[int, float]]:
        if not cand_pages or corpus is None:
            return []
        pm = corpus.pages(company, year)
        pairs = []
        for pg in cand_pages:
            if pg not in pm:
                continue
            for ch in self._chunks(pm[pg].text):
                if len(ch.strip()) >= 20:
                    pairs.append((pg, ch))
        if not pairs:
            return []
        scores: Dict[int, float] = {}
        with self.torch.no_grad():
            for s in range(0, len(pairs), self.batch):
                b = pairs[s:s + self.batch]
                enc = self.tok([self.TPL.format(ins=self.INS, q=query, d=d) for _, d in b],
                               return_tensors="pt", padding=True, truncation=True,
                               max_length=self.max_len, add_special_tokens=False).to("cuda")
                hs = self.mdl.model(**enc).last_hidden_state
                idx = enc["attention_mask"].sum(1) - 1
                lg = self.mdl.lm_head(hs[self.torch.arange(len(b)), idx])
                v = (lg[:, self.YES] - lg[:, self.NO]).float().cpu().numpy()
                for (pg, _), x in zip(b, v):
                    scores[pg] = max(scores.get(pg, -9e9), float(x))
        # 与 rerank_and_gen 同口径：CE rank 与粗排(候选序) rank 做 RRF α=0.5
        coarse = {pg: i for i, pg in enumerate(cand_pages)}
        ce_rank = {pg: i for i, (pg, _) in enumerate(sorted(scores.items(), key=lambda x: -x[1]))}
        fused = {pg: 0.5 / (60 + coarse.get(pg, 999)) + 0.5 / (60 + ce_rank[pg]) for pg in scores}
        return sorted(fused.items(), key=lambda x: -x[1])[:k]


# ─────────────────────────── 本地 4B ───────────────────────────
class LocalLLM:
    def __init__(self, model_dir: str, adapter: str = "", max_new: int = 384, workers: int = 4):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.max_new = max_new
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16,
                                                   device_map="cuda").eval()
        if adapter:
            from peft import PeftModel
            mdl = PeftModel.from_pretrained(mdl, adapter).eval()
        self.mdl = mdl
        import threading
        self.lock = threading.Lock()      # 单卡串行生成，避免 KV 抖动
        print(f"[LLM] {model_dir} adapter={adapter or '-'}", flush=True)

    def chat_raw(self, user: str, max_tokens: int = 0) -> str:
        """只有一条 user 消息，无 system role —— 与 rerank_and_gen.py 完全一致。"""
        text = self.tok.apply_chat_template([{"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True)
        return self._gen(text, max_tokens)

    def chat(self, system: str, user: str, max_tokens: int = 0) -> str:
        text = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        return self._gen(text, max_tokens)

    def _gen(self, text: str, max_tokens: int = 0) -> str:
        enc = self.tok([text], return_tensors="pt", truncation=True, max_length=8192).to("cuda")
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        n = max_tokens or self.max_new
        with self.lock, self.torch.no_grad():
            o = self.mdl.generate(**enc, position_ids=pos, max_new_tokens=n, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(o[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ─────────────────────────── 主流程 ───────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default=str(P.LORA_DIR / "cands_A15.jsonl"))
    ap.add_argument("--qa", default=str(P.QA))
    ap.add_argument("--pack", default=str(P.LORA_DIR / "pack_reports.jsonl"))
    ap.add_argument("--model-dir", default=os.environ.get("GEN_BASE", "models/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--adapter", default=os.environ.get("ADAPTER_DIR", "models/lora_fl"))
    ap.add_argument("--rr", default=P.RERANK_MODEL)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--cum-cap", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(P.RESULTS_DIR / "out_agent.jsonl"))
    ap.add_argument("--no-expand", action="store_true", help="关掉 Expansion（query=原问题）")
    ap.add_argument("--no-cite", action="store_true", help="关掉 CITE 契约与 L2（复现 27.00 的 prompt）")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--no-judge", action="store_true", help="关掉答案判官（rounds=1 时它改不了结果）")
    args = ap.parse_args()

    qa = {q["id"]: q for q in (json.loads(l) for l in open(args.qa, encoding="utf-8")
                               if l.strip())}
    cands = [json.loads(l) for l in open(args.cands, encoding="utf-8")][: args.limit]

    corpus = PackCorpus(args.pack)
    ce = CERetriever(args.rr)
    llm = LocalLLM(args.model_dir, args.adapter, max_new=args.max_new, workers=args.workers)

    class _Retriever:      # 把 corpus 绑进 CE 检索
        def search(self, company, year, query, k, cand_pages=None):
            return ce.search(company, year, query, k, cand_pages, corpus)

    judge = am.DocJudge(corpus, ce=None)
    agent = am.A15Agent(retriever=_Retriever(), corpus=corpus, llm=llm, doc_judge=judge,
                        answer_judge=am.AnswerJudge(llm), expansion=am.ExpansionAgent(llm),
                        solver=am.SolvingAgent(llm), rounds=args.rounds, topk=args.topk,
                        cum_cap=args.cum_cap, tiebreak=None)

    # ── 消融开关 ──
    if args.no_expand:
        agent.expansion.expand = lambda question, missing="": (question, [])
        print("[ablate] expansion OFF（query=原问题）", flush=True)
    if args.no_expand and args.no_cite:
        _SHOT = ("Q: A company reported net sales of $1,200 million in 2023 and $1,000 million in 2022. "
                 "What was the percentage increase in net sales?\n"
                 "A: (1200 - 1000) / 1000 * 100 = 20.0\nANSWER: 20.0")
        _SYS = ("You are a financial analyst. You are given pages from a company's annual report (10-K) "
                "in markdown. Answer the question with a single numeric answer. If the question asks "
                "for a percentage, answer in percent (e.g. 12.77 not 0.1277). Be brief: at most one "
                "short calculation, then the final line: ANSWER: <number>")

        def _baseline_solve(question, formula, pages, max_chars=30000, notes=""):
            body = "\n\n".join("[page %d]\n%s" % (p.page, p.text) for p in pages)[:max_chars]
            prompt = (_SYS + "\n\n" + _SHOT + "\n\n--- Document ---\n" + body
                      + "\n--- End ---\n\nQ: " + question + "\nA:")
            return llm.chat_raw(prompt, max_tokens=128)

        agent.solver.solve = _baseline_solve
        print("[ablate] prompt = 27.00 原版（单条 user + SHOT + 128 tokens）", flush=True)

    if args.no_judge:
        agent.answer_judge.check = lambda q, s_: "NONE"
        print("[ablate] answer judge OFF", flush=True)

    if args.no_cite:
        am.SolvingAgent.SYS = ("You are a financial analyst. You are given pages from a company's annual "
                               "report in markdown. Answer the question with a single numeric answer. If "
                               "the question asks for a percentage, answer in percent (e.g. 12.77 not "
                               "0.1277). Be brief: at most one short calculation, then the final line: "
                               "ANSWER: <number>")
        agent.doc_judge.check_citations = lambda *a, **k: am.DocVerdict(ok=True, note="L2 off")
        print("[ablate] CITE/L2 OFF（prompt 回到 27.00 版本）", flush=True)

    # 诊断计数
    stat = {"n": 0, "json_ok": 0, "accts": 0, "cites": 0, "none": 0,
            "skipped": 0, "rounds": 0, "em2": 0, "emp": 0, "tol": 0, "cov": 0}

    def work(r):
        q = dict(qa[r["id"]])
        q["_cand"] = r["cand"]
        return agent.run_one(q)

    out = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=1) as ex:      # CE 与生成都在同一张卡上，串行更稳
        for rec in ex.map(work, cands):
            out.append(rec)
            n = len(out)
            stat["n"] = n
            stat["json_ok"] += bool(next((t for t in rec["trace"]), {}).get("accounts"))
            stat["accts"] += sum(len(t.get("accounts") or []) for t in rec["trace"])
            stat["rounds"] += rec["rounds"]
            stat["skipped"] += sum(1 for t in rec["trace"]
                                   if str(t.get("answer_verdict", "")).startswith("SKIPPED"))
            stat["em2"] += rec["em2"]
            stat["emp"] += rec["em_paper"]
            stat["tol"] += rec["tol"]
            stat["cov"] += rec["gold_cov"]
            if n % 20 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(cands)}  EM2 {100*stat['em2']/n:.1f}%  EM论文 {100*stat['emp']/n:.1f}%"
                      f"  平均轮数 {stat['rounds']/n:.2f}  {el/n:.1f}s/题  eta {el/n*(len(cands)-n)/60:.0f}min",
                      flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = stat["n"]
    print(f"\n== {args.out}｜{n} 题｜EM2 {100*stat['em2']/n:.2f}%｜EM(论文) {100*stat['emp']/n:.2f}%"
          f"｜Tol {100*stat['tol']/n:.2f}%｜覆盖 {100*stat['cov']/n:.2f}%"
          f"｜平均轮数 {stat['rounds']/n:.2f}")
    print(f"   诊断：expansion 出 accounts 的题 {stat['json_ok']}（{100*stat['json_ok']/n:.0f}%）"
          f"｜SKIP(L1 missing) {stat['skipped']}｜总科目 {stat['accts']}")


if __name__ == "__main__":
    main()
