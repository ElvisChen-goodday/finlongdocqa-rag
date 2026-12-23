#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CE-select the 5 A15 pages from cands_A15.jsonl -> out_A15.jsonl (pages only).

This reproduces the page-selection step used by the 300-question design study:
  cands_A15.jsonl  (id, q, gold, type, gold_pages, cand, texts)
    -> Qwen3-Reranker-0.6B (2 chunks per page, max score)
    -> RRF(0.5, k=60) with the coarse candidate order
    -> top-5 pages, sorted by page number
    -> out_A15.jsonl  (id, gold, type, pages)

No generator / API is called here; the downstream scripts
(build_prompts_a15.py, q4_judge3.py, q4_loopB.py, recall_at_k.py) only use
`pages` (and id/gold/type) from out_A15.jsonl.

Usage:
  python code/select_pages_a15.py
  python code/select_pages_a15.py --cands lora/cands_A15.jsonl \
      --out results/out_A15.jsonl --reranker /path/to/qwen3_reranker_unified
"""
import argparse
import json
import os
import time
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fdl_paths as P  # noqa: E402

TPL = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
       "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
       "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
       "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
INS = "Given a financial question, retrieve the report page that contains the answer"
YES, NO = 9693, 2152


def chunks2(text: str, cap: int = 3200):
    """Same 2-chunk split used by rerank_and_gen.py / agent_local.CERetriever."""
    if len(text) <= cap:
        return [text]
    lines, acc, parts = text.split("\n"), 0, [[], []]
    half = len(text) / 2
    for line in lines:
        parts[0 if acc < half else 1].append(line)
        acc += len(line) + 1
    return ["\n".join(p)[:cap] for p in parts if p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default=str(P.LORA_DIR / "cands_A15.jsonl"))
    ap.add_argument("--out", default=str(P.RESULTS_DIR / "out_A15.jsonl"))
    ap.add_argument("--reranker", default=str(P.RERANK_MODEL))
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="optional smoke-test limit")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    rows = [json.loads(l) for l in open(args.cands, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"no rows in {args.cands}")

    pairs = []
    for i, r in enumerate(rows):
        for pg in r["cand"]:
            text = r.get("texts", {}).get(str(pg), "")
            for ch in chunks2(text):
                if len(ch.strip()) >= 20:      # empty page -> tokenizer would return 0 tokens
                    pairs.append((i, pg, ch))

    print(f"questions {len(rows)} | CE pairs {len(pairs)} | reranker {args.reranker}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.reranker)
    mdl = AutoModelForCausalLM.from_pretrained(
        args.reranker, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    scores = {}
    t0 = time.time()
    with torch.no_grad():
        for s0 in range(0, len(pairs), args.batch):
            b = pairs[s0:s0 + args.batch]
            enc = tok([TPL.format(ins=INS, q=rows[i]["q"], d=d) for i, _, d in b],
                      return_tensors="pt", padding=True, truncation=True,
                      max_length=args.max_len, add_special_tokens=False).to("cuda")
            hs = mdl.model(**enc).last_hidden_state
            idx = enc["attention_mask"].sum(1) - 1
            lg = mdl.lm_head(hs[torch.arange(len(b)), idx])
            for (i, pg, _), v in zip(b, (lg[:, YES] - lg[:, NO]).float().cpu().numpy()):
                scores[(i, pg)] = max(scores.get((i, pg), -9e9), float(v))
            if (s0 // args.batch) % 200 == 0:
                done = s0 + len(b)
                el = time.time() - t0
                print(f"  {done}/{len(pairs)}  {done / max(el, 1e-9):.0f} pairs/s", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_full = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            ce_rank = {p: k for k, p in enumerate(
                sorted(r["cand"], key=lambda p: -scores.get((i, p), -9e9)))}
            coarse_rank = {p: k for k, p in enumerate(r["cand"])}
            fused = {p: 0.5 / (60 + coarse_rank[p]) + 0.5 / (60 + ce_rank[p]) for p in r["cand"]}
            pages = sorted(p for p, _ in sorted(fused.items(), key=lambda x: -x[1])[: args.topk])
            gold_pages = set(r.get("gold_pages") or [])
            n_full += bool(gold_pages) and gold_pages <= set(pages)
            f.write(json.dumps({
                "id": r["id"], "gold": r["gold"], "type": r.get("type"), "pages": pages,
            }, ensure_ascii=False) + "\n")
    print(f"wrote {out_path}: {len(rows)} questions | gold pages all in top-{args.topk}: "
          f"{100 * n_full / len(rows):.2f}%")


if __name__ == "__main__":
    main()
