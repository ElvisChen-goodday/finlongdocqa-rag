#!/usr/bin/env python3
"""远端：用新 reranker 重排粗排候选 → top-5 → 生成（可选 LoRA adapter）
用法：python3 rerank_and_gen.py cands_test30.jsonl models/rr_fl models/lora_fl results/out_rr_lora.jsonl
"""
import json, os, re, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import fdl_paths as P

BASE = os.environ.get("MODEL_DIR", "models/Qwen3-4B-Instruct-2507")
CAND = sys.argv[1] if len(sys.argv) > 1 else str(P.LORA_DIR / "cands_test30.jsonl")
RR = sys.argv[2] if len(sys.argv) > 2 else P.RERANK_MODEL
ADAPTER = sys.argv[3] if len(sys.argv) > 3 else ""
OUT = sys.argv[4] if len(sys.argv) > 4 else str(P.RESULTS_DIR / "out_rr.jsonl")
KEEP = int(os.environ.get("KEEP", "5"))
BATCH = int(os.environ.get("BATCH", "4"))
MAXC = int(os.environ.get("MAXC", "30000"))

SYS = ("You are a financial analyst. You are given pages from a company's annual report (10-K) in "
       "markdown. Answer the question with a single numeric answer. If the question asks for a "
       "percentage, answer in percent (e.g. 12.77 not 0.1277). Be brief: at most one short "
       "calculation, then the final line: ANSWER: <number>")
SHOT = ("Q: A company reported net sales of $1,200 million in 2023 and $1,000 million in 2022. "
        "What was the percentage increase in net sales?\n"
        "A: (1200 - 1000) / 1000 * 100 = 20.0\nANSWER: 20.0")
INS = "Given a financial question, retrieve the report page that contains the answer"
TPL = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
       "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
       "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
       "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
YES, NO = 9693, 2152
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def chunks2(text, cap=3200):
    if len(text) <= cap:
        return [text]
    lines, acc, parts = text.split("\n"), 0, [[], []]
    half = len(text) / 2
    for l in lines:
        parts[0 if acc < half else 1].append(l)
        acc += len(l) + 1
    return ["\n".join(p)[:cap] for p in parts if p]


def to_num(s):
    t = s.strip().replace("$", "").replace("%", "").replace(",", "").replace(" ", "").rstrip("*.,")
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    try:
        v = float(t)
    except Exception:
        return None
    return -v if neg else v


def parse_answer(text):
    m = re.findall(r"ANSWER:\s*(.+)$", text, re.M)
    if m:
        ns = NUM.findall(m[-1])
        if ns:
            v = to_num(ns[-1])
            if v is not None:
                return v
    for s in reversed(NUM.findall(text)):
        v = to_num(s)
        if v is not None:
            return v
    return None


def decimals(g):
    s = repr(float(g))
    return 6 if "e" in s.lower() else (len(s.split(".")[1]) if "." in s else 0)


def main():
    rows = [json.loads(l) for l in open(CAND, encoding="utf-8")]
    print(f"题 {len(rows)}｜reranker {RR}｜adapter {ADAPTER or 'none'}｜KEEP {KEEP}", flush=True)

    rtok = AutoTokenizer.from_pretrained(RR)
    rmdl = AutoModelForCausalLM.from_pretrained(RR, torch_dtype=torch.bfloat16,
                                                device_map="cuda").eval()
    pairs = []
    for i, r in enumerate(rows):
        for pg in r["cand"]:
            for ch in chunks2(r["texts"].get(str(pg), "")):
                if len(ch.strip()) < 20:      # 空页会导致 tokenizer 出 0 token
                    continue
                pairs.append((i, pg, ch))
    print(f"CE {len(pairs)} 对", flush=True)
    ce = {}
    t0 = time.time()
    with torch.no_grad():
        for s0 in range(0, len(pairs), 16):
            b = pairs[s0:s0+16]
            enc = rtok([TPL.format(ins=INS, q=rows[i]["q"], d=d) for i, pg, d in b],
                       return_tensors="pt", padding=True, truncation=True, max_length=1024,
                       add_special_tokens=False).to("cuda")
            hs = rmdl.model(**enc).last_hidden_state
            idx = enc["attention_mask"].sum(1) - 1
            lg = rmdl.lm_head(hs[torch.arange(len(b)), idx])
            for (i, pg, d), v in zip(b, (lg[:, YES] - lg[:, NO]).float().cpu().numpy()):
                ce[(i, pg)] = max(ce.get((i, pg), -9e9), float(v))
            if (s0 // 16) % 300 == 0:
                done = s0 + len(b)
                el = time.time() - t0
                print(f"  {done}/{len(pairs)}  {done/el:.0f} 对/秒  eta {el/done*(len(pairs)-done):.0f}s",
                      flush=True)
    del rmdl
    torch.cuda.empty_cache()
    print(f"CE 完成 {time.time()-t0:.0f}s", flush=True)

    # 组装 prompt（CE 与粗排 rank 的 RRF，α=0.5）
    prompts, metas = [], []
    full = 0
    for i, r in enumerate(rows):
        cr = {p: k for k, p in enumerate(sorted(r["cand"], key=lambda p: -ce.get((i, p), -9e9)))}
        coarse = {p: k for k, p in enumerate(r["cand"])}
        fused = {p: 0.5 / (60 + coarse[p]) + 0.5 / (60 + cr[p]) for p in r["cand"]}
        pages = sorted([p for p, _ in sorted(fused.items(), key=lambda x: -x[1])[:KEEP]])
        full += set(r["gold_pages"]) <= set(pages)
        body = "\n\n".join("[page %d]\n%s" % (pg, r["texts"].get(str(pg), "")) for pg in pages)[:MAXC]
        prompts.append(SYS + "\n\n" + SHOT + "\n\n--- Document ---\n" + body
                       + "\n--- End ---\n\nQ: " + r["q"] + "\nA:")
        metas.append({"id": r["id"], "gold": r["gold"], "type": r.get("type"), "pages": pages})
    print(f"精排后 top-{KEEP} 金标全中 {100*full/len(rows):.2f}%", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16,
                                               device_map="cuda").eval()
    if ADAPTER:
        from peft import PeftModel
        mdl = PeftModel.from_pretrained(mdl, ADAPTER).eval()

    out, em2, em_p, tol_p = [], 0, 0, 0
    t0 = time.time()
    for s in range(0, len(prompts), BATCH):
        chunk = prompts[s:s+BATCH]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=8192).to("cuda")
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            o = mdl.generate(**enc, position_ids=pos, max_new_tokens=128, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        plen = enc["input_ids"].shape[1]
        for j, m in enumerate(metas[s:s+BATCH]):
            reply = tok.decode(o[j][plen:], skip_special_tokens=True).strip()
            pred = parse_answer(reply)
            g = float(m["gold"])
            d = min(decimals(g), 6)
            ok2 = pred is not None and round(pred, 2) == round(g, 2)
            okp = pred is not None and round(pred, d) == round(g, d)
            okT = pred is not None and abs(pred - g) <= 1e-4 + 1e-3 * max(abs(g), 1e-12)
            em2 += ok2; em_p += okp; tol_p += okT
            out.append({**m, "pred": pred, "em2": bool(ok2), "em_paper": bool(okp),
                        "tol_paper": bool(okT), "reply": reply})
        n = len(out)
        if n % 40 < BATCH:
            print(f"  {n}/{len(prompts)}  EM2 {100*em2/n:.1f}%  EM论文 {100*em_p/n:.1f}%", flush=True)

    n = len(out)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n== {OUT}｜{n} 题｜EM(2位) {100*em2/n:.2f}%｜EM(论文) {100*em_p/n:.2f}%"
          f"｜Tol(论文) {100*tol_p/n:.2f}% ==", flush=True)


if __name__ == "__main__":
    main()
