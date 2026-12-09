#!/usr/bin/env python3
"""BGE-M3 全量页级索引

输入：D:/RAG/finlongdoc_corpus/<TICKER>/<YEAR>.json（219,631 页）
输出：D:/RAG/finlongdoc_index/
  vectors.npy   float16 [N,1024]，已 L2 归一化
  meta.jsonl    每行 {i, company, year, page, nchars}
用法：python build_bge_index.py [--max-len 1024] [--batch 32]
"""
import argparse, json, os, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

CORPUS = Path(r"D:/RAG/finlongdoc_corpus")
OUT = Path(r"D:/RAG/finlongdoc_index")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit-files", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    files = sorted(CORPUS.glob("*/*.json"))
    if a.limit_files:
        files = files[:a.limit_files]
    print(f"报告 {len(files)} 份", flush=True)

    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    mdl = AutoModel.from_pretrained("BAAI/bge-m3", torch_dtype=torch.bfloat16,
                                    device_map="cuda").eval()
    dim = mdl.config.hidden_size
    print(f"dim={dim}｜显存 {torch.cuda.memory_allocated()/2**30:.1f} GB", flush=True)

    # 第一遍：数页数并写 meta
    meta_f = open(OUT / "meta.jsonl", "w", encoding="utf-8")
    n = 0
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        for p in d["pages"]:
            meta_f.write(json.dumps({"i": n, "company": d["company"], "year": d["year"],
                                     "page": p["page"], "nchars": len(p["text"])},
                                    ensure_ascii=False) + "\n")
            n += 1
    meta_f.close()
    print(f"总页数 {n:,}", flush=True)

    vecs = np.empty((n, dim), dtype=np.float16)
    # 第二遍：编码
    buf, idxs = [], []
    written = 0
    cur = 0
    t0 = time.time()

    def flush():
        nonlocal written, buf, idxs
        if not buf:
            return
        e = tok(buf, padding=True, truncation=True, max_length=a.max_len,
                return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = mdl(**e)
        v = o.last_hidden_state[:, 0]                      # BGE-M3: CLS pooling
        v = torch.nn.functional.normalize(v.float(), dim=-1)
        vecs[idxs] = v.half().cpu().numpy()
        written += len(buf)
        buf, idxs = [], []

    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        head = f"[{d['company']} {d['year']}] "
        for p in d["pages"]:
            buf.append(head + p["text"])
            idxs.append(cur)
            cur += 1
            if len(buf) >= a.batch:
                flush()
                if written % 4000 < a.batch:
                    el = time.time() - t0
                    print(f"  {written:,}/{n:,}  {written/el:.0f} 页/秒  "
                          f"eta {el/written*(n-written):.0f}s  "
                          f"显存 {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
    flush()

    np.save(OUT / "vectors.npy", vecs[:written])
    el = time.time() - t0
    print(f"\n== 索引完成 {el/60:.1f} 分钟｜{written:,} 页 × {dim} dim fp16 = "
          f"{written*dim*2/2**30:.2f} GB ==")
    print("wrote", OUT / "vectors.npy", "and meta.jsonl")


if __name__ == "__main__":
    main()
