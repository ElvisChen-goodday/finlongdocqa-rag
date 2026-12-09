#!/usr/bin/env python3
"""用 CE（rr_fl）给「科目 ↔ 表格行标签」打分，替代 L1 的 token 重叠。

模型是 yes/no 训练过的 Qwen3-Reranker：margin = logit(yes) - logit(no) > 0 视为"这一行就是该科目"。
"""
import json
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TPL = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
       "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
       "<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}<|im_end|>\n"
       "<|im_start|>assistant\n<think>\n\n</think>\n\n")
YES, NO = 9693, 2152


class RowMatcher:
    INS = ("Given an account name from a financial question, judge whether this table row "
           "reports that account")

    def __init__(self, rr_path: str, batch: int = 24, max_len: int = 384):
        self.tok = AutoTokenizer.from_pretrained(rr_path)
        self.mdl = AutoModelForCausalLM.from_pretrained(
            rr_path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
        self.batch, self.max_len = batch, max_len

    @torch.no_grad()
    def score(self, account: str, rows: List[str]) -> List[float]:
        if not rows:
            return []
        out = []
        for s in range(0, len(rows), self.batch):
            b = rows[s:s + self.batch]
            enc = self.tok([TPL.format(ins=self.INS, q=account, d=d) for d in b],
                           return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_len, add_special_tokens=False).to("cuda")
            hs = self.mdl.model(**enc).last_hidden_state
            idx = enc["attention_mask"].sum(1) - 1
            lg = self.mdl.lm_head(hs[torch.arange(len(b)), idx])
            out.extend((lg[:, YES] - lg[:, NO]).float().cpu().tolist())
        return out

    def best(self, account: str, rows: List[str]) -> Tuple[str, float]:
        if not rows:
            return None, -9e9
        sc = self.score(account, rows)
        i = max(range(len(sc)), key=lambda k: sc[k])
        return rows[i], sc[i]


if __name__ == "__main__":
    import sys
    import os
    m = RowMatcher(os.environ.get(
        "RERANK_MODEL",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "qwen3_reranker_unified")))
    rows = ["Total net sales", "Net revenue", "Services net sales", "Total assets",
            "Earnings before interest and taxes", "Market cap", "Interest expense, net of capitalized interest"]
    for acc in ["net sales", "EBIT", "market capitalization", "capitalized interest", "average total assets"]:
        sc = m.score(acc, rows)
        order = sorted(zip(rows, sc), key=lambda x: -x[1])
        print(f"\n{acc!r}:")
        for r, v in order[:3]:
            print(f"   {v:+7.2f}  {r}")
