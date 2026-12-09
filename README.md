# FinLongDocQA-RAG

Document-level numerical QA over financial reports: a page-level retrievial pipeline
with a **two-state answer judge** (NONE / MISSING) that re-retrieves only when the
answer is provably incomplete.

Evaluated on [FinLongDocQA](https://github.com/AI-Application-and-Integration-Lab/FinLongDocQA)
— 1,462 questions from 97 company-level held-out reports.

**Headline:** single-round **Tol 47.63 → 50.45** (+2.8pp), strict EM **38.09 → 40.22**
(+2.1pp) on 1,462 questions, with **42 fixed / 0 broken** answers.

---

## Results

All numbers are on the same 1,462 questions (97 companies). `EM2` = both sides rounded to
2 decimals; `EM*` = rounded to the gold answer's own decimal places (**our legacy metric,
not the paper's**); `Tol` = `|pred − gold| ≤ 1e-4 + 1e-3·max(|gold|, 1e-12)`, identical to
the paper's §A.3; `Strict EM` = normalized string equality (§A.3).

| Configuration | EM2 | EM* | Tol | Strict EM | F1 |
|---|---|---|---|---|---|
| Qwen3-4B + LoRA, 5 pages | 27.36 | 29.69 | 35.77 | – | – |
| Qwen4-35B-A3B, 5 pages (baseline) | 49.07 | 50.31 | 47.63 | 38.09 | – |
| **+ two-state judge** | **51.89** | **53.19** | **50.45** | **40.22** | **40.70** |
| Δ | +2.82 | +2.88 | +2.82 | +2.13 | – |

Paper's reported numbers (their own 7,527-question split, **not** this subset):
Gemini-3-Flash single-round 33.03 EM / 41.93 Tol; FinLongDocAgent 41.34 EM / 43.54 Tol / 51.29 F1.

300-question A15 ablation subset (same pipeline, used for the design study):

| Configuration | EM* | Tol |
|---|---|---|
| Qwen4, 5 pages | 51.67 | 47.00 |
| Qwen4, 30 pages | 54.33 | 50.67 |
| DeepSeek-flash, 5 / 30 pages | 49.00 / 55.00 | – |
| Qwen4 5 pages + two-state judge | 54.67 | 50.33 |
| 3-arm vote (Q4-5p, Q4-30p, DS-30p) | **57.67** | – |

Retrieval on the same 300: page-level `Recall@5 = 65.83%`, all gold pages inside top-5 =
44.0%, candidate pool (20 pages/question) page recall = 84.22%.

---

## Architecture

```
question
   │
   ├─ candidate pool: 20 pages/question  (table path 15 + text path 15, deduped)
   │
   ├─ CE rerank: Qwen3-Reranker-0.6B  (RRF α=0.5)  → top-5 pages
   │
   ├─ solve: Qwen4-35B-A3B, 5 pages of markdown, contract `ANSWER: <number>`
   │
   ├─ two-state judge (question + answer text ONLY; no pages, no numbers)
   │     ├─ NONE    → emit answer
   │     └─ MISSING → full-report BGE-M3 top-30  ∪ current 5 pages
   │                  → CE rerank with the question → top-5 → re-answer
   │                  → back to the judge  (≤3 rounds)
   │
   └─ output: answer from the last round
```

Why the repair is a **union**, never a replacement: replacing the page set dropped gold
pages in 14/34 triggered questions (net −2.0pp); keeping them and re-ranking the union
removes that failure mode entirely.

Judge stats on 1,462 questions: `NONE 1,212 | MISSING 245`, 42 fixed, 0 broken,
3,838 model calls, 137 minutes.

![architecture](diagrams/architecture.png)

---

## What did *not* work (measured, kept here on purpose)

| Attempt | Result |
|---|---|
| 4B LoRA self-correction loop (expansion + CITE + judge) | **−10pp** |
| Expansion rewriting the retrieval query | −6.7pp coverage |
| CITE contract in the solving prompt | −5.0pp |
| Corrective with page **replacement** | −1.33 … −2.00pp |
| Cleaner corrective (round 1 = baseline, judge-triggered) | −1.67pp |
| L1 (account-in-row-label) as the trigger + union rerank | +0.33pp (noise) |
| Operand-first (locate → verify cell → compute) | +1.0pp only on the 35% of questions where cells verify |
| Retraining the page reranker on 20,099 pairs | 0.00pp (page signal saturated) |
| WORDING branch (synonym hint, same pages) | net 0 (1 fixed / 1 broken) → removed |
| Answer judge without page access, 4B | 42.2% false-positive rate |

The reason is structural: with a cross-encoder in the loop, an extra pre-solve
"retrieval correction" re-checks the same decision with a weaker instrument. What *is*
independent is the answer-side completeness check, which is what the final system keeps.

---

## Reproduce

```bash
# 1) data: papers' benchmark (PDFs + QA jsonl)
#    https://github.com/AI-Application-and-Integration-Lab/FinLongDocQA
#    place as: finlongdoc_corpus/<COMPANY>/<YEAR>.json  and  finlongdoc_qa.jsonl

# 2) corpus + page index
python code/build_finlongdoc_corpus.py          # PDFs -> page-level markdown + tables
python code/build_bge_index.py                  # BGE-M3 page vectors

# 3) candidates + CE rerank
python code/build_two_path_cands.py             # 20-page pool per question
python code/build_facts_pack.py                 # rows/values for the judge

# 4) the reported run (Qwen4 endpoint, OpenAI-compatible)
export Q4_KEY=...  Q4_BASE=http://<host>:8001/v1  Q4_MODEL=Qwen4-35B-A3B-NVFP4
python code/q4_judge_full.py --limit 1462 --rounds 3 --out out_judge_full_strict.jsonl

# 5) metrics (paper §A.3 + our legacy variants)
python code/em_three_ways.py                    # EM2 / EM* / trailing-zero-normalized
python code/calib_strict_em.py                  # strict EM calibration on the 300 subset
```

Hardware/runtime: one 16 GB GPU for the CE reranker; generation is API-backed
(~5.7 s/question, ~2.3 h for 1,462 questions). The 4B baseline needs ~16 GB VRAM.

---

## Metric caveats (read before comparing with the paper)

* The paper's EM is **normalized string equality**. Three defensible readings of "normalized"
  differ by up to **11.7pp on the same predictions**: strict 40.22 / trailing-zero-normalized
  46.51 / 2-decimals 51.89. Only **Tol** is unambiguous, so cross-system comparisons should use Tol.
* Re-running the identical configuration (temperature 0) changes **5.0% of answers**, moving
  EM by ±0.35pp. Differences below ~0.5pp are noise.
* Our gold answers are stored as floats, so `23.0` vs `23` and `20.10` vs `20.1` are counted as
  errors under strict EM. The paper does not state whether it strips trailing zeros.

---

## Limitations

* 97 of 489 companies (company-level held-out); 1,462 of 7,527 questions. There is no official
  train/test split in the benchmark, so these numbers are **not** a claim of SOTA on the full set.
* 47.0% of tables have no separable year columns (merged headers) → column-level verification is
  impossible for half the corpus.
* 49.5% of gold operands do not appear in any structured table row (prose only), so cell-level
  checks cannot cover them.
* The judge never sees the pages: it detects *missing components*, not wrong numbers. Retrieval
  failures that leave all account names present are invisible to it (≈75% of total retrieval misses).
* Dataset licence is the benchmark's own (NTU AI²Lab); no benchmark data is redistributed here.

## Contents

```
code/       pipeline, judges, metrics, diagnostics (36 files)
results/    the JSONL runs quoted above
diagrams/   architecture (HTML + PNG)
```

Code: MIT. Dataset and paper text remain with their original authors.
