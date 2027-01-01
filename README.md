# FinLongDocQA-RAG

Document-level numerical QA over financial reports: a page-level retrieval pipeline
with a **two-state answer judge** (NONE / MISSING) that re-retrieves only when the
judge identifies missing answer components.

Evaluated on [FinLongDocQA](https://github.com/AI-Application-and-Integration-Lab/FinLongDocQA)
— **1,162 held-out questions from 97 company-level held-out reports**. The 300-question
A15 design subset is excluded from the headline test and kept only as the design set
(see Design study below).

**Headline:** baseline single-pass (5 pages) → **two-state judge** on the **1,162-question
held-out test** (average 1.26 main-loop rounds, cap 3; 1.36 judge calls/question including
113 post-hoc final safety checks):
**Tol 47.85 → 50.34** (+2.50pp), strict EM **37.95 → 39.93** (+1.98pp). The intervention
count is metric-specific: **30 fixed / 0 broken on EM*** (our legacy metric, not the paper's);
under **Tol: 30 fixed / 1 broken** and under **strict EM: 23 fixed / 0 broken**.

Cap-3 stats on the 1,162 test: 117 of 189 triggered questions reached 3 loop rounds
(113 all-MISSING + a final safety check; 4 ended NONE on round 3); 82 retained the same
numeric prediction (80 the exact raw reply), while the cap group still contains 3 EM* /
4 Tol fixes.

---

## Results

All headline numbers are on the **1,162 held-out test questions** (97 companies; all 300
design-study question IDs excluded). `EM2` = both sides rounded to 2 decimals; `EM*` =
rounded to the gold answer's own decimal places (**our legacy metric, not the paper's**);
`Tol` = `|pred − gold| ≤ 1e-4 + 1e-3·max(|gold|, 1e-12)`, identical to the paper's §A.3;
`Strict EM` = normalized string equality (§A.3).

| Configuration | EM2 | EM* | Tol | Strict EM | F1 |
|---|---|---|---|---|---|
| Qwen3-4B + LoRA, 5 pages | 28.23 | 30.55 | 35.97 | – | – |
| Qwen4-35B-A3B, 5 pages (baseline) | 48.80 | 50.00 | 47.85 | 37.95 | – |
| **+ two-state judge** | **51.38** | **52.58** | **50.34** | **39.93** | **40.36** |
| Δ | +2.58 | +2.58 | +2.50 | +1.98 | – |

Exact McNemar on the same 1,162 paired questions: Tol **p = 3.0e-8** (1 vs 30 discordant);
strict EM **p = 2.4e-7** (0 vs 23 discordant); EM* **p = 1.9e-9** (0 vs 30 discordant).

The full 1,462-question run (which includes the 300 design questions) is retained in
`results/out_judge_full_strict.jsonl` + its sidecar for provenance. Its metrics are
**exploratory and not the headline**: Tol 47.67→50.48, strict EM 38.17→40.29,
EM* 42 fixed / 0 broken (Tol 42/1, strict 32/1).

Paper's reported numbers (their own 7,527-question split, **not** this subset):
Gemini-3-Flash single-round 33.03 EM / 41.93 Tol; FinLongDocAgent 41.34 EM / 43.54 Tol / 51.29 F1.

### Design study: 300-question A15 subset (excluded from the headline test)

This 300-question subset was used to choose the pipeline; it is **not** part of the
1,162-question test. All 300 design ids are contained in the full 1,462-question run.

| Configuration | EM* | Tol |
|---|---|---|
| Qwen4, 5 pages | 51.67 | 47.00 |
| Qwen4, 30 pages | 54.33 | 50.67 |
| DeepSeek-flash, 5 / 30 pages | 49.00 / 55.00 | – |
| 3-arm vote (Q4-5p, Q4-30p, DS-30p) | **57.67** | – |

This 300-question table is a design-study artifact only. The earlier 300-question judge probe
(`results/out_judge3.jsonl`: first-round verdicts NONE 234 / MISSING 57 / WORDING 9; 54.67 EM* /
50.33 Tol) is a **historical three-state run** whose WORDING branch was removed. No 300-question two-state artifact is shipped or planned; the headline two-state result is the
1,162-question table above.

Vote tie rule: majority over the three predicted values; for the 49/300 questions where all three
predictions differ, the tie is broken by the first arm (Q4-5p). Discarding ties instead gives
55.00 EM*.

Retrieval on the same 300: page-level `Recall@5 = 65.83%`, all gold pages inside top-5 =
44.0%, candidate-pool **page-level** recall = 84.22% (mean fraction of gold pages found; this is
not the all-gold-in-pool rate, which is 72.7% in the local 300-question diagnostic — evidence not
shipped).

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

Judge stats on the 1,162 test: `NONE 973 | MISSING 189`; repair transitions by metric:
**EM*** 30 fixed / 0 broken, **Tol** 30 fixed / 1 broken (net +29),
**strict EM** 23 fixed / 0 broken; 3,162 model calls (estimated), subset wall clock not
separately recorded (full 1,462 run: 146 min) — see Cost and headroom for provenance. The detailed architecture diagram in
`diagrams/` depicts the full 1,462 exploratory run; the headline test is the 1,162 subset above.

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
# 0) environment + metric self-test (no data, no GPU, no API key needed)
pip install -r requirements.txt
python code/selftest.py                     # 29 assertions on normalization / EM / Tol / F1
export RERANK_MODEL=/path/to/qwen3_reranker_unified    # local cross-encoder
export Q4_BASE=http://<host>:8001/v1 Q4_KEY=... Q4_MODEL=Qwen4-35B-A3B-NVFP4

# 1) data — the benchmark's reports.zip (page-delimited markdown, "# Page N") + QA jsonl
#    https://github.com/AI-Application-and-Integration-Lab/FinLongDocQA
#    the corpus is not PDF: reports.zip -> <COMPANY>/<YEAR>.md -> finlongdoc_corpus/<COMPANY>/<YEAR>.json

# 2) corpus + page index
python code/build_finlongdoc_corpus.py      # reports.zip (markdown pages) -> per-report JSON (tables kept)
python code/build_bge_index.py              # BGE-M3 page vectors

# 3) candidate pool: 20 pages/question (table path + text path, deduped)
python code/make_test_ids.py               # -> lora/test_ids.json (300 design ids + 97 test companies)
python code/build_cands_all97.py            # -> lora/cands_all97.jsonl  (154 MB, not shipped)
python code/build_facts_pack.py             # -> rows/values used by legacy local-agent PackCorpus (not the final two-state judge)

# 4) the 5 pages each question is answered from (frozen so every arm sees the same input)
bash code/run_all97.sh                      # -> out_all97.jsonl

# 5) full 1,462 run (the 300 design questions are included by design)
python code/q4_judge_full.py --limit 1462 --rounds 3 --safe-final \
       --out out_judge_full_strict.jsonl

# 6) derive the headline 1,162 held-out subset offline (no model call)
python code/make_heldout1162.py             # -> results/out_judge_heldout1162.jsonl + .metrics.json
python code/em_three_ways.py results/out_judge_heldout1162.jsonl
python code/analyze_ceiling.py out_judge_full_strict.jsonl lora/cands_all97.jsonl   # full-run diagnostic; needs rebuilt cands_all97

# 7) the 300-question design study (historical design artifacts; inputs reproducible below)
python code/build_cands_all97.py --ids-file results/out_q4_5p300.jsonl \
       --out lora/cands_A15.jsonl           # -> 300-question A15 15+15 pool (not shipped)
python code/select_pages_a15.py             # -> results/out_A15.jsonl (CE top-5 pages, not shipped)
python code/build_prompts_a15.py            # -> prompts_a15.jsonl
python code/q4_eval.py prompts_a15.jsonl out_q4_5p300.jsonl
# historical three-state artifact only; current q4_judge3.py is two-state and cannot reproduce out_judge3.jsonl
python code/q4_judge3.py --limit 300 --out out_judge3.jsonl
```

Path defaults are relative to the current working directory (see `code/fdl_paths.py`) and can be
overridden with environment variables:

| variable | default | meaning |
|---|---|---|
| `FDL_CORPUS` | `finlongdoc_corpus` | per-report page-store JSONs |
| `FDL_INDEX` | `finlongdoc_index` | BGE-M3 page vectors + meta |
| `FDL_QA` | `finlongdoc_qa.jsonl` | benchmark QA file |
| `FDL_REPORTS_ZIP` | `reports.zip` | original benchmark markdown archive |
| `FDL_LORA_DIR` | `lora` | candidate pools / prompt files (not shipped) |
| `FDL_RESULTS_DIR` | `results` | run outputs |
| `RERANK_MODEL` | `code/models/qwen3_reranker_unified` | local cross-encoder |
| `Q4_BASE` / `Q4_MODEL` / `Q4_KEY` | `http://localhost:8001/v1` / `Qwen4-35B-A3B-NVFP4` / (required) | OpenAI-compatible generator endpoint |

## Verify

Offline, no data / GPU / API key needed:

```bash
python code/selftest.py        # 29 metric assertions
python verify_results.py       # 112 checks: 1,162 held-out table + full 1,462 provenance + 300 design study + README anchors
```

CI runs both on every push (`.github/workflows/verify.yml`).

## Audit artifacts

Retrospective application of the [Financial RAG Evaluation & Audit Framework](https://github.com/ElvisChen-goodday/financial-rag-eval):

- [Evaluation Card](docs/evaluation-card.md) — claim, population, configuration, paired decision, cost and boundaries
- [Claim Register](docs/claim-register.csv) — claim → artifact → verifier → limitation
- [G0–G5 gap audit](docs/gap-audit.md) — what is supported by shipped artifacts vs what remains local/partial

These documents do not change the reported results.

Artifact chain (each file is produced by exactly one command above):

| artifact | producer | shipped |
|---|---|---|
| `lora/test_ids.json` | `make_test_ids.py` | no (ids only) |
| `lora/cands_all97.jsonl` (154 MB) | `build_cands_all97.py` | no (too large) |
| `lora/cands_A15.jsonl` | `build_cands_all97.py --ids-file results/out_q4_5p300.jsonl --out lora/cands_A15.jsonl` | no |
| `results/out_A15.jsonl` | `select_pages_a15.py` | no |
| `prompts_a15.jsonl` | `build_prompts_a15.py` | no |
| `out_all97.jsonl` | `run_all97.sh` (4B + LoRA) | yes |
| `out_q4_5p300.jsonl`, `out_q4_30p300.jsonl` | `q4_eval.py` | yes |
| `out_judge3.jsonl` | historical 300-question three-state run (WORDING 9/300; superseded by the two-state runs) | yes |
| `out_judge_full_strict.jsonl` + `.metrics.json` | `q4_judge_full.py` | yes |
| `out_judge_heldout1162.jsonl` + `.metrics.json` | `make_heldout1162.py` | yes |
| `out_ds_flash_{5p,30p}.jsonl` | `deepseek_eval.py` | yes |

Runtime: one 16 GB GPU for the CE reranker; generation is API-backed
(6.0 s/question, 146 min for the full 1,462-question run). The 4B baseline needs ~16 GB VRAM.

Import graph (entry points are the scripts you run; everything else is a library):

```
q4_judge_full.py  (full 1,462 run)
  ├─ agent_multiround      scoring, BGE Retriever, corpus helpers
  ├─ agent_local           CERetriever (local cross-encoder)
  ├─ q4_agent_a15          Q4LLM (OpenAI-compatible client), SYS / SHOT prompts
  ├─ q4_judge3             ask_judge + JUDGE_SYS (two-state judge)
  ├─ q4_loopB              CORPUS (page store)
  └─ em_paper              normalization, strict EM / Tol / F1

make_heldout1162.py (offline subset derivation)
q4_judge3.py (300-question study) → same libraries, smaller pool (cands_A15)
q4_eval.py / deepseek_eval.py     → prompt file in, answers out (no GPU)
em_three_ways.py / analyze_*.py   → read a result JSONL, print metrics
```

---

## Cost and headroom

| per 1,162-question held-out test | value |
|---|---|
| model calls | 3,162 for 1,162 questions (2.72 per question) — **estimated**; see cost provenance below |
| judge-side calls | 1,581 — estimated |
| wall clock | full 1,462 run: 146 min recorded; the 1,162 subset was not separately timed |
| average loop rounds | **1.26** (84% of questions stop after exactly one round) |
| average judge calls | **1.36**, including 113 `--safe-final` post-hoc checks (max 4) |
| tokens | **not measured / not persisted** |

Cost provenance: in the shipped sidecars `calls_measured` / `minutes_measured` are `null`
because the first JSONL was assembled across resumed runs and `q4_judge_full.py` only counts
the current process. The subset sidecar's `calls_estimate` (3,162) is the sum of per-row
`solve_calls + judge_calls` for the 1,162 rows; the full run recorded 146 min wall clock.
In the shipped JSONL, `rounds` is main-loop rounds (max 3) and `judge_calls` includes the
optional `final_check` (max 4); token counts were not persisted.

Where the remaining headroom is — of the 189 triggered questions in the 1,162 test, 46 ended
correct and 143 remained wrong. The candidate-pool diagnostic on the full 1,462 run
(181 triggered-but-unfixed; 160 / 88.4% with the gold value absent from the 20-page pool)
is exploratory and is not recomputed for the 1,162 test because `lora/cands_all97.jsonl`
(154 MB) is not shipped. A perfect solver restricted to the same pool was estimated at
+1.4pp for the full run; that is a local diagnostic, not a test-set claim here.

---

## Metric caveats (read before comparing with the paper)

* The paper's EM is **normalized string equality**. On the same 1,162 predictions, strict
  EM (39.93) and 2-decimal EM2 (51.38) differ by **11.4pp**. Only **Tol** is unambiguous,
  so cross-system comparisons should use Tol.
* Re-running this exact code is **deterministic**: two independent full runs (about five hours
  apart, one of them interrupted twice by a CUDA fault and resumed) produced **1,462/1,462
  identical answers and identical judge verdicts**. The 1,162 test is a fixed ID subset of
  that run. An earlier draft of this README claimed ±0.35pp rerun noise; that measurement
  actually compared two different *code versions* (a WORDING branch present vs removed),
  not two reruns.
* Our gold answers are stored as floats, so `23.0` vs `23` and `20.10` vs `20.1` are counted as
  errors under strict EM. The paper does not state whether it strips trailing zeros.

---

## Limitations

* 97 of 489 companies (company-level held-out); **1,162 of 7,527 questions** after excluding
  the 300-question design subset. There is no official train/test split in the benchmark,
  so these numbers are **not** a claim of SOTA on the full set.
* The 300 design questions come from the same 97 companies as the 1,162 test. The test is
  question-level held-out after design, **not company-disjoint from the design subset**.
* 47.0% of tables have no separable year columns (merged headers) → column-level verification is
  impossible for half the corpus (local diagnostic; evidence not shipped).
* 49.5% of gold operands do not appear in any structured table row (prose only), so cell-level
  checks cannot cover them (local diagnostic; evidence not shipped).
* The judge never sees the pages: it detects *missing components*, not wrong numbers. In the
  full 1,462 exploratory run, 88.4% (160/181) of triggered-but-unfixed questions had the gold
  value absent from the entire 20-page pool — a local diagnostic, not recomputed for the 1,162 test.
* **“0 broken” is observed, not guaranteed.** On the 1,162 test, EM* is 30 fixed / 0 broken and
  strict EM is 23 / 0; Tol has 1 regression (30/1). A single benchmark run cannot establish
  that the component is unable to break a correct answer.
* **Round-count and cost provenance.** In the 1,162 subset, `rounds` is main-loop rounds
  (mean 1.26, max 3) and `judge_calls` includes the optional `--safe-final` post-hoc check
  (mean 1.36, max 4). Of 189 triggered questions, 117 reached the 3-round cap (113 all-MISSING
  + final check; 4 ended NONE on round 3); 82 kept the same numeric prediction (80 exact raw
  reply), while the cap group still contains 3 EM* / 4 Tol fixes. `calls_measured` is `null`;
  3,162 is a trace-derived estimate and no token counts were persisted.
* Dataset licence is the benchmark's own (NTU AI²Lab); no benchmark data is redistributed here.

## Contents

```
code/       pipeline, judges, metrics, diagnostics (41 Python modules + run_all97.sh; selftest included)
results/    the JSONL runs quoted above
diagrams/   architecture (HTML + PNG) + two-state judge diagram
docs/       evaluation card, claim register, G0–G5 gap audit
samples/    artifact schemas — no benchmark data is redistributed
```

Code: MIT (see `LICENSE`). Third-party dataset terms are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Dataset and paper text remain with their
original authors.

## Citation

```bibtex
@article{wang2026finlongdocqa,
  title={Document-Level Numerical Reasoning across Single and Multiple Tables in Financial Reports},
  author={Wang, Yi-Cheng and Wang, Wei-An and Chen, Chu-Song},
  journal={arXiv preprint arXiv:2604.03664},
  year={2026}
}
```

Benchmark: https://github.com/AI-Application-and-Integration-Lab/FinLongDocQA ·
paper: https://arxiv.org/abs/2604.03664
