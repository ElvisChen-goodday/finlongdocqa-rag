# Evaluation Card — FinLongDocQA two-state judge (retrospective)

> This card applies the [Financial RAG Evaluation & Audit Framework](https://github.com/ElvisChen-goodday/financial-rag-eval) retrospectively. It was written after the run, not as a pre-run contract; see the [G0–G5 gap audit](gap-audit.md).

## 1. Claim and scope

- **Claim:** On the **1,162-question held-out test** (all 300 A15 design questions excluded), the two-state answer judge with judge-triggered union re-retrieval improves **Tol 47.85 → 50.34** (+2.50pp) and **strict EM 37.95 → 39.93** (+1.98pp) versus the same single-pass 5-page baseline.
- **Primary metric:** Tol (paper-aligned deterministic tolerance).
- **Guardrail:** strict EM; legacy `EM*` reported separately.
- **Design set:** the 300-question A15 ablation subset (`results/out_q4_5p300.jsonl`) is excluded from the test and used only for pipeline design.
- **Owner:** Ziyin Chen.
- **Date / commit:** 2027-01-01 / `099d65c` (result artifacts; this card is a later documentation commit).
- **Decision requested:** publish as a benchmark result; keep it out of production-deployment claims.

## 2. Data and population

- **Dataset / version:** FinLongDocQA (NTU AI²Lab); page-delimited `reports.zip` markdown; no dataset hash or corpus is shipped.
- **Split:** 97 of 489 companies held out (company-level); 1,462 held-out candidate questions; **300 A15 design ids are excluded**, leaving **1,162 test questions**; no official split.
- **n:** 1,162 test questions; first-round verdicts NONE 973 / MISSING 189. The 300 design ids are all contained in the 1,462 source run (300/300 overlap) and are removed from the test.
- **Slices:** test split by first-round verdict (NONE 973 / MISSING 189); mixed/table/text question types exist in the benchmark, but per-type results for the 1,162 test are not reported. The 300-question design subset and its 245-trigger / 147-cap-3 subsets are reported separately in the README (full-run exploratory).
- **Gold audit:** numeric gold answers come from the upstream benchmark; no independent re-adjudication artifact is shipped. `em_paper.py` defines strict EM / Tol / EM* / F1. Strict EM is sensitive to trailing-zero representation of float gold.
- **Leakage check:** company-level holdout; no company overlap with training. The 300 design ids are fully excluded from the 1,162 test. The test is **question-level held-out after design**, but design and test share the same 97 companies (not company-disjoint from design). No gold-in-prompt path is present in the shipped pipeline. No dataset hash is recorded.

## 3. Configuration

- **Retriever / index:** BGE-M3 page-level index; two candidate paths at 15 pages each (table + text), deduplicated to about 20 pages/question; retry union adds full-report BGE-M3 top-30 and reranks the union.
- **Router / filters:** N/A — company and report year are supplied by the benchmark; no learned router.
- **Reranker:** Qwen3-Reranker-0.6B; RRF α=0.5; top-5 pages.
- **Generator:** Qwen4-35B-A3B (NVFP4 API); temperature 0; `max_tokens=512`; 5 pages of markdown; answer contract `ANSWER: <number>`.
- **Judge:** Qwen4-35B-A3B; two-state `NONE / MISSING`; sees the question and answer text only — not the retrieved pages or gold; max 3 main-loop rounds plus optional `--safe-final` post-hoc check.
- **K / pool size / context budget:** top-5; ~20-page candidate pool; 5-page context; loop cap 3.
- **Seed / environment lock:** temperature 0; two independent full 1,462 runs produced 1,462/1,462 identical answers and identical judge verdicts. The 1,162 test is a fixed ID subset of that run. CE reranker runs on one 16 GB GPU; generation is API-backed; index/corpus and candidate-pool files are not shipped.

## 4. Retrieval and context

| Check | Result | Oracle? | Notes |
|---|---:|---|---|
| Pages / tables / cells in corpus | 1,456 reports; 1,462 source questions / 1,162 test | no | corpus/index not shipped; page/table/cell counts not recomputed in this repo |
| Route recall / misroute / coverage | N/A | N/A | company/report year are given by the benchmark; no router |
| Candidate recall (page granularity) | 84.22% on 300-question design subset | no | full-1,162 candidate recall is not recomputable: `cands_all97.jsonl` (154 MB) is not shipped |
| All-gold-in-pool | 72.7% on local 300-question diagnostic | no | local diagnostic; evidence not shipped |
| Pool size per query | 20 pages/question design (15 table + 15 text, deduped) | no | exact 1,162 mean not in shipped artifacts |
| Recall@5 | 65.83% on 300 design subset | no | full-run Recall@5 not in shipped artifacts |
| All-gold-in-top-5 | 44.0% on 300 design subset | no | page-level top-5 |
| Hit@K / MRR / nDCG@K | not reported | no | |
| Gold-in-context coverage | not separately reported | no | final context is fixed to 5 pages |
| Truncation rate / tokens | tokens not measured / not persisted | no | 5-page context; token counts unavailable |
| Oracle ceiling | N/A for this claim | N/A | no oracle page experiment in the headline result |

## 5. Generation and judge

### Numeric / table tasks

- **Strict EM:** 37.95% → 39.93% (23 fixed / 0 broken).
- **Tolerant:** 47.85% → 50.34% (30 fixed / 1 broken).
- **Legacy `EM*`:** 50.00% → 52.58% (30 fixed / 0 broken).
- **F1:** 40.36 (treatment only; baseline F1 not in the headline table).
- **`cov_full` / conditional accuracy:** N/A (not applicable to this repo's metric table).
- **Unparsed / null:** 0 null baseline predictions and 0 null treatment predictions in the 1,162 test.
- **Answer length / contract compliance:** `ANSWER: <number>` contract; length distribution not separately reported.

### Narrative tasks

- N/A — FinLongDocQA is a numeric-answer benchmark; no narrative answer-correctness or faithfulness score is reported.

### Judge validation

- Same generator and judge model: **yes**, Qwen4-35B-A3B.
- Judge role: trigger for re-retrieval, not the correctness scorer; numeric correctness is computed deterministically from the final answer.
- No human-agreement calibration or `n_valid` artifact is shipped for the two-state judge; this remains an open G4 gap.

## 6. Paired decision

| Metric | Baseline | Treatment | Delta | p / CI | Fixed | Broken |
|---|---:|---:|---:|---:|---:|---:|
| **Primary: Tol** | 47.85% | 50.34% | +2.50pp | exact McNemar *p* = 3.0e-8 (1 vs 30) | 30 | 1 |
| **Guardrail: strict EM** | 37.95% | 39.93% | +1.98pp | exact McNemar *p* = 2.4e-7 (0 vs 23) | 23 | 0 |
| Legacy `EM*` | 50.00% | 52.58% | +2.58pp | exact McNemar *p* = 1.9e-9 (0 vs 30) | 30 | 0 |

- **Metric-specific fixed/broken note:** on the 1,162 test, `EM*` is 30 fixed / 0 broken; Tol is 30 / 1; strict EM is 23 / 0. Do not quote one metric's transition count for another.
- **Slice regressions:** per-question question-type slices are not in the headline artifacts; not reported.
- **Decision:** publish as a benchmark result; **do not ship as a production claim**. The test excludes the design subset; the full 1,462 run remains exploratory.

## 7. Cost and latency

- **Tokens (input / output):** not measured / not persisted.
- **LLM calls / rounds per query:** 3,162 estimated total calls for the 1,162 test (2.72/question); 1,581 judge-side calls estimated; average 1.26 main-loop rounds; average 1.36 judge calls including 113 final checks; max 4 judge calls.
- **Latency p50 / p95:** not reported; full 1,462 run: 146 min recorded wall clock, 6.0 s/question; the 1,162 subset was not separately timed.
- **Cost per net-fixed answer:** not separately computed for the 1,162 subset; the full-run sidecar retains the 60-call estimate.
- **Budget status:** no pre-declared budget; this is a G5 gap.

## 8. Limitations and boundaries

- **Same generator/judge:** yes — Qwen4-35B-A3B served both roles.
- **Subset scale / benchmark-specific caveat:** 1,162 of 7,527 questions, 97 of 489 companies; 300 design questions excluded; design and test share companies; no official split.
- **Directional comparison vs paper:** not a like-for-like comparison with the paper's 7,527-question split; Tol is the paper-aligned metric, not a SOTA claim.
- **Data licence / redistribution:** FinLongDocQA is under the benchmark authors' terms (NTU AI²Lab); no benchmark data is redistributed; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
- **Unrun / untested items:** 1,162 candidate recall; 1,162 all-gold-in-pool; human judge calibration; token counts; p50/p95 latency; per-slice regressions; independent third-party validation.
- **Full-run diagnostic:** the 1,462 run (including the design subset) retains 181 triggered-but-unfixed, 160 (88.4%) gold-absent residual analysis and a +1.4pp local ceiling; these are exploratory local diagnostics, not the 1,162 test.
- **Negative results retained:** the README keeps self-correction (−10pp), expansion (−6.7pp coverage), CITE (−5.0pp), replacement (−1.33…−2.00pp), and other rejected variants.

## 9. Reproduction

```bash
python code/selftest.py
python verify_results.py

# full 1,462 run needs benchmark data, the BGE index, the CE reranker and API access:
python code/q4_judge_full.py --limit 1462 --rounds 3 --safe-final \
       --out out_judge_full_strict.jsonl

# headline 1,162 test is derived offline (all 300 design ids excluded):
python code/make_heldout1162.py
```

- **Result artifact:** `results/out_judge_heldout1162.jsonl` and `results/out_judge_heldout1162.metrics.json` (full 1,462 provenance in `results/out_judge_full_strict.jsonl`)
- **Verifier / CI:** `verify_results.py`; `.github/workflows/verify.yml` (112 checks locally)
- **Claim register rows:** `FINLONG-JUDGE-01`, `FINLONG-EMSTAR-01`, `FINLONG-CAP-01`, `FINLONG-RESID-01`

## 10. Sign-off

- **Retrieval owner:** Ziyin Chen / 2027-01-01 (self-review)
- **Evaluation owner:** Ziyin Chen / 2027-01-01 (self-review)
- **Audit owner:** not independently assigned — no third-party sign-off
