# Artifact schemas

No benchmark content is redistributed in this repository (the dataset has its own licence
with the original authors). These are the **schemas** of the intermediate files, so you can
build and check them without shipping 154 MB of report text.

Every file is JSONL — one JSON object per line, UTF-8, no trailing commas — except
`lora/test_ids.json`, which is a single JSON object.

## `finlongdoc_qa.jsonl` — the benchmark questions (you supply this)

```json
{"id": "<str, unique>", "company": "<str, ticker>", "year": <int>,
 "question": "<str>", "answer": <float>, "type": "table|mixed|text"}
```

## `lora/test_ids.json` — split ids (not shipped; generated)

Produced by `make_test_ids.py` from `finlongdoc_qa.jsonl` + the shipped `out_all97.jsonl` and
`out_q4_5p300.jsonl`: `ids` is the 300 design-study question ids (in `out_q4_5p300` order), and
`test_companies` is the sorted list of 97 held-out tickers. Only ids/tickers are stored, no report text.

```json
{"ids": ["<300 question ids>"], "test_companies": ["<97 tickers, sorted>"]}
```

## `lora/cands_all97.jsonl` — 20-page candidate pool (154 MB, not shipped)

Produced by `build_cands_all97.py` using `test_companies` from `lora/test_ids.json`. `cand` is the
page-id list in retrieval order; `texts` maps page-id → markdown (tables kept as markdown), truncated
per page upstream.

```json
{"id": "<str>", "q": "<str>", "gold": <float>, "type": "table|mixed|text",
 "gold_pages": [<int>, ...],
 "cand": [<int> ×20],
 "texts": {"<page-id>": "<markdown page>", ...}}      // exactly the keys in `cand`
```

## `lora/cands_A15.jsonl` — 300-question A15 pool (not shipped)

Produced by `build_cands_all97.py --ids-file results/out_q4_5p300.jsonl --out lora/cands_A15.jsonl`.
Same schema as `cands_all97.jsonl`, restricted to the 300 design-study ids; `cand` is the 15+15
dual-path union (verified: the 300 rows equal the corresponding `cands_all97` rows).

## `out_A15.jsonl` — 300-question CE-selected 5 pages (not shipped)

Produced by `select_pages_a15.py` from `cands_A15.jsonl` (Qwen3-Reranker-0.6B, 2 chunks/page max,
RRF α=0.5 with coarse order, top-5, page-number order). It is the page source for
`build_prompts_a15.py` / `q4_judge3.py` / `q4_loopB.py`. Legacy copies also carried 4B
`pred/reply` fields; consumers only require `pages`.

```json
{"id": "<str>", "gold": <float>, "type": "table|mixed|text", "pages": [<int> ×5]}
```

## `prompts_a15.jsonl` — ready-to-send prompts

Produced by `build_prompts_a15.py`. Consumed by `q4_eval.py` / `deepseek_eval.py`, i.e. the
prompt is already assembled, so evaluation needs no GPU and no corpus.

```json
{"id": "<str>", "gold": <float>, "pages": [<int>, ...],
 "prompt": "<SYS + SHOT + [page n] blocks + question>"}
```

## `out_all97.jsonl` — the frozen page choice (4B baseline arm)

The 5 pages each question is answered from. Every arm reuses these pages, so differences
between arms come from the model, not from re-retrieval.

```json
{"id": "<str>", "gold": <float>, "pred": <float|null>, "reply": "<raw model text>",
 "pages": [<int> ×5], "em2": <bool>, "em_paper": <bool>, "tol_paper": <bool>}
```

Standalone result files (`out_all97.jsonl`, `out_q4_*`, `out_ds_flash_*`) share the shape
`id/gold/type/pred/em2/em_paper/tol_or_tol_paper/reply[/pages/usage]`. `q4_eval.py` writes
`tol`, `deepseek_eval.py` writes `tol_paper`; `em_three_ways.py` recomputes from
`gold/pred/reply` (strict EM / F1 need `reply`).

## `out_judge_full_strict.jsonl` — the reported two-state-judge run

Produced by `q4_judge_full.py --safe-final`. `reply` / `base_reply` hold the **extracted
answer string** (everything after the last `ANSWER:`), which is what strict EM compares.

```json
{"id": "<str>", "gold": <float>,
 "pred": <float|null>, "base_pred": <float|null>,
 "reply": "<answer string>", "base_reply": "<answer string>",
 "em2": <bool>, "em_paper": <bool>, "base_em": <bool>,
 "tol": <bool>, "base_tol": <bool>,
 "strict_em": <bool>, "base_strict": <bool>, "f1": <float>,
 "rounds": <int>, "loop_rounds": <int>, "judge_calls": <int>,
 "final_check": <bool>, "solve_calls": <int>, "trace": [
    {"round": <int>, "verdict": "NONE|MISSING",
     "components": ["<missing component>", ...], "pred": <float|null>},
    {"round": <int>, "verdict": "...", "final_check": true}    // only with --safe-final
 ]}
```

`rounds` and `loop_rounds` are the main-loop rounds (cap 3); `judge_calls` is
`len(trace)` and includes the optional `--safe-final` post-hoc check (max 4).
`final_check` records whether that post-hoc check ran, and `solve_calls` counts the
baseline solve plus actual re-solves; total calls on a row are `solve_calls +
judge_calls`.

## `out_judge3.jsonl` — historical 300-question three-state artifact

Retained for provenance only. Its first-round verdicts include the removed `WORDING` branch
(`NONE 234 / MISSING 57 / WORDING 9`). The current script `q4_judge3.py` and the final system are
two-state (`NONE / MISSING`); the authoritative two-state run is `out_judge_full_strict.jsonl`.

## `out_judge_full_strict.metrics.json` — machine-written summary

Written by the run itself (never by hand). `em_three_ways.py` recomputes the same numbers
from the JSONL; if the two disagree, the JSONL wins.

```json
{"n": <int>, "rounds_cap": <int>, "safe_final": <bool>,
 "verdicts": {"NONE": <int>, "MISSING": <int>},
 "fixed": <int>, "broken": <int>,
 "fixed_metric": "em_star",
 "fixed_broken_by_metric": {
   "em_star": {"fixed": <int>, "broken": <int>},
   "tol": {"fixed": <int>, "broken": <int>},
   "strict_em": {"fixed": <int>, "broken": <int>}},
 "fixed_note": "<str>",
 "em2_transition": {"fixed": <int>, "broken": <int>},
 "loop_rounds": {"mean": <float>, "max": <int>, "distribution": {"1": <int>, ...}},
 "judge_calls": {"mean": <float>, "max": <int>, "final_checks": <int>,
                 "distribution": {"1": <int>, ...}},
 "round_cap_stats": {"cap": <int>, "triggered": <int>, "reached_cap": <int>,
                     "reached_cap_pct": <float>, "all_missing": <int>,
                     "ends_none_at_cap": <int>, "same_pred": <int>,
                     "same_reply": <int>, "fixed_em_star": <int>, "fixed_tol": <int>},
 "paired_mcnemar": {"tol": {"discordant_old_only": <int>, "discordant_new_only": <int>,
                            "n_discordant": <int>, "p_two_sided": <float>}, ...},
 "calls_measured": <int|null>, "calls_estimate": <int>, "tokens_measured": <null>,
 "minutes_measured": <float|null>, "minutes_estimate": <float|null>, "cost_note": "<str>",
 "baseline": {"em2": <pct>, "em_legacy": <pct>, "tol": <pct>, "strict_em": <pct>},
 "judge":     {"em2": <pct>, "em_legacy": <pct>, "tol": <pct>, "strict_em": <pct>, "f1": <pct>},
 "delta":     {"em2": <pp>,  "em_legacy": <pp>,  "tol": <pp>,  "strict_em": <pp>},
 "out": "<path>"}
```

Top-level `fixed` / `broken` are **EM*** (`em_paper`, the legacy metric) for backward
compatibility — the shipped sidecar is EM* 42/0, Tol 42/1, strict EM 32/1; always quote the
metric-specific `fixed_broken_by_metric` entry when discussing breakage.

`calls_measured` / `minutes_measured` cover only the current process (0 / 0.0 after a fully
resumed run, as in the shipped sidecar where they are `null`); `calls_estimate` is
reconstructed from the per-question trace. `rounds` / `loop_rounds` count main-loop rounds
(max 3); `judge_calls` includes the optional `--safe-final` post-hoc check (max 4).
`tokens_measured` is `null`: token counts were not persisted in the shipped artifacts.
`out_loopB_*.jsonl` do not persist `reply`, so only EM2 / EM* / Tol are recomputable for those
files (`strict EM` / `F1` print as `n/a`).
