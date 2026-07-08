# xinkuohard Progress

## Current Snapshot

- Built a modular `xinkuohard/modules` layout for expansion, quality review, and difficulty filtering.
- Added two configured expansion forms:
  - `single_choice`: 6 to 8 options.
  - `multi_select`: 4 to 6 options.
- Added answer-key fields to generated candidates:
  - `correct_options`
  - `answer_text`
  - `answer_explanation`
- Added `answer_verify` between expansion and quality review.
- Added `pipeline.yaml` as the central control plane for models, parameters, concurrency, paths, and batch settings.
- Added `run_pipeline.py` with two modes:
  - `full`: legacy full-stage execution.
  - `batch`: deterministic batch execution using explicit `sft_id` lists from the hard-folder seed/factor overlap.
- Added `verify_pipeline.py` for static validation without model calls.
- Added `init.ps1` for repeatable local verification.

## Source Data

- Seed questions: `../hard/hard_questions-615_with_question_type.jsonl`
- Error/factor data: `../hard/disagreement_factors_deepseek_v4_flash/disagreement_factors.jsonl`
- Static verification found 334 eligible overlapping `sft_id` values, which produce 4 batches at `batch_size: 100`.
- Current production estimate is 10020 raw candidates:
  - 334 seeds * 3 expansion models * 2 question forms * 5 questions per form/model/seed.

## Validation Evidence

- Ran:
  - `python .\xinkuohard\run_pipeline.py --dry-run --batch-id batch_0001`
  - `python .\xinkuohard\verify_pipeline.py`
  - single-choice smoke with 1 seed and 3 expansion models
  - multi-select smoke with 1 seed and 3 expansion models
- Result:
  - Batch plan generated successfully.
  - `batch_0001` contains 100 seed ids.
  - Commands are correctly wired for expansion, answer_verify, quality, normalize, and difficulty stages.
  - Static verification estimates 3000 raw candidates per full batch and 10020 raw candidates in total.
  - Single-choice smoke: 3 generated, 3 answer-verified.
  - Multi-select smoke: 3 generated, 2 answer-verified, 1 retryable API empty-response error.

## Recommended Next Action

1. Run static verification:
   ```powershell
   python .\xinkuohard\verify_pipeline.py --dry-run-command
   ```
2. Start production:
   ```powershell
   python .\xinkuohard\run_pipeline.py
   ```
3. If answer verification stops with retryable errors, rerun the same command; completed accepted/rejected rows are skipped.
4. Inspect:
   - `xinkuohard/runs_choice/batches/batch_0001/status.json`
   - `xinkuohard/runs_choice/batches/batch_0001/01_expand/hard_question_candidates.jsonl`
   - `xinkuohard/runs_choice/batches/batch_0001/015_answer_verify/accepted_with_answers.jsonl`
   - `xinkuohard/runs_choice/batches/batch_0001/02_quality/final/summary.json`
   - `xinkuohard/runs_choice/batches/batch_0001/03_difficulty/quality_gap_summary.json`

## Risks / Notes

- Expansion is still internally serial within a batch. Batch mode improves resumability and feedback, but does not yet parallelize expansion calls.
- `hard_question_pipeline.py` receives many `--sft-id` arguments per batch. With `batch_size: 100` this is currently within normal Windows command length, but very large batch sizes should be avoided.
- Difficulty filtering calls external model APIs and can be expensive; smoke with tiny batches first.

## 2026-07-04 Production Run

- Produced and froze 10000 raw answer-keyed expansion candidates using the three requested models:
  - `deepseek-v4-pro`
  - `kimi/kimi-k2.6`
  - `gemini-3.5-flash-thinking`
- Final frozen delivery file:
  - `xinkuohard/runs_choice/final/all_candidates_10000.jsonl`
- Full deduplicated raw merge:
  - `xinkuohard/runs_choice/final/all_candidates.jsonl`
- Merge summary:
  - `xinkuohard/runs_choice/final/merge_summary.json`
- Final raw counts:
  - all deduplicated raw candidates: 10010
  - frozen delivery slice: 10000
  - batch_0001: 3000
  - batch_0002: 2995
  - batch_0003: 2980
  - batch_0004: 1035
- Frozen-file schema check:
  - rows: 10000
  - missing required fields: 0
  - bad `answer_text` / `correct_options` consistency: 0
  - question forms: 5025 single_choice, 4975 multi_select
  - model distribution: 3350 gemini-3.5-flash-thinking, 3330 deepseek-v4-pro, 3320 kimi/kimi-k2.6
- To cross the exact 10000-row target, a small supplement was generated on batch_0004 with request index `r1` for two seeds. The frozen file contains 9980 original `r0` rows and 20 supplemental `r1` rows.
- The full funnel remains resumable. During this snapshot, `batch_0002` quality review was still running in the background, while `batch_0003` and `batch_0004` had raw expansion outputs ready for downstream answer verification, quality review, and difficulty filtering.

## 2026-07-08 Public Repo and Knowledge-Tree Plan

- Initialized `xinkuohard` as an independent public-safe Git repository.
- Created and pushed the public baseline on `main`:
  - `https://github.com/petitmainfroid/xinkuohard-knowledge-tree`
- Started the knowledge-tree assisted generation plan on branch `F001-knowledge-schema`.
- Added `knowledge_feature_list.json` to track knowledge-tree nodes separately from the existing batch-pipeline feature list.
- Added the F001 knowledge contract:
  - `knowledge_tree/schemas/knowledge_card.schema.json`
  - `knowledge_tree/schemas/taxonomy.schema.json`
  - `knowledge_tree/taxonomy.seed.json`
  - `knowledge_tree/examples/supply_chain_knowledge_cards.sample.jsonl`
  - `docs/knowledge_tree_harness_design.md`
- F001 intent:
  - make generation, reflection repair, and DeepSeek v4 Flash validation share the same domain-rule contract;
  - reduce failures from `non_open_endedness_score=0` and `parameter_completeness_score=0`;
  - keep model endpoints tool-call agnostic by allowing programmatic retrieval before prompt construction.
- F001 verification:
  - parsed `knowledge_feature_list.json`;
  - parsed both JSON schemas;
  - parsed `taxonomy.seed.json`;
  - parsed 3 sample JSONL knowledge cards and confirmed the required card fields are present.

## 2026-07-08 F002 Seed Corpus

- Created branch `F002-seed-corpus`.
- Added `knowledge_tree/cards/supply_chain_seed_cards.jsonl` with 18 public seed knowledge cards.
- Coverage:
  - procurement and supplier quotation analysis;
  - inventory replenishment, safety stock, and ABC classification;
  - logistics mode selection, chargeable weight, and delivery KPI;
  - planning forecast accuracy and capacity feasibility;
  - warehousing cycle count and picking priority;
  - supplier OTIF and risk tiering;
  - risk/compliance holds and single-source continuity risk;
  - landed-cost calculation.
- Updated `taxonomy.seed.json` so taxonomy nodes reference the seed card IDs.
- Updated `.gitignore` to allow public knowledge-card JSONL under `knowledge_tree/cards/` while keeping generated datasets ignored.
- F002 verification:
  - parsed 18 main seed cards and 3 sample cards;
  - confirmed all main seed cards include the required F001 fields;
  - confirmed all 18 taxonomy knowledge references resolve to existing card IDs.

## 2026-07-08 F003 Knowledge Index

- Created branch `F003-knowledge-index`.
- Added `knowledge_tree/knowledge_index.py`.
- The indexer:
  - reads `knowledge_tree/cards/*.jsonl`;
  - builds a deterministic lexical BM25-style index with no third-party dependencies;
  - writes a reproducible index JSON under `knowledge_tree/index/`;
  - supports direct query with top-k results and matched-term diagnostics.
- Updated `.gitignore` so generated index JSON files stay out of Git.
- F003 verification:
  - built `knowledge_tree/index/supply_chain_seed_index.json`;
  - build output reported `doc_count=18`;
  - query `reorder point safety stock open purchase order` returned `SC-INV-0001` as top result;
  - query `air freight dimensional weight chargeable weight divisor` returned `SC-LOG-0002` as top result;
  - both queries emitted per-term retrieval diagnostics.

## 2026-07-08 F004 Retrieval Tool Interface

- Created branch `F004-retrieval-tool`.
- Added `knowledge_tree/retrieval_tool.py`.
- The retrieval tool exposes:
  - `retrieve_knowledge_pack(...)` for programmatic pipeline calls;
  - `format_prompt_block(...)` for endpoints that cannot do native tool calling;
  - CLI output in `json` or `prompt` format.
- If the index file is missing, the tool rebuilds it from `knowledge_tree/cards/*.jsonl`.
- F004 verification:
  - ran JSON retrieval for `supplier invoice variance exceeds tolerance`;
  - ran prompt-block retrieval for the same query;
  - both returned `SC-PROC-0001` as the top card;
  - JSON output included compact cards plus retrieval diagnostics;
  - prompt output included rules, required parameters, exceptions, answer logic, and question constraints for DeepSeek v4 Flash prompt injection.

## 2026-07-08 F005 Knowledge-Conditioned Expansion

- Created branch `F005-knowledge-conditioned-expansion`.
- Added optional knowledge retrieval flags to `modules/01_expand_kuoyang1/hard_question_pipeline.py`:
  - `--knowledge-retrieval`
  - `--knowledge-top-k`
  - `--knowledge-index`
  - `--knowledge-card-glob`
- Injected `supply_chain_knowledge_pack` into both role-example batch prompts and legacy blueprint question prompts.
- Added `knowledge_requirement` prompt instructions:
  - use the selected cards as the domain-rule boundary;
  - explicitly bind relevant required parameters;
  - respect exceptions;
  - keep answers derivable from `answer_logic`;
  - do not invent unstated external rules.
- Added output metadata:
  - `knowledge_retrieval`;
  - `knowledge_card_ids`;
  - full `knowledge_pack` when `--include-source-fields` is enabled.
- Improved the lexical retriever with Chinese-to-English query expansions and English stopword filtering, so Chinese seed questions can retrieve the English seed corpus more reliably.
- Added agent trace:
  - `docs/agent_traces/F005-knowledge-conditioned-expansion.md`
- F005 verification:
  - `python -m py_compile modules\01_expand_kuoyang1\hard_question_pipeline.py knowledge_tree\retrieval_tool.py knowledge_tree\knowledge_index.py` passed;
  - rebuilt the local reproducible knowledge index with `doc_count=18`;
  - query `供应链 预测 计划 供应能力 资源计划 需求` returned planning-related cards, with `SC-PLAN-0001` as top result;
  - role-example dry-run with `--knowledge-retrieval --knowledge-top-k 2` injected `supply_chain_knowledge_pack`;
  - dry-run reported injected card ids `SC-PLAN-0001` and `SC-INV-0001`.
