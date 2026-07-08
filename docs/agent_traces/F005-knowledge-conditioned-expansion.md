# F005 Agent Trace: Knowledge-Conditioned Expansion

## Objective

Start F005 and inject retrieved supply-chain knowledge cards into the expansion prompt, while preserving a trace that shows what changed and how the effect was checked.

## Branch

- Started from: `F004-retrieval-tool`
- New branch: `F005-knowledge-conditioned-expansion`

## Files Touched

- `modules/01_expand_kuoyang1/hard_question_pipeline.py`
- `knowledge_tree/knowledge_index.py`
- `modules/01_expand_kuoyang1/README_pipeline.md`
- `knowledge_feature_list.json`
- `progress.md`
- `docs/agent_traces/F005-knowledge-conditioned-expansion.md`

## Implementation Steps

1. Read the long-running harness instructions.
2. Inspected the current Git branch and expansion prompt code.
3. Created F005 branch from F004.
4. Added optional CLI flags to `hard_question_pipeline.py`:
   - `--knowledge-retrieval`
   - `--knowledge-top-k`
   - `--knowledge-index`
   - `--knowledge-card-glob`
5. Added retrieval before prompt construction:
   - role-example batch mode retrieves one knowledge pack per seed, role example, and request;
   - legacy blueprint mode retrieves one knowledge pack per seed and question constraints.
6. Injected `supply_chain_knowledge_pack` into the user prompt.
7. Added `knowledge_requirement` instructions so the model treats the pack as the domain-rule boundary.
8. Added output metadata:
   - `knowledge_retrieval`
   - `knowledge_card_ids`
   - full `knowledge_pack` when `--include-source-fields` is enabled.
9. Improved lexical retrieval for Chinese seed text:
   - added Chinese-to-English query expansions for procurement, inventory, planning, logistics, warehousing, supplier, compliance, risk, and cost concepts;
   - added English stopword filtering so weak matches like `a` do not dominate diagnostics.

## Verification Commands

Syntax check:

```powershell
python -m py_compile modules\01_expand_kuoyang1\hard_question_pipeline.py knowledge_tree\retrieval_tool.py knowledge_tree\knowledge_index.py
```

Rebuild local reproducible index:

```powershell
Remove-Item -LiteralPath .\knowledge_tree\index\supply_chain_seed_index.json -ErrorAction SilentlyContinue
python .\knowledge_tree\knowledge_index.py build
```

Retrieval check:

```powershell
python .\knowledge_tree\knowledge_index.py query "供应链 预测 计划 供应能力 资源计划 需求" --top-k 5
```

Dry-run prompt check without model calls:

```powershell
python .\modules\01_expand_kuoyang1\hard_question_pipeline.py --input .\data\615.seed.jsonl --factors .\data\disagreement_factors.seed.jsonl --dry-run --count 1 --expansion-mode role_examples --questions-per-request 2 --blueprints-per-seed 1 --question-form single_choice --option-count-min 6 --option-count-max 8 --knowledge-retrieval --knowledge-top-k 2 --role-examples .\data\role_examples.supply_chain_jd.jsonl
```

## Observed Effect

- Before adding Chinese query expansion, the dry-run retrieved weaker cards such as `SC-RISK-0002` and `SC-LOG-0001`, driven partly by English noise terms.
- After adding Chinese query expansion and stopword filtering, the planning-oriented query retrieved:
  - `SC-PLAN-0001` as the top result;
  - `SC-PLAN-0002`, `SC-INV-0002`, and `SC-INV-0001` as related results.
- The F005 dry-run prompt included `supply_chain_knowledge_pack`.
- The F005 dry-run top injected card ids were:
  - `SC-PLAN-0001`
  - `SC-INV-0001`

## Notes

- F005 is optional by flag and does not change existing production behavior unless `--knowledge-retrieval` is enabled.
- The generated index remains ignored by Git because it is reproducible from `knowledge_tree/cards/*.jsonl`.
- F008 should later wire these flags into `pipeline.yaml` and `run_pipeline.py`.
