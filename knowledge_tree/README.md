# Knowledge Tree

This directory defines the public contract for the supply-chain knowledge tree used by the hard-question pipeline.

The goal is to give generation and validation stages a shared, inspectable standard instead of relying on free-form model memory. The orchestrator retrieves a small set of relevant knowledge cards, injects those cards into the generation prompt, then asks DeepSeek v4 Flash to validate the generated question against the same cards.

## Directory Layout

- `schemas/knowledge_card.schema.json`: JSON schema for one reusable domain knowledge card.
- `schemas/taxonomy.schema.json`: JSON schema for the domain taxonomy tree.
- `taxonomy.seed.json`: initial supply-chain taxonomy seed.
- `cards/supply_chain_seed_cards.jsonl`: initial public seed corpus used by retrieval and validation work.
- `examples/supply_chain_knowledge_cards.sample.jsonl`: tiny public sample corpus for verification and prompt design.

The sample file intentionally mirrors a few cards from the seed corpus. Runtime index builders should load either `cards/` or `examples/`, not both, unless duplicate-id handling is explicitly enabled.

## Runtime Pattern

1. Retrieve top-k knowledge cards for the seed question, role template, error type, or target scenario.
2. Inject a compact knowledge pack into the expansion prompt.
3. Require generated questions to bind the card's required parameters.
4. Run a reflection repair pass for closure and parameter completeness.
5. Use DeepSeek v4 Flash as a validator over the generated question, answer key, and retrieved knowledge cards.

Native model tool-calling is optional. If an endpoint cannot call tools directly, the Python orchestrator should call the retrieval function first and place the retrieved cards into the prompt.

## Local Index

Build the deterministic lexical index:

```powershell
python .\knowledge_tree\knowledge_index.py build
```

Query with diagnostics:

```powershell
python .\knowledge_tree\knowledge_index.py query "reorder point safety stock open purchase order" --top-k 3
```

The generated index JSON is ignored by Git because it is reproducible from `knowledge_tree/cards/*.jsonl`.

## Retrieval Tool Interface

Programmatic callers can import:

```python
from knowledge_tree.retrieval_tool import retrieve_knowledge_pack, format_prompt_block
```

Pipeline callers can use the CLI:

```powershell
python .\knowledge_tree\retrieval_tool.py --query "supplier invoice variance exceeds tolerance" --top-k 3 --format json
python .\knowledge_tree\retrieval_tool.py --query "supplier invoice variance exceeds tolerance" --top-k 3 --format prompt
```

The JSON output is intended for orchestration code. The prompt output is intended for endpoints that do not support native tool calling: the pipeline pre-fetches cards and injects the prompt block into the generation or DeepSeek v4 Flash validation prompt.

## Validator Standard

DeepSeek v4 Flash should judge only against the provided knowledge cards and the generated question. It should not infer missing business rules from outside knowledge. A question should be rejected when:

- the answer depends on a parameter not present in the question or selected knowledge cards;
- the answer space is open-ended or allows multiple plausible interpretations;
- the question conflicts with a rule or exception in the selected knowledge cards;
- the answer key cannot be derived from the stated rules and parameters.
