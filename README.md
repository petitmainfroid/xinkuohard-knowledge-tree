# xinkuohard

This folder collects the hard-question expansion workflow as reusable modules.

## Pipeline Shape

1. Expand single-choice and multi-select candidates with answer keys.
2. Verify answer keys before quality review.
3. Run question-quality acceptance on answer-verified questions.
4. Send accepted questions into the current difficulty filter.

The default runner now uses deterministic batch mode:

```text
hard seed ids -> batch_0001 / batch_0002 / ...
each batch: expand -> answer_verify -> quality -> normalize -> difficulty
then merge batch outputs into runs_choice/final
```

## Module Folders

- `modules/01_expand_kuoyang1/`
  - Source: `kuoyang1`
  - Purpose: expand seed/error cases into new candidate questions.
  - Main scripts:
    - `hard_question_pipeline.py`
    - `evaluate_blueprint_candidates.py`

- `modules/02_quality_shenhe/`
  - Source: `shenhe`
  - Purpose: lightweight question-only quality acceptance.
  - This is the recommended quality module when expanded rows mainly contain `question`.
  - Main script:
    - `run_hecheng_two_stage.py`

- `verify_answer_keys.py`
  - Purpose: verify `correct_options` and option-count compliance before quality review.
  - Outputs accepted, rejected, and retryable error JSONL files.

- `modules/02_quality_full_xiamenliushuxian_clean/`
  - Source: `xiamenliushuxian_clean`
  - Purpose: original fuller quality pipeline and prompt set.
  - Keep this as the reference/full-version module.

- `modules/03_difficulty_fencneg/`
  - Source: `fencneg`
  - Purpose: current difficulty filter using GPT5-5/Qwen answers and judge scoring.
  - Main script:
    - `run_6w_openai_flow.py`

- `modules/scripts/`
  - Shared helpers used by the expansion/evaluation adapters.

## Data

- Default seed input: `../hard/hard_questions-615_with_question_type.jsonl`
- Default factor input: `../hard/disagreement_factors_deepseek_v4_flash/disagreement_factors.jsonl`
- Copied reference data also exists in `data/`.

The batch runner uses overlapping `sft_id` values from the seed and factor files.

## Recommended Controls

Edit `pipeline.yaml` for models, parameters, concurrency, and batch size.

Important fields:

```yaml
pipeline:
  mode: "batch"
  batch_size: 100
  batch_count: 0

expand:
  model: "deepseek-v4-pro"
  blueprints_per_seed: 1
  questions_per_request: 5
  question_types:
    - name: "single_choice"
      objective_kind: "single_choice"
      option_count_min: 6
      option_count_max: 8
      requests_per_seed: 1
      questions_per_request: 5
    - name: "multi_select"
      objective_kind: "multi_select"
      option_count_min: 4
      option_count_max: 6
      requests_per_seed: 1
      questions_per_request: 5

answer_verify:
  model: "deepseek-v4-pro"
  concurrency: 20

quality:
  stage0:
    model: "deepseek-v4-flash"
    concurrency: 20
  stage1:
    model: "gpt-5.5"
    concurrency: 20

difficulty:
  gt_model: "gpt-5.5"
  qwen_model: "qwen3.5-35b-a3b"
  judge_model: "deepseek-v4-flash"
```

## Validation

Static validation without model calls:

```powershell
python .\xinkuohard\verify_pipeline.py
```

Static validation plus first-batch command dry-run:

```powershell
python .\xinkuohard\verify_pipeline.py --dry-run-command
```

PowerShell initialization check:

```powershell
powershell -ExecutionPolicy Bypass -File .\xinkuohard\init.ps1
```

## Suggested Batch Run

Preview the first batch without model calls:

```powershell
python .\xinkuohard\run_pipeline.py --dry-run --batch-id batch_0001
```

Run only the first batch:

```powershell
python .\xinkuohard\run_pipeline.py --batch-id batch_0001
```

Run all batches:

```powershell
python .\xinkuohard\run_pipeline.py
```

Merged outputs will be under:

```text
xinkuohard/runs_choice/final/all_candidates.jsonl
xinkuohard/runs_choice/final/all_answer_verified.jsonl
xinkuohard/runs_choice/final/all_answer_rejected.jsonl
xinkuohard/runs_choice/final/all_answer_errors.jsonl
xinkuohard/runs_choice/final/all_quality_accepted.jsonl
xinkuohard/runs_choice/final/all_hard_questions.jsonl
xinkuohard/runs_choice/final/merge_summary.json
```

## Manual Stage Run

From `xinkuohard/modules/01_expand_kuoyang1`:

```powershell
python .\hard_question_pipeline.py `
  --input ..\..\data\615.seed.jsonl `
  --factors ..\..\data\disagreement_factors.seed.jsonl `
  --output ..\..\runs_choice\01_expand\hard_question_candidates.jsonl `
  --count 10 `
  --blueprints-per-seed 1
```

From `xinkuohard/modules/02_quality_shenhe`:

```powershell
python .\run_hecheng_two_stage.py `
  --input ..\..\runs_choice\015_answer_verify\accepted_with_answers.jsonl `
  --output-dir ..\..\runs_choice\02_quality `
  --config .\config.yaml
```

From `xinkuohard/modules/03_difficulty_fencneg`:

```powershell
python .\run_6w_openai_flow.py `
  --input ..\..\runs_choice\02_quality\final\accepted_dedup.jsonl `
  --output ..\..\runs_choice\03_difficulty
```

Final hard questions will be written under:

```text
xinkuohard/runs_choice/03_difficulty/hard_questions.jsonl
xinkuohard/runs_choice/03_difficulty/hard_questions.md
```

## Long-Running Harness

For future resumable work, read:

- `feature_list.json`
- `progress.md`
- `README_AGENT.md`
