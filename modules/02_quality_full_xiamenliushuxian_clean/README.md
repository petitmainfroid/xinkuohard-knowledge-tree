# Question Acceptance Pipeline

这条 workflow 覆盖两步：

1. `stage0`：使用 `deepseek-v4-flash` 做问题分类与业务标签过滤。业务标签错误的数据直接拒绝；通过数据会按 `top1_label/top2_label` 写入五个可重叠数据集。
2. `stage1`：每个分类使用对应 prompt 和 `gpt-5.5` 做问题验收。`stage0` 每完成一条就会把该条推入对应分类验收队列，不需要等第一步全量结束。

所有运行所需代码和 prompt 都在当前文件夹内；运行时不会再去 `log_reason_pipeline` 或 `num_val_pipeline` 读取 prompt。

运行：

```bash
python workflows/question_acceptance_pipeline/run.py \
  --input path/to/input.jsonl \
  --output-dir workflows/output/question_acceptance/my_run
```

断点续跑：

- 各阶段结果都是 append-only JSONL。
- 重启时会读取已有 `stage0/reviews.jsonl` 和 `stage1/*/reviews.jsonl`。
- 已完成的 `row_id + category` 不会重复调用模型。

主要输出：

```text
stage0/reviews.jsonl
stage0/accepted_all.jsonl
stage0/rejected_business_label.jsonl
stage0/datasets/logical_reasoning.jsonl
stage0/datasets/numeric_calculation.jsonl
stage0/datasets/industry_knowledge_understanding.jsonl
stage0/datasets/compliance_safety.jsonl
stage0/datasets/information_extraction.jsonl

stage1/logical_reasoning/reviews.jsonl
stage1/logical_reasoning/accepted.jsonl
stage1/logical_reasoning/rejected.jsonl
... 其他分类同理

final/accepted_dedup.jsonl
final/rejected_all.jsonl
final/summary.json
```

`final/accepted_dedup.jsonl` 会按原始数据去重。如果一条数据有两个问题类型标签，但只通过其中一个分类验收，最终只保留通过的那个分类标签。

内置 prompt 路径：

```text
prompts/stage0/task_type_primary_label.yaml
prompts/stage1/logical_reasoning/question_acceptance.yaml
prompts/stage1/numeric_calculation/question_acceptance.yaml
prompts/stage1/compliance_safety/question_acceptance.yaml
prompts/stage1/information_extraction/question_acceptance.yaml
prompts/stage1/industry_knowledge_understanding/question_acceptance.yaml
```
