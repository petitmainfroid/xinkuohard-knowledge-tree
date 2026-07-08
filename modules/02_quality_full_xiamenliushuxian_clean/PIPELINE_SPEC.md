# 问题分类与验收 Pipeline 说明

## 目标

本 pipeline 用于完成从问题分类到问题验收的完整数据过滤流程：

1. 对输入数据进行问题分类与业务标签过滤。
2. 将业务标签正确的数据按问题类型分到五个逻辑数据集中。
3. 针对每类问题使用对应 prompt 进行问题验收。
4. 输出最终通过数据总和，并按原始数据去重。
5. 输出未通过验收的数据，保留拒绝阶段与模型评审结果。

五个问题类型为：

- 逻辑推理
- 数值计算
- 行业知识理解
- 合规安全
- 信息抽取

如果一条数据同时属于两个问题类型，例如同时属于“数值计算”和“逻辑推理”，则该数据会同时进入两个分类数据集，并分别走对应分类的验收 prompt。

本目录包含运行所需的全部代码与 prompt。运行时不会再去其他 workflow 目录读取 prompt。

## 模型配置

| 阶段 | 任务 | 模型 |
|------|------|------|
| Stage0 | 问题分类与业务标签过滤 | `deepseek-v4-flash` |
| Stage1 | 分类型问题验收 | `gpt-5.5` |

每一步只使用单模型，不使用 jury / meta。

## Prompt 配置

配置文件位于：

```text
workflows/question_acceptance_pipeline/config.yaml
```

当前使用的 prompt：

| 类型 | Prompt |
|------|--------|
| 问题分类与业务标签过滤 | `prompts/stage0/task_type_primary_label.yaml` |
| 逻辑推理 | `prompts/stage1/logical_reasoning/question_acceptance.yaml` |
| 数值计算 | `prompts/stage1/numeric_calculation/question_acceptance.yaml` |
| 合规安全 | `prompts/stage1/compliance_safety/question_acceptance.yaml` |
| 信息抽取 | `prompts/stage1/information_extraction/question_acceptance.yaml` |
| 行业知识理解 | `prompts/stage1/industry_knowledge_understanding/question_acceptance.yaml` |

## 流程

```text
输入数据
  |
  v
Stage0: 问题分类 + 业务标签过滤
  |
  |-- 业务标签错误 -> stage0/rejected_business_label.jsonl
  |
  |-- 业务标签正确
        |
        |-- 写入 stage0/accepted_all.jsonl
        |-- 写入 stage0/datasets/<category>.jsonl
        |
        v
Stage1: 按分类分别验收
  |
  |-- 分类验收通过 -> stage1/<category>/accepted.jsonl
  |
  |-- 分类验收拒绝 -> stage1/<category>/rejected.jsonl
        |
        v
Final: 汇总去重
  |
  |-- final/accepted_dedup.jsonl
  |-- final/rejected_all.jsonl
  |-- final/summary.json
```

Stage0 每完成一条数据，会立即将该数据投递到对应分类的 Stage1 队列。因此 Stage1 不需要等待 Stage0 全量结束后才开始。

## 运行方式

```powershell
.\.venv\Scripts\python.exe workflows\question_acceptance_pipeline\run.py `
  --input path\to\input.jsonl `
  --output-dir workflows\output\question_acceptance\run_001
```

如果需要指定 API key：

```powershell
.\.venv\Scripts\python.exe workflows\question_acceptance_pipeline\run.py `
  --input path\to\input.jsonl `
  --output-dir workflows\output\question_acceptance\run_001 `
  --api-key YOUR_API_KEY
```

如果只想小规模测试：

```powershell
.\.venv\Scripts\python.exe workflows\question_acceptance_pipeline\run.py `
  --input path\to\input.jsonl `
  --output-dir workflows\output\question_acceptance\smoke_test `
  --limit 20
```

## 输入格式

支持 JSONL 或 JSON 数组。

每条数据至少需要包含：

```json
{
  "question": "问题文本",
  "primary_label": "当前业务标签"
}
```

推荐保留稳定 ID 字段，例如：

```json
{
  "sft_id": "xxx",
  "question": "问题文本",
  "primary_label": "国际物流与跨境关务"
}
```

pipeline 会依次使用以下字段作为去重与断点续跑 ID：

```text
sft_id -> relabel_id -> question_id -> cot_id -> source_id -> id -> row_<index>
```

## 输出结构

假设输出目录为：

```text
workflows/output/question_acceptance/run_001
```

则主要输出如下：

```text
stage0/
  reviews.jsonl
  accepted_all.jsonl
  rejected_business_label.jsonl
  datasets/
    logical_reasoning.jsonl
    numeric_calculation.jsonl
    industry_knowledge_understanding.jsonl
    compliance_safety.jsonl
    information_extraction.jsonl

stage1/
  logical_reasoning/
    reviews.jsonl
    accepted.jsonl
    rejected.jsonl
  numeric_calculation/
    reviews.jsonl
    accepted.jsonl
    rejected.jsonl
  industry_knowledge_understanding/
    reviews.jsonl
    accepted.jsonl
    rejected.jsonl
  compliance_safety/
    reviews.jsonl
    accepted.jsonl
    rejected.jsonl
  information_extraction/
    reviews.jsonl
    accepted.jsonl
    rejected.jsonl

final/
  accepted_dedup.jsonl
  rejected_all.jsonl
  summary.json
```

## 最终通过数据规则

`final/accepted_dedup.jsonl` 会对 Stage1 通过的数据按 `row_id` 去重。

如果一条数据有两个问题类型标签：

- 两个分类都通过：最终保留两个问题类型标签。
- 只通过一个分类：最终只保留通过的那个问题类型标签。
- 两个分类都拒绝：进入最终拒绝数据。

最终通过数据中的核心字段：

```json
{
  "row_id": "xxx",
  "question": "问题文本",
  "primary_label": "业务标签",
  "problem_categories": ["数值计算"],
  "problem_category_keys": ["numeric_calculation"],
  "stage1_reviews": {
    "numeric_calculation": {}
  }
}
```

## 最终拒绝数据规则

`final/rejected_all.jsonl` 包含：

- Stage0 业务标签过滤未通过的数据。
- Stage1 所有分类验收都未通过的数据。

如果一条数据有多个分类，其中至少一个分类通过，则不会进入最终拒绝数据，只会在最终通过数据里保留通过的分类标签。

## 断点续跑

pipeline 继承旧 pipeline 的断点续跑思路：

- 每个阶段完成后立即 append 写入 JSONL。
- 重启时读取已有 `stage0/reviews.jsonl` 和 `stage1/*/reviews.jsonl`。
- 已完成的 `row_id + category` 不会重复调用模型。
- 如果崩溃发生在写入 review 后、写入视图文件前，重启时会自动补齐 `accepted.jsonl`、`rejected.jsonl`、分类数据集和最终汇总。

因此可以直接用同一个输出目录重复运行：

```powershell
.\.venv\Scripts\python.exe workflows\question_acceptance_pipeline\run.py `
  --input path\to\input.jsonl `
  --output-dir workflows\output\question_acceptance\run_001
```

## 注意事项

- `v1.0_hefahegui.yaml` 不是严格合法 YAML，runner 内部已做容错加载。
- 控制台在某些 PowerShell 编码下可能显示中文乱码，但输出文件均按 UTF-8 写入。
- 如果更换 prompt，只需要修改 `config.yaml` 中的路径。
- 如果更换模型，只需要修改 `config.yaml` 中的 `models.stage0` 或 `models.stage1`。
