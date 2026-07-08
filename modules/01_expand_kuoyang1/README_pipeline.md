# 难题扩样管线

这个目录里的 `hard_question_pipeline.py` 会执行两阶段扩样：

1. 从 `615.jsonl` 随机抽取 seed 题。
2. 用 `sft_id` 到 `disagreement_factors.jsonl` 找标准答案、错误答案和错因分析。
3. 用 `BLUEPRINT_SYSTEM_PROMPT` 生成错误蓝图。
4. 用 `QUESTION_SYSTEM_PROMPT` 把 seed 题和蓝图生成新的 verifier 前候选题面。
5. 写入 JSONL，默认路径是 `outputs/hard_question_candidates.jsonl`。

## 配置 API

脚本默认读取当前目录 `.env`，如果没有则读取上级目录 `../.env`。支持两种写法：

```env
API_ENDPOINTS=https://api.deepseek.com/v1|sk-...
```

多个 endpoint 或 key 用英文逗号分隔：

```env
API_ENDPOINTS=http://host:port/|sk-xxx,http://host:port/|sk-yyy
```

或：

```env
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
```

默认模型是 `deepseek-v4-pro`，可以用 `--model` 覆盖。
启动真实生成前，脚本会调用 `/models` 检查 endpoint 是否可用、是否支持目标模型；不可用的 key 会被跳过。若你的代理不支持 `/models`，可以加 `--skip-model-check` 直接调用生成接口。

## 先检查 prompt，不调用模型

```powershell
python .\hard_question_pipeline.py --dry-run --count 1 --blueprints-per-seed 2
```

## 生成候选题

随机抽 1 道 seed，每道生成 2 个蓝图，每个蓝图生成 1 道候选题：

```powershell
python .\hard_question_pipeline.py --count 1 --blueprints-per-seed 2
```

你当前 `.env` 中的第一个 endpoint 已能连通，并且模型列表里包含 `deepseek-v4-pro`。第二个 key 当前返回 401，脚本会在模型检查阶段自动跳过它。

指定某一道 seed：

```powershell
python .\hard_question_pipeline.py --sft-id sft_82e1a8910bfd575b377f605f5f00ed9c --blueprints-per-seed 2
```

覆盖旧输出：

```powershell
python .\hard_question_pipeline.py --count 5 --blueprints-per-seed 1 --overwrite
```

## 输出字段

每一行是一道候选题，主要字段包括：

- `parent_sft_id`: 来源 seed 的 ID
- `blueprint`: 生成候选题所用的错误蓝图
- `question`: 新候选题题面
- `changed_aspects`: 模型声明改变了哪些方面
- `preserved_failure_signal`: 保留了什么错因信号
- `verifier_notes`: 给后续 verifier 的重算备注

默认不会把原题答案和模型原始响应写进输出。需要完整追踪时加：

```powershell
python .\hard_question_pipeline.py --count 1 --include-source-fields
```

## 使用原项目评测机制

`evaluate_blueprint_candidates.py` 不重写评测逻辑，只动态加载并调用上级项目的：

```text
../scripts/expand_questions_zh.py
```

也就是说，它直接复用原项目的 `gpt-5.5` 作答、`qwen3.5-35b-a3b` 作答、`deepseek-v4-flash` judge 打分流程。

先检查要评测哪些候选题，不调用模型：

```powershell
python .\evaluate_blueprint_candidates.py --dry-run
```

评测蓝图扩样生成的候选题：

```powershell
python .\evaluate_blueprint_candidates.py --input .\outputs\hard_question_candidates.jsonl --output .\outputs\hard_question_candidates_evaluated.jsonl
```

输出里的 `gpt5_5`、`qwen`、`eval`、`error` 字段由原项目代码生成，方便和旧实验结果按同一口径对比。

## Knowledge-Conditioned Expansion

F005 adds optional retrieval from the local supply-chain knowledge tree before expansion prompts are sent to a model.

Dry-run without model calls:

```powershell
python .\hard_question_pipeline.py --dry-run --count 1 --expansion-mode role_examples --questions-per-request 2 --question-form single_choice --option-count-min 6 --option-count-max 8 --knowledge-retrieval --knowledge-top-k 2
```

Production generation can add the same flags:

```powershell
python .\hard_question_pipeline.py --count 1 --expansion-mode role_examples --knowledge-retrieval --knowledge-top-k 3
```

When enabled, the prompt receives `supply_chain_knowledge_pack`. Each output row records:

- `knowledge_retrieval`
- `knowledge_card_ids`
- `knowledge_pack`, only when `--include-source-fields` is enabled

The knowledge pack is a domain boundary: generated questions should explicitly include relevant required parameters, respect exceptions, and keep answers derivable from the selected cards' `answer_logic`.
