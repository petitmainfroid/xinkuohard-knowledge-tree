#!/usr/bin/env python
"""Two-stage hard-question expansion pipeline.

The pipeline samples seed questions, joins each seed to its disagreement/error
analysis, asks a model for expansion blueprints, then asks the model to turn
each blueprint into one verifier-ready candidate question.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, request


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from knowledge_tree.retrieval_tool import retrieve_knowledge_pack


DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_INPUT = "615.jsonl"
DEFAULT_FACTORS = "disagreement_factors.jsonl"
DEFAULT_OUTPUT = "outputs/hard_question_candidates.jsonl"
DEFAULT_KNOWLEDGE_INDEX = str(REPO_ROOT / "knowledge_tree" / "index" / "supply_chain_seed_index.json")
DEFAULT_KNOWLEDGE_CARD_GLOB = str(REPO_ROOT / "knowledge_tree" / "cards" / "*.jsonl")

BLUEPRINT_FIELDS = {
    "name",
    "strategy",
    "difficulty_goal",
    "preserve_core_logic",
    "allowed_changes",
    "forbidden_changes",
    "target_failure_modes",
    "generation_instructions",
    "verifier_notes",
}

QUESTION_FIELDS = {
    "question",
    "correct_options",
    "answer_text",
    "answer_explanation",
    "changed_aspects",
    "preserved_failure_signal",
    "verifier_notes",
}

BLUEPRINT_SYSTEM_PROMPT = """你是金融数值错题扩展的数据设计专家。
你的任务不是直接出最终题目，而是基于一道错题、标准答案、模型错误答案和错误原因，设计 expansion 蓝图。

硬性要求：
1. 每个蓝图必须围绕真实错因扩展，不能把题变简单，不能把错误点直接写成公式提示。
2. 每个蓝图必须说明：扩展策略、要保留的难点、允许改变的内容、禁止改变的内容、预期暴露的模型错误类型。
3. 可以建议改变数值、改变业务叙述顺序、增加干扰条件、增加边界条件或改变组合结构，但未来题面必须仍然可由 verifier 重算。
4. 不要生成最终题目，不要生成答案，不要生成解题过程。
5. 只输出严格 JSON。不要 Markdown，不要注释，不要尾随逗号。
6. JSON 对象只能有一个顶层字段："blueprints"。
7. "blueprints" 必须是数组，长度必须严格等于用户要求的数量。
8. 每个 blueprint 对象必须且只能包含这些字段："name", "strategy", "difficulty_goal", "preserve_core_logic", "allowed_changes", "forbidden_changes", "target_failure_modes", "generation_instructions", "verifier_notes"。
"""

QUESTION_SYSTEM_PROMPT = """你是金融数值题生成专家。
你的任务是根据一道 seed 错题和一个 expansion 蓝图，生成一条 verifier 之前的最终候选题面。

硬性要求：
1. 生成题面必须使用中文。
2. 题目只能放在指定 JSON 字段中。不要输出答案、解题过程或标准答案。
3. 必须保留蓝图指定的核心错因和计算依赖。
4. 不能把难点写成显式公式提示。
5. 如果改变数值，题面中所有必要金额、比例、费率、单位、业务规则和计算口径必须自洽，并且可由 verifier 重算。
6. 不要引入题面无法确定的新规则。
7. 只输出严格 JSON。不要 Markdown，不要注释，不要尾随逗号。
8. JSON 对象必须且只能包含这些字段："question", "changed_aspects", "preserved_failure_signal", "verifier_notes"。
"""

ROLE_EXAMPLE_SYSTEM_PROMPT = """你是供应链领域中文难题扩样专家。
你的任务是基于一道 seed 难题、模型错误原因、人物角色模板和实例题目，生成一条新的 verifier 之前的最终候选题面。

硬性要求：
1. 生成题面必须使用中文，必须是完整独立题目，可以直接交给模型作答。
2. 必须融合人物模板的岗位职责、业务场景和实例题目的真实感，但不要复写实例题目，不要只替换数字。
3. 必须保留 seed/factor 中的同类模型失误诱因，例如计算误差、约束遗漏、多选遗漏、规则优先级错误、结构化抽取边界等。
4. 可以改变业务对象、数值、路径、角色、成本项、规则顺序和干扰条件，但关键约束必须自洽、可验证。
5. 不要输出答案、解析、评分标准、Markdown 标题或额外说明。
6. 只输出严格 JSON。不要 Markdown，不要注释，不要尾随逗号。
7. JSON 对象必须且只能包含这些字段："question", "changed_aspects", "preserved_failure_signal", "verifier_notes"。
"""


ROLE_EXAMPLE_BATCH_SYSTEM_PROMPT = """你是供应链领域中文难题扩样专家。你的任务是基于一条 seed 难题、模型错误原因、人物角色模板和实例题目，一次生成多条新的最终候选题面。
硬性要求：
1. 题目必须使用中文，必须是完整独立题目，可以直接交给模型作答。
2. 必须融合人物模板的岗位职责、业务场景和实例题目的真实感，但不要复写实例题目，不要只替换数字。
3. 必须保留 seed/factor 中的同类模型失误诱因，例如计算误差、约束遗漏、多选遗漏、规则优先级错误、结构化抽取边界等。
4. 同一次输出中的题目要有明显差异：业务对象、数值、路径、角色、成本项、规则顺序或干扰条件至少有两类发生变化。
5. 关键约束必须自洽、可验证；不要引入题面无法确定的新规则。
6. 不要输出答案、解析、评分标准、Markdown 标题或额外说明。
7. 只输出严格 JSON，不要 Markdown，不要注释，不要尾随逗号。
8. JSON 顶层只能包含一个字段 "questions"。
9. "questions" 必须是数组，长度必须严格等于用户要求的 question_count。
10. 每个 questions 元素只能包含这些字段："question", "changed_aspects", "preserved_failure_signal", "verifier_notes"。"""


ANSWER_KEY_SYSTEM_PATCH = """

Current answer-key requirement overrides any earlier instruction that forbids answers:
Each generated item must include exactly these fields:
"question", "correct_options", "answer_text", "answer_explanation",
"changed_aspects", "preserved_failure_signal", "verifier_notes".
The "question" field must not reveal the answer or explanation.
"correct_options" must be an array of uppercase option letters.
"answer_text" must be the sorted uppercase letters joined without separators, for example "C" or "ACD".
"""

QUESTION_SYSTEM_PROMPT += ANSWER_KEY_SYSTEM_PATCH
ROLE_EXAMPLE_SYSTEM_PROMPT += ANSWER_KEY_SYSTEM_PATCH
ROLE_EXAMPLE_BATCH_SYSTEM_PROMPT += ANSWER_KEY_SYSTEM_PATCH


@dataclass(frozen=True)
class Endpoint:
    index: int
    base_url: str
    api_key: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate hard Chinese question candidates via error blueprints."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Seed JSONL path.")
    parser.add_argument("--factors", default=DEFAULT_FACTORS, help="Error/disagreement JSONL path.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument(
        "--env",
        default=None,
        help="Env file path. Defaults to .env, then ../.env if present.",
    )
    parser.add_argument(
        "--model",
        dest="models",
        action="append",
        default=None,
        help="Expansion model id. Repeat this flag to use multiple models.",
    )
    parser.add_argument("--count", type=int, default=1, help="Number of seeds to sample.")
    parser.add_argument(
        "--blueprints-per-seed",
        type=int,
        default=1,
        help="Legacy blueprint count. In role_examples mode this is requests per seed per model.",
    )
    parser.add_argument(
        "--questions-per-request",
        type=int,
        default=5,
        help="Number of final candidate questions to request in each role_examples API call.",
    )
    parser.add_argument(
        "--question-form",
        choices=["single_choice", "multi_select", "open_qa"],
        default="open_qa",
        help="Question form constraint to inject into the expansion prompt.",
    )
    parser.add_argument(
        "--objective-kind",
        default=None,
        help="Optional objective type tag written to output rows, for example single_choice or multi_select.",
    )
    parser.add_argument(
        "--option-count-min",
        type=int,
        default=0,
        help="Minimum number of answer options required for objective choice questions.",
    )
    parser.add_argument(
        "--option-count-max",
        type=int,
        default=0,
        help="Maximum number of answer options required for objective choice questions.",
    )
    parser.add_argument(
        "--per-model-concurrency",
        type=int,
        default=1,
        help="Max concurrent role_examples requests for each expansion model.",
    )
    parser.add_argument(
        "--expansion-mode",
        choices=["role_examples", "blueprint"],
        default="role_examples",
        help="Use role_examples for direct role+instance expansion, or blueprint for the legacy two-stage flow.",
    )
    parser.add_argument(
        "--role-examples",
        default=None,
        help="Role+instance-question examples JSON/JSONL/TXT. Used by --expansion-mode role_examples.",
    )
    parser.add_argument("--sft-id", action="append", default=[], help="Use specific seed id(s).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout seconds.")
    parser.add_argument("--retries", type=int, default=2, help="Retries per model stage.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected seed and both prompts without calling the model.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output file before generation.",
    )
    parser.add_argument(
        "--no-response-format",
        action="store_true",
        help="Do not send OpenAI-compatible response_format=json_object.",
    )
    parser.add_argument(
        "--skip-model-check",
        action="store_true",
        help="Skip /models probing and try configured endpoints directly.",
    )
    parser.add_argument(
        "--include-source-fields",
        action="store_true",
        help="Include full seed/factor answers in each output row.",
    )
    parser.add_argument(
        "--allow-request-errors",
        action="store_true",
        help="Keep successful candidates and exit 0 even when some request-level generations fail.",
    )
    parser.add_argument(
        "--knowledge-retrieval",
        action="store_true",
        help="Retrieve supply-chain knowledge cards and inject them into expansion prompts.",
    )
    parser.add_argument(
        "--knowledge-top-k",
        type=int,
        default=3,
        help="Number of knowledge cards to inject when --knowledge-retrieval is enabled.",
    )
    parser.add_argument(
        "--knowledge-index",
        default=DEFAULT_KNOWLEDGE_INDEX,
        help="Knowledge index JSON path. Rebuilt from --knowledge-card-glob when missing.",
    )
    parser.add_argument(
        "--knowledge-card-glob",
        action="append",
        default=None,
        help="Knowledge-card JSONL glob used if the index is missing. Repeat to add multiple globs.",
    )
    args = parser.parse_args()
    args.models = args.models or [DEFAULT_MODEL]
    args.model = args.models[0]
    args.objective_kind = args.objective_kind or args.question_form
    args.knowledge_card_glob = args.knowledge_card_glob or [DEFAULT_KNOWLEDGE_CARD_GLOB]
    return args


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_question_constraints(args: argparse.Namespace) -> dict[str, Any]:
    constraints: dict[str, Any] = {
        "question_form": args.question_form,
        "objective_kind": args.objective_kind,
    }
    if args.question_form == "single_choice":
        constraints.update(
            {
                "option_count_min": args.option_count_min,
                "option_count_max": args.option_count_max,
                "answer_rule": "必须是单选题，题面需要明确提示“请选择一个正确选项”；选项数量必须在指定范围内；只能有一个正确选项；不要在题面中泄露答案或解析。",
                "option_rule": "question 字段内必须完整列出 6 到 8 个选项，使用 A/B/C... 标号；选项互斥且可判定，避免“以上都对/以上都不对/无法判断”等逃逸选项。",
            }
        )
    elif args.question_form == "multi_select":
        constraints.update(
            {
                "option_count_min": args.option_count_min,
                "option_count_max": args.option_count_max,
                "answer_rule": "必须是多选题，题面需要明确提示“请选择所有正确选项”；选项数量必须在指定范围内；至少有两个正确选项；不要在题面中泄露答案或解析。",
                "option_rule": "question 字段内必须完整列出 4 到 6 个选项，使用 A/B/C... 标号；每个选项应能独立判断真假，避免“以上都对/以上都不对/无法判断”等逃逸选项。",
            }
        )
    else:
        constraints["answer_rule"] = "不强制选择题格式，但题面必须完整、独立、可稳定验收。"
    constraints["answer_output_rule"] = (
        "必须在 JSON 中输出 correct_options、answer_text、answer_explanation。"
        "correct_options 是大写选项字母数组；single_choice 长度必须为 1；"
        "multi_select 长度必须至少为 2。answer_text 是按字母升序拼接的答案，如 C 或 ACD。"
        "answer_explanation 只写给数据管线使用，不得泄露在 question 字段中。"
    )
    return constraints


def resolve_env_path(raw: str | None) -> Path:
    if raw:
        return Path(raw)
    local = Path(".env")
    parent = Path("../.env")
    if local.exists():
        return local
    if parent.exists():
        return parent
    return local


def parse_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def normalize_base_url(base_url: str) -> str:
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        raise ValueError("empty endpoint base_url")
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def load_endpoints(env_path: Path) -> list[Endpoint]:
    env = parse_env_file(env_path)
    raw_endpoints = env.get("API_ENDPOINTS", "")
    endpoints: list[Endpoint] = []

    for index, entry in enumerate(part.strip() for part in raw_endpoints.split(",") if part.strip()):
        if "|" not in entry:
            raise ValueError("API_ENDPOINTS entries must use base_url|api_key")
        base_url, api_key = entry.split("|", 1)
        api_key = api_key.strip()
        if not api_key:
            raise ValueError(f"API endpoint {index} is missing an api_key")
        endpoints.append(Endpoint(index=index, base_url=normalize_base_url(base_url), api_key=api_key))

    deepseek_key = env.get("DEEPSEEK_API_KEY")
    if not endpoints and deepseek_key:
        base_url = env.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        endpoints.append(Endpoint(index=0, base_url=normalize_base_url(base_url), api_key=deepseek_key))

    if not endpoints:
        raise ValueError(
            f"No endpoints found in {env_path}. Set API_ENDPOINTS=base_url|api_key "
            "or DEEPSEEK_API_KEY=sk-..."
        )
    return endpoints


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(obj)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def load_seed_rows(path: Path) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    for line_no, row in enumerate(rows, 1):
        if not isinstance(row.get("sft_id"), str) or not row["sft_id"].strip():
            raise ValueError(f"{path}:{line_no} missing sft_id")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"{path}:{line_no} missing question")
    return rows


def load_factor_map(path: Path) -> dict[str, dict[str, Any]]:
    factor_map: dict[str, dict[str, Any]] = {}
    for line_no, row in enumerate(load_jsonl(path), 1):
        sft_id = row.get("sft_id")
        if not isinstance(sft_id, str) or not sft_id.strip():
            raise ValueError(f"{path}:{line_no} missing sft_id")
        factor_map[sft_id] = row
    return factor_map


def infer_answer_roles(factor: dict[str, Any]) -> tuple[str, str, str, str]:
    winner = str(factor.get("old_quality_gap", {}).get("winner", "")).lower()
    gemini_answer = str(factor.get("gemini_answer", "") or "")
    qwen_answer = str(factor.get("qwen_answer", "") or "")
    if winner == "qwen":
        return qwen_answer, gemini_answer, "qwen", "gemini"
    return gemini_answer, qwen_answer, "gemini", "qwen"


def compact_error_reason(factor: dict[str, Any]) -> dict[str, Any]:
    analysis = factor.get("analysis")
    if not isinstance(analysis, dict):
        analysis = {}
    keys = [
        "disagreement_summary",
        "answer_relation",
        "primary_disagreement_type",
        "disagreement_factors",
        "root_cause",
        "hard_question_pattern",
        "generation_hint",
        "key_trap_designs",
        "capability_axes",
        "confidence",
    ]
    return {key: analysis.get(key) for key in keys if key in analysis}


def select_seed_rows(
    seed_rows: list[dict[str, Any]],
    factor_map: dict[str, dict[str, Any]],
    requested_ids: list[str],
    count: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    eligible = [row for row in seed_rows if row["sft_id"] in factor_map]
    if not eligible:
        raise ValueError("No seed rows have matching factor rows")

    by_id = {row["sft_id"]: row for row in eligible}
    if requested_ids:
        missing = [sft_id for sft_id in requested_ids if sft_id not in by_id]
        if missing:
            raise ValueError(f"Requested sft_id not found or unmatched: {', '.join(missing)}")
        return [by_id[sft_id] for sft_id in requested_ids]

    rng = random.Random(random_seed)
    sample_count = min(count, len(eligible))
    return rng.sample(eligible, sample_count)


def build_seed_payload(seed: dict[str, Any], factor: dict[str, Any]) -> dict[str, Any]:
    standard_answer, model_error_answer, standard_model, error_model = infer_answer_roles(factor)
    return {
        "sft_id": seed["sft_id"],
        "task_type": factor.get("task_type"),
        "question": seed["question"],
        "standard_answer": standard_answer,
        "standard_answer_source": standard_model,
        "model_error_answer": model_error_answer,
        "model_error_source": error_model,
        "error_reason": compact_error_reason(factor),
    }


def build_blueprint_user_prompt(seed_payload: dict[str, Any], blueprint_count: int) -> str:
    payload = {
        "request": {
            "blueprint_count": blueprint_count,
            "instruction": "请基于 seed 错题、标准答案、模型错误答案和错误原因，生成 expansion 蓝图。",
        },
        "seed_case": seed_payload,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_question_user_prompt(
    seed_payload: dict[str, Any],
    blueprint: dict[str, Any],
    question_constraints: dict[str, Any] | None = None,
    knowledge_pack: dict[str, Any] | None = None,
) -> str:
    payload = {
        "request": {
            "instruction": "请基于 seed 错题和 expansion 蓝图生成一条新的最终候选题面。",
            "question_constraints": question_constraints or {},
            "knowledge_requirement": (
                "If supply_chain_knowledge_pack is provided, use it as the domain-rule boundary. "
                "Every generated question must explicitly bind relevant required_parameters, "
                "respect exceptions, and make the answer derivable from answer_logic."
            ),
        },
        "seed_case": {
            "sft_id": seed_payload["sft_id"],
            "task_type": seed_payload.get("task_type"),
            "question": seed_payload["question"],
        },
        "expansion_blueprint": blueprint,
        "supply_chain_knowledge_pack": knowledge_pack or {},
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_knowledge_query(
    seed_payload: dict[str, Any],
    role_example: dict[str, str] | None = None,
    question_constraints: dict[str, Any] | None = None,
) -> str:
    parts = [
        str(seed_payload.get("question", "")),
        str(seed_payload.get("task_type", "")),
        str(seed_payload.get("error_reason", "")),
    ]
    if role_example:
        parts.append(role_example.get("template", ""))
        parts.append(role_example.get("example_question", ""))
    if question_constraints:
        parts.append(str(question_constraints.get("question_form", "")))
        parts.append(str(question_constraints.get("objective_kind", "")))
    return "\n".join(part for part in parts if part).strip()


def maybe_retrieve_knowledge_pack(
    seed_payload: dict[str, Any],
    role_example: dict[str, str] | None,
    question_constraints: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.knowledge_retrieval:
        return None
    query = build_knowledge_query(seed_payload, role_example, question_constraints)
    return retrieve_knowledge_pack(
        query=query,
        top_k=args.knowledge_top_k,
        index_path=args.knowledge_index,
        card_patterns=args.knowledge_card_glob,
    )


DEFAULT_ROLE_EXAMPLES = [
    {
        "template": "作为某跨境电商物流方案经理，你正在复核海外仓补货路径、配送时效和总成本。",
        "example_question": (
            "作为某跨境电商物流方案经理，你需要为一批从义乌发往德国海外仓的补货订单选择运输方案。"
            "已知空运、铁运和海运分别存在不同的固定费用、单箱费用、清关时效、入仓预约窗口和缺货罚金，"
            "且该订单必须在促销开始前完成上架。请根据题目给出的费用和时效规则，计算三种方案的总成本，"
            "并判断哪一种方案满足时效约束且成本最低。"
        ),
    },
    {
        "template": "作为某关务合规主管，你正在复核进口申报、监管条件、许可证和原产地规则。",
        "example_question": (
            "作为某关务合规主管，你需要审核一批进口设备的申报方案。题目给出商品编码、监管证件要求、"
            "原产地证适用条件、到港日期和许可证有效期，并设置一项证件可补交但另一项必须随附的例外规则。"
            "请判断该批货物是否可以按计划申报放行，并指出最关键的合规风险点。"
        ),
    },
    {
        "template": "作为某供应链金融风控经理，你正在审核企业贸易背景、回款周期和质押/应收账款风险。",
        "example_question": (
            "作为某供应链金融风控经理，你需要判断一家贸易企业是否满足应收账款融资准入条件。题目给出合同金额、"
            "历史回款天数、买方集中度、逾期记录、质押货值折扣率和授信上限规则。请按规则计算可融资金额，"
            "并判断是否触发风险预警。"
        ),
    },
]


def normalize_role_example(item: Any, source: str) -> dict[str, str]:
    if isinstance(item, str):
        template = item.strip()
        if not template:
            raise ValueError(f"{source} empty role template")
        return {"template": template, "example_question": ""}
    if not isinstance(item, dict):
        raise ValueError(f"{source} must be string or object")

    template = (
        item.get("template")
        or item.get("role_template")
        or item.get("persona")
        or item.get("role")
        or item.get("content")
        or item.get("prompt")
    )
    example_question = (
        item.get("example_question")
        or item.get("instance_question")
        or item.get("sample_question")
        or item.get("question")
        or item.get("example")
    )
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"{source} missing template/role_template/persona/role")
    if example_question is not None and not isinstance(example_question, str):
        raise ValueError(f"{source} example question must be a string")
    return {
        "template": template.strip(),
        "example_question": (example_question or "").strip(),
    }


def load_role_examples(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return DEFAULT_ROLE_EXAMPLES
    if not path.exists():
        raise FileNotFoundError(f"Role example file not found: {path}")
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(f"Role example file is empty: {path}")

    examples: list[dict[str, str]] = []
    suffix = path.suffix.lower()
    if suffix == ".json":
        value = json.loads(text)
        if not isinstance(value, list):
            raise ValueError("JSON role example file must be a list")
        for idx, item in enumerate(value, 1):
            examples.append(normalize_role_example(item, f"{path} item {idx}"))
    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as fin:
            for line_no, line in enumerate(fin, 1):
                if line.strip():
                    examples.append(normalize_role_example(json.loads(line), f"{path}:{line_no}"))
    else:
        for idx, block in enumerate(re.split(r"\n\s*\n", text), 1):
            block = block.strip()
            if block:
                examples.append(normalize_role_example(block, f"{path} block {idx}"))
    if not examples:
        raise ValueError(f"No usable role examples found in {path}")
    return examples


def build_role_example_user_prompt(
    seed_payload: dict[str, Any],
    role_example: dict[str, str],
    candidate_index: int,
    knowledge_pack: dict[str, Any] | None = None,
) -> str:
    payload = {
        "request": {
            "instruction": "请基于 seed 难题、错因和人物模板生成一条新的最终候选题面。",
            "candidate_index": candidate_index,
            "style_requirement": "人物模板和实例题目用于提供真实业务场景风格，不允许复写实例题目。",
        },
        "role_example": {
            "template": role_example["template"],
            "example_question": role_example.get("example_question", ""),
        },
        "seed_case": seed_payload,
        "supply_chain_knowledge_pack": knowledge_pack or {},
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_role_example_batch_user_prompt(
    seed_payload: dict[str, Any],
    role_example: dict[str, str],
    request_index: int,
    question_count: int,
    question_constraints: dict[str, Any] | None = None,
    knowledge_pack: dict[str, Any] | None = None,
) -> str:
    payload = {
        "request": {
            "instruction": "请基于 seed 难题、错因和人物模板生成多条新的最终候选题面。",
            "request_index": request_index,
            "question_count": question_count,
            "style_requirement": "人物模板和实例题目用于提供真实业务场景风格，不允许复写实例题目。",
            "question_constraints": question_constraints or {},
            "knowledge_requirement": (
                "If supply_chain_knowledge_pack is provided, use it as the domain-rule boundary. "
                "Generated questions must explicitly state relevant required_parameters, "
                "respect exceptions, and keep the answer derivable from answer_logic. "
                "Do not invent unstated rules outside the retrieved cards."
            ),
            "output_schema": {
                "questions": [
                    {
                        "question": "完整独立题面",
                        "correct_options": ["A"],
                        "answer_text": "A",
                        "answer_explanation": "简要说明为什么这些选项正确，以及其他选项为什么不正确",
                        "changed_aspects": "相对 seed 和实例题目改变了哪些方面",
                        "preserved_failure_signal": "保留了哪类模型失误诱因",
                        "verifier_notes": "供后续 verifier 理解的校验要点",
                    }
                ]
            },
        },
        "role_example": {
            "template": role_example["template"],
            "example_question": role_example.get("example_question", ""),
        },
        "seed_case": seed_payload,
        "supply_chain_knowledge_pack": knowledge_pack or {},
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def post_json(url: str, api_key: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def get_models(endpoint: Endpoint, timeout: int) -> set[str]:
    req = request.Request(
        f"{endpoint.base_url}/models",
        headers={"Authorization": f"Bearer {endpoint.api_key}"},
    )
    with request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return {
        item["id"]
        for item in data.get("data", [])
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }


def filter_endpoints_for_model(
    endpoints: list[Endpoint],
    model: str,
    timeout: int,
) -> list[Endpoint]:
    usable: list[Endpoint] = []
    failures: list[str] = []
    for endpoint in endpoints:
        try:
            models = get_models(endpoint, timeout)
        except error.HTTPError as exc:
            failures.append(f"endpoint {endpoint.index}: HTTP {exc.code}")
            continue
        except (error.URLError, json.JSONDecodeError, ValueError) as exc:
            failures.append(f"endpoint {endpoint.index}: {type(exc).__name__}: {exc}")
            continue

        if model in models:
            usable.append(endpoint)
        else:
            near_matches = sorted(
                candidate for candidate in models if model.lower() in candidate.lower()
            )[:5]
            suffix = f"; nearby={near_matches}" if near_matches else ""
            failures.append(f"endpoint {endpoint.index}: model {model!r} not found{suffix}")

    if not usable:
        raise RuntimeError(
            f"No configured endpoint is usable for model {model!r}. "
            + " | ".join(failures)
        )
    if failures:
        print("endpoint check skipped unusable entries: " + " | ".join(failures), file=sys.stderr)
    print(
        "using endpoint indexes: " + ", ".join(str(endpoint.index) for endpoint in usable),
        file=sys.stderr,
    )
    return usable


def chat_completion(
    endpoints: list[Endpoint],
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: int,
    use_response_format: bool,
) -> tuple[str, int]:
    base_payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }

    failures: list[str] = []
    payload_variants = [base_payload]
    if use_response_format:
        with_format = dict(base_payload)
        with_format["response_format"] = {"type": "json_object"}
        payload_variants = [with_format, base_payload]

    for endpoint in endpoints:
        for payload in payload_variants:
            try:
                data = post_json(
                    f"{endpoint.base_url}/chat/completions",
                    endpoint.api_key,
                    payload,
                    timeout,
                )
                content = data["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("empty model response")
                return content.strip(), endpoint.index
            except error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:500]
                failures.append(f"endpoint {endpoint.index}: HTTP {exc.code}: {body}")
            except (error.URLError, KeyError, ValueError, json.JSONDecodeError) as exc:
                failures.append(f"endpoint {endpoint.index}: {type(exc).__name__}: {exc}")

    raise RuntimeError("All endpoints failed. " + " | ".join(failures))


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"No JSON object found: {cleaned[:200]}")
        value = json.loads(cleaned[start : end + 1])

    if not isinstance(value, dict):
        raise ValueError("Model response JSON is not an object")
    return value


def validate_blueprints(value: dict[str, Any], expected_count: int) -> list[dict[str, Any]]:
    if set(value.keys()) != {"blueprints"}:
        raise ValueError(f"Blueprint JSON must only contain top key blueprints, got {sorted(value)}")
    blueprints = value["blueprints"]
    if not isinstance(blueprints, list):
        raise ValueError("blueprints must be a list")
    if len(blueprints) != expected_count:
        raise ValueError(f"blueprints length must be {expected_count}, got {len(blueprints)}")
    for idx, blueprint in enumerate(blueprints):
        if not isinstance(blueprint, dict):
            raise ValueError(f"blueprints[{idx}] is not an object")
        fields = set(blueprint.keys())
        if fields != BLUEPRINT_FIELDS:
            raise ValueError(
                f"blueprints[{idx}] fields mismatch. missing={sorted(BLUEPRINT_FIELDS - fields)} "
                f"extra={sorted(fields - BLUEPRINT_FIELDS)}"
            )
    return blueprints


def validate_question(value: dict[str, Any]) -> dict[str, Any]:
    if "answer_explanation" not in value and "answer_explained" in value:
        value["answer_explanation"] = value.pop("answer_explained")
    fields = set(value.keys())
    if fields != QUESTION_FIELDS:
        raise ValueError(
            f"Question JSON fields mismatch. missing={sorted(QUESTION_FIELDS - fields)} "
            f"extra={sorted(fields - QUESTION_FIELDS)}"
        )
    question = value.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    correct_options = value.get("correct_options")
    if not isinstance(correct_options, list) or not correct_options:
        raise ValueError("correct_options must be a non-empty list")
    normalized_options: list[str] = []
    for option in correct_options:
        if not isinstance(option, str):
            raise ValueError("correct_options entries must be strings")
        letter = option.strip().upper()
        if not re.fullmatch(r"[A-Z]", letter):
            raise ValueError("correct_options entries must be single uppercase letters")
        normalized_options.append(letter)
    value["correct_options"] = sorted(dict.fromkeys(normalized_options))
    expected_answer_text = "".join(value["correct_options"])
    answer_text = str(value.get("answer_text", "") or "").strip().upper()
    answer_text = "".join(re.findall(r"[A-Z]", answer_text))
    if answer_text and answer_text != expected_answer_text:
        raise ValueError("answer_text must match sorted correct_options")
    value["answer_text"] = expected_answer_text
    explanation = value.get("answer_explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("answer_explanation must be a non-empty string")
    return value


def extract_option_letters(question: str) -> list[str]:
    letters: set[str] = set()
    patterns = [
        r"(?:^|\n)\s*([A-Z])\s*[\.．、:：)]",
        r"(?:^|\n)\s*([A-Z])\s+",
        r"(?<![A-Z])([A-H])\s*[\.．、:：)]",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, question):
            letters.add(match.group(1).upper())
    return sorted(letters)


def validate_question_for_args(value: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    value = validate_question(value)
    if args.question_form not in {"single_choice", "multi_select"}:
        return value
    option_letters = extract_option_letters(str(value["question"]))
    if len(option_letters) < args.option_count_min or len(option_letters) > args.option_count_max:
        raise ValueError(
            f"question must contain {args.option_count_min}-{args.option_count_max} explicit options, "
            f"detected {len(option_letters)}"
        )
    correct_options = list(value["correct_options"])
    if any(letter not in option_letters for letter in correct_options):
        raise ValueError("correct_options must refer to options explicitly present in question")
    if args.question_form == "single_choice" and len(correct_options) != 1:
        raise ValueError("single_choice must have exactly one correct option")
    if args.question_form == "multi_select" and len(correct_options) < 2:
        raise ValueError("multi_select must have at least two correct options")
    return value


def validate_question_batch_for_args(value: dict[str, Any], expected_count: int, args: argparse.Namespace) -> list[dict[str, Any]]:
    if set(value.keys()) != {"questions"}:
        raise ValueError(f"Question batch JSON must only contain top key questions, got {sorted(value)}")
    questions = value["questions"]
    if not isinstance(questions, list):
        raise ValueError("questions must be a list")
    if len(questions) != expected_count:
        raise ValueError(f"questions length must be {expected_count}, got {len(questions)}")
    return [validate_question_for_args(item, args) for item in questions]


def validate_question_batch(value: dict[str, Any], expected_count: int) -> list[dict[str, Any]]:
    if set(value.keys()) != {"questions"}:
        raise ValueError(f"Question batch JSON must only contain top key questions, got {sorted(value)}")
    questions = value["questions"]
    if not isinstance(questions, list):
        raise ValueError("questions must be a list")
    if len(questions) != expected_count:
        raise ValueError(f"questions length must be {expected_count}, got {len(questions)}")
    return [validate_question(item) for item in questions]


def call_with_validation(
    stage: str,
    endpoints: list[Endpoint],
    model: str,
    system_prompt: str,
    user_prompt: str,
    args: argparse.Namespace,
    validator: Any,
) -> tuple[Any, str, int]:
    prompt = user_prompt
    last_error = ""
    raw_text = ""
    endpoint_index = -1

    for attempt in range(args.retries + 1):
        try:
            raw_text, endpoint_index = chat_completion(
                endpoints=endpoints,
                model=model,
                system_prompt=system_prompt,
                user_prompt=prompt,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                use_response_format=not args.no_response_format,
            )
        except RuntimeError as exc:
            last_error = str(exc)
            if attempt >= args.retries:
                break
            time.sleep(min(2**attempt, 8))
            continue
        try:
            parsed = extract_json_object(raw_text)
            return validator(parsed), raw_text, endpoint_index
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = str(exc)
            if attempt >= args.retries:
                break
            prompt = (
                f"{user_prompt}\n\n"
                "上一次输出未通过严格 JSON 校验。请只重新输出合格 JSON，不要解释。\n"
                f"校验错误：{last_error}"
            )
            time.sleep(min(2**attempt, 8))

    raise RuntimeError(f"{stage} validation failed after retries: {last_error}\nRaw: {raw_text[:1000]}")


def read_existing_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            key = obj.get("candidate_key")
            if isinstance(key, str):
                keys.add(key)
    return keys


def make_candidate_key(sft_id: str, blueprint_index: int, question_form: str) -> str:
    return f"{sft_id}::{question_form}::bp{blueprint_index}"


def safe_model_name(model: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "-", model.strip())
    return cleaned.strip("-") or "model"


def make_role_candidate_key(
    sft_id: str,
    model: str,
    request_index: int,
    question_index: int,
    question_form: str,
) -> str:
    return f"{sft_id}::{safe_model_name(model)}::{question_form}::r{request_index}::q{question_index}"


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_role_example_batch(
    *,
    seed_payload: dict[str, Any],
    role_example: dict[str, str],
    request_index: int,
    model: str,
    endpoints: list[Endpoint],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], str, int, dict[str, Any] | None]:
    question_constraints = build_question_constraints(args)
    knowledge_pack = maybe_retrieve_knowledge_pack(seed_payload, role_example, question_constraints, args)
    question_user_prompt = build_role_example_batch_user_prompt(
        seed_payload,
        role_example,
        request_index,
        args.questions_per_request,
        question_constraints,
        knowledge_pack,
    )
    candidates, raw_question_response, question_endpoint = call_with_validation(
        stage="role_example_question_batch",
        endpoints=endpoints,
        model=model,
        system_prompt=ROLE_EXAMPLE_BATCH_SYSTEM_PROMPT,
        user_prompt=question_user_prompt,
        args=args,
        validator=lambda parsed: validate_question_batch_for_args(parsed, args.questions_per_request, args),
    )
    return candidates, raw_question_response, question_endpoint, knowledge_pack


def dry_run(selected: list[dict[str, Any]], factor_map: dict[str, dict[str, Any]], args: argparse.Namespace) -> None:
    seed = selected[0]
    seed_payload = build_seed_payload(seed, factor_map[seed["sft_id"]])
    if args.expansion_mode == "role_examples":
        role_examples = load_role_examples(Path(args.role_examples) if args.role_examples else None)
        question_constraints = build_question_constraints(args)
        knowledge_pack = maybe_retrieve_knowledge_pack(seed_payload, role_examples[0], question_constraints, args)
        role_prompt = build_role_example_batch_user_prompt(
            seed_payload,
            role_examples[0],
            0,
            args.questions_per_request,
            question_constraints,
            knowledge_pack,
        )
        print(json.dumps(
            {
                "dry_run": True,
                "expansion_mode": args.expansion_mode,
                "question_constraints": question_constraints,
                "knowledge_retrieval": args.knowledge_retrieval,
                "knowledge_card_ids": [
                    card["knowledge_id"] for card in (knowledge_pack or {}).get("cards", [])
                ],
                "models": args.models,
                "requests_per_seed_per_model": args.blueprints_per_seed,
                "questions_per_request": args.questions_per_request,
                "per_model_concurrency": args.per_model_concurrency,
                "selected_sft_ids": [row["sft_id"] for row in selected],
                "role_example_count": len(role_examples),
                "role_example_system_prompt": ROLE_EXAMPLE_BATCH_SYSTEM_PROMPT,
                "role_example_user_prompt": role_prompt,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return

    blueprint_prompt = build_blueprint_user_prompt(seed_payload, args.blueprints_per_seed)
    fake_blueprint = {field: f"<{field}>" for field in sorted(BLUEPRINT_FIELDS)}
    question_constraints = build_question_constraints(args)
    knowledge_pack = maybe_retrieve_knowledge_pack(seed_payload, None, question_constraints, args)
    question_prompt = build_question_user_prompt(seed_payload, fake_blueprint, question_constraints, knowledge_pack)
    print(json.dumps(
        {
            "dry_run": True,
            "expansion_mode": args.expansion_mode,
            "question_constraints": question_constraints,
            "knowledge_retrieval": args.knowledge_retrieval,
            "knowledge_card_ids": [
                card["knowledge_id"] for card in (knowledge_pack or {}).get("cards", [])
            ],
            "selected_sft_ids": [row["sft_id"] for row in selected],
            "blueprint_system_prompt": BLUEPRINT_SYSTEM_PROMPT,
            "blueprint_user_prompt": blueprint_prompt,
            "question_system_prompt": QUESTION_SYSTEM_PROMPT,
            "question_user_prompt_example": question_prompt,
        },
        ensure_ascii=False,
        indent=2,
    ))


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    factors_path = Path(args.factors)
    output_path = Path(args.output)

    if args.blueprints_per_seed <= 0:
        raise ValueError("--blueprints-per-seed must be positive")
    if args.questions_per_request <= 0:
        raise ValueError("--questions-per-request must be positive")
    if args.per_model_concurrency <= 0:
        raise ValueError("--per-model-concurrency must be positive")
    if args.question_form in {"single_choice", "multi_select"}:
        if args.option_count_min <= 0 or args.option_count_max <= 0:
            raise ValueError("--option-count-min and --option-count-max must be positive for choice questions")
        if args.option_count_min > args.option_count_max:
            raise ValueError("--option-count-min must be <= --option-count-max")
    if args.count <= 0 and not args.sft_id:
        raise ValueError("--count must be positive unless --sft-id is provided")

    seed_rows = load_seed_rows(input_path)
    factor_map = load_factor_map(factors_path)
    selected = select_seed_rows(seed_rows, factor_map, args.sft_id, args.count, args.seed)

    if args.dry_run:
        dry_run(selected, factor_map, args)
        return 0

    endpoints = load_endpoints(resolve_env_path(args.env))
    if args.skip_model_check:
        endpoints_by_model = {model: endpoints for model in args.models}
    else:
        endpoints_by_model = {
            model: filter_endpoints_for_model(endpoints, model, args.timeout)
            for model in args.models
        }
    if args.overwrite and output_path.exists():
        output_path.unlink()
    existing_keys = read_existing_keys(output_path)
    run_id = uuid.uuid4().hex
    rng = random.Random(args.seed)
    role_examples = (
        load_role_examples(Path(args.role_examples) if args.role_examples else None)
        if args.expansion_mode == "role_examples"
        else []
    )

    if args.expansion_mode == "role_examples":
        error_output_path = output_path.with_name(output_path.stem + ".errors.jsonl")
        executors: dict[str, ThreadPoolExecutor] = {
            model: ThreadPoolExecutor(max_workers=args.per_model_concurrency)
            for model in args.models
        }
        futures: dict[Future[tuple[list[dict[str, Any]], str, int, dict[str, Any] | None]], dict[str, Any]] = {}
        error_count = 0
        try:
            for seed in selected:
                sft_id = seed["sft_id"]
                factor = factor_map[sft_id]
                seed_payload = build_seed_payload(seed, factor)
                for model in args.models:
                    for request_index in range(args.blueprints_per_seed):
                        expected_keys = [
                            make_role_candidate_key(
                                sft_id,
                                model,
                                request_index,
                                question_index,
                                args.question_form,
                            )
                            for question_index in range(args.questions_per_request)
                        ]
                        if all(candidate_key in existing_keys for candidate_key in expected_keys):
                            print(
                                f"skip existing {sft_id} {model} request {request_index}",
                                file=sys.stderr,
                            )
                            continue
                        role_example = rng.choice(role_examples)
                        future = executors[model].submit(
                            generate_role_example_batch,
                            seed_payload=seed_payload,
                            role_example=role_example,
                            request_index=request_index,
                            model=model,
                            endpoints=endpoints_by_model[model],
                            args=args,
                        )
                        futures[future] = {
                            "sft_id": sft_id,
                            "seed_payload": seed_payload,
                            "model": model,
                            "request_index": request_index,
                            "role_example": role_example,
                        }

            for future in as_completed(futures):
                meta = futures[future]
                sft_id = meta["sft_id"]
                model = meta["model"]
                request_index = meta["request_index"]
                role_example = meta["role_example"]
                try:
                    candidates, raw_question_response, question_endpoint, knowledge_pack = future.result()
                except Exception as exc:  # noqa: BLE001 - keep successful requests resumable.
                    error_count += 1
                    error_key = f"{sft_id}::{safe_model_name(model)}::{args.question_form}::r{request_index}"
                    write_jsonl(
                        error_output_path,
                        {
                            "run_id": run_id,
                            "created_at": now_iso(),
                            "error_key": error_key,
                            "parent_sft_id": sft_id,
                            "request_index": request_index,
                            "question_form": args.question_form,
                            "objective_kind": args.objective_kind,
                            "model": model,
                            "expansion_model": model,
                            "expansion_mode": args.expansion_mode,
                            "role_template": role_example["template"],
                            "role_example_question": role_example.get("example_question", ""),
                            "error": str(exc),
                        },
                    )
                    print(f"request error {error_key}: {exc}", file=sys.stderr)
                    continue
                for question_index, candidate in enumerate(candidates):
                    candidate_key = make_role_candidate_key(
                        sft_id,
                        model,
                        request_index,
                        question_index,
                        args.question_form,
                    )
                    if candidate_key in existing_keys:
                        print(f"skip existing {candidate_key}", file=sys.stderr)
                        continue
                    row: dict[str, Any] = {
                        "run_id": run_id,
                        "created_at": now_iso(),
                        "candidate_key": candidate_key,
                        "parent_sft_id": sft_id,
                        "blueprint_index": request_index,
                        "request_index": request_index,
                        "request_candidate_index": question_index,
                        "questions_per_request": args.questions_per_request,
                        "question_form": args.question_form,
                        "objective_kind": args.objective_kind,
                        "option_count_min": args.option_count_min,
                        "option_count_max": args.option_count_max,
                        "model": model,
                        "expansion_model": model,
                        "expansion_mode": args.expansion_mode,
                        "question_endpoint_index": question_endpoint,
                        "role_template": role_example["template"],
                        "role_example_question": role_example.get("example_question", ""),
                        "knowledge_retrieval": args.knowledge_retrieval,
                        "knowledge_card_ids": [
                            card["knowledge_id"] for card in (knowledge_pack or {}).get("cards", [])
                        ],
                        "question": candidate["question"],
                        "correct_options": candidate["correct_options"],
                        "answer_text": candidate["answer_text"],
                        "answer_explanation": candidate["answer_explanation"],
                        "changed_aspects": candidate["changed_aspects"],
                        "preserved_failure_signal": candidate["preserved_failure_signal"],
                        "verifier_notes": candidate["verifier_notes"],
                    }
                    if args.include_source_fields:
                        row["seed_case"] = meta["seed_payload"]
                        row["raw_question_response"] = raw_question_response
                        row["knowledge_pack"] = knowledge_pack or {}
                    write_jsonl(output_path, row)
                    existing_keys.add(candidate_key)
                    print(f"wrote {candidate_key}", file=sys.stderr)
        finally:
            for executor in executors.values():
                executor.shutdown(wait=True, cancel_futures=False)
        if error_count and not args.allow_request_errors:
            raise RuntimeError(
                f"{error_count} role_examples request(s) failed. "
                "Successful candidates were kept; rerun the same batch to retry missing keys."
            )
        if error_count:
            print(
                f"WARNING: {error_count} role_examples request(s) failed; "
                "successful candidates were kept because --allow-request-errors is set.",
                file=sys.stderr,
            )
        return 0

    endpoints = endpoints_by_model[args.model]

    for seed in selected:
        sft_id = seed["sft_id"]
        factor = factor_map[sft_id]
        seed_payload = build_seed_payload(seed, factor)
        blueprint_user_prompt = build_blueprint_user_prompt(seed_payload, args.blueprints_per_seed)
        blueprints, raw_blueprint_response, blueprint_endpoint = call_with_validation(
            stage="blueprint",
            endpoints=endpoints,
            model=args.model,
            system_prompt=BLUEPRINT_SYSTEM_PROMPT,
            user_prompt=blueprint_user_prompt,
            args=args,
            validator=lambda parsed: validate_blueprints(parsed, args.blueprints_per_seed),
        )

        for blueprint_index, blueprint in enumerate(blueprints):
            candidate_key = make_candidate_key(sft_id, blueprint_index, args.question_form)
            if candidate_key in existing_keys:
                print(f"skip existing {candidate_key}", file=sys.stderr)
                continue

            question_constraints = build_question_constraints(args)
            knowledge_pack = maybe_retrieve_knowledge_pack(seed_payload, None, question_constraints, args)
            question_user_prompt = build_question_user_prompt(
                seed_payload,
                blueprint,
                question_constraints,
                knowledge_pack,
            )
            candidate, raw_question_response, question_endpoint = call_with_validation(
                stage="question",
                endpoints=endpoints,
                model=args.model,
                system_prompt=QUESTION_SYSTEM_PROMPT,
                user_prompt=question_user_prompt,
                args=args,
                validator=lambda parsed: validate_question_for_args(parsed, args),
            )

            row: dict[str, Any] = {
                "run_id": run_id,
                "created_at": now_iso(),
                "candidate_key": candidate_key,
                "parent_sft_id": sft_id,
                "blueprint_index": blueprint_index,
                "question_form": args.question_form,
                "objective_kind": args.objective_kind,
                "option_count_min": args.option_count_min,
                "option_count_max": args.option_count_max,
                "model": args.model,
                "blueprint_endpoint_index": blueprint_endpoint,
                "question_endpoint_index": question_endpoint,
                "knowledge_retrieval": args.knowledge_retrieval,
                "knowledge_card_ids": [
                    card["knowledge_id"] for card in (knowledge_pack or {}).get("cards", [])
                ],
                "blueprint": blueprint,
                "question": candidate["question"],
                "correct_options": candidate["correct_options"],
                "answer_text": candidate["answer_text"],
                "answer_explanation": candidate["answer_explanation"],
                "changed_aspects": candidate["changed_aspects"],
                "preserved_failure_signal": candidate["preserved_failure_signal"],
                "verifier_notes": candidate["verifier_notes"],
            }
            if args.include_source_fields:
                row["seed_case"] = seed_payload
                row["raw_blueprint_response"] = raw_blueprint_response
                row["raw_question_response"] = raw_question_response
                row["knowledge_pack"] = knowledge_pack or {}
            write_jsonl(output_path, row)
            existing_keys.add(candidate_key)
            print(f"wrote {candidate_key}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - CLI should report actionable errors.
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
