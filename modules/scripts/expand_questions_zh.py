#!/usr/bin/env python
"""Chinese question expansion inspired by Self-Instruct bootstrap."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import re
import string
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, request


DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_GT_MODEL = "gpt-5.5"
DEFAULT_QWEN_MODEL = "qwen3.5-35b-a3b"
DEFAULT_JUDGE_MODEL = "deepseek-v4-flash"
DEFAULT_SYSTEM_PROMPT = (
    "你是中文任务题目扩写助手。请模仿用户给出的任务题目列表，继续生成新的中文任务题目。"
    "只输出编号题目，不要输出答案、解析、难度、评分标准或额外说明。"
    "每道题应是完整题目，可以包含业务背景、约束、选项或输出格式要求。"
)
ANSWER_SYSTEM_PROMPT = (
    "你是供应链、国际贸易、物流、海关合规领域的专业答题助手。"
    "请完整、准确地回答用户题目，只输出最终答案和必要的简要理由。"
    "不要输出思考过程、推理链、内部分析、草稿或任何以“### 思考过程”开头的内容。"
)
JUDGE_SYSTEM_PROMPT = "你是一个 JSON API。只返回一个合法 JSON 对象，不要输出额外说明。"
JUDGE_PROMPT_TEMPLATE = """你是一名供应链领域大模型回答质量评估专家。请根据给定的【问题】、【GT标准答案】和【模型回答】，判断模型回答相比 GT 能得多少分，满分 100 分。
请重点评估模型回答是否准确覆盖 GT 的核心信息、业务逻辑、计算过程、结论和关键约束。不要因为表达方式不同而扣分，只要含义一致即可给分；但如果模型回答存在事实错误、计算错误、遗漏关键条件、逻辑跳跃或结论与 GT 相反，需要扣分。

评分维度：
- 核心结论一致性，30 分。
- 关键事实与业务要点覆盖，25 分。
- 计算与推理正确性，20 分；如果题目不涉及计算，则合并到事实覆盖和逻辑完整性中。
- 供应链业务逻辑合理性，15 分。
- 表达清晰度与可用性，10 分。

请输出 JSON，字段固定为：
{{
  "score": 0-100 的整数,
  "grade": "优秀/良好/一般/较差/错误",
  "reason": "用 2-4 句话说明主要得分原因，指出模型回答相对 GT 的主要一致点和主要问题",
  "major_missing_points": ["遗漏的关键点1", "遗漏的关键点2"],
  "major_errors": ["主要错误1", "主要错误2"],
  "can_accept": true 或 false
}}

打分参考：
- 90-100：几乎等同 GT，可直接接受。
- 75-89：总体正确，有少量遗漏或表达不足。
- 60-74：部分正确，但遗漏较多或推理不完整。
- 40-59：有一定相关性，但关键结论、计算或业务逻辑存在明显问题。
- 0-39：严重偏离 GT，基本不可用。

【问题】
{question}

【GT标准答案】
{gt_answer}

【模型回答】
{model_answer}
"""


@dataclass(frozen=True)
class Endpoint:
    index: int
    base_url: str
    api_key: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expand Chinese seed questions with a Self-Instruct style prompt."
    )
    parser.add_argument("--input", default="615.jsonl", help="Seed JSONL path.")
    parser.add_argument(
        "--output",
        default="outputs/expanded_questions.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument("--env", default=".env", help="Path to .env with API_ENDPOINTS.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model id.")
    parser.add_argument("--gt-model", default=DEFAULT_GT_MODEL, help="GT answer model id.")
    parser.add_argument("--qwen-model", default=DEFAULT_QWEN_MODEL, help="Qwen answer model id.")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Judge model id.")
    parser.add_argument("--target-count", type=int, default=10, help="Total output rows.")
    parser.add_argument("--prompt-size", type=int, default=3, help="Seed questions per prompt.")
    parser.add_argument("--per-request", type=int, default=5, help="Requested new questions per call.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--answer-max-tokens", type=int, default=32768)
    parser.add_argument("--judge-max-tokens", type=int, default=32768)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Concurrent question answer/judge workers.",
    )
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout seconds.")
    parser.add_argument("--dry-run", action="store_true", help="Print one prompt and exit.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output file before generating.",
    )
    parser.add_argument(
        "--skip-model-check",
        action="store_true",
        help="Skip /models validation before generation.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip judge feedback and write eval={} with an explanatory error.",
    )
    return parser.parse_args()


def read_env_value(env_path: Path, key: str) -> str:
    if not env_path.exists():
        raise FileNotFoundError(f"Env file not found: {env_path}")

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == key:
            return value.strip().strip('"').strip("'")
    raise ValueError(f"{key} is not set in {env_path}")


def normalize_base_url(base_url: str) -> str:
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        raise ValueError("Empty endpoint base_url")
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def load_endpoints(env_path: Path) -> list[Endpoint]:
    raw = read_env_value(env_path, "API_ENDPOINTS")
    endpoints: list[Endpoint] = []
    for index, entry in enumerate(part.strip() for part in raw.split(",") if part.strip()):
        if "|" not in entry:
            raise ValueError("API_ENDPOINTS entries must use base_url|api_key")
        base_url, api_key = entry.split("|", 1)
        api_key = api_key.strip()
        if not api_key:
            raise ValueError(f"API endpoint {index} is missing an api_key")
        endpoints.append(Endpoint(index=index, base_url=normalize_base_url(base_url), api_key=api_key))
    if not endpoints:
        raise ValueError("API_ENDPOINTS has no usable entries")
    return endpoints


def load_seed_questions(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            sft_id = obj.get("sft_id")
            question = obj.get("question")
            if not isinstance(sft_id, str) or not sft_id.strip():
                raise ValueError(f"Line {line_no} has no non-empty sft_id")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Line {line_no} has no non-empty question")
            rows.append({"sft_id": sft_id.strip(), "question": question.strip()})
    if not rows:
        raise ValueError(f"No seed questions found in {path}")
    return rows


def encode_prompt(seed_rows: list[dict[str, str]]) -> str:
    prompt = "请提出一系列任务题目：\n"
    for idx, row in enumerate(seed_rows, 1):
        question = re.sub(r"\n{3,}", "\n\n", row["question"]).strip().rstrip(":：")
        prompt += f"{idx}. {question}\n"
    prompt += f"{len(seed_rows) + 1}."
    return prompt


def build_user_prompt(seed_prompt: str, per_request: int) -> str:
    return (
        f"请从编号4开始继续生成{per_request}道新的任务题目。"
        "不要输出答案、解析或额外说明。\n\n"
        f"{seed_prompt}"
    )


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def is_answer_like(text: str) -> bool:
    stripped = text.strip()
    if re.match(r"^(答案|解析|参考答案|解答|答复)\s*[:：]", stripped):
        return True
    if re.fullmatch(r"[A-HＡ-Ｈ][.．、]?", stripped, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"(正确|错误|对|错|是|否)", stripped):
        return True
    return False


def is_valid_question(text: str, min_chars: int, max_chars: int) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped[0] in string.punctuation:
        return False
    if len(stripped) < min_chars or len(stripped) > max_chars:
        return False
    if not has_cjk(stripped):
        return False
    if is_answer_like(stripped):
        return False
    return True


def parse_numbered_questions(text: str, min_chars: int, max_chars: int) -> list[str]:
    normalized = text.replace("\r\n", "\n").strip()
    pattern = re.compile(r"(?m)^\s*(\d+)[.．、]\s*")
    matches = list(pattern.finditer(normalized))
    if not matches:
        candidate = re.sub(r"^\s*\d+[.．、]\s*", "", normalized).strip()
        return [candidate] if is_valid_question(candidate, min_chars, max_chars) else []

    questions: list[str] = []
    for pos, match in enumerate(matches):
        start = match.end()
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(normalized)
        item = normalized[start:end].strip()
        if is_valid_question(item, min_chars, max_chars):
            questions.append(item)
    return questions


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
        response_body = response.read().decode("utf-8")
    return json.loads(response_body)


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


def validate_model(endpoints: list[Endpoint], model: str, timeout: int) -> None:
    errors: list[str] = []
    for endpoint in endpoints:
        try:
            models = get_models(endpoint, timeout)
        except Exception as exc:  # noqa: BLE001 - report sanitized endpoint-level failures.
            errors.append(f"endpoint {endpoint.index}: {type(exc).__name__}: {exc}")
            continue
        if model in models:
            return
        errors.append(f"endpoint {endpoint.index}: model not found")
    raise RuntimeError(f"Model {model!r} was not found. " + " | ".join(errors))


def call_chat_completion(
    endpoints: list[Endpoint],
    model: str,
    prompt: str,
    per_request: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: int,
) -> tuple[str, int]:
    user_prompt = build_user_prompt(prompt, per_request)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }

    failures: list[str] = []
    for endpoint in endpoints:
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
            return content, endpoint.index
        except (
            error.HTTPError,
            error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            failures.append(f"endpoint {endpoint.index}: {type(exc).__name__}: {exc}")
    raise RuntimeError("All endpoints failed. " + " | ".join(failures))


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"No JSON object found in judge response: {cleaned[:200]}")
    value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Judge response JSON is not an object")
    return value


def normalize_eval(value: dict[str, Any]) -> dict[str, Any]:
    try:
        score = int(value.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(100, score))
    grade = str(value.get("grade", "")).strip()
    if not grade:
        if score >= 90:
            grade = "优秀"
        elif score >= 75:
            grade = "良好"
        elif score >= 60:
            grade = "一般"
        elif score >= 40:
            grade = "较差"
        else:
            grade = "错误"
    return {
        "score": score,
        "grade": grade,
        "reason": str(value.get("reason", "")).strip(),
        "major_missing_points": value.get("major_missing_points")
        if isinstance(value.get("major_missing_points"), list)
        else [],
        "major_errors": value.get("major_errors")
        if isinstance(value.get("major_errors"), list)
        else [],
        "can_accept": bool(value.get("can_accept", score >= 75)),
    }


def answer_question(
    endpoints: list[Endpoint],
    model: str,
    question: str,
    max_tokens: int,
    timeout: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "请直接回答下面题目，不要输出思考过程、推理链或内部分析。"
                    "若题目要求判断选项，请逐项判断并给出简要理由；"
                    "若要求计算，请给出关键计算过程和最终结论；若要求结构化输出，"
                    "请尽量遵守题目要求的格式。\n\n"
                    f"{question}"
                ),
            },
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
    }

    failures: list[str] = []
    for endpoint in endpoints:
        try:
            data = post_json(
                f"{endpoint.base_url}/chat/completions",
                endpoint.api_key,
                payload,
                timeout,
            )
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty answer response")
            return {
                "answer": content.strip(),
                "model": model,
                "endpoint_index": endpoint.index,
                "error": "",
            }
        except (
            error.HTTPError,
            error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            failures.append(f"endpoint {endpoint.index}: {type(exc).__name__}: {exc}")
    return {
        "answer": "",
        "model": model,
        "endpoint_index": None,
        "error": "All answer endpoints failed. " + " | ".join(failures),
    }


def judge_answers(
    endpoints: list[Endpoint],
    judge_model: str,
    question: str,
    gt_answer: str,
    model_answer: str,
    max_tokens: int,
    timeout: int,
) -> tuple[dict[str, Any], str]:
    payload = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": JUDGE_PROMPT_TEMPLATE.format(
                    question=question,
                    gt_answer=gt_answer,
                    model_answer=model_answer,
                ),
            },
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
    }

    failures: list[str] = []
    for endpoint in endpoints:
        try:
            data = post_json(
                f"{endpoint.base_url}/chat/completions",
                endpoint.api_key,
                payload,
                timeout,
            )
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty judge response")
            return normalize_eval(extract_json_object(content)), ""
        except (
            error.HTTPError,
            error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            failures.append(f"endpoint {endpoint.index}: {type(exc).__name__}: {exc}")
    return {}, "All judge endpoints failed. " + " | ".join(failures)


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                json.loads(line)
                count += 1
    return count


def build_record(
    question: str,
    seed_rows: list[dict[str, str]],
    gt_answer: dict[str, Any],
    qwen_answer: dict[str, Any],
    eval_result: dict[str, Any],
    error_message: str,
) -> dict[str, Any]:
    return {
        "parent_sft_id": [row["sft_id"] for row in seed_rows],
        "question": question,
        "gpt5_5": gt_answer,
        "qwen": qwen_answer,
        "eval": eval_result,
        "error": error_message,
    }


def process_question_record(
    question: str,
    prompt_rows: list[dict[str, str]],
    endpoints: list[Endpoint],
    args: argparse.Namespace,
) -> dict[str, Any]:
    gt_answer = answer_question(
        endpoints=endpoints,
        model=args.gt_model,
        question=question,
        max_tokens=args.answer_max_tokens,
        timeout=args.timeout,
    )
    qwen_answer = answer_question(
        endpoints=endpoints,
        model=args.qwen_model,
        question=question,
        max_tokens=args.answer_max_tokens,
        timeout=args.timeout,
    )
    if args.skip_judge:
        eval_result = {}
        error_message = "judge skipped by --skip-judge"
    elif gt_answer.get("error") or qwen_answer.get("error"):
        eval_result = {}
        error_message = "; ".join(
            part
            for part in [
                gt_answer.get("error", ""),
                qwen_answer.get("error", ""),
            ]
            if part
        )
    else:
        eval_result, error_message = judge_answers(
            endpoints=endpoints,
            judge_model=args.judge_model,
            question=question,
            gt_answer=str(gt_answer.get("answer", "")),
            model_answer=str(qwen_answer.get("answer", "")),
            max_tokens=args.judge_max_tokens,
            timeout=args.timeout,
        )
    return build_record(
        question=question,
        seed_rows=prompt_rows,
        gt_answer=gt_answer,
        qwen_answer=qwen_answer,
        eval_result=eval_result,
        error_message=error_message,
    )


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    env_path = Path(args.env)
    input_path = Path(args.input)
    output_path = Path(args.output)

    seed_questions = load_seed_questions(input_path)
    if len(seed_questions) < args.prompt_size:
        raise ValueError(
            f"Need at least {args.prompt_size} seed questions, found {len(seed_questions)}"
        )

    sample_rows = random.sample(seed_questions, args.prompt_size)
    sample_prompt = encode_prompt(sample_rows)
    if args.dry_run:
        print(build_user_prompt(sample_prompt, args.per_request))
        return 0

    endpoints = load_endpoints(env_path)
    if not args.skip_model_check:
        validate_model(endpoints, args.model, args.timeout)
        validate_model(endpoints, args.gt_model, args.timeout)
        validate_model(endpoints, args.qwen_model, args.timeout)
        if not args.skip_judge:
            validate_model(endpoints, args.judge_model, args.timeout)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and output_path.exists():
        output_path.unlink()

    existing_count = count_jsonl_rows(output_path)
    if existing_count >= args.target_count:
        print(f"{output_path} already has {existing_count} rows; target is {args.target_count}.")
        return 0

    written = existing_count
    request_idx = 0
    with output_path.open("a", encoding="utf-8") as fout:
        while written < args.target_count:
            prompt_rows = random.sample(seed_questions, args.prompt_size)
            prompt = encode_prompt(prompt_rows)
            response_text, _endpoint_index = call_chat_completion(
                endpoints=endpoints,
                model=args.model,
                prompt=prompt,
                per_request=args.per_request,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            questions = parse_numbered_questions(response_text, args.min_chars, args.max_chars)
            if not questions:
                request_idx += 1
                time.sleep(1)
                continue

            remaining = args.target_count - written
            questions_to_process = questions[:remaining]
            max_workers = max(1, min(args.concurrency, len(questions_to_process)))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        process_question_record,
                        question,
                        prompt_rows,
                        endpoints,
                        args,
                    )
                    for question in questions_to_process
                ]
                for future in as_completed(futures):
                    record = future.result()
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
                    written += 1
                    print(f"wrote {written}/{args.target_count}")
            request_idx += 1

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - CLI should surface a concise failure.
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
