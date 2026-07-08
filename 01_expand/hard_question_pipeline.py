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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, request


DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_INPUT = "615.jsonl"
DEFAULT_FACTORS = "disagreement_factors.jsonl"
DEFAULT_OUTPUT = "outputs/hard_question_candidates.jsonl"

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
    parser.add_argument("--model", default=DEFAULT_MODEL, help="DeepSeek model id.")
    parser.add_argument("--count", type=int, default=1, help="Number of seeds to sample.")
    parser.add_argument(
        "--blueprints-per-seed",
        type=int,
        default=1,
        help="Number of blueprints to request for each selected seed.",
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
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def build_question_user_prompt(seed_payload: dict[str, Any], blueprint: dict[str, Any]) -> str:
    payload = {
        "request": {
            "instruction": "请基于 seed 错题和 expansion 蓝图生成一条新的最终候选题面。",
        },
        "seed_case": {
            "sft_id": seed_payload["sft_id"],
            "task_type": seed_payload.get("task_type"),
            "question": seed_payload["question"],
        },
        "expansion_blueprint": blueprint,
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
    fields = set(value.keys())
    if fields != QUESTION_FIELDS:
        raise ValueError(
            f"Question JSON fields mismatch. missing={sorted(QUESTION_FIELDS - fields)} "
            f"extra={sorted(fields - QUESTION_FIELDS)}"
        )
    question = value.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    return value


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


def make_candidate_key(sft_id: str, blueprint_index: int) -> str:
    return f"{sft_id}::bp{blueprint_index}"


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def dry_run(selected: list[dict[str, Any]], factor_map: dict[str, dict[str, Any]], args: argparse.Namespace) -> None:
    seed = selected[0]
    seed_payload = build_seed_payload(seed, factor_map[seed["sft_id"]])
    blueprint_prompt = build_blueprint_user_prompt(seed_payload, args.blueprints_per_seed)
    fake_blueprint = {field: f"<{field}>" for field in sorted(BLUEPRINT_FIELDS)}
    question_prompt = build_question_user_prompt(seed_payload, fake_blueprint)
    print(json.dumps(
        {
            "dry_run": True,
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
    if args.count <= 0 and not args.sft_id:
        raise ValueError("--count must be positive unless --sft-id is provided")

    seed_rows = load_seed_rows(input_path)
    factor_map = load_factor_map(factors_path)
    selected = select_seed_rows(seed_rows, factor_map, args.sft_id, args.count, args.seed)

    if args.dry_run:
        dry_run(selected, factor_map, args)
        return 0

    endpoints = load_endpoints(resolve_env_path(args.env))
    if not args.skip_model_check:
        endpoints = filter_endpoints_for_model(endpoints, args.model, args.timeout)
    if args.overwrite and output_path.exists():
        output_path.unlink()
    existing_keys = read_existing_keys(output_path)
    run_id = uuid.uuid4().hex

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
            candidate_key = make_candidate_key(sft_id, blueprint_index)
            if candidate_key in existing_keys:
                print(f"skip existing {candidate_key}", file=sys.stderr)
                continue

            question_user_prompt = build_question_user_prompt(seed_payload, blueprint)
            candidate, raw_question_response, question_endpoint = call_with_validation(
                stage="question",
                endpoints=endpoints,
                model=args.model,
                system_prompt=QUESTION_SYSTEM_PROMPT,
                user_prompt=question_user_prompt,
                args=args,
                validator=validate_question,
            )

            row: dict[str, Any] = {
                "run_id": run_id,
                "created_at": now_iso(),
                "candidate_key": candidate_key,
                "parent_sft_id": sft_id,
                "blueprint_index": blueprint_index,
                "model": args.model,
                "blueprint_endpoint_index": blueprint_endpoint,
                "question_endpoint_index": question_endpoint,
                "blueprint": blueprint,
                "question": candidate["question"],
                "changed_aspects": candidate["changed_aspects"],
                "preserved_failure_signal": candidate["preserved_failure_signal"],
                "verifier_notes": candidate["verifier_notes"],
            }
            if args.include_source_fields:
                row["seed_case"] = seed_payload
                row["raw_blueprint_response"] = raw_blueprint_response
                row["raw_question_response"] = raw_question_response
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
