#!/usr/bin/env python
"""Verify generated choice-question answer keys before quality review."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Endpoint:
    index: int
    base_url: str
    api_key: str


def parse_env_file(path: Path) -> dict[str, str]:
    env = dict(os.environ)
    if not path.exists():
        return env
    with path.open("r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def normalize_base_url(value: str) -> str:
    base = value.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    return base


def load_endpoints(env_path: Path) -> list[Endpoint]:
    env = parse_env_file(env_path)
    endpoints: list[Endpoint] = []
    raw_endpoints = env.get("API_ENDPOINTS", "")
    for index, entry in enumerate(part.strip() for part in raw_endpoints.split(",") if part.strip()):
        if "|" not in entry:
            raise ValueError("API_ENDPOINTS entries must use base_url|api_key")
        base_url, api_key = entry.split("|", 1)
        endpoints.append(Endpoint(index=index, base_url=normalize_base_url(base_url), api_key=api_key.strip()))
    if not endpoints and env.get("DEEPSEEK_API_KEY"):
        endpoints.append(
            Endpoint(
                index=0,
                base_url=normalize_base_url(env.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")),
                api_key=env["DEEPSEEK_API_KEY"],
            )
        )
    if not endpoints:
        raise ValueError(f"No endpoints found in {env_path}")
    return endpoints


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_done_keys(*paths: Path) -> set[str]:
    keys: set[str] = set()
    for path in paths:
        for row in read_jsonl(path):
            key = stable_key(row)
            if key:
                keys.add(key)
    return keys


def stable_key(row: dict[str, Any]) -> str:
    for key in ("candidate_key", "sft_id", "row_id", "generated_id"):
        value = row.get(key)
        if value:
            return str(value)
    return ""


def post_json(url: str, api_key: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def chat_json(
    endpoints: list[Endpoint],
    *,
    model: str,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    failures: list[str] = []
    for endpoint in endpoints:
        try:
            data = post_json(f"{endpoint.base_url}/chat/completions", endpoint.api_key, payload, timeout)
            text = data["choices"][0]["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty model response")
            return extract_json(text)
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            failures.append(f"endpoint {endpoint.index}: HTTP {exc.code}: {body}")
        except (error.URLError, KeyError, ValueError, json.JSONDecodeError) as exc:
            failures.append(f"endpoint {endpoint.index}: {type(exc).__name__}: {exc}")
    raise RuntimeError("All verifier endpoints failed. " + " | ".join(failures))


def extract_json(text: str) -> dict[str, Any]:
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
            raise
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("verifier response is not an object")
    return value


def normalize_letters(value: Any) -> list[str]:
    if isinstance(value, list):
        raw = "".join(str(item) for item in value)
    else:
        raw = str(value or "")
    return sorted(dict.fromkeys(re.findall(r"[A-Z]", raw.upper())))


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


def local_check(row: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    violations: list[str] = []
    question = str(row.get("question", "") or "")
    question_form = str(row.get("question_form", "") or "")
    option_letters = extract_option_letters(question)
    correct = normalize_letters(row.get("correct_options") or row.get("answer_text"))
    opt_min = int(row.get("option_count_min", 0) or 0)
    opt_max = int(row.get("option_count_max", 0) or 0)
    if not question.strip():
        violations.append("missing_question")
    if opt_min and len(option_letters) < opt_min:
        violations.append(f"too_few_options:{len(option_letters)}<{opt_min}")
    if opt_max and len(option_letters) > opt_max:
        violations.append(f"too_many_options:{len(option_letters)}>{opt_max}")
    if not correct:
        violations.append("missing_correct_options")
    if any(letter not in option_letters for letter in correct):
        violations.append("correct_option_not_in_question")
    if question_form == "single_choice" and len(correct) != 1:
        violations.append("single_choice_must_have_one_answer")
    if question_form == "multi_select" and len(correct) < 2:
        violations.append("multi_select_must_have_at_least_two_answers")
    metadata = {
        "detected_options": option_letters,
        "detected_option_count": len(option_letters),
        "normalized_correct_options": correct,
        "normalized_answer_text": "".join(correct),
    }
    return not violations, violations, metadata


SYSTEM_PROMPT = """You are a strict answer-key verifier for Chinese supply-chain choice questions.
Return only JSON with these fields:
is_answer_correct: boolean,
canonical_correct_options: array of uppercase option letters,
option_count: integer,
reason: short Chinese explanation,
violations: array of short strings.
Solve the question independently. Do not trust the supplied answer key."""


def compact_text(value: Any, max_chars: int) -> str:
    text = str(value or "")
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    return text[:head].rstrip() + "\n\n...[middle truncated for answer-key verification]...\n\n" + text[-tail:].lstrip()


def compact_question_for_verifier(value: Any, max_chars: int) -> str:
    text = str(value or "")
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    option_matches = list(re.finditer(r"(?m)(?:^|\n)\s*([A-H])\s*[\.．、:：\)]\s*", text))
    if not option_matches:
        return compact_text(text, max_chars)

    stem_budget = min(2800, max(1200, max_chars // 3))
    stem = compact_text(text[: option_matches[0].start()], stem_budget)
    remaining = max(1200, max_chars - len(stem))
    per_option_budget = max(260, remaining // max(1, len(option_matches)))

    parts = [stem.rstrip(), "\n\nOptions:"]
    for index, match in enumerate(option_matches):
        end = option_matches[index + 1].start() if index + 1 < len(option_matches) else len(text)
        segment = text[match.start() : end].strip()
        parts.append(compact_text(segment, per_option_budget))
    compacted = "\n".join(part for part in parts if part)
    return compact_text(compacted, max_chars)


def build_user_prompt(row: dict[str, Any], local_meta: dict[str, Any], max_question_chars: int) -> str:
    payload = {
        "question_form": row.get("question_form"),
        "objective_kind": row.get("objective_kind"),
        "option_count_min": row.get("option_count_min"),
        "option_count_max": row.get("option_count_max"),
        "detected_options": local_meta.get("detected_options"),
        "supplied_correct_options": row.get("correct_options"),
        "supplied_answer_text": row.get("answer_text"),
        "question": compact_question_for_verifier(row.get("question"), max_question_chars),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def verify_one(row: dict[str, Any], args: argparse.Namespace, endpoints: list[Endpoint]) -> dict[str, Any]:
    ok, violations, local_meta = local_check(row)
    result = {
        "local_ok": ok,
        "local_violations": violations,
        **local_meta,
    }
    if not ok and not args.verify_invalid_local:
        return {**row, "answer_verification": result, "answer_key_status": "rejected"}
    if args.skip_model_check:
        supplied = local_meta["normalized_correct_options"]
        fixed = dict(row)
        fixed["correct_options"] = supplied
        fixed["answer_text"] = "".join(supplied)
        fixed["answer_verification"] = {
            **result,
            "model_ok": None,
            "model_skipped": True,
            "model_reason": "Skipped by configuration; local answer-key checks passed.",
        }
        fixed["answer_key_status"] = "accepted" if ok else "rejected"
        return fixed
    last_error = ""
    for attempt in range(args.retries + 1):
        try:
            parsed = chat_json(
                endpoints,
                model=args.model,
                system=SYSTEM_PROMPT,
                user=build_user_prompt(row, local_meta, args.max_question_chars),
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            canonical = normalize_letters(parsed.get("canonical_correct_options"))
            supplied = local_meta["normalized_correct_options"]
            model_ok = bool(parsed.get("is_answer_correct")) and canonical == supplied
            merged = {
                **result,
                "model_ok": model_ok,
                "model_canonical_correct_options": canonical,
                "model_reason": str(parsed.get("reason", "") or ""),
                "model_violations": parsed.get("violations", []),
                "raw_model_verification": parsed,
            }
            status = "accepted" if ok and model_ok else "rejected"
            fixed = dict(row)
            fixed["correct_options"] = supplied
            fixed["answer_text"] = "".join(supplied)
            fixed["answer_verification"] = merged
            fixed["answer_key_status"] = status
            return fixed
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            if attempt < args.retries:
                time.sleep(min(2**attempt, 8))
    return {
        **row,
        "answer_verification": {**result, "model_ok": False, "error": last_error},
        "answer_key_status": "error",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rejected-output", type=Path, required=True)
    parser.add_argument("--error-output", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-question-chars", type=int, default=12000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--verify-invalid-local", action="store_true")
    parser.add_argument("--allow-errors", action="store_true")
    parser.add_argument("--skip-model-check", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.input)
    if args.limit > 0:
        rows = rows[: args.limit]
    done = load_done_keys(args.output, args.rejected_output)
    pending = [row for row in rows if stable_key(row) not in done]
    print(f"answer_verify input={len(rows)} done={len(done)} pending={len(pending)}", flush=True)
    endpoints = load_endpoints(args.env)
    accepted = 0
    rejected = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        futures = {executor.submit(verify_one, row, args, endpoints): row for row in pending}
        for future in as_completed(futures):
            result = future.result()
            if result.get("answer_key_status") == "accepted":
                append_jsonl(args.output, result)
                accepted += 1
            elif result.get("answer_key_status") == "rejected":
                append_jsonl(args.rejected_output, result)
                rejected += 1
            else:
                append_jsonl(args.error_output, result)
                errors += 1
            processed = accepted + rejected + errors
            if processed % 50 == 0:
                print(
                    f"answer_verify processed={processed}/{len(pending)} "
                    f"accepted={accepted} rejected={rejected} errors={errors}",
                    flush=True,
                )
    print(f"answer_verify complete accepted={accepted} rejected={rejected} errors={errors}", flush=True)
    if errors and not args.allow_errors:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
