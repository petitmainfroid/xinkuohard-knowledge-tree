from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib import error, request


ROOT = Path(__file__).resolve().parents[1]
NANDU_DIR = ROOT / "nandu"
sys.path.insert(0, str(NANDU_DIR))

import objective_eval  # noqa: E402


GT_KEY = "gpt5_5"
DEFAULT_GT_MODEL = "gpt-5.5"
DEFAULT_QWEN_MODEL = "qwen3.5-35b-a3b"
DEFAULT_JUDGE_MODEL = "deepseek-v4-flash"
HARD_QWEN_SCORE_THRESHOLD = 40.0
QUALITY_WEIGHT_DIFF = 0.6
QUALITY_WEIGHT_NON_TIE = 40
QUALITY_MAX_DIFF = 100
QUALITY_DIMENSION_COUNT = 4


ANSWER_SYSTEM_PROMPT = (
    "You are a rigorous question-answering assistant. Return only valid JSON with "
    'two string fields: "thinking" and "answer". The thinking field should contain '
    "your concise reasoning process, and answer should contain the final answer."
)

QUESTION_TYPE_SYSTEM_PROMPT = (
    "You are the DeepSeek question-type router and objective-answer extractor. "
    "The Chinese question and answers may be provided as literal Python "
    "unicode_escape ASCII; decode them mentally before judging. Classify each "
    "question into exactly one question_form enum: true_false for true/false or "
    "A/B/C/D statement-correctness judgement tasks; multiple_choice for fixed "
    "competing candidate options such as choices, paths, plans, actions, numbers, "
    "or resources; subjective "
    "for open-ended QA, calculation, extraction, explanation, generation, sorting, "
    "or JSON/table construction without a fixed option set; other only if none fit. "
    "Do not label A/B/C/D statement-correctness judgement as multiple_choice. Set "
    "is_objective=true only for true_false or multiple_choice. Use "
    "objective_kind=true_false for true_false questions, choice for single-choice "
    "multiple_choice questions, multi_select for multi-select multiple_choice "
    "questions, otherwise unknown. If objective, extract final canonical answers "
    "from GPT5-5 and Qwen answers using uppercase A/B/C/D sorted as ABCD only. "
    "For non-objective or unclear extraction, use empty strings. Return only JSON with keys: "
    "question_form, is_objective, objective_kind, standard_answer, model_answer, "
    "confidence, reason."
)

PAIRWISE_JUDGE_SYSTEM_PROMPT = (
    "You are a fair difficulty evaluator. Compare GPT5-5/GT and Qwen answers to "
    "the same question head-to-head. Score each answer from 0 to 100. "
    f"If Qwen score < {HARD_QWEN_SCORE_THRESHOLD:g}, difficulty must be hard; "
    "otherwise difficulty must be easy. score_diff must be the absolute score "
    "difference, but score_diff is not used for hard/easy on subjective questions. "
    "Return only JSON with keys: gemini_score, qwen_score, score_diff, difficulty, "
    "pairwise_analysis, dimension_analysis, reason. In pairwise_analysis use four "
    "dimensions: reasoning_quality, final_answer_correctness, capability_coverage, "
    "expression_format. For each dimension include winner and reason."
)


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.5 * (attempt + 1))


def load_by_id(path: Path) -> dict[str, dict[str, Any]]:
    return {row["sft_id"]: row for row in read_jsonl(path)}


def chunks(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def extract_json_value(text: str) -> Any:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned, strict=False)
    except Exception:
        pass
    decoder = json.JSONDecoder(strict=False)
    for start, char in enumerate(cleaned):
        if char not in "{[":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[start:])
            return value
        except Exception:
            continue
    raise ValueError(f"No complete JSON found in response: {cleaned[:300]}")


def openai_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    system: str | None,
    max_tokens: int,
    timeout: float,
    temperature: float = 0,
    retries: int = 3,
    json_mode: bool = False,
) -> tuple[str, dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    full_messages = ([{"role": "system", "content": system}] if system else []) + messages
    payload = {
        "model": model,
        "messages": full_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = request.Request(url, data=data, headers=headers, method="POST")
            with request.urlopen(req, timeout=timeout) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw_body)
            if parsed.get("error"):
                raise RuntimeError(f"API error payload: {parsed.get('error')}")
            choice = parsed.get("choices", [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content")
            reasoning = message.get("reasoning_content")
            text = content if content is not None else ""
            if not text and reasoning:
                text = reasoning
            elif reasoning:
                text = f"{reasoning}\n{text}"
            return str(text or ""), parsed
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:1000]
            last_error = RuntimeError(f"HTTP {exc.code}: {body}")
        except Exception as exc:
            last_error = exc
        if attempt < retries:
            time.sleep(2 * attempt)
    raise RuntimeError(f"OpenAI chat failed after {retries} retries: {last_error}")


def parse_answer(raw_text: str) -> dict[str, str]:
    try:
        parsed = extract_json_value(raw_text)
        if isinstance(parsed, dict):
            return {
                "thinking": str(parsed.get("thinking", "") or parsed.get("reasoning", "") or ""),
                "answer": str(parsed.get("answer", "") or parsed.get("final_answer", "") or ""),
                "raw": raw_text,
                "error": "",
            }
    except Exception as exc:
        return {"thinking": "", "answer": raw_text.strip(), "raw": raw_text, "error": f"json_parse_failed: {exc}"}
    return {"thinking": "", "answer": raw_text.strip(), "raw": raw_text, "error": "answer_json_not_object"}


def generate_one(
    question: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    timeout: float,
) -> dict[str, str]:
    try:
        text, _ = openai_chat(
            base_url,
            api_key,
            model,
            [{"role": "user", "content": question}],
            system=ANSWER_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            timeout=timeout,
            json_mode=True,
            retries=3,
        )
        return parse_answer(text)
    except Exception as exc:
        return {"thinking": "", "answer": "", "raw": "", "error": str(exc)}


def get_gt_record(record: dict[str, Any]) -> dict[str, Any]:
    return record.get(GT_KEY, {}) if isinstance(record.get(GT_KEY), dict) else {}


def record_is_complete(record: dict[str, Any], retry_errors: bool) -> bool:
    gt = get_gt_record(record)
    qwen = record.get("qwen", {})
    if not gt or not qwen:
        return False
    return not (retry_errors and (gt.get("error") or qwen.get("error")))


def count_answer_errors(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "gpt5_5_answer_errors": sum(1 for r in rows if get_gt_record(r).get("error")),
        "qwen_answer_errors": sum(1 for r in rows if r.get("qwen", {}).get("error")),
        "hard_answer_errors": sum(1 for r in rows if hard_answer_error(r)),
    }


def hard_answer_error(record: dict[str, Any]) -> str:
    gt = get_gt_record(record)
    qwen = record.get("qwen", {})
    if gt.get("error") and not gt.get("raw"):
        return f"Answer generation failed. gpt5_5_error={gt.get('error')}; qwen_error={qwen.get('error')}"
    if qwen.get("error") and not qwen.get("raw"):
        return f"Answer generation failed. gpt5_5_error={gt.get('error')}; qwen_error={qwen.get('error')}"
    return ""


def answer_is_complete(answer: dict[str, Any] | None, retry_errors: bool) -> bool:
    if not answer:
        return False
    if retry_errors and answer.get("error"):
        return False
    return True


def load_model_answers(path: Path, model_key: str) -> dict[str, dict[str, Any]]:
    answers: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        answer = row.get(model_key)
        if isinstance(answer, dict):
            answers[row["sft_id"]] = answer
    return answers


def write_model_answers(path: Path, model_key: str, answers_by_id: dict[str, dict[str, Any]], questions: list[dict[str, Any]]) -> None:
    rows = [
        {"sft_id": item["sft_id"], model_key: answers_by_id[item["sft_id"]]}
        for item in questions
        if item["sft_id"] in answers_by_id
    ]
    write_jsonl(path, rows)


def merge_answer_records(
    questions: list[dict[str, Any]],
    gt_by_id: dict[str, dict[str, Any]],
    qwen_by_id: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows = []
    for item in questions:
        sft_id = item["sft_id"]
        if sft_id not in gt_by_id or sft_id not in qwen_by_id:
            continue
        rows.append(
            {
                **item,
                GT_KEY: gt_by_id[sft_id],
                "qwen": qwen_by_id[sft_id],
                "models": {GT_KEY: args.gt_model, "qwen": args.qwen_model},
                "answer_max_tokens": {GT_KEY: args.answer_max_tokens, "qwen": args.answer_max_tokens},
                "answer_mode": "json",
            }
        )
    return rows


def write_progress(output_dir: Path, **payload: Any) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = now_iso()
    with (output_dir / "progress.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    lines = [f"{k}: {v}" for k, v in payload.items() if not isinstance(v, (dict, list))]
    (output_dir / "progress.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_answers(args: argparse.Namespace, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    answers_path = args.output / "answers_001.jsonl"
    gt_partial_path = args.output / f"answers_{GT_KEY}_partial.jsonl"
    qwen_partial_path = args.output / "answers_qwen_partial.jsonl"
    existing = load_by_id(answers_path)
    gt_by_id = load_model_answers(gt_partial_path, GT_KEY)
    qwen_by_id = load_model_answers(qwen_partial_path, "qwen")
    for sft_id, row in existing.items():
        gt = get_gt_record(row)
        qwen = row.get("qwen", {})
        if isinstance(gt, dict):
            gt_by_id.setdefault(sft_id, gt)
        if isinstance(qwen, dict):
            qwen_by_id.setdefault(sft_id, qwen)
    pending_gt = [
        q for q in questions if not answer_is_complete(gt_by_id.get(q["sft_id"]), args.retry_errors)
    ]
    pending_qwen = [
        q for q in questions if not answer_is_complete(qwen_by_id.get(q["sft_id"]), args.retry_errors)
    ]
    qwen_helper_enabled = bool(
        args.qwen_helper_enabled
        and args.qwen_helper_base_url
        and args.qwen_helper_api_key
        and args.qwen_helper_model
        and args.qwen_helper_concurrency > 0
    )
    pending_qwen_primary = list(pending_qwen)
    pending_qwen_helper: list[dict[str, Any]] = []
    if qwen_helper_enabled and pending_qwen:
        pending_qwen_primary = []
        primary_weight = max(1, int(args.qwen_answer_concurrency))
        helper_weight = max(1, int(args.qwen_helper_concurrency))
        total_weight = primary_weight + helper_weight
        for idx, item in enumerate(pending_qwen):
            if idx % total_weight < primary_weight:
                pending_qwen_primary.append(item)
            else:
                pending_qwen_helper.append(item)
        if not pending_qwen_helper:
            qwen_helper_enabled = False

    started = time.time()
    print(f"Answer records already paired: {len(existing)}", flush=True)
    print(f"GPT5-5 answers already present: {len(gt_by_id)} pending: {len(pending_gt)}", flush=True)
    print(f"Qwen answers already present: {len(qwen_by_id)} pending: {len(pending_qwen)}", flush=True)
    print(
        f"Independent answer concurrency: {args.gt_answer_concurrency} GPT5-5 requests + "
        f"{args.qwen_answer_concurrency} Qwen requests",
        flush=True,
    )
    if qwen_helper_enabled:
        print(
            f"Qwen helper after GPT5-5 done: {args.qwen_helper_concurrency} requests via "
            f"{args.qwen_helper_base_url} / {args.qwen_helper_model}; "
            f"reserved {len(pending_qwen_helper)} of {len(pending_qwen)} pending Qwen answers",
            flush=True,
        )
    print(f"GPT5-5 answer max tokens: {args.answer_max_tokens}", flush=True)
    print(f"Qwen answer max tokens: {args.answer_max_tokens}", flush=True)

    futures = {}
    completed_since_flush = 0
    processed_futures = 0
    qwen_helper_done = 0
    stalled = False
    gt_remaining = len(pending_gt)
    total_futures = len(pending_gt) + len(pending_qwen_primary) + len(pending_qwen_helper)
    helper_submitted = False

    gt_executor = ThreadPoolExecutor(max_workers=max(1, args.gt_answer_concurrency))
    qwen_executor = ThreadPoolExecutor(max_workers=max(1, args.qwen_answer_concurrency))
    qwen_helper_executor = (
        ThreadPoolExecutor(max_workers=max(1, args.qwen_helper_concurrency)) if qwen_helper_enabled else None
    )

    def submit_qwen_helper() -> None:
        nonlocal helper_submitted
        if helper_submitted or not qwen_helper_enabled or qwen_helper_executor is None:
            return
        helper_submitted = True
        for item in pending_qwen_helper:
            future = qwen_helper_executor.submit(
                generate_one,
                item.get("question", ""),
                base_url=args.qwen_helper_base_url,
                api_key=args.qwen_helper_api_key,
                model=args.qwen_helper_model,
                max_tokens=args.answer_max_tokens,
                timeout=args.timeout,
            )
            futures[future] = ("qwen", item["sft_id"], "qwen_helper")
        if pending_qwen_helper:
            print(f"Qwen helper started: {len(pending_qwen_helper)} reserved answers", flush=True)

    def mark_pending_answer_errors(reason: str) -> None:
        nonlocal stalled
        stalled = True
        for future, (model_key, sft_id, route) in list(futures.items()):
            future.cancel()
            failed = {"thinking": "", "answer": "", "raw": "", "error": f"{reason}; route={route}"}
            if model_key == GT_KEY:
                gt_by_id.setdefault(sft_id, failed)
            else:
                qwen_by_id.setdefault(sft_id, failed)
        futures.clear()
        print(reason, flush=True)

    try:
        for item in pending_gt:
            future = gt_executor.submit(
                generate_one,
                item.get("question", ""),
                base_url=args.gt_base_url,
                api_key=args.gt_api_key,
                model=args.gt_model,
                max_tokens=args.answer_max_tokens,
                timeout=args.timeout,
            )
            futures[future] = (GT_KEY, item["sft_id"], "gt")
        for item in pending_qwen_primary:
            future = qwen_executor.submit(
                generate_one,
                item.get("question", ""),
                base_url=args.qwen_base_url,
                api_key=args.qwen_api_key,
                model=args.qwen_model,
                max_tokens=args.answer_max_tokens,
                timeout=args.timeout,
            )
            futures[future] = ("qwen", item["sft_id"], "qwen_primary")

        if gt_remaining == 0:
            submit_qwen_helper()

        answer_loop_started = time.time()
        while futures:
            if args.answer_wall_timeout > 0 and time.time() - answer_loop_started >= args.answer_wall_timeout:
                mark_pending_answer_errors(
                    f"answer generation exceeded wall timeout {args.answer_wall_timeout}s; "
                    "marked remaining futures as answer_error so judge can skip them"
                )
                break
            done, _ = wait(futures, timeout=args.stalled_timeout, return_when=FIRST_COMPLETED)
            if not done:
                mark_pending_answer_errors(
                    f"answer generation stalled for {args.stalled_timeout}s; "
                    "marked as answer_error so judge can skip this record"
                )
                break
            for future in done:
                model_key, sft_id, route = futures.pop(future)
                if model_key == GT_KEY:
                    gt_by_id[sft_id] = future.result()
                    gt_remaining -= 1
                    if gt_remaining == 0:
                        submit_qwen_helper()
                else:
                    qwen_by_id[sft_id] = future.result()
                    if route == "qwen_helper":
                        qwen_helper_done += 1
                completed_since_flush += 1
                processed_futures += 1

            if completed_since_flush >= args.answer_batch_size or processed_futures == total_futures:
                ordered = merge_answer_records(questions, gt_by_id, qwen_by_id, args)
                write_model_answers(gt_partial_path, GT_KEY, gt_by_id, questions)
                write_model_answers(qwen_partial_path, "qwen", qwen_by_id, questions)
                write_jsonl(answers_path, ordered)
                errors = count_answer_errors(ordered)
                write_progress(
                    args.output,
                    stage="answers",
                    status="running",
                    total_questions=len(questions),
                    answers_done=len(ordered),
                    answers_pending=len(questions) - len(ordered),
                    gpt5_5_done=len(gt_by_id),
                    gpt5_5_pending=len(questions) - len(gt_by_id),
                    qwen_done=len(qwen_by_id),
                    qwen_pending=len(questions) - len(qwen_by_id),
                    batch_size=args.answer_batch_size,
                    gt_answer_concurrency=args.gt_answer_concurrency,
                    qwen_answer_concurrency=args.qwen_answer_concurrency,
                    qwen_helper_enabled=qwen_helper_enabled,
                    qwen_helper_concurrency=args.qwen_helper_concurrency if qwen_helper_enabled else 0,
                    qwen_helper_done=qwen_helper_done,
                    qwen_helper_model=args.qwen_helper_model if qwen_helper_enabled else "",
                    elapsed_seconds=round(time.time() - started, 1),
                    extra=errors,
                )
                print(
                    f"Completed answers paired={len(ordered)}/{len(questions)} "
                    f"gpt5_5={len(gt_by_id)}/{len(questions)} qwen={len(qwen_by_id)}/{len(questions)} "
                    f"errors={errors}",
                    flush=True,
                )
                completed_since_flush = 0
    finally:
        gt_executor.shutdown(wait=not stalled, cancel_futures=stalled)
        qwen_executor.shutdown(wait=not stalled, cancel_futures=stalled)
        if qwen_helper_executor is not None:
            qwen_helper_executor.shutdown(wait=not stalled, cancel_futures=stalled)

    ordered = merge_answer_records(questions, gt_by_id, qwen_by_id, args)
    write_model_answers(gt_partial_path, GT_KEY, gt_by_id, questions)
    write_model_answers(qwen_partial_path, "qwen", qwen_by_id, questions)
    write_jsonl(answers_path, ordered)
    write_progress(
        args.output,
        stage="answers",
        status="done",
        total_questions=len(questions),
        answers_done=len(ordered),
        gpt5_5_done=len(gt_by_id),
        qwen_done=len(qwen_by_id),
        qwen_helper_enabled=qwen_helper_enabled,
        qwen_helper_concurrency=args.qwen_helper_concurrency if qwen_helper_enabled else 0,
        qwen_helper_done=qwen_helper_done,
        qwen_helper_model=args.qwen_helper_model if qwen_helper_enabled else "",
        elapsed_seconds=round(time.time() - started, 1),
    )
    return ordered


def classify_question_type(record: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    gt = get_gt_record(record)
    qwen = record.get("qwen", {})
    metadata_form = str(record.get("question_form", "") or "").encode("unicode_escape").decode("ascii")
    question = str(record.get("question", "") or "").encode("unicode_escape").decode("ascii")
    gt_answer = str(gt.get("answer", "") or "").encode("unicode_escape").decode("ascii")
    qwen_answer = str(qwen.get("answer", "") or "").encode("unicode_escape").decode("ascii")
    content = (
        f"Known metadata question_form encoded as literal Python unicode_escape ASCII: {metadata_form}\n\n"
        "Question encoded as literal Python unicode_escape ASCII:\n"
        f"{question}\n\n"
        "GPT5-5 standard answer encoded as literal Python unicode_escape ASCII:\n"
        f"{gt_answer}\n\n"
        "Qwen model answer encoded as literal Python unicode_escape ASCII:\n"
        f"{qwen_answer}\n"
    )
    text, _ = openai_chat(
        args.judge_base_url,
        args.judge_api_key,
        args.judge_model,
        [{"role": "user", "content": content}],
        system=QUESTION_TYPE_SYSTEM_PROMPT,
        max_tokens=min(args.judge_max_tokens, 1024),
        timeout=args.timeout,
        json_mode=True,
        retries=3,
    )
    parsed = extract_json_value(text)
    if not isinstance(parsed, dict):
        raise ValueError("question type response is not object")
    return objective_eval.normalize_question_type(parsed, raw=text)


def compute_quality_score(judgement: dict[str, Any]) -> float:
    score_diff = int(judgement.get("score_diff", 0))
    diff_component = min(score_diff, QUALITY_MAX_DIFF) * QUALITY_WEIGHT_DIFF
    pairwise = judgement.get("pairwise_analysis", {})
    non_tie_count = 0
    if isinstance(pairwise, dict):
        non_tie_count = sum(
            1
            for dim_data in pairwise.values()
            if isinstance(dim_data, dict) and dim_data.get("winner") != "tie"
        )
    non_tie_component = (non_tie_count / QUALITY_DIMENSION_COUNT) * QUALITY_WEIGHT_NON_TIE
    return round(max(0.0, min(100.0, diff_component + non_tie_component)), 2)


def normalize_judgement(parsed: dict[str, Any]) -> dict[str, Any]:
    gemini_score = int(parsed.get("gemini_score", 0))
    qwen_score = int(parsed.get("qwen_score", 0))
    score_diff = abs(gemini_score - qwen_score)
    if gemini_score > qwen_score:
        winner = "gemini"
    elif qwen_score > gemini_score:
        winner = "qwen"
    else:
        winner = "tie"
    judgement = {
        "gemini_score": gemini_score,
        "qwen_score": qwen_score,
        "score_diff": score_diff,
        "difficulty": "hard" if qwen_score < HARD_QWEN_SCORE_THRESHOLD else "easy",
        "large_difference": qwen_score < HARD_QWEN_SCORE_THRESHOLD,
        "winner": winner,
        "pairwise_analysis": parsed.get("pairwise_analysis", {}),
        "dimension_analysis": parsed.get("dimension_analysis", {}),
        "reason": str(parsed.get("reason", "")).strip(),
        "raw": json.dumps(parsed, ensure_ascii=False),
        "error": "",
        "judge_method": "deepseek_pairwise_quality_gap",
    }
    judgement["quality_score"] = compute_quality_score(judgement)
    return judgement


def failed_judgement(record: dict[str, Any], error_msg: str) -> dict[str, Any]:
    return {
        **record,
        "quality_gap_judgement": {
            "gemini_score": 0,
            "qwen_score": 0,
            "score_diff": 0,
            "difficulty": "unknown",
            "large_difference": False,
            "winner": "tie",
            "pairwise_analysis": {},
            "dimension_analysis": {},
            "reason": "",
            "raw": "",
            "error": error_msg,
            "quality_score": 0.0,
        },
    }


def add_answer_warnings(record: dict[str, Any], judgement: dict[str, Any]) -> dict[str, Any]:
    warnings = []
    if get_gt_record(record).get("error"):
        warnings.append(f"gpt5_5_answer_warning={get_gt_record(record).get('error')}")
    if record.get("qwen", {}).get("error"):
        warnings.append(f"qwen_answer_warning={record.get('qwen', {}).get('error')}")
    if warnings:
        judgement["answer_warnings"] = warnings
    return judgement


def judge_record(record: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    err = hard_answer_error(record)
    if err:
        result = failed_judgement(record, err)
        result["question_type_judgement"] = objective_eval.failed_question_type("skipped_due_to_answer_generation_error")
        return result
    try:
        type_judgement = classify_question_type(record, args)
    except Exception as exc:
        result = failed_judgement(record, f"question_type_classification_failed: {exc}")
        result["question_type_judgement"] = objective_eval.failed_question_type(str(exc))
        result["quality_gap_judgement"]["judge_method"] = "question_type_classification"
        return result
    if type_judgement.get("is_objective"):
        result = objective_eval.build_strict_objective_judgement(record, type_judgement, args.threshold)
        result["quality_gap_judgement"] = add_answer_warnings(record, result["quality_gap_judgement"])
        return result
    gt = get_gt_record(record)
    qwen = record.get("qwen", {})
    content = (
        f"threshold: {args.threshold}\n\nQuestion:\n{record.get('question', '')}\n\n"
        f"GPT5-5 thinking:\n{gt.get('thinking', '')}\n\nGPT5-5 answer:\n{gt.get('answer', '')}\n\n"
        f"Qwen thinking:\n{qwen.get('thinking', '')}\n\nQwen answer:\n{qwen.get('answer', '')}\n"
    )
    try:
        text, _ = openai_chat(
            args.judge_base_url,
            args.judge_api_key,
            args.judge_model,
            [{"role": "user", "content": content}],
            system=PAIRWISE_JUDGE_SYSTEM_PROMPT,
            max_tokens=args.judge_max_tokens,
            timeout=args.timeout,
            json_mode=True,
            retries=3,
        )
        parsed = extract_json_value(text)
        if not isinstance(parsed, dict):
            raise ValueError("pairwise response is not object")
        judgement = add_answer_warnings(record, normalize_judgement(parsed))
        judgement["raw"] = text
        return {**record, "question_type_judgement": type_judgement, "quality_gap_judgement": judgement}
    except Exception as exc:
        result = failed_judgement(record, str(exc))
        result["question_type_judgement"] = type_judgement
        return result


def judgement_is_complete(record: dict[str, Any], retry_errors: bool) -> bool:
    type_judgement = record.get("question_type_judgement", {})
    judgement = record.get("quality_gap_judgement", {})
    if not type_judgement or not judgement:
        return False
    return not (retry_errors and (type_judgement.get("error") or judgement.get("error")))


def build_summary(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    judgements = [r.get("quality_gap_judgement", {}) for r in rows]
    valid = [j for j in judgements if not j.get("error")]
    diffs = [int(j.get("score_diff", 0)) for j in valid]
    g_scores = [int(j.get("gemini_score", 0)) for j in valid]
    q_scores = [int(j.get("qwen_score", 0)) for j in valid]
    q_quality = [float(j.get("quality_score", 0)) for j in valid]
    hard = sum(1 for j in valid if j.get("difficulty") == "hard")
    easy = sum(1 for j in valid if j.get("difficulty") == "easy")
    objective = sum(1 for r in rows if r.get("quality_gap_judgement", {}).get("judge_method") == "strict_objective_match")
    semantic = sum(1 for r in rows if r.get("quality_gap_judgement", {}).get("judge_method") == "deepseek_pairwise_quality_gap")
    return {
        "total": len(rows),
        "valid": len(valid),
        "errors": len(rows) - len(valid),
        "hard": hard,
        "easy": easy,
        "unknown": len(rows) - hard - easy,
        "hard_ratio": round(hard / len(valid), 4) if valid else 0,
        "threshold": args.threshold,
        "hard_qwen_score_threshold": HARD_QWEN_SCORE_THRESHOLD,
        "large_difference": sum(1 for j in valid if j.get("large_difference")),
        "avg_score_diff": round(sum(diffs) / len(diffs), 2) if diffs else 0,
        "avg_gemini_score": round(sum(g_scores) / len(g_scores), 2) if g_scores else 0,
        "avg_qwen_score": round(sum(q_scores) / len(q_scores), 2) if q_scores else 0,
        "quality": {
            "avg": round(sum(q_quality) / len(q_quality), 2) if q_quality else 0,
            "max": round(max(q_quality), 2) if q_quality else 0,
            "min": round(min(q_quality), 2) if q_quality else 0,
            "median": round(sorted(q_quality)[len(q_quality) // 2], 2) if q_quality else 0,
        },
        "answer_max_tokens": {GT_KEY: args.answer_max_tokens, "qwen": args.answer_max_tokens},
        "models": {GT_KEY: args.gt_model, "qwen": args.qwen_model, "judge": args.judge_model},
        "judge_methods": {
            "strict_objective_match": objective,
            "deepseek_pairwise_quality_gap": semantic,
            "other": len(rows) - objective - semantic,
        },
    }


def hard_question_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        r
        for r in rows
        if r.get("quality_gap_judgement", {}).get("difficulty") == "hard"
        and not r.get("quality_gap_judgement", {}).get("error")
    ]


def write_hard_question_exports(rows: list[dict[str, Any]], output_dir: Path) -> None:
    hards = hard_question_rows(rows)
    write_jsonl(output_dir / "hard_questions.jsonl", hards)
    with (output_dir / "hard_questions.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Hard Questions\n\nTotal: {len(hards)}\n\n")
        for idx, row in enumerate(hards, 1):
            j = row.get("quality_gap_judgement", {})
            t = row.get("question_type_judgement", {})
            f.write(f"## {idx}. {row.get('sft_id', '')}\n\n")
            f.write(f"- judge_method: {j.get('judge_method', '')}\n")
            f.write(f"- objective_kind: {t.get('objective_kind', '')}\n")
            f.write(f"- standard_answer: {j.get('standard_answer', '')}\n")
            f.write(f"- model_answer_canonical: {j.get('model_answer_canonical', '')}\n")
            f.write(f"- gemini_score: {j.get('gemini_score', '')}\n")
            f.write(f"- qwen_score: {j.get('qwen_score', '')}\n")
            f.write(f"- score_diff: {j.get('score_diff', '')}\n")
            f.write(f"- reason: {str(j.get('reason', '')).replace(chr(10), ' ').strip()}\n\n")
            f.write("### Question\n\n")
            f.write(str(row.get("question", "")).strip() + "\n\n")
    method_counts: dict[str, int] = {}
    for row in hards:
        method = str(row.get("quality_gap_judgement", {}).get("judge_method", "unknown"))
        method_counts[method] = method_counts.get(method, 0) + 1
    with (output_dir / "hard_questions_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "total": len(rows),
                "hard": len(hards),
                "hard_by_method": method_counts,
                "files": {
                    "jsonl": str((output_dir / "hard_questions.jsonl").resolve()),
                    "markdown": str((output_dir / "hard_questions.md").resolve()),
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def judge_answers(args: argparse.Namespace, answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output_path = args.output / "quality_gap_001.jsonl"
    summary_path = args.output / "quality_gap_summary.json"
    existing = load_by_id(output_path)
    results_by_id = dict(existing)
    pending = [r for r in answers if not judgement_is_complete(existing.get(r["sft_id"], {}), args.retry_errors)]
    pending_batches = chunks(pending, args.judge_batch_size)
    started = time.time()
    print(f"Judgement records already present: {len(existing)}", flush=True)
    print(f"Judgement records pending: {len(pending)}", flush=True)
    print(f"Judge concurrency batch size: {args.judge_batch_size} pairs; one pair per API request", flush=True)
    for batch_no, batch in enumerate(pending_batches, 1):
        print(f"[judge batch {batch_no}/{len(pending_batches)}] pairs={len(batch)}", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, len(batch))) as executor:
            futures = {executor.submit(judge_record, record, args): record["sft_id"] for record in batch}
            for future in as_completed(futures):
                result = future.result()
                results_by_id[result["sft_id"]] = result
                j = result["quality_gap_judgement"]
                print(f"[judge] {result['sft_id']} diff={j['score_diff']} difficulty={j['difficulty']} error={bool(j['error'])}", flush=True)
        ordered = [results_by_id[r["sft_id"]] for r in answers if r["sft_id"] in results_by_id]
        write_jsonl(output_path, ordered)
        write_hard_question_exports(ordered, args.output)
        summary = build_summary(ordered, args)
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        write_progress(
            args.output,
            stage="judge",
            status="running",
            total_questions=len(answers),
            answers_done=len(answers),
            judgements_done=len(ordered),
            judgements_pending=len(answers) - len(ordered),
            batch_no=batch_no,
            batch_count=len(pending_batches),
            batch_size=args.judge_batch_size,
            elapsed_seconds=round(time.time() - started, 1),
            extra={"summary": summary},
        )
        print(f"Completed judgements: {len(ordered)}/{len(answers)} hard={summary['hard']} easy={summary['easy']} errors={summary['errors']}", flush=True)
    ordered = [results_by_id[r["sft_id"]] for r in answers if r["sft_id"] in results_by_id]
    write_jsonl(output_path, ordered)
    write_hard_question_exports(ordered, args.output)
    summary = build_summary(ordered, args)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    write_progress(args.output, stage="judge", status="done", total_questions=len(answers), judgements_done=len(ordered), extra={"summary": summary})
    return ordered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=Path(__file__).with_name(".env"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--answer-max-tokens", type=int, default=32768)
    parser.add_argument("--judge-max-tokens", type=int, default=32768)
    parser.add_argument("--answer-batch-size", type=int, default=20)
    parser.add_argument("--gt-answer-concurrency", type=int, default=0)
    parser.add_argument("--qwen-answer-concurrency", type=int, default=0)
    parser.add_argument("--judge-batch-size", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--stalled-timeout", type=float, default=600)
    parser.add_argument("--answer-wall-timeout", type=float, default=0)
    parser.add_argument("--threshold", type=int, default=15)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--skip-answers", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--gt-model", default=DEFAULT_GT_MODEL)
    parser.add_argument("--qwen-model", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--qwen-helper-enabled", action="store_true")
    parser.add_argument("--qwen-helper-base-url-env", default="DEEPSEEK_BASE_URL")
    parser.add_argument("--qwen-helper-api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--qwen-helper-model", default=None)
    parser.add_argument("--qwen-helper-concurrency", type=int, default=0)
    args = parser.parse_args()
    load_dotenv(args.env)
    args.gt_base_url = os.environ["DEEPSEEK_BASE_URL"]
    args.gt_api_key = os.environ["DEEPSEEK_API_KEY"]
    args.qwen_base_url = os.environ["QWEN_BASE_URL"]
    args.qwen_api_key = os.environ.get("QWEN_API_KEY", "dummy")
    args.qwen_model = args.qwen_model or os.environ.get("QWEN_MODEL", DEFAULT_QWEN_MODEL)
    args.judge_base_url = os.environ["DEEPSEEK_BASE_URL"]
    args.judge_api_key = os.environ["DEEPSEEK_API_KEY"]
    args.judge_model = args.judge_model or os.environ.get("DEEPSEEK_MODEL", DEFAULT_JUDGE_MODEL)
    args.gt_answer_concurrency = args.gt_answer_concurrency or args.answer_batch_size
    args.qwen_answer_concurrency = args.qwen_answer_concurrency or args.answer_batch_size
    args.qwen_helper_base_url = os.environ.get(args.qwen_helper_base_url_env, "")
    args.qwen_helper_api_key = os.environ.get(args.qwen_helper_api_key_env, "")
    args.qwen_helper_model = args.qwen_helper_model or args.qwen_model
    args.qwen_helper_concurrency = args.qwen_helper_concurrency or args.gt_answer_concurrency
    return args


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    questions = read_jsonl(args.input)
    if args.limit > 0:
        questions = questions[: args.limit]
    print(f"Input: {args.input}", flush=True)
    print(f"Output: {args.output}", flush=True)
    print(f"Questions: {len(questions)}", flush=True)
    print(f"GPT5-5 API/model: {args.gt_base_url} / {args.gt_model}", flush=True)
    print(f"Qwen API/model: {args.qwen_base_url} / {args.qwen_model}", flush=True)
    if args.qwen_helper_enabled:
        print(
            f"Qwen helper API/model: {args.qwen_helper_base_url} / {args.qwen_helper_model} "
            f"(key env: {args.qwen_helper_api_key_env})",
            flush=True,
        )
    print(f"Judge API/model: {args.judge_base_url} / {args.judge_model}", flush=True)
    print(f"Timeout: {args.timeout}", flush=True)
    if args.skip_answers:
        answers = read_jsonl(args.output / "answers_001.jsonl")
    else:
        answers = generate_answers(args, questions)
    if not args.skip_judge:
        judge_answers(args, answers)


if __name__ == "__main__":
    main()
