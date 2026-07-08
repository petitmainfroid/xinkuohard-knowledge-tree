#!/usr/bin/env python
"""Evaluate blueprint-generated candidates with the original project evaluator.

This file is intentionally a thin adapter. It reads candidate questions produced
by hard_question_pipeline.py, then calls the evaluator functions from
../scripts/expand_questions_zh.py so the answer/judge workflow stays identical
to the original project.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any


DEFAULT_INPUT = "outputs/hard_question_candidates.jsonl"
DEFAULT_OUTPUT = "outputs/hard_question_candidates_evaluated.jsonl"
DEFAULT_ORIGINAL_EVALUATOR = "../scripts/expand_questions_zh.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the original kuoyang evaluator on blueprint candidates."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Candidate JSONL path.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Evaluated JSONL path.")
    parser.add_argument(
        "--original-evaluator",
        default=DEFAULT_ORIGINAL_EVALUATOR,
        help="Path to the original expand_questions_zh.py script.",
    )
    parser.add_argument(
        "--env",
        default=None,
        help="Env path. Defaults to .env, then ../.env if present.",
    )
    parser.add_argument("--gt-model", default=None, help="Override original DEFAULT_GT_MODEL.")
    parser.add_argument("--qwen-model", default=None, help="Override original DEFAULT_QWEN_MODEL.")
    parser.add_argument("--judge-model", default=None, help="Override original DEFAULT_JUDGE_MODEL.")
    parser.add_argument("--answer-max-tokens", type=int, default=32768)
    parser.add_argument("--judge-max-tokens", type=int, default=32768)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most this many new rows.")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many input rows before evaluating.")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true", help="Delete output before evaluating.")
    parser.add_argument("--skip-model-check", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument(
        "--compatible-only",
        action="store_true",
        help="Write only the original evaluator fields: parent_sft_id, question, gpt5_5, qwen, eval, error.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load candidates and print what would be evaluated without model calls.",
    )
    return parser.parse_args()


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


def load_original_evaluator(path: Path) -> ModuleType:
    if not path.exists():
        raise FileNotFoundError(f"Original evaluator not found: {path}")
    spec = importlib.util.spec_from_file_location("kuoyang_original_evaluator", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load original evaluator from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            question = obj.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{path}:{line_no} missing non-empty question")
            rows.append(obj)
    return rows


def stable_candidate_key(row: dict[str, Any], index: int) -> str:
    key = row.get("candidate_key") or row.get("generated_id") or row.get("sft_id")
    if isinstance(key, str) and key.strip():
        return key.strip()
    digest = hashlib.sha1(str(row["question"]).encode("utf-8")).hexdigest()[:16]
    return f"row{index}::{digest}"


def parent_rows_for_original(row: dict[str, Any]) -> list[dict[str, str]]:
    parent = row.get("parent_sft_id")
    if isinstance(parent, list):
        ids = [str(item) for item in parent if str(item).strip()]
    elif isinstance(parent, str) and parent.strip():
        ids = [parent.strip()]
    else:
        ids = []
    if not ids:
        ids = [stable_candidate_key(row, 0)]
    return [{"sft_id": item, "question": ""} for item in ids]


def read_done_keys(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            key = obj.get("candidate_key")
            if isinstance(key, str) and key:
                done.add(key)
    return done


def build_original_args(args: argparse.Namespace, original: ModuleType) -> SimpleNamespace:
    return SimpleNamespace(
        gt_model=args.gt_model or original.DEFAULT_GT_MODEL,
        qwen_model=args.qwen_model or original.DEFAULT_QWEN_MODEL,
        judge_model=args.judge_model or original.DEFAULT_JUDGE_MODEL,
        answer_max_tokens=args.answer_max_tokens,
        judge_max_tokens=args.judge_max_tokens,
        timeout=args.timeout,
        skip_judge=args.skip_judge,
    )


def evaluate_one(
    original: ModuleType,
    endpoints: list[Any],
    original_args: SimpleNamespace,
    row: dict[str, Any],
    index: int,
    compatible_only: bool,
) -> dict[str, Any]:
    record = original.process_question_record(
        question=str(row["question"]).strip(),
        prompt_rows=parent_rows_for_original(row),
        endpoints=endpoints,
        args=original_args,
    )
    if compatible_only:
        return record

    enriched = {
        "candidate_key": stable_candidate_key(row, index),
        "generated_id": row.get("generated_id"),
        "primary_disagreement_type": row.get("primary_disagreement_type"),
        "source_parent_sft_id": row.get("parent_sft_id"),
        "source_error_reasons": row.get("source_error_reasons"),
        "source_model": row.get("model"),
        "source_created_at": row.get("created_at"),
        "source_request_idx": row.get("request_idx"),
        "blueprint_index": row.get("blueprint_index"),
        "blueprint": row.get("blueprint"),
        **record,
    }
    return enriched


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    original = load_original_evaluator(Path(args.original_evaluator))

    candidates = load_jsonl(input_path)
    indexed = list(enumerate(candidates))[args.offset :]
    if args.limit is not None:
        indexed = indexed[: args.limit]
    if not indexed:
        print("No candidate rows to evaluate.")
        return 0

    if args.dry_run:
        preview = [
            {
                "candidate_key": stable_candidate_key(row, index),
                "parent_sft_id": row.get("parent_sft_id"),
                "question_chars": len(str(row["question"])),
            }
            for index, row in indexed[:5]
        ]
        print(json.dumps({"rows_to_evaluate": len(indexed), "preview": preview}, ensure_ascii=False, indent=2))
        return 0

    env_path = resolve_env_path(args.env)
    endpoints = original.load_endpoints(env_path)
    original_args = build_original_args(args, original)

    if not args.skip_model_check:
        original.validate_model(endpoints, original_args.gt_model, args.timeout)
        original.validate_model(endpoints, original_args.qwen_model, args.timeout)
        if not args.skip_judge:
            original.validate_model(endpoints, original_args.judge_model, args.timeout)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and output_path.exists():
        output_path.unlink()
    done = read_done_keys(output_path)

    pending = [
        (index, row)
        for index, row in indexed
        if args.compatible_only or stable_candidate_key(row, index) not in done
    ]
    if not pending:
        print("All selected candidates are already evaluated.")
        return 0

    max_workers = max(1, min(args.concurrency, len(pending)))
    with output_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    evaluate_one,
                    original,
                    endpoints,
                    original_args,
                    row,
                    index,
                    args.compatible_only,
                )
                for index, row in pending
            ]
            completed = 0
            for future in as_completed(futures):
                record = future.result()
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                completed += 1
                print(f"evaluated {completed}/{len(pending)}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - CLI wrapper should surface concise failures.
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
