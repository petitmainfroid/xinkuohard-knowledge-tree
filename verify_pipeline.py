#!/usr/bin/env python
"""Static verification for the kuohard batch pipeline.

This script does not call any model API. It verifies configuration, data shape,
module entrypoints, seed/factor alignment, and expected batch counts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent


def resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise AssertionError(f"{path}:{line_no} invalid JSON: {exc}") from exc


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_file(path: Path, label: str) -> None:
    require(path.exists(), f"missing {label}: {path}")
    require(path.is_file(), f"{label} is not a file: {path}")


def verify_dir(path: Path, label: str) -> None:
    require(path.exists(), f"missing {label}: {path}")
    require(path.is_dir(), f"{label} is not a directory: {path}")


def expand_question_types(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    question_types = cfg.get("question_types")
    if question_types:
        return [dict(item) for item in question_types]
    return [
        {
            "name": cfg.get("question_form", "open_qa"),
            "objective_kind": cfg.get("objective_kind", cfg.get("question_form", "open_qa")),
            "option_count_min": int(cfg.get("option_count_min", 0)),
            "option_count_max": int(cfg.get("option_count_max", 0)),
            "questions_per_request": int(cfg.get("questions_per_request", 1)),
            "requests_per_seed": int(cfg.get("blueprints_per_seed", 1)),
        }
    ]


def verify_question_types(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    question_types = expand_question_types(cfg)
    require(question_types, "expand.question_types must not be empty")
    seen: set[str] = set()
    for item in question_types:
        name = str(item.get("name") or item.get("question_form") or "")
        require(name, "each expand.question_types item needs name")
        require(name not in seen, f"duplicate expand.question_types name: {name}")
        seen.add(name)
        qpr = int(item.get("questions_per_request", cfg.get("questions_per_request", 1)))
        rps = int(item.get("requests_per_seed", cfg.get("blueprints_per_seed", 1)))
        require(qpr > 0, f"{name}.questions_per_request must be positive")
        require(rps > 0, f"{name}.requests_per_seed must be positive")
        if name in {"single_choice", "multi_select"}:
            opt_min = int(item.get("option_count_min", 0))
            opt_max = int(item.get("option_count_max", 0))
            require(opt_min > 0 and opt_max > 0, f"{name} option counts must be positive")
            require(opt_min <= opt_max, f"{name} option_count_min must be <= option_count_max")
            if name == "single_choice":
                require((opt_min, opt_max) == (6, 8), "single_choice must use 6 to 8 options")
            if name == "multi_select":
                require((opt_min, opt_max) == (4, 6), "multi_select must use 4 to 6 options")
    return question_types


def verify_jsonl_schema(path: Path, required: list[str], label: str) -> tuple[int, set[str]]:
    count = 0
    ids: set[str] = set()
    for _, row in iter_jsonl(path):
        count += 1
        for key in required:
            require(row.get(key) not in (None, ""), f"{label} row {count} missing {key}")
        if row.get("sft_id"):
            ids.add(str(row["sft_id"]))
    require(count > 0, f"{label} has no rows: {path}")
    return count, ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "pipeline.yaml")
    parser.add_argument("--dry-run-command", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)

    seed_path = resolve(config["paths"]["seed_input"])
    factor_path = resolve(config["paths"]["factor_input"])
    verify_file(seed_path, "seed_input")
    verify_file(factor_path, "factor_input")

    modules = {
        "expand": resolve(config["expand"]["module_dir"]) / "hard_question_pipeline.py",
        "answer_verify": ROOT / "verify_answer_keys.py",
        "quality": resolve(config["quality"]["module_dir"]) / "run_hecheng_two_stage.py",
        "difficulty": resolve(config["difficulty"]["module_dir"]) / "run_6w_openai_flow.py",
        "difficulty_objective_eval": resolve(config["difficulty"]["module_dir"]) / "objective_eval.py",
    }
    for label, path in modules.items():
        verify_file(path, label)

    verify_file(resolve(config["quality"]["module_dir"]) / "config.yaml", "quality config")
    verify_dir(resolve(config["quality"]["module_dir"]) / "prompts" / "stage0", "quality stage0 prompts")
    verify_dir(resolve(config["quality"]["module_dir"]) / "prompts" / "stage1", "quality stage1 prompts")

    seed_count, seed_ids = verify_jsonl_schema(seed_path, ["sft_id", "question"], "seed_input")
    factor_count, factor_ids = verify_jsonl_schema(factor_path, ["sft_id"], "factor_input")
    eligible = [sid for sid in seed_ids if sid in factor_ids]
    require(eligible, "no overlapping sft_id between seed_input and factor_input")

    batch_cfg = config.get("pipeline", {})
    batch_size = int(batch_cfg.get("batch_size", 100))
    require(batch_size > 0, "pipeline.batch_size must be positive")
    expected_batches = (len(eligible) + batch_size - 1) // batch_size
    batch_count = int(batch_cfg.get("batch_count", 0))
    planned_batches = min(expected_batches, batch_count) if batch_count > 0 else expected_batches
    question_types = verify_question_types(config["expand"])
    answer_verify = config.get("answer_verify", {})
    require("answer_verify" in config, "missing answer_verify config")
    require(answer_verify.get("model"), "answer_verify.model is required")
    require(int(answer_verify.get("concurrency", 0)) > 0, "answer_verify.concurrency must be positive")
    expand_models = config["expand"].get("models") or [config["expand"]["model"]]
    candidates_per_seed_per_model = sum(
        int(item.get("requests_per_seed", config["expand"].get("blueprints_per_seed", 1)))
        * int(item.get("questions_per_request", config["expand"].get("questions_per_request", 1)))
        for item in question_types
    )
    estimated_candidates_per_full_batch = batch_size * len(expand_models) * candidates_per_seed_per_model
    estimated_candidates_total = len(eligible) * len(expand_models) * candidates_per_seed_per_model

    summary = {
        "status": "ok",
        "seed_rows": seed_count,
        "factor_rows": factor_count,
        "eligible_seed_ids": len(eligible),
        "batch_size": batch_size,
        "planned_batches": planned_batches,
        "expand_question_types": question_types,
        "estimated_candidates_per_full_batch": estimated_candidates_per_full_batch,
        "estimated_candidates_total": estimated_candidates_total,
        "models": {
            "expand": config["expand"]["model"],
            "expand_models": expand_models,
            "quality_stage0": config["quality"]["stage0"]["model"],
            "quality_stage1": config["quality"]["stage1"]["model"],
            "answer_verify": config["answer_verify"]["model"],
            "difficulty_gt": config["difficulty"]["gt_model"],
            "difficulty_qwen": config["difficulty"]["qwen_model"],
            "difficulty_judge": config["difficulty"]["judge_model"],
        },
        "concurrency": {
            "expand_per_model": config["expand"].get("per_model_concurrency", 1),
            "answer_verify": config["answer_verify"]["concurrency"],
            "quality_stage0": config["quality"]["stage0"]["concurrency"],
            "quality_stage1": config["quality"]["stage1"]["concurrency"],
            "difficulty_gt": config["difficulty"]["gt_answer_concurrency"],
            "difficulty_qwen": config["difficulty"]["qwen_answer_concurrency"],
            "difficulty_judge": config["difficulty"]["judge_batch_size"],
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.dry_run_command:
        subprocess.run(
            [sys.executable, str(ROOT / "run_pipeline.py"), "--dry-run", "--batch-id", "batch_0001"],
            cwd=str(ROOT.parent),
            check=True,
        )


if __name__ == "__main__":
    main()
