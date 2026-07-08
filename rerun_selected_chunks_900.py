#!/usr/bin/env python
"""Rerun selected existing difficulty chunks with smaller subchunks."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def count_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.open(encoding="utf-8") if line.strip())


def chunks(rows: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def build_cmd(runner, base_config: dict[str, Any], batch_cfg: dict[str, Any], input_path: Path, output_dir: Path) -> list[str]:
    d = batch_cfg["difficulty"]
    cmd = [
        sys.executable or "python",
        "run_6w_openai_flow.py",
        "--input",
        str(input_path),
        "--output",
        str(output_dir),
        "--env",
        str(runner.resolve(base_config.get("env_file", ".env"))),
        "--gt-model",
        str(d["gt_model"]),
        "--qwen-model",
        str(d["qwen_model"]),
        "--judge-model",
        str(d["judge_model"]),
        "--answer-max-tokens",
        str(d["answer_max_tokens"]),
        "--judge-max-tokens",
        str(d["judge_max_tokens"]),
        "--answer-batch-size",
        str(d["answer_batch_size"]),
        "--gt-answer-concurrency",
        str(d["gt_answer_concurrency"]),
        "--qwen-answer-concurrency",
        str(d["qwen_answer_concurrency"]),
        "--judge-batch-size",
        str(d["judge_batch_size"]),
        "--timeout",
        "900",
        "--stalled-timeout",
        "900",
        "--answer-wall-timeout",
        "900",
        "--threshold",
        str(d["threshold"]),
        "--retry-errors",
    ]
    helper = d.get("qwen_helper", {})
    if helper.get("enabled", False):
        cmd.extend(
            [
                "--qwen-helper-enabled",
                "--qwen-helper-base-url-env",
                str(helper.get("base_url_env", "DEEPSEEK_BASE_URL")),
                "--qwen-helper-api-key-env",
                str(helper.get("api_key_env", "DEEPSEEK_API_KEY")),
                "--qwen-helper-model",
                str(helper.get("model", d["qwen_model"])),
                "--qwen-helper-concurrency",
                str(helper.get("concurrency", d["gt_answer_concurrency"])),
            ]
        )
    return cmd


def merge_dirs(flow, target_dir: Path, source_dirs: list[Path], summary_args: argparse.Namespace) -> None:
    merged: dict[str, list[dict[str, Any]]] = {
        "answers_gpt5_5_partial.jsonl": [],
        "answers_qwen_partial.jsonl": [],
        "answers_001.jsonl": [],
        "quality_gap_001.jsonl": [],
    }
    for src in source_dirs:
        for name in merged:
            merged[name].extend(read_jsonl(src / name))
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in merged.items():
        write_jsonl(target_dir / name, rows)
    quality_rows = merged["quality_gap_001.jsonl"]
    flow.write_hard_question_exports(quality_rows, target_dir)
    summary = flow.build_summary(quality_rows, summary_args)
    with (target_dir / "quality_gap_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    flow.write_progress(
        target_dir,
        stage="judge",
        status="done",
        total_questions=len(merged["answers_001.jsonl"]),
        judgements_done=len(quality_rows),
        extra={"summary": summary},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "pipeline.yaml"))
    parser.add_argument("--batch-id", default="batch_0001")
    parser.add_argument("--chunk", action="append", required=True)
    parser.add_argument("--subchunk-size", type=int, default=20)
    parser.add_argument("--backup-tag", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    runner = load_module("xinkuohard_run_pipeline", ROOT / "run_pipeline.py")
    flow = load_module("xinkuohard_6w_flow", ROOT / "modules" / "03_difficulty_fencneg" / "run_6w_openai_flow.py")
    base_config = runner.load_yaml(Path(args.config))
    base_config["difficulty"]["timeout"] = 900
    base_config["difficulty"]["stalled_timeout"] = 900
    base_config["difficulty"]["answer_wall_timeout"] = 900
    base_config["difficulty"]["retry_errors"] = True
    batch_cfg = runner.batch_config(base_config, args.batch_id)
    module_dir = runner.resolve(base_config["difficulty"]["module_dir"])
    batch_output = runner.resolve(batch_cfg["difficulty"]["output"])
    chunk_input_root = batch_output / "_chunks" / "inputs"
    chunk_output_root = batch_output / "_chunks" / "outputs"
    retry_root = batch_output / "_chunks" / "retry_outputs"

    summary_args = argparse.Namespace(
        threshold=base_config["difficulty"]["threshold"],
        answer_max_tokens=base_config["difficulty"]["answer_max_tokens"],
        gt_model=base_config["difficulty"]["gt_model"],
        qwen_model=base_config["difficulty"]["qwen_model"],
        judge_model=base_config["difficulty"]["judge_model"],
    )

    for chunk_name in args.chunk:
        original_input = chunk_input_root / f"{chunk_name}.jsonl"
        original_output = chunk_output_root / chunk_name
        rows = read_jsonl(original_input)
        if not rows:
            raise FileNotFoundError(f"No rows for {original_input}")
        backup = original_output.with_name(f"{original_output.name}.backup_{args.backup_tag}")
        if original_output.exists() and not backup.exists():
            shutil.copytree(original_output, backup)
            print(f"[backup] {original_output} -> {backup}", flush=True)
        sub_rows = chunks(rows, args.subchunk_size)
        sub_input_root = retry_root / chunk_name / "inputs"
        sub_output_root = retry_root / chunk_name / "outputs"
        sub_dirs: list[Path] = []
        print(f"[chunk] {chunk_name} rows={len(rows)} subchunks={len(sub_rows)} size={args.subchunk_size}", flush=True)
        for idx, part in enumerate(sub_rows, 1):
            sub_input = sub_input_root / f"sub_{idx:04d}.jsonl"
            sub_output = sub_output_root / f"sub_{idx:04d}"
            write_jsonl(sub_input, part)
            sub_dirs.append(sub_output)
            if count_rows(sub_output / "quality_gap_001.jsonl") == len(part):
                print(f"[sub skip] {chunk_name} {idx}/{len(sub_rows)} complete", flush=True)
                continue
            print(f"[sub run] {chunk_name} {idx}/{len(sub_rows)} rows={len(part)}", flush=True)
            cmd = build_cmd(runner, base_config, batch_cfg, sub_input, sub_output)
            subprocess.run(cmd, cwd=str(module_dir), check=True)
            print(
                f"[sub done] {chunk_name} {idx}/{len(sub_rows)} "
                f"answers={count_rows(sub_output / 'answers_001.jsonl')} "
                f"judges={count_rows(sub_output / 'quality_gap_001.jsonl')} "
                f"hard={count_rows(sub_output / 'hard_questions.jsonl')}",
                flush=True,
            )
        merge_dirs(flow, original_output, sub_dirs, summary_args)
        print(
            f"[chunk merged] {chunk_name} "
            f"answers={count_rows(original_output / 'answers_001.jsonl')} "
            f"judges={count_rows(original_output / 'quality_gap_001.jsonl')} "
            f"hard={count_rows(original_output / 'hard_questions.jsonl')}",
            flush=True,
        )

    chunk_dirs = sorted(path for path in chunk_output_root.glob("chunk_*") if path.is_dir() and ".backup_" not in path.name)
    merge_dirs(flow, batch_output, chunk_dirs, summary_args)
    print(
        f"[batch merged] {args.batch_id} "
        f"answers={count_rows(batch_output / 'answers_001.jsonl')} "
        f"judges={count_rows(batch_output / 'quality_gap_001.jsonl')} "
        f"hard={count_rows(batch_output / 'hard_questions.jsonl')}",
        flush=True,
    )
    runner.merge_batch_outputs(base_config, dry_run=False)
    print("[final merged]", flush=True)


if __name__ == "__main__":
    main()
