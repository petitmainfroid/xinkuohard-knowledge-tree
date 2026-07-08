#!/usr/bin/env python
"""Chunked difficulty rerun with 900s timeouts.

This avoids treating a whole 2k-row batch as one wall-time window. Each chunk
gets its own answer_wall_timeout, then chunk outputs are merged back to the
batch-level 03_difficulty directory.
"""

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
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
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


def chunks(rows: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def count_rows(path: Path) -> int:
    return sum(1 for line in path.open(encoding="utf-8") if line.strip()) if path.exists() else 0


def build_difficulty_cmd(runner, config: dict[str, Any], cfg: dict[str, Any], input_path: Path, output_dir: Path) -> list[str]:
    d = cfg["difficulty"]
    cmd = [
        sys.executable or "python",
        "run_6w_openai_flow.py",
        "--input",
        str(input_path),
        "--output",
        str(output_dir),
        "--env",
        str(runner.resolve(config.get("env_file", ".env"))),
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
        str(d["timeout"]),
        "--stalled-timeout",
        str(d.get("stalled_timeout", 900)),
        "--answer-wall-timeout",
        str(d.get("answer_wall_timeout", 900)),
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


def merge_batch_outputs(flow, batch_output: Path, chunk_dirs: list[Path], args_ns: argparse.Namespace) -> None:
    merged_files = {
        "answers_gpt5_5_partial.jsonl": [],
        "answers_qwen_partial.jsonl": [],
        "answers_001.jsonl": [],
        "quality_gap_001.jsonl": [],
    }
    for chunk_dir in chunk_dirs:
        for name in merged_files:
            merged_files[name].extend(read_jsonl(chunk_dir / name))

    for name, rows in merged_files.items():
        write_jsonl(batch_output / name, rows)

    quality_rows = merged_files["quality_gap_001.jsonl"]
    flow.write_hard_question_exports(quality_rows, batch_output)
    summary = flow.build_summary(quality_rows, args_ns)
    with (batch_output / "quality_gap_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    flow.write_progress(
        batch_output,
        stage="judge",
        status="done",
        total_questions=len(merged_files["answers_001.jsonl"]),
        judgements_done=len(quality_rows),
        extra={"summary": summary},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "pipeline.yaml"))
    parser.add_argument("--batch-id", action="append", default=[])
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--backup-tag", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    runner = load_module("xinkuohard_run_pipeline", ROOT / "run_pipeline.py")
    flow = load_module("xinkuohard_6w_flow", ROOT / "modules" / "03_difficulty_fencneg" / "run_6w_openai_flow.py")
    config = runner.load_yaml(Path(args.config))
    config["difficulty"]["timeout"] = 900
    config["difficulty"]["stalled_timeout"] = 900
    config["difficulty"]["answer_wall_timeout"] = 900
    config["difficulty"]["retry_errors"] = True
    config["difficulty"]["skip_answers"] = False
    config["difficulty"]["skip_judge"] = False

    batch_ids = args.batch_id or ["batch_0001", "batch_0002", "batch_0003", "batch_0004"]
    module_dir = runner.resolve(config["difficulty"]["module_dir"])

    for bid in batch_ids:
        cfg = runner.batch_config(config, bid)
        input_path = runner.resolve(cfg["difficulty"]["input"])
        batch_output = runner.resolve(cfg["difficulty"]["output"])
        rows = read_jsonl(input_path)
        if not rows:
            print(f"[skip] {bid} has no difficulty input: {input_path}", flush=True)
            continue

        if (batch_output / "_chunks").exists():
            print(f"[resume] {bid} using existing chunk workspace: {batch_output}", flush=True)
        elif batch_output.exists():
            backup = batch_output.with_name(f"{batch_output.name}.backup_{args.backup_tag}")
            if backup.exists():
                raise FileExistsError(f"Backup already exists: {backup}")
            shutil.move(str(batch_output), str(backup))
            print(f"[backup] {batch_output} -> {backup}", flush=True)
        batch_output.mkdir(parents=True, exist_ok=True)

        chunk_root = batch_output / "_chunks"
        input_root = chunk_root / "inputs"
        output_root = chunk_root / "outputs"
        chunk_rows = chunks(rows, args.chunk_size)
        print(f"[batch] {bid} rows={len(rows)} chunks={len(chunk_rows)} chunk_size={args.chunk_size}", flush=True)
        chunk_dirs: list[Path] = []
        for idx, part in enumerate(chunk_rows, 1):
            chunk_input = input_root / f"chunk_{idx:04d}.jsonl"
            chunk_output = output_root / f"chunk_{idx:04d}"
            write_jsonl(chunk_input, part)
            chunk_dirs.append(chunk_output)
            if (chunk_output / "quality_gap_001.jsonl").exists() and count_rows(chunk_output / "quality_gap_001.jsonl") == len(part):
                print(f"[chunk skip] {bid} {idx}/{len(chunk_rows)} already complete", flush=True)
                continue
            print(f"[chunk run] {bid} {idx}/{len(chunk_rows)} rows={len(part)}", flush=True)
            cmd = build_difficulty_cmd(runner, config, cfg, chunk_input, chunk_output)
            subprocess.run(cmd, cwd=str(module_dir), check=True)
            print(f"[chunk done] {bid} {idx}/{len(chunk_rows)}", flush=True)

        summary_args = argparse.Namespace(
            threshold=config["difficulty"]["threshold"],
            answer_max_tokens=config["difficulty"]["answer_max_tokens"],
            gt_model=config["difficulty"]["gt_model"],
            qwen_model=config["difficulty"]["qwen_model"],
            judge_model=config["difficulty"]["judge_model"],
        )
        merge_batch_outputs(flow, batch_output, chunk_dirs, summary_args)
        print(
            f"[batch merged] {bid} answers={count_rows(batch_output / 'answers_001.jsonl')} "
            f"judgements={count_rows(batch_output / 'quality_gap_001.jsonl')} "
            f"hard={count_rows(batch_output / 'hard_questions.jsonl')}",
            flush=True,
        )

    print("[final merge]", flush=True)
    runner.merge_batch_outputs(config, dry_run=False)
    print("[all done]", flush=True)


if __name__ == "__main__":
    main()
