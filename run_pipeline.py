#!/usr/bin/env python
"""Run the kuohard expansion -> quality -> difficulty pipeline from pipeline.yaml."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def resolve(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return ROOT / path


def run(cmd: list[str], cwd: Path, *, dry_run: bool) -> None:
    shown = " ".join(f'"{part}"' if " " in part else part for part in cmd)
    print(f"\n[cwd] {cwd}")
    print(f"[run] {shown}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), check=True)


def py() -> str:
    return sys.executable or "python"


def add_flag(cmd: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        cmd.append(flag)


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
        }
    ]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def stage_expand(config: dict[str, Any], *, dry_run: bool, sft_ids: list[str] | None = None) -> None:
    cfg = config["expand"]
    if not cfg.get("enabled", True):
        print("[skip] expand")
        return

    module_dir = resolve(cfg["module_dir"])
    output = resolve(cfg["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    models = cfg.get("models") or [cfg["model"]]
    question_types = expand_question_types(cfg)

    if cfg.get("overwrite", False) and output.exists():
        if dry_run:
            print(f"[dry-run] would remove existing expand output: {output}")
        else:
            output.unlink()

    for question_type in question_types:
        question_form = str(question_type.get("name") or question_type.get("question_form") or "open_qa")
        objective_kind = str(question_type.get("objective_kind") or question_form)
        option_count_min = int(question_type.get("option_count_min", cfg.get("option_count_min", 0)))
        option_count_max = int(question_type.get("option_count_max", cfg.get("option_count_max", 0)))
        questions_per_request = int(question_type.get("questions_per_request", cfg.get("questions_per_request", 5)))
        requests_per_seed = int(question_type.get("requests_per_seed", cfg.get("blueprints_per_seed", 1)))

        cmd = [
            py(),
            "hard_question_pipeline.py",
            "--input",
            str(resolve(config["paths"]["seed_input"])),
            "--factors",
            str(resolve(config["paths"]["factor_input"])),
            "--output",
            str(output),
            "--env",
            str(resolve(config.get("env_file", ".env"))),
            "--count",
            str(len(sft_ids) if sft_ids else cfg["count"]),
            "--blueprints-per-seed",
            str(requests_per_seed),
            "--questions-per-request",
            str(questions_per_request),
            "--question-form",
            question_form,
            "--objective-kind",
            objective_kind,
            "--option-count-min",
            str(option_count_min),
            "--option-count-max",
            str(option_count_max),
            "--per-model-concurrency",
            str(cfg.get("per_model_concurrency", 1)),
            "--expansion-mode",
            str(cfg.get("expansion_mode", "role_examples")),
            "--temperature",
            str(cfg["temperature"]),
            "--top-p",
            str(cfg["top_p"]),
            "--max-tokens",
            str(cfg["max_tokens"]),
            "--timeout",
            str(cfg["timeout"]),
            "--retries",
            str(cfg["retries"]),
        ]
        for model in models:
            cmd.extend(["--model", str(model)])
        if cfg.get("role_examples"):
            cmd.extend(["--role-examples", str(resolve(cfg["role_examples"]))])
        for sft_id in sft_ids or []:
            cmd.extend(["--sft-id", sft_id])
        add_flag(cmd, "--skip-model-check", bool(cfg.get("skip_model_check", False)))
        add_flag(cmd, "--allow-request-errors", bool(cfg.get("allow_request_errors", False)))
        run(cmd, module_dir, dry_run=dry_run)


def make_quality_config(config: dict[str, Any]) -> Path:
    cfg = config["quality"]
    module_dir = resolve(cfg["module_dir"])
    base_config = load_yaml(module_dir / "config.yaml")

    base_config.setdefault("models", {})
    base_config["models"]["stage0"] = cfg["stage0"]["model"]
    base_config["models"]["stage1"] = cfg["stage1"]["model"]

    base_config.setdefault("concurrency", {})
    base_config["concurrency"]["stage0"] = int(cfg["stage0"]["concurrency"])
    base_config["concurrency"]["stage1"] = int(cfg["stage1"]["concurrency"])

    base_config.setdefault("request", {})
    base_config["request"].setdefault("max_tokens", {})
    base_config["request"].setdefault("timeout", {})
    base_config["request"]["max_tokens"]["stage0"] = int(cfg["stage0"]["max_tokens"])
    base_config["request"]["max_tokens"]["stage1"] = int(cfg["stage1"]["max_tokens"])
    base_config["request"]["timeout"]["stage0"] = int(cfg["stage0"]["timeout"])
    base_config["request"]["timeout"]["stage1"] = int(cfg["stage1"]["timeout"])
    base_config["request"]["retries"] = int(cfg["retries"])

    generated = resolve(config["paths"]["runs_dir"]) / "_generated" / "quality_config.yaml"
    write_yaml(generated, base_config)
    return generated


def stage_quality(config: dict[str, Any], *, dry_run: bool) -> None:
    cfg = config["quality"]
    if not cfg.get("enabled", True):
        print("[skip] quality")
        return

    module_dir = resolve(cfg["module_dir"])
    output_dir = resolve(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_config = make_quality_config(config)

    cmd = [
        py(),
        "run_hecheng_two_stage.py",
        "--input",
        str(resolve(cfg["input"])),
        "--output-dir",
        str(output_dir),
        "--config",
        str(generated_config),
    ]
    run(cmd, module_dir, dry_run=dry_run)


def stage_answer_verify(config: dict[str, Any], *, dry_run: bool) -> None:
    cfg = config.get("answer_verify", {})
    if not cfg.get("enabled", True):
        print("[skip] answer_verify")
        return

    output = resolve(cfg["output"])
    rejected = resolve(cfg["rejected_output"])
    errors = resolve(cfg["error_output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    rejected.parent.mkdir(parents=True, exist_ok=True)
    errors.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        py(),
        "verify_answer_keys.py",
        "--input",
        str(resolve(cfg["input"])),
        "--output",
        str(output),
        "--rejected-output",
        str(rejected),
        "--error-output",
        str(errors),
        "--env",
        str(resolve(config.get("env_file", ".env"))),
        "--model",
        str(cfg["model"]),
        "--concurrency",
        str(cfg.get("concurrency", 20)),
        "--max-tokens",
        str(cfg.get("max_tokens", 2048)),
        "--timeout",
        str(cfg.get("timeout", 240)),
        "--retries",
        str(cfg.get("retries", 2)),
        "--temperature",
        str(cfg.get("temperature", 0.0)),
        "--max-question-chars",
        str(cfg.get("max_question_chars", 12000)),
    ]
    if int(cfg.get("limit", 0)) > 0:
        cmd.extend(["--limit", str(cfg["limit"])])
    add_flag(cmd, "--verify-invalid-local", bool(cfg.get("verify_invalid_local", False)))
    add_flag(cmd, "--allow-errors", bool(cfg.get("allow_errors", False)))
    add_flag(cmd, "--skip-model-check", bool(cfg.get("skip_model_check", False)))
    run(cmd, ROOT, dry_run=dry_run)


def normalize_for_difficulty(config: dict[str, Any], *, dry_run: bool) -> None:
    cfg = config["normalize_for_difficulty"]
    if not cfg.get("enabled", True):
        print("[skip] normalize_for_difficulty")
        return

    input_path = resolve(cfg["input"])
    output_path = resolve(cfg["output"])
    print(f"\n[normalize] {input_path} -> {output_path}")
    if dry_run:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    id_priority = list(cfg.get("id_priority", ["sft_id", "row_id", "candidate_key"]))
    written = 0
    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            if not line.strip():
                continue
            row = json.loads(line)
            stable_id = next((str(row.get(key)) for key in id_priority if row.get(key)), f"kuohard_{idx}")
            row["sft_id"] = stable_id
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    print(f"[normalize] wrote {written} rows")


def stage_difficulty(config: dict[str, Any], *, dry_run: bool) -> None:
    cfg = config["difficulty"]
    if not cfg.get("enabled", True):
        print("[skip] difficulty")
        return

    module_dir = resolve(cfg["module_dir"])
    output = resolve(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)

    cmd = [
        py(),
        "run_6w_openai_flow.py",
        "--input",
        str(resolve(cfg["input"])),
        "--output",
        str(output),
        "--env",
        str(resolve(config.get("env_file", ".env"))),
        "--gt-model",
        str(cfg["gt_model"]),
        "--qwen-model",
        str(cfg["qwen_model"]),
        "--judge-model",
        str(cfg["judge_model"]),
        "--answer-max-tokens",
        str(cfg["answer_max_tokens"]),
        "--judge-max-tokens",
        str(cfg["judge_max_tokens"]),
        "--answer-batch-size",
        str(cfg["answer_batch_size"]),
        "--gt-answer-concurrency",
        str(cfg["gt_answer_concurrency"]),
        "--qwen-answer-concurrency",
        str(cfg["qwen_answer_concurrency"]),
        "--judge-batch-size",
        str(cfg["judge_batch_size"]),
        "--timeout",
        str(cfg["timeout"]),
        "--stalled-timeout",
        str(cfg.get("stalled_timeout", 600)),
        "--answer-wall-timeout",
        str(cfg.get("answer_wall_timeout", 0)),
        "--threshold",
        str(cfg["threshold"]),
    ]
    qwen_helper = cfg.get("qwen_helper", {})
    if qwen_helper.get("enabled", False):
        cmd.extend(
            [
                "--qwen-helper-enabled",
                "--qwen-helper-base-url-env",
                str(qwen_helper.get("base_url_env", "DEEPSEEK_BASE_URL")),
                "--qwen-helper-api-key-env",
                str(qwen_helper.get("api_key_env", "DEEPSEEK_API_KEY")),
                "--qwen-helper-model",
                str(qwen_helper.get("model", cfg["qwen_model"])),
                "--qwen-helper-concurrency",
                str(qwen_helper.get("concurrency", cfg["gt_answer_concurrency"])),
            ]
        )
    add_flag(cmd, "--retry-errors", bool(cfg.get("retry_errors", False)))
    add_flag(cmd, "--skip-answers", bool(cfg.get("skip_answers", False)))
    add_flag(cmd, "--skip-judge", bool(cfg.get("skip_judge", False)))
    run(cmd, module_dir, dry_run=dry_run)


def eligible_seed_ids(config: dict[str, Any]) -> list[str]:
    seed_rows = read_jsonl(resolve(config["paths"]["seed_input"]))
    factor_rows = read_jsonl(resolve(config["paths"]["factor_input"]))
    factor_ids = {str(row.get("sft_id")) for row in factor_rows if row.get("sft_id")}
    ids: list[str] = []
    seen: set[str] = set()
    for row in seed_rows:
        sft_id = row.get("sft_id")
        if not sft_id:
            continue
        sid = str(sft_id)
        if sid in factor_ids and sid not in seen:
            ids.append(sid)
            seen.add(sid)
    return ids


def batch_id(index: int) -> str:
    return f"batch_{index:04d}"


def batch_config(config: dict[str, Any], bid: str) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    root = Path(cfg["pipeline"].get("batch_root", "runs/batches")) / bid
    cfg["expand"]["output"] = str(root / "01_expand" / "hard_question_candidates.jsonl")
    cfg["answer_verify"]["input"] = cfg["expand"]["output"]
    cfg["answer_verify"]["output"] = str(root / "015_answer_verify" / "accepted_with_answers.jsonl")
    cfg["answer_verify"]["rejected_output"] = str(root / "015_answer_verify" / "rejected_answer_keys.jsonl")
    cfg["answer_verify"]["error_output"] = str(root / "015_answer_verify" / "error_answer_keys.jsonl")
    cfg["quality"]["input"] = cfg["answer_verify"]["output"]
    cfg["quality"]["output_dir"] = str(root / "02_quality")
    cfg["normalize_for_difficulty"]["input"] = str(root / "02_quality" / "final" / "accepted_dedup.jsonl")
    cfg["normalize_for_difficulty"]["output"] = str(root / "02_quality" / "accepted_for_difficulty.jsonl")
    cfg["difficulty"]["input"] = cfg["normalize_for_difficulty"]["output"]
    cfg["difficulty"]["output"] = str(root / "03_difficulty")
    return cfg


def stage_done(state: dict[str, Any], name: str, config: dict[str, Any]) -> bool:
    return bool(config["pipeline"].get("resume", True) and state.get("stages", {}).get(name) == "done")


def mark_stage(state_path: Path, state: dict[str, Any], name: str, status: str, **extra: Any) -> None:
    state.setdefault("stages", {})[name] = status
    if extra:
        state.setdefault("details", {})[name] = extra
    write_json(state_path, state)


def run_one_batch(
    config: dict[str, Any],
    *,
    bid: str,
    index: int,
    sft_ids: list[str],
    dry_run: bool,
    stop_after: str | None = None,
) -> None:
    cfg = batch_config(config, bid)
    batch_root = resolve(Path(cfg["pipeline"].get("batch_root", "runs/batches")) / bid)
    state_path = batch_root / "status.json"
    state = read_json(state_path) or {
        "batch_id": bid,
        "batch_index": index,
        "seed_count": len(sft_ids),
        "sft_ids": sft_ids,
        "stages": {},
    }
    write_json(state_path, state)

    print(f"\n=== {bid}: {len(sft_ids)} seed(s) ===")
    if not stage_done(state, "expand", config):
        mark_stage(state_path, state, "expand", "running")
        stage_expand(cfg, dry_run=dry_run, sft_ids=sft_ids)
        if not dry_run:
            mark_stage(state_path, state, "expand", "done", output=cfg["expand"]["output"])
    else:
        print(f"[skip] {bid} expand already done")
    if stop_after == "expand":
        return

    if not stage_done(state, "answer_verify", config):
        mark_stage(state_path, state, "answer_verify", "running")
        stage_answer_verify(cfg, dry_run=dry_run)
        if not dry_run:
            mark_stage(state_path, state, "answer_verify", "done", output=cfg["answer_verify"]["output"])
    else:
        print(f"[skip] {bid} answer_verify already done")
    if stop_after == "answer_verify":
        return

    if not stage_done(state, "quality", config):
        mark_stage(state_path, state, "quality", "running")
        stage_quality(cfg, dry_run=dry_run)
        if not dry_run:
            mark_stage(state_path, state, "quality", "done", output_dir=cfg["quality"]["output_dir"])
    else:
        print(f"[skip] {bid} quality already done")
    if stop_after == "quality":
        return

    if not stage_done(state, "normalize", config):
        mark_stage(state_path, state, "normalize", "running")
        normalize_for_difficulty(cfg, dry_run=dry_run)
        if not dry_run:
            mark_stage(state_path, state, "normalize", "done", output=cfg["normalize_for_difficulty"]["output"])
    else:
        print(f"[skip] {bid} normalize already done")
    if stop_after == "normalize":
        return

    if not stage_done(state, "difficulty", config):
        mark_stage(state_path, state, "difficulty", "running")
        stage_difficulty(cfg, dry_run=dry_run)
        if not dry_run:
            mark_stage(state_path, state, "difficulty", "done", output=cfg["difficulty"]["output"])
    else:
        print(f"[skip] {bid} difficulty already done")
    if stop_after == "difficulty":
        return

    if not dry_run:
        state["status"] = "done"
        write_json(state_path, state)


def merge_jsonl(paths: list[Path], output: Path, id_keys: list[str]) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    written = 0
    with output.open("w", encoding="utf-8") as fout:
        for path in paths:
            for row in read_jsonl(path):
                stable_id = next((str(row.get(key)) for key in id_keys if row.get(key)), "")
                if stable_id:
                    if stable_id in seen:
                        continue
                    seen.add(stable_id)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
    return written


def merge_batch_outputs(config: dict[str, Any], *, dry_run: bool) -> None:
    if not config["pipeline"].get("merge_outputs", True):
        print("[skip] merge_outputs")
        return
    batch_root = resolve(config["pipeline"].get("batch_root", "runs/batches"))
    final_root = resolve(config["paths"]["runs_dir"]) / "final"
    batches = sorted(path for path in batch_root.glob("batch_*") if path.is_dir())
    print(f"\n[merge] batches={len(batches)} -> {final_root}")
    if dry_run:
        return
    specs = [
        (
            [b / "01_expand" / "hard_question_candidates.jsonl" for b in batches],
            final_root / "all_candidates.jsonl",
            ["candidate_key", "row_id", "sft_id"],
        ),
        (
            [b / "015_answer_verify" / "accepted_with_answers.jsonl" for b in batches],
            final_root / "all_answer_verified.jsonl",
            ["candidate_key", "row_id", "sft_id"],
        ),
        (
            [b / "015_answer_verify" / "rejected_answer_keys.jsonl" for b in batches],
            final_root / "all_answer_rejected.jsonl",
            ["candidate_key", "row_id", "sft_id"],
        ),
        (
            [b / "015_answer_verify" / "error_answer_keys.jsonl" for b in batches],
            final_root / "all_answer_errors.jsonl",
            ["candidate_key", "row_id", "sft_id"],
        ),
        (
            [b / "02_quality" / "final" / "accepted_dedup.jsonl" for b in batches],
            final_root / "all_quality_accepted.jsonl",
            ["row_id", "candidate_key", "sft_id"],
        ),
        (
            [b / "03_difficulty" / "hard_questions.jsonl" for b in batches],
            final_root / "all_hard_questions.jsonl",
            ["sft_id", "row_id", "candidate_key"],
        ),
    ]
    summary: dict[str, Any] = {"batches": len(batches), "files": {}}
    for inputs, output, id_keys in specs:
        existing = [path for path in inputs if path.exists()]
        count = merge_jsonl(existing, output, id_keys)
        summary["files"][output.name] = {"rows": count, "path": str(output)}
    write_json(final_root / "merge_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def run_batch_pipeline(
    config: dict[str, Any],
    *,
    dry_run: bool,
    batch_id_filter: str | None,
    stop_after: str | None = None,
) -> None:
    ids = eligible_seed_ids(config)
    batch_size = int(config["pipeline"].get("batch_size", 100))
    batch_count = int(config["pipeline"].get("batch_count", 0))
    chunks = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]
    if batch_count > 0:
        chunks = chunks[:batch_count]
    print(f"[batch-plan] eligible_seed_ids={len(ids)} batch_size={batch_size} batches={len(chunks)}")
    for idx, sft_ids in enumerate(chunks, 1):
        bid = batch_id(idx)
        if batch_id_filter and bid != batch_id_filter:
            continue
        run_one_batch(
            config,
            bid=bid,
            index=idx,
            sft_ids=sft_ids,
            dry_run=dry_run,
            stop_after=stop_after,
        )
    if not batch_id_filter and not stop_after:
        merge_batch_outputs(config, dry_run=dry_run)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run kuohard pipeline from YAML.")
    parser.add_argument("--config", type=Path, default=ROOT / "pipeline.yaml")
    parser.add_argument(
        "--stage",
        choices=["all", "expand", "answer_verify", "quality", "normalize", "difficulty"],
        default="all",
    )
    parser.add_argument("--mode", choices=["auto", "full", "batch"], default="auto")
    parser.add_argument("--batch-id", help="Run only one batch, for example batch_0001.")
    parser.add_argument(
        "--stop-after",
        choices=["expand", "answer_verify", "quality", "normalize", "difficulty"],
        help="In batch mode, stop each selected batch after this stage.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    os.chdir(ROOT)
    mode = args.mode
    if mode == "auto":
        mode = str(config.get("pipeline", {}).get("mode", "full"))

    if mode == "batch":
        if args.stage != "all":
            raise SystemExit("--stage is only supported in full mode; use --batch-id to resume a batch.")
        run_batch_pipeline(
            config,
            dry_run=args.dry_run,
            batch_id_filter=args.batch_id,
            stop_after=args.stop_after,
        )
        return

    if args.stage in ("all", "expand"):
        stage_expand(config, dry_run=args.dry_run)
    if args.stage in ("all", "answer_verify"):
        stage_answer_verify(config, dry_run=args.dry_run)
    if args.stage in ("all", "quality"):
        stage_quality(config, dry_run=args.dry_run)
    if args.stage in ("all", "normalize"):
        normalize_for_difficulty(config, dry_run=args.dry_run)
    if args.stage in ("all", "difficulty"):
        stage_difficulty(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
