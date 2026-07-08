#!/usr/bin/env python
"""Rerun difficulty filtering for selected batches with the current YAML config."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load_runner():
    runner_path = ROOT / "run_pipeline.py"
    spec = importlib.util.spec_from_file_location("xinkuohard_run_pipeline", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "pipeline.yaml"))
    parser.add_argument("--batch-id", action="append", default=[])
    parser.add_argument("--backup-tag", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    runner = load_runner()
    config = runner.load_yaml(Path(args.config))
    config["difficulty"]["timeout"] = 900
    config["difficulty"]["stalled_timeout"] = 900
    config["difficulty"]["answer_wall_timeout"] = 900
    config["difficulty"]["retry_errors"] = True
    config["difficulty"]["skip_answers"] = False
    config["difficulty"]["skip_judge"] = False

    batch_ids = args.batch_id or ["batch_0002", "batch_0003", "batch_0004"]
    for bid in batch_ids:
        cfg = runner.batch_config(config, bid)
        output = runner.resolve(cfg["difficulty"]["output"])
        if output.exists():
            backup = output.with_name(f"{output.name}.backup_{args.backup_tag}")
            if backup.exists():
                raise FileExistsError(f"Backup already exists: {backup}")
            shutil.move(str(output), str(backup))
            print(f"[backup] {output} -> {backup}", flush=True)
        print(f"[rerun] {bid} difficulty timeout=900 stalled_timeout=900 answer_wall_timeout=900", flush=True)
        runner.stage_difficulty(cfg, dry_run=False)
        print(f"[done] {bid}", flush=True)


if __name__ == "__main__":
    main()
