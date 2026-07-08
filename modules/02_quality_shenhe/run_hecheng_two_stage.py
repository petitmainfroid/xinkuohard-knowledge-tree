#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import requests
import yaml


MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
DEFAULT_CONFIG = MODULE_DIR / "config.yaml"

CATEGORIES = {
    "logical_reasoning": {"label": "逻辑推理", "aliases": {"逻辑推理"}},
    "numeric_calculation": {"label": "数值计算", "aliases": {"数值计算"}},
    "industry_knowledge_understanding": {
        "label": "行业知识理解",
        "aliases": {"行业知识理解"},
    },
    "compliance_safety": {"label": "合规安全", "aliases": {"合规安全"}},
    "information_extraction": {
        "label": "信息抽取",
        "aliases": {"信息抽取", "信息抽取与结构化"},
    },
}
LABEL_TO_CATEGORY = {
    alias: key for key, spec in CATEGORIES.items() for alias in spec["aliases"]
}


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fin:
        return yaml.safe_load(fin)


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    for base in (MODULE_DIR, PROJECT_ROOT, Path.cwd()):
        candidate = base / path
        if candidate.exists():
            return candidate
    return MODULE_DIR / path


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fin:
        for raw in fin:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            if key and key not in os.environ:
                os.environ[key] = value.strip().strip("'\"")


def resolve_api_key(cli_key: str, config: dict[str, Any]) -> str:
    if cli_key.strip():
        return cli_key.strip()
    env_candidates = [
        MODULE_DIR / ".env",
        PROJECT_ROOT / ".env",
        Path.cwd() / ".env",
        PROJECT_ROOT / "xiamenliushuxian_clean" / "xiamenliushuxian_clean" / ".env",
    ]
    for env_path in env_candidates:
        load_env_file(env_path)
    for name in config.get("api_key_env", []):
        value = os.getenv(name, "").strip()
        if value:
            return value
    raise SystemExit("Missing API key. Set API_KEY/OPENAI_API_KEY/KIMI_API_KEY or pass --api-key.")


def iter_input_rows(path: Path):
    with path.open("r", encoding="utf-8-sig") as fin:
        first = fin.read(1)
        fin.seek(0)
        if first == "[":
            data = json.load(fin)
            if not isinstance(data, list):
                raise ValueError("JSON input must be a list")
            for item in data:
                if isinstance(item, dict):
                    yield item
            return
        for line in fin:
            line = line.strip()
            if line:
                yield json.loads(line)


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        json.dump(obj, fout, ensure_ascii=False, indent=2, default=str)
        fout.write("\n")


def row_id(row: dict[str, Any], idx: int) -> str:
    for key in ("sft_id", "candidate_key", "generated_id", "question_id", "id"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return f"row_{idx}"


def load_yaml_prompt(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        return yaml.safe_load(text) or {}
    except yaml.YAMLError:
        pass

    # Some legacy prompt files are not strict YAML but still keep system/user
    # sections as literal blocks. Preserve those sections so the original
    # stage1 prompts can be reused unchanged.
    lines = text.splitlines()
    prompt: dict[str, Any] = {"definitions": {"criteria": {}}}
    i = 0
    while i < len(lines):
        line = lines[i]
        top = re.match(r"^(system|user|decision_rule):\s*\|", line)
        if top:
            prompt[top.group(1)], i = _collect_literal_block(lines, i, 2)
            continue
        out_schema = re.match(r"^  output_schema:\s*\|", line)
        if out_schema:
            prompt["definitions"]["output_schema"], i = _collect_literal_block(lines, i, 4)
            continue
        criterion = re.match(r"^    ([^:#]+):\s*\|", line)
        if criterion:
            key = criterion.group(1).strip()
            prompt["definitions"]["criteria"][key], i = _collect_literal_block(lines, i, 6)
            continue
        i += 1
    prompt["definitions"].setdefault("output_schema", '{"final_decision": "REJECT"}')
    prompt.setdefault("system", "你是严格的结构化评审器。只输出 JSON。")
    if "user" not in prompt:
        raise ValueError(f"prompt missing user section: {path}")
    return prompt


def _collect_literal_block(lines: list[str], start: int, child_indent: int) -> tuple[str, int]:
    out: list[str] = []
    idx = start + 1
    prefix = " " * child_indent
    while idx < len(lines):
        line = lines[idx].rstrip("\n")
        if line and not line.startswith(prefix):
            break
        out.append(line[child_indent:] if line.startswith(prefix) else "")
        idx += 1
    return "\n".join(out).rstrip(), idx


def walk_definitions(definitions: dict[str, Any], key_path: str) -> str:
    node: Any = definitions
    for part in key_path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return "{definitions." + key_path + "}"
    return str(node).rstrip()


def render_template(template: str, prompt: dict[str, Any], variables: dict[str, str]) -> str:
    text = template or ""
    definitions = prompt.get("definitions", {}) or {}

    def repl_def(match: re.Match[str]) -> str:
        return walk_definitions(definitions, match.group(1))

    text = re.sub(r"\{\{\s*definitions\.([A-Za-z0-9_.\u4e00-\u9fff]+)\s*\}\}", repl_def, text)
    text = re.sub(r"\{definitions\.([A-Za-z0-9_.\u4e00-\u9fff]+)\}", repl_def, text)
    for key in ("decision_rule",):
        if key in prompt:
            value = str(prompt[key]).rstrip()
            text = text.replace("{" + key + "}", value)
            text = text.replace("{{ " + key + " }}", value)
            text = text.replace("{{" + key + "}}", value)
    for key, value in variables.items():
        text = text.replace("{" + key + "}", value)
        text = text.replace("{{ " + key + " }}", value)
        text = text.replace("{{" + key + "}}", value)
    return text


def build_prompts(prompt: dict[str, Any], row: dict[str, Any]) -> tuple[str, str]:
    variables = {
        "question": str(row.get("question", "")),
        "evidence": str(row.get("evidence", "")),
        "evidence_text": str(row.get("evidence_text") or row.get("evidence", "")),
        "task_type": str(row.get("task_type", "")),
        "primary_label": str(row.get("primary_label") or row.get("business_label") or ""),
        "title": str(row.get("title") or row.get("law_title") or ""),
        "publish_org": str(row.get("publish_org") or row.get("law_publish_org") or ""),
    }
    return (
        render_template(prompt.get("system", ""), prompt, variables),
        render_template(prompt.get("user", ""), prompt, variables),
    )


def extract_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    if "```" in raw:
        parts = raw.split("```")
        for idx in range(1, len(parts), 2):
            block = parts[idx].strip()
            if block.lower().startswith("json"):
                block = block[4:].strip()
            raw = block
            break
    first = raw.find("{")
    last = raw.rfind("}")
    if first != -1 and last != -1 and last > first:
        raw = raw[first : last + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        fixed = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw)
        return json.loads(fixed)


def call_model(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    timeout: int,
    retries: int,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt or "You are a helpful assistant."},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
        "api-key": api_key,
    }
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(base_url, headers=headers, data=json.dumps(payload), timeout=timeout)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
            data = resp.json()
            message = data["choices"][0]["message"]
            content = (message.get("content") or "").strip()
            if not content:
                content = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
            if not content:
                raise ValueError("empty model response")
            return content, data
        except Exception as exc:  # noqa: BLE001 - retry and persist concise error.
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise last_error  # type: ignore[misc]


def decision_of(review: dict[str, Any]) -> str:
    for key in ("final_decision", "decision"):
        value = review.get(key)
        if value in ("ACCEPT", "REJECT"):
            return value
    return "REJECT"


def stage0_categories(review: dict[str, Any]) -> list[str]:
    label = review.get("label") or review.get("top1_label")
    key = LABEL_TO_CATEGORY.get(str(label))
    return [key] if key else []


def source_view(row: dict[str, Any]) -> dict[str, Any]:
    return dict(row.get("source_row") or row.get("original_row") or row)


class OutputPaths:
    def __init__(self, output_dir: Path) -> None:
        self.root = output_dir
        self.stage0_reviews = output_dir / "stage0" / "reviews.jsonl"
        self.stage0_classified = output_dir / "stage0" / "classified_all.jsonl"
        self.stage0_datasets = {
            key: output_dir / "stage0" / "datasets" / f"{key}.jsonl" for key in CATEGORIES
        }
        self.stage1_reviews = {
            key: output_dir / "stage1" / key / "reviews.jsonl" for key in CATEGORIES
        }
        self.stage1_accepted = {
            key: output_dir / "stage1" / key / "accepted.jsonl" for key in CATEGORIES
        }
        self.stage1_rejected = {
            key: output_dir / "stage1" / key / "rejected.jsonl" for key in CATEGORIES
        }
        self.final_accepted = output_dir / "final" / "accepted_dedup.jsonl"
        self.final_rejected = output_dir / "final" / "rejected_all.jsonl"
        self.final_summary = output_dir / "final" / "summary.json"


class ResumeIndex:
    def __init__(self, paths: OutputPaths) -> None:
        self.stage0: dict[str, dict[str, Any]] = {}
        for row in iter_jsonl(paths.stage0_reviews) or []:
            rid = str(row.get("row_id", ""))
            if rid and not row.get("error"):
                self.stage0[rid] = row

        self.stage1: dict[tuple[str, str], dict[str, Any]] = {}
        for category, path in paths.stage1_reviews.items():
            for row in iter_jsonl(path) or []:
                rid = str(row.get("row_id", ""))
                if rid and not row.get("error"):
                    self.stage1[(rid, category)] = row

    def stage0_done(self, rid: str) -> bool:
        return rid in self.stage0

    def stage1_done(self, rid: str, category: str) -> bool:
        return (rid, category) in self.stage1


class Runner:
    def __init__(self, config: dict[str, Any], paths: OutputPaths, api_key: str, limit: int) -> None:
        self.config = config
        self.paths = paths
        self.api_key = api_key
        self.limit = limit
        self.base_url = config["base_url"]
        self.stage0_model = config["models"]["stage0"]
        self.stage1_model = config["models"]["stage1"]
        self.stage0_prompt = load_yaml_prompt(resolve_path(config["prompts"]["stage0"]))
        self.category_prompts = {
            key: load_yaml_prompt(resolve_path(path))
            for key, path in config["prompts"]["categories"].items()
        }
        self.resume = ResumeIndex(paths)
        self.file_lock = asyncio.Lock()
        self.stats = Counter()

    async def append(self, path: Path, row: dict[str, Any]) -> None:
        async with self.file_lock:
            append_jsonl(path, row)

    def request_cfg(self, stage: str) -> dict[str, int]:
        req = self.config.get("request", {})
        return {
            "max_tokens": int(req.get("max_tokens", {}).get(stage, 2200)),
            "timeout": int(req.get("timeout", {}).get(stage, 240)),
            "retries": int(req.get("retries", 2)),
        }

    async def llm_review(
        self,
        stage: str,
        prompt: dict[str, Any],
        row: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str]:
        system_prompt, user_prompt = build_prompts(prompt, row)
        model = self.config["models"][stage]
        cfg = self.request_cfg(stage)
        try:
            raw, _ = await asyncio.to_thread(
                call_model,
                base_url=self.base_url,
                api_key=self.api_key,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=cfg["max_tokens"],
                timeout=cfg["timeout"],
                retries=cfg["retries"],
            )
            return extract_json(raw), raw, ""
        except Exception as exc:  # noqa: BLE001
            return {}, "", str(exc)

    def stage0_view_row(self, result: dict[str, Any], categories: list[str]) -> dict[str, Any]:
        row = source_view(result)
        row.update(
            {
                "row_id": result["row_id"],
                "problem_categories": [CATEGORIES[c]["label"] for c in categories],
                "problem_category_keys": categories,
                "task_type_label": result["review"].get("label")
                or result["review"].get("top1_label", ""),
                "task_type_top1": result["review"].get("label")
                or result["review"].get("top1_label", ""),
                "task_type_top2": "",
                "stage0_review": result["review"],
                "stage0_error": result.get("error", ""),
            }
        )
        return row

    async def emit_stage0_outputs(self, result: dict[str, Any]) -> None:
        categories = result.get("categories") or stage0_categories(result.get("review", {}))
        if result.get("error") or not categories:
            return
        view = self.stage0_view_row(result, categories)
        await self.append(self.paths.stage0_classified, view)
        for category in categories:
            dataset_row = dict(view)
            dataset_row["problem_category"] = CATEGORIES[category]["label"]
            dataset_row["problem_category_key"] = category
            await self.append(self.paths.stage0_datasets[category], dataset_row)

    async def process_stage0_one(self, idx: int, source_row: dict[str, Any]) -> None:
        rid = row_id(source_row, idx)
        if self.resume.stage0_done(rid):
            self.stats["stage0_resume"] += 1
            return
        review, raw, error = await self.llm_review("stage0", self.stage0_prompt, source_row)
        categories = stage0_categories(review)
        result = {
            "row_index": idx,
            "row_id": rid,
            "source_row": source_row,
            "stage": "stage0",
            "model": self.stage0_model,
            "decision": "ACCEPT" if categories and not error else "REJECT",
            "categories": categories,
            "review": review,
            "error": error,
            "raw_output": raw,
        }
        await self.append(self.paths.stage0_reviews, result)
        if not error:
            self.resume.stage0[rid] = result
        await self.emit_stage0_outputs(result)
        self.stats[f"stage0_{result['decision']}"] += 1
        print(f"[stage0] {rid} {result['decision']} {categories}")

    def stage1_view_row(self, result: dict[str, Any]) -> dict[str, Any]:
        row = source_view(result)
        row.update(
            {
                "row_id": result["row_id"],
                "problem_category": result["category_label"],
                "problem_category_key": result["category"],
                "decision": result["decision"],
                "review": result["review"],
                "error": result["error"],
                "stage0_categories": result.get("stage0_categories", []),
                "stage0_review": result.get("stage0_review", {}),
            }
        )
        return row

    async def process_stage1_one(self, stage0_result: dict[str, Any], category: str) -> None:
        rid = str(stage0_result["row_id"])
        if self.resume.stage1_done(rid, category):
            self.stats["stage1_resume"] += 1
            return
        source_row = source_view(stage0_result)
        review, raw, error = await self.llm_review("stage1", self.category_prompts[category], source_row)
        decision = decision_of(review)
        result = {
            "row_id": rid,
            "source_row": source_row,
            "stage": "stage1",
            "category": category,
            "category_label": CATEGORIES[category]["label"],
            "model": self.stage1_model,
            "decision": decision,
            "review": review,
            "error": error,
            "raw_output": raw,
            "stage0_categories": stage0_result.get("categories", []),
            "stage0_review": stage0_result.get("review", {}),
        }
        await self.append(self.paths.stage1_reviews[category], result)
        if not error:
            self.resume.stage1[(rid, category)] = result
        view = self.stage1_view_row(result)
        if decision == "ACCEPT" and not error:
            await self.append(self.paths.stage1_accepted[category], view)
        else:
            await self.append(self.paths.stage1_rejected[category], view)
        self.stats[f"stage1_{category}_{decision}"] += 1
        print(f"[stage1] {rid} {category} {decision}")

    async def run(self, input_path: Path) -> None:
        input_rows = []
        for idx, row in enumerate(iter_input_rows(input_path)):
            if self.limit > 0 and idx >= self.limit:
                break
            input_rows.append((idx, row))

        sem_s0 = asyncio.Semaphore(int(self.config.get("concurrency", {}).get("stage0", 20)))
        tasks_s0 = []
        for idx, row in input_rows:
            async def wrapped_s0(i: int = idx, r: dict[str, Any] = row) -> None:
                async with sem_s0:
                    await self.process_stage0_one(i, r)

            tasks_s0.append(asyncio.create_task(wrapped_s0()))
        await asyncio.gather(*tasks_s0)

        stage0_results = [
            row for row in iter_jsonl(self.paths.stage0_reviews) or []
            if row.get("decision") == "ACCEPT" and not row.get("error")
        ]

        sem_s1 = asyncio.Semaphore(int(self.config.get("concurrency", {}).get("stage1", 20)))
        tasks_s1 = []
        for stage0_result in stage0_results:
            categories = stage0_result.get("categories") or stage0_categories(stage0_result.get("review", {}))
            for category in categories:
                async def wrapped_s1(
                    r: dict[str, Any] = stage0_result,
                    c: str = category,
                ) -> None:
                    async with sem_s1:
                        await self.process_stage1_one(r, c)

                tasks_s1.append(asyncio.create_task(wrapped_s1()))
        await asyncio.gather(*tasks_s1)
        self.integrate_outputs()

    def integrate_outputs(self) -> None:
        accepted_by_row: dict[str, dict[str, Any]] = {}
        rejected_reviews: list[dict[str, Any]] = []
        stage1_seen: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for category, path in self.paths.stage1_reviews.items():
            for review in iter_jsonl(path) or []:
                rid = str(review.get("row_id", ""))
                stage1_seen[rid].append(review)
                if review.get("decision") == "ACCEPT" and not review.get("error"):
                    entry = accepted_by_row.setdefault(
                        rid,
                        {
                            "source_row": source_view(review),
                            "accepted_categories": [],
                            "stage1_reviews": {},
                        },
                    )
                    if category not in entry["accepted_categories"]:
                        entry["accepted_categories"].append(category)
                    entry["stage1_reviews"][category] = review.get("review", {})
                else:
                    rejected_reviews.append(review)

        self.paths.final_accepted.parent.mkdir(parents=True, exist_ok=True)
        with self.paths.final_accepted.open("w", encoding="utf-8") as fout:
            for rid, entry in accepted_by_row.items():
                row = dict(entry["source_row"])
                cats = entry["accepted_categories"]
                row.update(
                    {
                        "row_id": rid,
                        "problem_categories": [CATEGORIES[c]["label"] for c in cats],
                        "problem_category_keys": cats,
                        "stage1_reviews": entry["stage1_reviews"],
                    }
                )
                fout.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

        stage0_rejects = [
            row for row in iter_jsonl(self.paths.stage0_reviews) or []
            if row.get("decision") != "ACCEPT" or row.get("error")
        ]
        with self.paths.final_rejected.open("w", encoding="utf-8") as fout:
            for row in stage0_rejects:
                out = dict(row)
                out["reject_stage"] = "stage0"
                fout.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
            for row in rejected_reviews:
                rid = str(row.get("row_id", ""))
                if rid in accepted_by_row:
                    continue
                out = dict(row)
                out["reject_stage"] = "stage1"
                fout.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")

        summary = {
            "stage0_reviews": len(list(iter_jsonl(self.paths.stage0_reviews) or [])),
            "stage0_classified_rows": len(list(iter_jsonl(self.paths.stage0_classified) or [])),
            "stage0_dataset_counts": {
                category: len(list(iter_jsonl(path) or []))
                for category, path in self.paths.stage0_datasets.items()
            },
            "stage1_review_counts": {
                category: len(list(iter_jsonl(path) or []))
                for category, path in self.paths.stage1_reviews.items()
            },
            "final_accepted_dedup_rows": len(accepted_by_row),
            "final_rejected_rows": sum(1 for _ in iter_jsonl(self.paths.final_rejected) or []),
            "final_category_distribution": dict(
                Counter(
                    CATEGORIES[category]["label"]
                    for entry in accepted_by_row.values()
                    for category in entry["accepted_categories"]
                )
            ),
        }
        write_json(self.paths.final_summary, summary)
        print("[final] integrated outputs")
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-stage hecheng hard-question review: task-type classification + per-type acceptance."
    )
    parser.add_argument("--input", required=True, help="Input JSONL or JSON list.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--api-key", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    api_key = resolve_api_key(args.api_key, config)
    runner = Runner(config, OutputPaths(Path(args.output_dir)), api_key, args.limit)
    asyncio.run(runner.run(Path(args.input)))


if __name__ == "__main__":
    main()
