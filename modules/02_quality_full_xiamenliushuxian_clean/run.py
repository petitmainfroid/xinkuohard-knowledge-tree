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
from typing import Any, Dict, Iterable, List, Tuple

import requests
import yaml


PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent.parent
DEFAULT_CONFIG = PIPELINE_DIR / "config.yaml"

CATEGORIES = {
    "logical_reasoning": {"label": "逻辑推理", "aliases": {"逻辑推理"}},
    "numeric_calculation": {"label": "数值计算", "aliases": {"数值计算"}},
    "industry_knowledge_understanding": {"label": "行业知识理解", "aliases": {"行业知识理解"}},
    "compliance_safety": {"label": "合规安全", "aliases": {"合规安全"}},
    "information_extraction": {"label": "信息抽取", "aliases": {"信息抽取", "信息抽取与结构化"}},
}
LABEL_TO_CATEGORY = {
    alias: key
    for key, spec in CATEGORIES.items()
    for alias in spec["aliases"]
}


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    local = PIPELINE_DIR / p
    if local.exists():
        return local
    return REPO_ROOT / p


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            if key and key not in os.environ:
                os.environ[key] = value.strip().strip("'\"")


def resolve_api_key(cli_key: str, config: Dict[str, Any]) -> str:
    if cli_key.strip():
        return cli_key.strip()
    for env_path in (PIPELINE_DIR / ".env", REPO_ROOT / ".env", Path.cwd() / ".env"):
        load_env_file(env_path)
    for name in config.get("api_key_env", []):
        value = os.getenv(name, "").strip()
        if value:
            return value
    raise SystemExit("Missing API key. Set API_KEY/OPENAI_API_KEY/KIMI_API_KEY or pass --api-key.")


def iter_input_rows(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("JSON input must be a list.")
            for item in data:
                if isinstance(item, dict):
                    yield item
            return
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")


def row_id(row: Dict[str, Any], idx: int) -> str:
    for key in ("sft_id", "relabel_id", "question_id", "cot_id", "source_id", "id"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return f"row_{idx}"


def _collect_literal_block(lines: List[str], start: int, child_indent: int) -> Tuple[str, int]:
    out: List[str] = []
    i = start + 1
    prefix = " " * child_indent
    while i < len(lines):
        line = lines[i].rstrip("\n")
        if line and not line.startswith(prefix):
            break
        out.append(line[child_indent:] if line.startswith(prefix) else "")
        i += 1
    return "\n".join(out).rstrip(), i


def _fallback_output_schema(path: Path) -> str:
    name = path.name
    if "hefahegui" in name:
        return """{
  "supply_chain_relevance": 0,
  "question_quality_score": 0,
  "compliance_safety_orientation_score": 0,
  "setting_reasonableness_score": 0,
  "score_rationales": {
    "supply_chain_relevance": "",
    "question_quality": "",
    "compliance_safety_orientation": "",
    "setting_reasonableness": ""
  },
  "final_decision": "REJECT"
}"""
    return """{
  "final_decision": "REJECT"
}"""


def load_yaml_prompt(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        return yaml.safe_load(text) or {}
    except yaml.YAMLError:
        pass

    # Some legacy prompt files are not valid YAML, but their prompt sections
    # are still literal blocks. Preserve enough structure to render them.
    lines = text.splitlines()
    prompt: Dict[str, Any] = {"definitions": {"criteria": {}}}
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
    prompt["definitions"].setdefault("output_schema", _fallback_output_schema(path))
    prompt.setdefault("system", "你是严格的结构化评审器。只输出 JSON。")
    if "user" not in prompt:
        raise ValueError(f"prompt missing user section: {path}")
    return prompt


def walk_definitions(definitions: Dict[str, Any], key_path: str) -> str:
    node: Any = definitions
    for part in key_path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return "{definitions." + key_path + "}"
    return str(node).rstrip()


def render_template(template: str, prompt: Dict[str, Any], variables: Dict[str, str]) -> str:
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


def build_prompts(prompt: Dict[str, Any], row: Dict[str, Any]) -> Tuple[str, str]:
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


def extract_json(text: str) -> Dict[str, Any]:
    raw = text.strip()
    if "```" in raw:
        parts = raw.split("```")
        for i in range(1, len(parts), 2):
            block = parts[i].strip()
            if block.lower().startswith("json"):
                block = block[4:].strip()
            raw = block
            break
    first = raw.find("{")
    last = raw.rfind("}")
    if first != -1 and last != -1 and last > first:
        raw = raw[first:last + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        fixed = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw)
        return json.loads(fixed)


def search_tools_for(model: str) -> Dict[str, Any]:
    lower = model.lower()
    if "kimi" in lower or "moonshot" in lower:
        return {
            "thinking": {"type": "disabled"},
            "tools": [{"type": "builtin_function", "function": {"name": "$web_search"}}],
        }
    if "glm" in lower or "zai" in lower or "z-ai" in lower:
        return {
            "web_search": {
                "enable": True,
                "search_result": True,
                "search_engine": "search_pro",
                "count": 5,
                "search_recency_filter": "noLimit",
                "content_size": "high",
            }
        }
    if "qwen" in lower:
        return {"enable_search": True}
    return {}


def normalize_messages_for_tool_loop(
    messages: List[Dict[str, Any]], message: Dict[str, Any]
) -> List[Dict[str, Any]]:
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return messages
    messages = messages + [message]
    for tool_call in tool_calls:
        function = tool_call.get("function") or {}
        arguments = function.get("arguments") or "{}"
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.get("id"),
            "name": function.get("name", "$web_search"),
            "content": arguments,
        })
    return messages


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
    enable_web_search: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 1.0 if model.startswith("kimi-") else 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt or "You are a helpful assistant."},
            {"role": "user", "content": user_prompt},
        ],
    }
    if enable_web_search:
        payload.update(search_tools_for(model))
    headers = {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
        "api-key": api_key,
    }
    last_error = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(base_url, headers=headers, data=json.dumps(payload), timeout=timeout)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
            data = resp.json()
            message = data["choices"][0]["message"]

            # Kimi/Moonshot built-in search may return tool_calls requiring an extra round.
            finish_reason = data["choices"][0].get("finish_reason")
            if enable_web_search and (finish_reason == "tool_calls" or message.get("tool_calls")):
                payload["messages"] = normalize_messages_for_tool_loop(payload["messages"], message)
                payload.pop("tools", None)
                resp = requests.post(base_url, headers=headers, data=json.dumps(payload), timeout=timeout)
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
                data = resp.json()
                message = data["choices"][0]["message"]

            content = (message.get("content") or "").strip()
            if not content:
                content = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
            return content, data
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise last_error  # type: ignore[misc]


def decision_of(review: Dict[str, Any]) -> str:
    for key in ("final_decision", "decision"):
        value = review.get(key)
        if value in ("ACCEPT", "REJECT"):
            return value
    return "REJECT"


def stage0_categories(review: Dict[str, Any]) -> List[str]:
    labels = [review.get("top1_label"), review.get("top2_label")]
    out: List[str] = []
    for label in labels:
        key = LABEL_TO_CATEGORY.get(str(label))
        if key and key not in out:
            out.append(key)
    return out


def source_view(row: Dict[str, Any]) -> Dict[str, Any]:
    return dict(row.get("source_row") or row.get("original_row") or row)


class OutputPaths:
    def __init__(self, output_dir: Path) -> None:
        self.root = output_dir
        self.stage0_reviews = output_dir / "stage0" / "reviews.jsonl"
        self.stage0_accepted = output_dir / "stage0" / "accepted_all.jsonl"
        self.stage0_rejected = output_dir / "stage0" / "rejected_business_label.jsonl"
        self.stage0_datasets = {
            key: output_dir / "stage0" / "datasets" / f"{key}.jsonl"
            for key in CATEGORIES
        }
        self.stage1_reviews = {
            key: output_dir / "stage1" / key / "reviews.jsonl"
            for key in CATEGORIES
        }
        self.stage1_accepted = {
            key: output_dir / "stage1" / key / "accepted.jsonl"
            for key in CATEGORIES
        }
        self.stage1_rejected = {
            key: output_dir / "stage1" / key / "rejected.jsonl"
            for key in CATEGORIES
        }
        # Pre-stage outputs
        self.pre_evidence_quality_reviews = output_dir / "pre_evidence_quality" / "reviews.jsonl"
        self.pre_evidence_quality_accepted = output_dir / "pre_evidence_quality" / "accepted.jsonl"
        self.pre_evidence_quality_rejected = output_dir / "pre_evidence_quality" / "rejected.jsonl"
        self.pre_question_evidence_reviews = output_dir / "pre_question_evidence" / "reviews.jsonl"
        self.pre_question_evidence_accepted = output_dir / "pre_question_evidence" / "accepted.jsonl"
        self.pre_question_evidence_rejected = output_dir / "pre_question_evidence" / "rejected.jsonl"
        self.law_timeliness_reviews = output_dir / "law_timeliness" / "reviews.jsonl"
        self.law_timeliness_accepted = output_dir / "law_timeliness" / "accepted.jsonl"
        self.law_timeliness_rejected = output_dir / "law_timeliness" / "rejected.jsonl"
        self.final_accepted = output_dir / "final" / "accepted_dedup.jsonl"
        self.final_rejected = output_dir / "final" / "rejected_all.jsonl"
        self.final_summary = output_dir / "final" / "summary.json"


class ResumeIndex:
    def __init__(self, paths: OutputPaths) -> None:
        self.stage0: Dict[str, Dict[str, Any]] = {}
        for row in iter_jsonl(paths.stage0_reviews) or []:
            rid = str(row.get("row_id", ""))
            if rid:
                self.stage0[rid] = row
        self.stage0_accepted_ids = {
            str(row.get("row_id", ""))
            for row in iter_jsonl(paths.stage0_accepted) or []
            if row.get("row_id")
        }
        self.stage0_rejected_ids = {
            str(row.get("row_id", ""))
            for row in iter_jsonl(paths.stage0_rejected) or []
            if row.get("row_id")
        }
        self.stage0_dataset_ids = {
            category: {
                str(row.get("row_id", ""))
                for row in iter_jsonl(path) or []
                if row.get("row_id")
            }
            for category, path in paths.stage0_datasets.items()
        }

        self.stage1: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for category, path in paths.stage1_reviews.items():
            for row in iter_jsonl(path) or []:
                rid = str(row.get("row_id", ""))
                if rid:
                    self.stage1[(rid, category)] = row
        self.stage1_accepted_ids = {
            category: {
                str(row.get("row_id", ""))
                for row in iter_jsonl(path) or []
                if row.get("row_id")
            }
            for category, path in paths.stage1_accepted.items()
        }
        self.stage1_rejected_ids = {
            category: {
                str(row.get("row_id", ""))
                for row in iter_jsonl(path) or []
                if row.get("row_id")
            }
            for category, path in paths.stage1_rejected.items()
        }

        # Pre-evidence quality
        self.pre_evidence_quality: Dict[str, Dict[str, Any]] = {}
        for row in iter_jsonl(paths.pre_evidence_quality_reviews) or []:
            rid = str(row.get("row_id", ""))
            if rid:
                self.pre_evidence_quality[rid] = row
        self.pre_evidence_quality_accepted_ids: set[str] = {
            str(row.get("row_id", ""))
            for row in iter_jsonl(paths.pre_evidence_quality_accepted) or []
            if row.get("row_id")
        }
        self.pre_evidence_quality_rejected_ids: set[str] = {
            str(row.get("row_id", ""))
            for row in iter_jsonl(paths.pre_evidence_quality_rejected) or []
            if row.get("row_id")
        }

        # Pre-question evidence
        self.pre_question_evidence: Dict[str, Dict[str, Any]] = {}
        for row in iter_jsonl(paths.pre_question_evidence_reviews) or []:
            rid = str(row.get("row_id", ""))
            if rid:
                self.pre_question_evidence[rid] = row
        self.pre_question_evidence_accepted_ids: set[str] = {
            str(row.get("row_id", ""))
            for row in iter_jsonl(paths.pre_question_evidence_accepted) or []
            if row.get("row_id")
        }
        self.pre_question_evidence_rejected_ids: set[str] = {
            str(row.get("row_id", ""))
            for row in iter_jsonl(paths.pre_question_evidence_rejected) or []
            if row.get("row_id")
        }

        # Law timeliness
        self.law_timeliness: Dict[str, Dict[str, Any]] = {}
        for row in iter_jsonl(paths.law_timeliness_reviews) or []:
            rid = str(row.get("row_id", ""))
            if rid:
                self.law_timeliness[rid] = row
        self.law_timeliness_accepted_ids: set[str] = {
            str(row.get("row_id", ""))
            for row in iter_jsonl(paths.law_timeliness_accepted) or []
            if row.get("row_id")
        }
        self.law_timeliness_rejected_ids: set[str] = {
            str(row.get("row_id", ""))
            for row in iter_jsonl(paths.law_timeliness_rejected) or []
            if row.get("row_id")
        }

    def stage0_done(self, rid: str) -> bool:
        return rid in self.stage0

    def stage1_done(self, rid: str, category: str) -> bool:
        return (rid, category) in self.stage1

    def pre_evidence_quality_done(self, rid: str) -> bool:
        return rid in self.pre_evidence_quality

    def pre_question_evidence_done(self, rid: str) -> bool:
        return rid in self.pre_question_evidence

    def law_timeliness_done(self, rid: str) -> bool:
        return rid in self.law_timeliness


class Runner:
    def __init__(self, config: Dict[str, Any], paths: OutputPaths, api_key: str, limit: int) -> None:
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
        self.pre_evidence_quality_prompt = load_yaml_prompt(resolve_path(config["prompts"]["pre_evidence_quality"]))
        self.pre_question_evidence_prompt = load_yaml_prompt(resolve_path(config["prompts"]["pre_question_evidence"]))
        self.law_timeliness_prompt = load_yaml_prompt(resolve_path(config["prompts"]["law_timeliness"]))
        self.filters = config.get("filters", {}).get("evidence_quality", {})
        self.resume = ResumeIndex(paths)
        self.file_lock = asyncio.Lock()
        self.stats = Counter()

    async def append(self, path: Path, row: Dict[str, Any]) -> None:
        async with self.file_lock:
            append_jsonl(path, row)

    def request_cfg(self, stage: str) -> Dict[str, int]:
        req = self.config.get("request", {})
        return {
            "max_tokens": int(req.get("max_tokens", {}).get(stage, 2200)),
            "timeout": int(req.get("timeout", {}).get(stage, 240)),
            "retries": int(req.get("retries", 2)),
        }

    async def llm_review(
        self,
        stage: str,
        prompt: Dict[str, Any],
        row: Dict[str, Any],
        enable_web_search: bool = False,
    ) -> Tuple[Dict[str, Any], str, str]:
        system_prompt, user_prompt = build_prompts(prompt, row)
        model = self.config["models"].get(stage, self.stage1_model)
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
                enable_web_search=enable_web_search,
            )
            return extract_json(raw), raw, ""
        except Exception as exc:
            return {}, "", str(exc)

    async def emit_stage0_outputs(self, result: Dict[str, Any], from_resume: bool = False) -> None:
        rid = str(result["row_id"])
        if decision_of(result.get("review", {})) != "ACCEPT" or result.get("error"):
            if not from_resume or rid not in self.resume.stage0_rejected_ids:
                await self.append(self.paths.stage0_rejected, result)
                self.resume.stage0_rejected_ids.add(rid)
            return

        categories = result.get("categories") or stage0_categories(result.get("review", {}))
        if not categories:
            if not from_resume or rid not in self.resume.stage0_rejected_ids:
                rejected = dict(result)
                rejected["error"] = rejected.get("error") or "stage0_accept_without_category"
                await self.append(self.paths.stage0_rejected, rejected)
                self.resume.stage0_rejected_ids.add(rid)
            return

        if not from_resume or rid not in self.resume.stage0_accepted_ids:
            accepted_row = self.accepted_stage0_row(result, categories)
            await self.append(self.paths.stage0_accepted, accepted_row)
            self.resume.stage0_accepted_ids.add(rid)
        for category in categories:
            if not from_resume or rid not in self.resume.stage0_dataset_ids[category]:
                await self.append(self.paths.stage0_datasets[category], self.category_dataset_row(result, category, categories))
                self.resume.stage0_dataset_ids[category].add(rid)

        # Stage0 outputs are consumed by downstream phases directly in run()

    def accepted_stage0_row(self, result: Dict[str, Any], categories: List[str]) -> Dict[str, Any]:
        row = source_view(result)
        row.update({
            "row_id": result["row_id"],
            "problem_categories": [CATEGORIES[c]["label"] for c in categories],
            "task_type_top1": result["review"].get("top1_label", ""),
            "task_type_top2": result["review"].get("top2_label", ""),
            "primary_label_valid": True,
            "suggested_primary_label": result["review"].get("suggested_primary_label", ""),
        })
        return row

    def category_dataset_row(self, result: Dict[str, Any], category: str, categories: List[str]) -> Dict[str, Any]:
        row = self.accepted_stage0_row(result, categories)
        row["problem_category"] = CATEGORIES[category]["label"]
        row["problem_category_key"] = category
        return row

    # --- Pre-stage methods ---

    def evidence_quality_decision(self, review: Dict[str, Any]) -> Tuple[str, List[str]]:
        reasons: List[str] = []
        filters = self.filters
        if not review.get("is_valid", True):
            reasons.append("is_valid=false")
        if review.get("quality_score", 0) < filters.get("min_quality_score", 0):
            reasons.append(f"quality_score={review.get('quality_score')}<{filters.get('min_quality_score')}")
        if review.get("information_richness", 0) < filters.get("min_information_richness", 0):
            reasons.append(f"information_richness={review.get('information_richness')}<{filters.get('min_information_richness')}")
        if review.get("domain_professionalism", 0) < filters.get("min_domain_professionalism", 0):
            reasons.append(f"domain_professionalism={review.get('domain_professionalism')}<{filters.get('min_domain_professionalism')}")
        if filters.get("require_can_generate_questions") and not review.get("can_generate_questions", False):
            reasons.append("can_generate_questions=false")
        if filters.get("require_has_scenario") and not review.get("has_scenario", False):
            reasons.append("has_scenario=false")
        return ("ACCEPT" if not reasons else "REJECT", reasons)

    async def emit_evidence_quality_outputs(self, result: Dict[str, Any], from_resume: bool = False) -> None:
        rid = str(result["row_id"])
        decision = result.get("decision", "REJECT")
        if decision == "ACCEPT" and not result.get("error"):
            if not from_resume or rid not in self.resume.pre_evidence_quality_accepted_ids:
                accepted_row = dict(source_view(result))
                accepted_row["row_id"] = rid
                await self.append(self.paths.pre_evidence_quality_accepted, accepted_row)
                self.resume.pre_evidence_quality_accepted_ids.add(rid)
        else:
            if not from_resume or rid not in self.resume.pre_evidence_quality_rejected_ids:
                rejected = dict(result)
                rejected["source_row"] = source_view(result)
                await self.append(self.paths.pre_evidence_quality_rejected, rejected)
                self.resume.pre_evidence_quality_rejected_ids.add(rid)

    async def process_evidence_quality_one(self, idx: int, source_row: Dict[str, Any]) -> None:
        rid = row_id(source_row, idx)
        if self.resume.pre_evidence_quality_done(rid):
            stored = self.resume.pre_evidence_quality[rid]
            await self.emit_evidence_quality_outputs(stored, from_resume=True)
            self.stats["pre_evidence_quality_resume"] += 1
            return
        eq_row = dict(source_row)
        eq_row["evidence_text"] = str(source_row.get("evidence", ""))
        review, raw, error = await self.llm_review("pre_evidence_quality", self.pre_evidence_quality_prompt, eq_row)
        decision, reasons = self.evidence_quality_decision(review)
        result = {
            "row_index": idx,
            "row_id": rid,
            "source_row": source_row,
            "stage": "pre_evidence_quality",
            "model": self.config["models"]["pre_evidence_quality"],
            "decision": decision,
            "review": review,
            "error": error,
            "raw_output": raw,
            "reject_reasons": reasons,
        }
        await self.append(self.paths.pre_evidence_quality_reviews, result)
        self.resume.pre_evidence_quality[rid] = result
        await self.emit_evidence_quality_outputs(result)
        self.stats[f"pre_evidence_quality_{decision}"] += 1
        print(f"[pre_evidence_quality] {rid} {decision} {reasons}")

    async def emit_question_evidence_outputs(self, result: Dict[str, Any], from_resume: bool = False) -> None:
        rid = str(result["row_id"])
        decision = result.get("decision", "REJECT")
        if decision == "ACCEPT" and not result.get("error"):
            if not from_resume or rid not in self.resume.pre_question_evidence_accepted_ids:
                accepted_row = dict(source_view(result))
                accepted_row["row_id"] = rid
                await self.append(self.paths.pre_question_evidence_accepted, accepted_row)
                self.resume.pre_question_evidence_accepted_ids.add(rid)
        else:
            if not from_resume or rid not in self.resume.pre_question_evidence_rejected_ids:
                rejected = dict(result)
                rejected["source_row"] = source_view(result)
                await self.append(self.paths.pre_question_evidence_rejected, rejected)
                self.resume.pre_question_evidence_rejected_ids.add(rid)

    async def process_question_evidence_one(self, idx: int, source_row: Dict[str, Any]) -> None:
        rid = row_id(source_row, idx)
        if self.resume.pre_question_evidence_done(rid):
            stored = self.resume.pre_question_evidence[rid]
            await self.emit_question_evidence_outputs(stored, from_resume=True)
            self.stats["pre_question_evidence_resume"] += 1
            return
        qe_row = dict(source_row)
        qe_row["evidence"] = str(source_row.get("evidence", ""))
        review, raw, error = await self.llm_review("pre_question_evidence", self.pre_question_evidence_prompt, qe_row)
        decision = decision_of(review)
        result = {
            "row_index": idx,
            "row_id": rid,
            "source_row": source_row,
            "stage": "pre_question_evidence",
            "model": self.config["models"]["pre_question_evidence"],
            "decision": decision,
            "review": review,
            "error": error,
            "raw_output": raw,
        }
        await self.append(self.paths.pre_question_evidence_reviews, result)
        self.resume.pre_question_evidence[rid] = result
        await self.emit_question_evidence_outputs(result)
        self.stats[f"pre_question_evidence_{decision}"] += 1
        print(f"[pre_question_evidence] {rid} {decision}")

    async def emit_law_timeliness_outputs(self, result: Dict[str, Any], from_resume: bool = False) -> None:
        rid = str(result["row_id"])
        decision = result.get("decision", "REJECT")
        view = dict(source_view(result))
        view.update({
            "row_id": rid,
            "has_law_reference": result.get("has_law_reference", False),
            "law_title": result.get("law_title", ""),
            "publish_org": result.get("publish_org", ""),
            "timeliness": result.get("timeliness", ""),
            "decision": decision,
            "review": result.get("review", {}),
            "error": result.get("error", ""),
        })
        if decision == "ACCEPT" and not result.get("error"):
            if not from_resume or rid not in self.resume.law_timeliness_accepted_ids:
                await self.append(self.paths.law_timeliness_accepted, view)
                self.resume.law_timeliness_accepted_ids.add(rid)
        else:
            if not from_resume or rid not in self.resume.law_timeliness_rejected_ids:
                await self.append(self.paths.law_timeliness_rejected, view)
                self.resume.law_timeliness_rejected_ids.add(rid)

    async def process_law_timeliness_one(self, stage0_result: Dict[str, Any]) -> None:
        rid = str(stage0_result["row_id"])
        if self.resume.law_timeliness_done(rid):
            stored = self.resume.law_timeliness[rid]
            await self.emit_law_timeliness_outputs(stored, from_resume=True)
            self.stats["law_timeliness_resume"] += 1
            return
        source_row = source_view(stage0_result)
        lt_row = {"evidence": str(source_row.get("evidence", ""))}
        review, raw, error = await self.llm_review("law_timeliness", self.law_timeliness_prompt, lt_row, enable_web_search=True)
        has_law_reference = review.get("has_law_reference", False)
        if not has_law_reference:
            decision = "ACCEPT"
            timeliness = ""
        else:
            timeliness = review.get("timeliness", "")
            decision = "REJECT" if timeliness in ("已废止", "已废止/修改决定") else "ACCEPT"
        result = {
            "row_id": rid,
            "source_row": source_row,
            "stage": "law_timeliness",
            "model": self.config["models"]["law_timeliness"],
            "decision": decision,
            "has_law_reference": has_law_reference,
            "law_title": review.get("law_title", ""),
            "publish_org": review.get("publish_org", ""),
            "timeliness": timeliness,
            "review": review,
            "error": error,
            "raw_output": raw,
        }
        await self.append(self.paths.law_timeliness_reviews, result)
        self.resume.law_timeliness[rid] = result
        await self.emit_law_timeliness_outputs(result)
        self.stats[f"law_timeliness_{decision}"] += 1
        print(f"[law_timeliness] {rid} decision={decision} has_law={has_law_reference} timeliness={timeliness}")

    async def process_stage0_one(self, idx: int, source_row: Dict[str, Any]) -> None:
        rid = row_id(source_row, idx)
        if self.resume.stage0_done(rid):
            stored = self.resume.stage0[rid]
            await self.emit_stage0_outputs(stored, from_resume=True)
            self.stats["stage0_resume"] += 1
            return

        review, raw, error = await self.llm_review("stage0", self.stage0_prompt, source_row)
        result = {
            "row_index": idx,
            "row_id": rid,
            "source_row": source_row,
            "stage": "stage0",
            "model": self.stage0_model,
            "decision": decision_of(review),
            "categories": stage0_categories(review),
            "review": review,
            "error": error,
            "raw_output": raw,
        }
        await self.append(self.paths.stage0_reviews, result)
        self.resume.stage0[rid] = result
        await self.emit_stage0_outputs(result)
        self.stats[f"stage0_{result['decision']}"] += 1
        print(f"[stage0] {rid} {result['decision']} {result['categories']}")

    async def process_stage1_one(self, stage0_result: Dict[str, Any], category: str) -> None:
        rid = str(stage0_result["row_id"])
        if self.resume.stage1_done(rid, category):
            stored = self.resume.stage1[(rid, category)]
            if stored.get("error"):
                # Retry failed records
                print(f"[stage1] {rid} {category} retry due to error: {stored.get('error', '')[:60]}")
                pass
            else:
                view = self.stage1_view_row(stored)
                if stored.get("decision") == "ACCEPT":
                    if rid not in self.resume.stage1_accepted_ids[category]:
                        await self.append(self.paths.stage1_accepted[category], view)
                        self.resume.stage1_accepted_ids[category].add(rid)
                else:
                    if rid not in self.resume.stage1_rejected_ids[category]:
                        await self.append(self.paths.stage1_rejected[category], view)
                        self.resume.stage1_rejected_ids[category].add(rid)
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
        self.resume.stage1[(rid, category)] = result
        view = self.stage1_view_row(result)
        if decision == "ACCEPT" and not error:
            await self.append(self.paths.stage1_accepted[category], view)
            self.resume.stage1_accepted_ids[category].add(rid)
        else:
            await self.append(self.paths.stage1_rejected[category], view)
            self.resume.stage1_rejected_ids[category].add(rid)
        self.stats[f"stage1_{category}_{decision}"] += 1
        print(f"[stage1] {rid} {category} {decision}")

    def stage1_view_row(self, result: Dict[str, Any]) -> Dict[str, Any]:
        row = source_view(result)
        row.update({
            "row_id": result["row_id"],
            "problem_category": result["category_label"],
            "problem_category_key": result["category"],
            "decision": result["decision"],
            "review": result["review"],
            "error": result["error"],
        })
        return row

    async def run(self, input_path: Path) -> None:
        # === Phase 1: evidence_quality ===
        sem_eq = asyncio.Semaphore(int(self.config.get("concurrency", {}).get("pre_evidence_quality", 20)))
        tasks_eq = []
        for idx, row in enumerate(iter_input_rows(input_path)):
            if self.limit > 0 and idx >= self.limit:
                break

            async def wrapped_eq(i: int = idx, r: Dict[str, Any] = row) -> None:
                async with sem_eq:
                    rid = row_id(r, i)
                    if self.resume.pre_evidence_quality_done(rid):
                        stored = self.resume.pre_evidence_quality[rid]
                        await self.emit_evidence_quality_outputs(stored, from_resume=True)
                        self.stats["pre_evidence_quality_resume"] += 1
                    else:
                        await self.process_evidence_quality_one(i, r)

            tasks_eq.append(asyncio.create_task(wrapped_eq()))
        await asyncio.gather(*tasks_eq)

        # === Phase 2: question_evidence_validation ===
        sem_qe = asyncio.Semaphore(int(self.config.get("concurrency", {}).get("pre_question_evidence", 20)))
        tasks_qe = []
        for idx, row in enumerate(iter_input_rows(input_path)):
            if self.limit > 0 and idx >= self.limit:
                break

            async def wrapped_qe(i: int = idx, r: Dict[str, Any] = row) -> None:
                async with sem_qe:
                    rid = row_id(r, i)
                    if rid not in self.resume.pre_evidence_quality_accepted_ids:
                        return
                    if self.resume.pre_question_evidence_done(rid):
                        stored = self.resume.pre_question_evidence[rid]
                        await self.emit_question_evidence_outputs(stored, from_resume=True)
                        self.stats["pre_question_evidence_resume"] += 1
                    else:
                        await self.process_question_evidence_one(i, r)

            tasks_qe.append(asyncio.create_task(wrapped_qe()))
        await asyncio.gather(*tasks_qe)

        # === Phase 3: stage0 ===
        sem_s0 = asyncio.Semaphore(int(self.config.get("concurrency", {}).get("stage0", 20)))
        tasks_s0 = []
        for idx, row in enumerate(iter_input_rows(input_path)):
            if self.limit > 0 and idx >= self.limit:
                break

            async def wrapped_s0(i: int = idx, r: Dict[str, Any] = row) -> None:
                async with sem_s0:
                    rid = row_id(r, i)
                    if rid not in self.resume.pre_question_evidence_accepted_ids:
                        return
                    if self.resume.stage0_done(rid):
                        stored = self.resume.stage0[rid]
                        await self.emit_stage0_outputs(stored, from_resume=True)
                        self.stats["stage0_resume"] += 1
                    else:
                        await self.process_stage0_one(i, r)

            tasks_s0.append(asyncio.create_task(wrapped_s0()))
        await asyncio.gather(*tasks_s0)

        # Collect stage0 accepted results for downstream
        stage0_accepted: List[Dict[str, Any]] = []
        for row in iter_jsonl(self.paths.stage0_reviews) or []:
            rid = str(row.get("row_id", ""))
            if rid in self.resume.stage0_accepted_ids:
                stage0_accepted.append(row)

        # === Phase 4: law_timeliness (only compliance_safety types) ===
        sem_lt = asyncio.Semaphore(int(self.config.get("concurrency", {}).get("law_timeliness", 20)))
        tasks_lt = []
        for stage0_result in stage0_accepted:
            rid = str(stage0_result["row_id"])
            categories = stage0_result.get("categories") or stage0_categories(stage0_result.get("review", {}))
            if "compliance_safety" not in categories:
                continue
            if self.resume.law_timeliness_done(rid):
                stored = self.resume.law_timeliness[rid]
                await self.emit_law_timeliness_outputs(stored, from_resume=True)
                self.stats["law_timeliness_resume"] += 1
                continue

            async def wrapped_lt(r: Dict[str, Any] = stage0_result) -> None:
                async with sem_lt:
                    await self.process_law_timeliness_one(r)

            tasks_lt.append(asyncio.create_task(wrapped_lt()))
        await asyncio.gather(*tasks_lt)

        # === Phase 5: stage1 ===
        sem_s1 = asyncio.Semaphore(int(self.config.get("concurrency", {}).get("stage1", 20)))
        tasks_s1 = []
        for stage0_result in stage0_accepted:
            rid = str(stage0_result["row_id"])
            categories = stage0_result.get("categories") or stage0_categories(stage0_result.get("review", {}))
            for category in categories:
                if category == "compliance_safety" and rid in self.resume.law_timeliness_rejected_ids:
                    continue

                async def wrapped_s1(r: Dict[str, Any] = stage0_result, c: str = category) -> None:
                    async with sem_s1:
                        await self.process_stage1_one(r, c)

                tasks_s1.append(asyncio.create_task(wrapped_s1()))
        await asyncio.gather(*tasks_s1)
        self.integrate_outputs()

    def integrate_outputs(self) -> None:
        accepted_by_row: Dict[str, Dict[str, Any]] = {}
        rejected_reviews: List[Dict[str, Any]] = []
        stage1_seen_by_row: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for category, path in self.paths.stage1_reviews.items():
            for review in iter_jsonl(path) or []:
                rid = str(review.get("row_id", ""))
                stage1_seen_by_row[rid].append(review)
                if review.get("decision") == "ACCEPT" and not review.get("error"):
                    if rid not in self.resume.stage1_accepted_ids[category]:
                        append_jsonl(self.paths.stage1_accepted[category], self.stage1_view_row(review))
                        self.resume.stage1_accepted_ids[category].add(rid)
                    entry = accepted_by_row.setdefault(rid, {
                        "source_row": source_view(review),
                        "accepted_categories": [],
                        "stage1_reviews": {},
                    })
                    if category not in entry["accepted_categories"]:
                        entry["accepted_categories"].append(category)
                    entry["stage1_reviews"][category] = review.get("review", {})
                else:
                    if rid not in self.resume.stage1_rejected_ids[category]:
                        append_jsonl(self.paths.stage1_rejected[category], self.stage1_view_row(review))
                        self.resume.stage1_rejected_ids[category].add(rid)
                    rejected_reviews.append(review)

        self.paths.final_accepted.parent.mkdir(parents=True, exist_ok=True)
        with self.paths.final_accepted.open("w", encoding="utf-8") as f:
            for rid, entry in accepted_by_row.items():
                row = dict(entry["source_row"])
                cats = entry["accepted_categories"]
                row.update({
                    "row_id": rid,
                    "problem_categories": [CATEGORIES[c]["label"] for c in cats],
                    "problem_category_keys": cats,
                    "stage1_reviews": entry["stage1_reviews"],
                })
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

        stage0_rejects = list(iter_jsonl(self.paths.stage0_rejected) or [])
        law_timeliness_rejects = list(iter_jsonl(self.paths.law_timeliness_rejected) or [])
        with self.paths.final_rejected.open("w", encoding="utf-8") as f:
            for row in stage0_rejects:
                out = dict(row)
                out["reject_stage"] = "stage0"
                f.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
            for row in law_timeliness_rejects:
                out = dict(row)
                out["reject_stage"] = "law_timeliness"
                f.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
            for row in rejected_reviews:
                rid = str(row.get("row_id", ""))
                if rid in accepted_by_row:
                    # It failed one label but survived another; keep it out of final rejected.
                    continue
                out = dict(row)
                out["reject_stage"] = "stage1"
                f.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")

        summary = {
            "pre_evidence_quality_reviews": len(list(iter_jsonl(self.paths.pre_evidence_quality_reviews) or [])),
            "pre_evidence_quality_accepted": len(list(iter_jsonl(self.paths.pre_evidence_quality_accepted) or [])),
            "pre_evidence_quality_rejected": len(list(iter_jsonl(self.paths.pre_evidence_quality_rejected) or [])),
            "pre_question_evidence_reviews": len(list(iter_jsonl(self.paths.pre_question_evidence_reviews) or [])),
            "pre_question_evidence_accepted": len(list(iter_jsonl(self.paths.pre_question_evidence_accepted) or [])),
            "pre_question_evidence_rejected": len(list(iter_jsonl(self.paths.pre_question_evidence_rejected) or [])),
            "law_timeliness_reviews": len(list(iter_jsonl(self.paths.law_timeliness_reviews) or [])),
            "law_timeliness_accepted": len(list(iter_jsonl(self.paths.law_timeliness_accepted) or [])),
            "law_timeliness_rejected": len(list(iter_jsonl(self.paths.law_timeliness_rejected) or [])),
            "stage0_reviews": len(list(iter_jsonl(self.paths.stage0_reviews) or [])),
            "stage0_accepted_rows": len(list(iter_jsonl(self.paths.stage0_accepted) or [])),
            "stage0_rejected_rows": len(stage0_rejects),
            "stage1_review_counts": {
                category: len(list(iter_jsonl(path) or []))
                for category, path in self.paths.stage1_reviews.items()
            },
            "final_accepted_dedup_rows": len(accepted_by_row),
            "final_rejected_rows": sum(1 for _ in iter_jsonl(self.paths.final_rejected) or []),
            "final_category_distribution": dict(Counter(
                CATEGORIES[c]["label"]
                for entry in accepted_by_row.values()
                for c in entry["accepted_categories"]
            )),
        }
        write_json(self.paths.final_summary, summary)
        print("[final] integrated outputs")
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming question classification + per-category acceptance pipeline.")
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
