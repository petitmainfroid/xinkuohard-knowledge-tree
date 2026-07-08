from __future__ import annotations

import argparse
import glob
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_CARD_GLOB = "knowledge_tree/cards/*.jsonl"
DEFAULT_INDEX_PATH = "knowledge_tree/index/supply_chain_seed_index.json"

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "if",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}

ZH_QUERY_EXPANSIONS = {
    "采购": ["procurement", "purchase", "purchasing", "sourcing"],
    "供应商": ["supplier"],
    "报价": ["quotation", "quote"],
    "发票": ["invoice"],
    "订单": ["order", "purchase_order"],
    "库存": ["inventory", "stock"],
    "补货": ["replenishment", "reorder"],
    "安全库存": ["safety_stock"],
    "再订货": ["reorder"],
    "预测": ["forecast", "forecasting"],
    "需求": ["demand"],
    "计划": ["planning", "plan"],
    "产能": ["capacity"],
    "仓库": ["warehouse", "warehousing"],
    "拣货": ["picking"],
    "盘点": ["cycle_count"],
    "物流": ["logistics"],
    "运输": ["transportation", "freight"],
    "运费": ["freight", "transport_cost"],
    "空运": ["air_freight"],
    "时效": ["deadline", "transit_time", "delivery"],
    "交付": ["delivery"],
    "准时": ["on_time"],
    "合规": ["compliance"],
    "风控": ["risk"],
    "风险": ["risk"],
    "放行": ["release"],
    "许可证": ["license"],
    "制裁": ["restricted_party", "screening"],
    "成本": ["cost"],
    "到岸": ["landed_cost"],
    "权重": ["weighted", "weight"],
    "评分": ["score", "scoring"],
}


def tokenize(text: str) -> list[str]:
    """Tokenize mixed English/Chinese text without external dependencies."""
    text = text.lower()
    ascii_terms = [term for term in re.findall(r"[a-z0-9_]+", text) if term not in STOPWORDS]
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    cjk_bigrams = [a + b for a, b in zip(cjk_chars, cjk_chars[1:])]
    expansion_terms: list[str] = []
    for phrase, terms in ZH_QUERY_EXPANSIONS.items():
        if phrase in text:
            expansion_terms.extend(terms)
    return ascii_terms + cjk_chars + cjk_bigrams + expansion_terms


def card_text(card: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in [
        "knowledge_id",
        "domain",
        "process",
        "scenario",
        "rule_text",
        "answer_logic",
    ]:
        value = card.get(key)
        if value:
            parts.append(str(value))
    for item in card.get("role_context", []):
        parts.append(str(item))
    for item in card.get("required_parameters", []):
        if isinstance(item, dict):
            parts.append(str(item.get("name", "")))
            parts.append(str(item.get("description", "")))
            parts.append(str(item.get("unit", "")))
    for key in ["exceptions", "question_constraints", "difficulty_hooks", "tags"]:
        for item in card.get(key, []):
            parts.append(str(item))
    return "\n".join(part for part in parts if part)


def load_cards(patterns: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    cards: list[dict[str, Any]] = []
    files: list[str] = []
    seen_ids: set[str] = set()
    for pattern in patterns:
        for path_text in sorted(glob.glob(pattern)):
            path = Path(path_text)
            files.append(path.as_posix())
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                card = json.loads(line)
                knowledge_id = str(card.get("knowledge_id", ""))
                if not knowledge_id:
                    raise ValueError(f"{path}:{line_no} missing knowledge_id")
                if knowledge_id in seen_ids:
                    raise ValueError(f"{path}:{line_no} duplicate knowledge_id {knowledge_id}")
                seen_ids.add(knowledge_id)
                card["_source_file"] = path.as_posix()
                card["_source_line"] = line_no
                cards.append(card)
    if not cards:
        raise ValueError(f"No knowledge cards found for patterns: {patterns}")
    return cards, files


def build_index(cards: list[dict[str, Any]], source_files: list[str]) -> dict[str, Any]:
    docs: list[dict[str, Any]] = []
    document_frequency: dict[str, int] = defaultdict(int)
    total_length = 0

    for card in cards:
        tokens = tokenize(card_text(card))
        tf = Counter(tokens)
        total_length += len(tokens)
        for token in tf:
            document_frequency[token] += 1
        docs.append(
            {
                "knowledge_id": card["knowledge_id"],
                "domain": card.get("domain", ""),
                "process": card.get("process", ""),
                "scenario": card.get("scenario", ""),
                "tags": card.get("tags", []),
                "source_file": card.get("_source_file", ""),
                "source_line": card.get("_source_line", 0),
                "length": len(tokens),
                "term_frequency": dict(sorted(tf.items())),
                "card": {k: v for k, v in card.items() if not k.startswith("_")},
            }
        )

    return {
        "version": "1.0.0",
        "algorithm": "bm25_lexical_baseline",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source_files": source_files,
        "doc_count": len(docs),
        "avg_doc_length": total_length / len(docs),
        "document_frequency": dict(sorted(document_frequency.items())),
        "documents": docs,
    }


def bm25_score(
    query_terms: list[str],
    doc: dict[str, Any],
    document_frequency: dict[str, int],
    doc_count: int,
    avg_doc_length: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[float, list[dict[str, Any]]]:
    tf = doc["term_frequency"]
    doc_length = max(float(doc["length"]), 1.0)
    avgdl = max(float(avg_doc_length), 1.0)
    score = 0.0
    matches: list[dict[str, Any]] = []
    for term in sorted(set(query_terms)):
        term_tf = int(tf.get(term, 0))
        if term_tf <= 0:
            continue
        df = int(document_frequency.get(term, 0))
        idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
        denom = term_tf + k1 * (1 - b + b * doc_length / avgdl)
        contribution = idf * (term_tf * (k1 + 1)) / denom
        score += contribution
        matches.append(
            {
                "term": term,
                "tf": term_tf,
                "df": df,
                "score": round(contribution, 6),
            }
        )
    return score, matches


def query_index(index: dict[str, Any], query: str, top_k: int) -> list[dict[str, Any]]:
    query_terms = tokenize(query)
    results: list[dict[str, Any]] = []
    for doc in index["documents"]:
        score, matches = bm25_score(
            query_terms=query_terms,
            doc=doc,
            document_frequency=index["document_frequency"],
            doc_count=index["doc_count"],
            avg_doc_length=index["avg_doc_length"],
        )
        if score <= 0:
            continue
        results.append(
            {
                "knowledge_id": doc["knowledge_id"],
                "domain": doc["domain"],
                "process": doc["process"],
                "scenario": doc["scenario"],
                "score": round(score, 6),
                "matched_terms": matches[:20],
                "card": doc["card"],
            }
        )
    results.sort(key=lambda item: (-item["score"], item["knowledge_id"]))
    return results[:top_k]


def command_build(args: argparse.Namespace) -> int:
    cards, source_files = load_cards(args.cards)
    index = build_index(cards, source_files)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": out_path.as_posix(), "doc_count": index["doc_count"]}, ensure_ascii=False))
    return 0


def command_query(args: argparse.Namespace) -> int:
    index = json.loads(Path(args.index).read_text(encoding="utf-8"))
    results = query_index(index, args.query, args.top_k)
    payload = {
        "query": args.query,
        "top_k": args.top_k,
        "result_count": len(results),
        "results": results,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and query the local supply-chain knowledge index.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="Build a deterministic lexical index from knowledge-card JSONL.")
    build.add_argument("--cards", action="append", default=[DEFAULT_CARD_GLOB], help="Glob for knowledge-card JSONL files.")
    build.add_argument("--out", default=DEFAULT_INDEX_PATH, help="Output index JSON path.")
    build.set_defaults(func=command_build)

    query = subparsers.add_parser("query", help="Query a built index and print retrieval diagnostics.")
    query.add_argument("query", help="Natural-language query text.")
    query.add_argument("--index", default=DEFAULT_INDEX_PATH, help="Input index JSON path.")
    query.add_argument("--top-k", type=int, default=5, help="Number of cards to return.")
    query.set_defaults(func=command_query)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
