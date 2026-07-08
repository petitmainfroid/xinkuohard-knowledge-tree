from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .knowledge_index import (
        DEFAULT_CARD_GLOB,
        DEFAULT_INDEX_PATH,
        build_index,
        load_cards,
        query_index,
    )
except ImportError:
    from knowledge_index import (
        DEFAULT_CARD_GLOB,
        DEFAULT_INDEX_PATH,
        build_index,
        load_cards,
        query_index,
    )


TOOL_NAME = "retrieve_supply_chain_knowledge"


def ensure_index(index_path: str = DEFAULT_INDEX_PATH, card_patterns: list[str] | None = None) -> dict[str, Any]:
    path = Path(index_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    cards, source_files = load_cards(card_patterns or [DEFAULT_CARD_GLOB])
    index = build_index(cards, source_files)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


def compact_card(result: dict[str, Any]) -> dict[str, Any]:
    card = result["card"]
    return {
        "knowledge_id": card["knowledge_id"],
        "score": result["score"],
        "domain": card.get("domain", ""),
        "process": card.get("process", ""),
        "scenario": card.get("scenario", ""),
        "role_context": card.get("role_context", []),
        "rule_text": card.get("rule_text", ""),
        "required_parameters": card.get("required_parameters", []),
        "exceptions": card.get("exceptions", []),
        "answer_logic": card.get("answer_logic", ""),
        "question_constraints": card.get("question_constraints", []),
        "difficulty_hooks": card.get("difficulty_hooks", []),
        "tags": card.get("tags", []),
    }


def retrieve_knowledge_pack(
    query: str,
    top_k: int = 5,
    index_path: str = DEFAULT_INDEX_PATH,
    card_patterns: list[str] | None = None,
) -> dict[str, Any]:
    index = ensure_index(index_path=index_path, card_patterns=card_patterns)
    results = query_index(index, query, top_k)
    cards = [compact_card(result) for result in results]
    diagnostics = [
        {
            "knowledge_id": result["knowledge_id"],
            "score": result["score"],
            "matched_terms": result.get("matched_terms", []),
        }
        for result in results
    ]
    return {
        "tool_name": TOOL_NAME,
        "query": query,
        "top_k": top_k,
        "index_path": index_path,
        "cards": cards,
        "diagnostics": diagnostics,
    }


def format_prompt_block(pack: dict[str, Any]) -> str:
    lines = [
        "SUPPLY_CHAIN_KNOWLEDGE_PACK",
        f"query: {pack['query']}",
        "instruction: Use only these knowledge cards as the domain standard. If a required parameter is missing, the generated or evaluated question is not complete.",
        "",
    ]
    for index, card in enumerate(pack["cards"], 1):
        lines.append(f"[{index}] {card['knowledge_id']} score={card['score']}")
        lines.append(f"domain: {card['domain']}")
        lines.append(f"process: {card['process']}")
        lines.append(f"scenario: {card['scenario']}")
        lines.append(f"rule: {card['rule_text']}")
        lines.append("required_parameters:")
        for param in card.get("required_parameters", []):
            name = param.get("name", "")
            description = param.get("description", "")
            unit = param.get("unit", "")
            suffix = f" ({unit})" if unit else ""
            lines.append(f"- {name}{suffix}: {description}")
        if card.get("exceptions"):
            lines.append("exceptions:")
            for item in card["exceptions"]:
                lines.append(f"- {item}")
        lines.append(f"answer_logic: {card['answer_logic']}")
        lines.append("question_constraints:")
        for item in card.get("question_constraints", []):
            lines.append(f"- {item}")
        if card.get("difficulty_hooks"):
            lines.append("difficulty_hooks:")
            for item in card["difficulty_hooks"]:
                lines.append(f"- {item}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def command_retrieve(args: argparse.Namespace) -> int:
    pack = retrieve_knowledge_pack(
        query=args.query,
        top_k=args.top_k,
        index_path=args.index,
        card_patterns=args.cards,
    )
    if args.format == "prompt":
        print(format_prompt_block(pack))
    else:
        print(json.dumps(pack, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retrieve compact supply-chain knowledge packs for generation and DeepSeek validation."
    )
    parser.add_argument("--query", required=True, help="Seed question, error type, role description, or scenario.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of knowledge cards to retrieve.")
    parser.add_argument("--index", default=DEFAULT_INDEX_PATH, help="Knowledge index path.")
    parser.add_argument("--cards", action="append", default=None, help="Card JSONL glob used only when the index is missing.")
    parser.add_argument("--format", choices=["json", "prompt"], default="json", help="Output format.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return command_retrieve(args)


if __name__ == "__main__":
    raise SystemExit(main())
