"""Objective-question routing and strict answer matching helpers."""
from __future__ import annotations

import re
from typing import Any


QUESTION_TYPE_SYSTEM_PROMPT = """你是题型分流器和客观题答案抽取器。
客观题包括选择题、多选题、判断题，以及要求判断 A/B/C/D 陈述正确或错误的题目。
非客观题包括开放问答、分析题、需要长文本解释且没有固定选项或固定正误集合的题目。

如果是客观题，你必须分别从 GPT5-5 标准答案和 Qwen 模型答案中抽取最终答案。
答案字段只能包含大写字母 A/B/C/D，多个字母必须按 ABCD 顺序排列，不能有逗号、空格、解释、正误标记或其他文字。
如果无法明确抽取答案，输出空字符串 ""。

判断题按以下规则抽取答案：
1. 单句正误判断题：陈述正确/对/是时输出 "A"，陈述错误/错/否时输出 "B"。
2. A-D 多陈述正误判断题：如果题目要求找正确陈述，输出所有正确陈述的字母；如果题目要求找错误陈述，输出所有错误陈述的字母。必须按 ABCD 顺序输出，例如 "ABD"。
3. 带计算、规则校验、路径/动作可行性判断的 A-D 陈述题，也按第 2 条处理，只输出满足题目要求的 A-D 字母。
4. 候选方案、路径、动作、资源分配等题目如果存在固定 A-D 候选项，按单选或多选客观题处理，输出被选择的字母。

只输出合法 JSON，不要输出 JSON 之外的任何内容。
JSON 格式：
{
  "question_form": "选择题|判断题|问答题|其他",
  "is_objective": true,
  "objective_kind": "choice|true_false|multi_select|unknown",
  "standard_answer": "AC",
  "model_answer": "A",
  "confidence": 0.0,
  "reason": "简短说明"
}
非客观题或无法抽取答案时，standard_answer 和 model_answer 必须填 ""。
"""

QUESTION_TYPE_SYSTEM_PROMPT = """
You are the DeepSeek question-type router and objective-answer extractor.

Classify each Chinese question into exactly one of these pipeline forms:
- "\u5224\u65ad\u9898": true/false or statement-judgement tasks. This includes
  questions asking whether one statement is correct/incorrect, and questions
  asking whether A/B/C/D statements are correct or wrong.
- "\u9009\u62e9\u9898": fixed candidate-option tasks where A/B/C/D are competing
  choices, paths, plans, actions, numbers, or resources to select from. Do not
  use this label merely because A/B/C/D statements are being judged as true or
  false.
- "\u95ee\u7b54\u9898": open-ended QA, calculation, extraction, explanation,
  generation, sorting, or JSON/table construction without a fixed option set.
- "\u5176\u4ed6": only if none of the above applies.

Set is_objective=true only for "\u5224\u65ad\u9898" or "\u9009\u62e9\u9898".
For objective_kind:
- "\u5224\u65ad\u9898" -> "true_false"
- single-choice "\u9009\u62e9\u9898" -> "choice"
- multi-select "\u9009\u62e9\u9898" -> "multi_select"
- otherwise -> "unknown"

If is_objective=true, extract final canonical answers from the GPT5-5 standard
answer and the Qwen model answer. standard_answer/model_answer may contain only
uppercase A/B/C/D letters sorted as ABCD, with no commas, spaces, explanation,
or correctness markers. If no clear answer can be extracted, use "".

For "\u5224\u65ad\u9898":
1. Single true/false statement: correct/true/yes -> "A"; wrong/false/no -> "B".
2. A-D statement judgement: if the question asks for correct statements, output
   all correct statement letters; if it asks for wrong statements, output all
   wrong statement letters. Sort as ABCD.

Return only one valid JSON object:
{
  "question_form": "\u9009\u62e9\u9898|\u5224\u65ad\u9898|\u95ee\u7b54\u9898|\u5176\u4ed6",
  "is_objective": true,
  "objective_kind": "choice|true_false|multi_select|unknown",
  "standard_answer": "AC",
  "model_answer": "A",
  "confidence": 0.0,
  "reason": "brief reason"
}
"""

OBJECTIVE_KINDS = {"choice", "true_false", "multi_select", "unknown"}
TRUE_WORDS = {"正确", "对", "是", "true", "yes", "y"}
FALSE_WORDS = {"错误", "错", "否", "false", "no", "n"}
GENERIC_OPTION_WORDS = {"方案", "路径", "动作", "选项", "陈述", "说法", "表述"}


def get_gt_answer(record: dict[str, Any]) -> str:
    for key in ("gpt5_5", "gpt5-5", "gemini"):
        value = record.get(key, {})
        if isinstance(value, dict) and value.get("answer"):
            return str(value.get("answer", "") or "")
    return str(record.get("gpt5_5_answer", "") or "")


def build_question_type_prompt(record: dict[str, Any]) -> list[dict[str, str]]:
    metadata_form = (
        record.get("question_form")
        or record.get("process_data", {}).get("question_generation", {}).get("question_form")
        or ""
    )
    gt_answer = get_gt_answer(record)
    qwen_answer = str(record.get("qwen", {}).get("answer", "") or "")
    content = f"""请判断下面题目的题型，并按系统提示词输出 JSON。

已知元数据 question_form: {metadata_form}

### 题目
{record.get("question", "")}

### GPT5-5 标准答案（standard_answer 来源）
{gt_answer}

### Qwen 模型答案（model_answer 来源）
{qwen_answer}
"""
    return [{"role": "user", "content": content}]


def normalize_extracted_answer_letters(value: Any) -> str:
    text = _prepare_answer_text(str(value or "")).upper()
    if not text:
        return ""
    compact = re.sub(r"[\s、,，/和及与;；]+", "", text)
    compact = re.sub(r"^(答案|最终答案|正确答案|选项|选择|为|是|:|：)+", "", compact)
    if not re.fullmatch(r"[A-D]*", compact):
        return ""
    return "".join(letter for letter in "ABCD" if letter in compact)


def normalize_question_type(parsed: dict[str, Any], raw: str = "") -> dict[str, Any]:
    question_form = str(parsed.get("question_form", "")).strip()
    question_form_map = {
        "true_false": "\u5224\u65ad\u9898",
        "judgement": "\u5224\u65ad\u9898",
        "judgment": "\u5224\u65ad\u9898",
        "statement_judgement": "\u5224\u65ad\u9898",
        "statement_judgment": "\u5224\u65ad\u9898",
        "multiple_choice": "\u9009\u62e9\u9898",
        "single_choice": "\u9009\u62e9\u9898",
        "choice": "\u9009\u62e9\u9898",
        "subjective": "\u95ee\u7b54\u9898",
        "qa": "\u95ee\u7b54\u9898",
        "open_ended": "\u95ee\u7b54\u9898",
        "other": "\u5176\u4ed6",
    }
    normalized_form = question_form_map.get(question_form.lower(), question_form)

    objective_kind = str(parsed.get("objective_kind", "unknown")).strip().lower()
    objective_kind = objective_kind.replace("-", "_")
    if objective_kind in {"single_choice", "multiple_choice"}:
        objective_kind = "choice" if objective_kind == "single_choice" else "multi_select"
    if objective_kind not in OBJECTIVE_KINDS:
        objective_kind = "unknown"

    raw_is_objective = parsed.get(
        "is_objective",
        normalized_form in {"\u5224\u65ad\u9898", "\u9009\u62e9\u9898"},
    )
    if isinstance(raw_is_objective, bool):
        is_objective = raw_is_objective
    else:
        is_objective = str(raw_is_objective).strip().lower() in {"1", "true", "yes", "y", "是"}

    try:
        confidence = float(parsed.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0

    answer_extraction_present = "standard_answer" in parsed or "model_answer" in parsed

    return {
        "question_form": normalized_form,
        "is_objective": is_objective,
        "objective_kind": objective_kind,
        "standard_answer": normalize_extracted_answer_letters(parsed.get("standard_answer", "")),
        "model_answer": normalize_extracted_answer_letters(parsed.get("model_answer", "")),
        "answer_extraction_present": answer_extraction_present,
        "confidence": max(0.0, min(1.0, confidence)),
        "reason": str(parsed.get("reason", "")).strip(),
        "raw": raw,
        "error": "",
    }


def failed_question_type(error: str) -> dict[str, Any]:
    return {
        "question_form": "",
        "is_objective": False,
        "objective_kind": "unknown",
        "standard_answer": "",
        "model_answer": "",
        "answer_extraction_present": False,
        "confidence": 0.0,
        "reason": "",
        "raw": "",
        "error": error,
    }


def build_objective_answer_extraction(
    record: dict[str, Any],
    type_judgement: dict[str, Any],
    gt: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    return {
        "extractor": "deepseek_question_type_classification",
        "question_form": type_judgement.get("question_form", ""),
        "objective_kind": type_judgement.get("objective_kind", "unknown"),
        "gt_answer_source": "gpt5_5.answer",
        "model_answer_source": "qwen.answer",
        "gt_answer_raw": get_gt_answer(record),
        "model_answer_raw": str(record.get("qwen", {}).get("answer", "") or ""),
        "standard_answer_extracted": str(type_judgement.get("standard_answer", "") or ""),
        "model_answer_extracted": str(type_judgement.get("model_answer", "") or ""),
        "standard_answer_canonical": str(gt or ""),
        "model_answer_canonical": str(model or ""),
        "answer_extraction_present": bool(type_judgement.get("answer_extraction_present")),
        "confidence": type_judgement.get("confidence", 0.0),
        "reason": type_judgement.get("reason", ""),
        "error": type_judgement.get("error", ""),
    }


def normalize_objective_answer(
    answer: str,
    objective_kind: str = "unknown",
    question: str = "",
) -> str | None:
    text = _prepare_answer_text(answer)
    if not text:
        return None

    judgement = _extract_statement_judgements(text)
    if judgement:
        return judgement

    if objective_kind == "true_false":
        tf = _extract_true_false(text)
        if tf:
            return tf

    mapped_choices = _extract_choices_by_option_text(text, question)
    if mapped_choices:
        return "".join(sorted(set(mapped_choices)))

    choices = _extract_choice_letters(text)
    if choices:
        return "".join(sorted(set(choices)))

    tf = _extract_true_false(text)
    if tf:
        return tf
    return None


def build_strict_objective_judgement(
    record: dict[str, Any],
    type_judgement: dict[str, Any],
    threshold: int,
) -> dict[str, Any]:
    objective_kind = str(type_judgement.get("objective_kind", "unknown"))
    gt_raw = get_gt_answer(record)
    model_raw = str(record.get("qwen", {}).get("answer", "") or "")
    question = str(record.get("question", "") or "")
    if type_judgement.get("answer_extraction_present"):
        gt = str(type_judgement.get("standard_answer", "") or "")
        model = str(type_judgement.get("model_answer", "") or "")
    else:
        gt = normalize_objective_answer(gt_raw, objective_kind, question=question)
        model = normalize_objective_answer(model_raw, objective_kind, question=question)

    if not gt:
        extraction = build_objective_answer_extraction(record, type_judgement, gt or "", model or "")
        return {
            **record,
            "question_type_judgement": type_judgement,
            "objective_answer_extraction": {
                **extraction,
                "match": False,
                "error": "standard_answer_extract_failed",
            },
            "quality_gap_judgement": {
                "gemini_score": 0,
                "qwen_score": 0,
                "score_diff": 0,
                "difficulty": "unknown",
                "large_difference": False,
                "winner": "tie",
                "pairwise_analysis": {},
                "dimension_analysis": {},
                "reason": "Could not extract standard objective answer from GPT5-5 answer.",
                "raw": "",
                "error": "standard_answer_extract_failed",
                "quality_score": 0.0,
                "judge_method": "strict_objective_match",
                "gt_answer_source": "gpt5_5.answer",
                "model_answer_source": "qwen.answer",
                "standard_answer": "",
                "model_answer_canonical": model or "",
                "objective_answer_extraction": {
                    **extraction,
                    "match": False,
                    "error": "standard_answer_extract_failed",
                },
            },
        }

    matched = model == gt
    gemini_score = 100
    qwen_score = 100 if matched else 0
    score_diff = abs(gemini_score - qwen_score)
    judgement = {
        "gemini_score": gemini_score,
        "qwen_score": qwen_score,
        "score_diff": score_diff,
        "difficulty": "hard" if score_diff >= threshold else "easy",
        "large_difference": score_diff >= threshold,
        "winner": "tie" if matched else "gemini",
        "pairwise_analysis": {},
        "dimension_analysis": {},
        "reason": (
            "Objective answer matched exactly after canonicalization."
            if matched
            else "Objective answer did not exactly match the standard answer after canonicalization."
        ),
        "raw": "",
        "error": "",
        "quality_score": float(score_diff),
        "judge_method": "strict_objective_match",
        "gt_answer_source": "gpt5_5.answer",
        "model_answer_source": "qwen.answer",
        "standard_answer": gt,
        "model_answer_canonical": model or "",
        "question_form": type_judgement.get("question_form", ""),
        "objective_kind": objective_kind,
    }
    extraction = build_objective_answer_extraction(record, type_judgement, gt, model or "")
    extraction["match"] = matched
    judgement["objective_answer_extraction"] = extraction
    if not model:
        judgement["answer_warnings"] = ["qwen_answer_warning=objective_answer_extract_failed"]

    return {
        **record,
        "question_type_judgement": type_judgement,
        "objective_answer_extraction": extraction,
        "quality_gap_judgement": judgement,
    }


def _prepare_answer_text(answer: str) -> str:
    text = str(answer or "").strip()
    if not text:
        return ""
    text = text.replace("Ａ", "A").replace("Ｂ", "B").replace("Ｃ", "C").replace("Ｄ", "D")
    text = text.replace("（", "(").replace("）", ")")
    text = re.sub(r"\s+", " ", text)
    return text


def _extract_statement_judgements(text: str) -> str | None:
    normalized = text.upper()
    values: dict[str, str] = {}
    grouped = re.finditer(
        r"([A-D](?:\s*[、,，/和及与]\s*[A-D])*)\s*(正确|错误|对|错|是|否|TRUE|FALSE)",
        normalized,
    )
    for match in grouped:
        value = _truth_value(match.group(2))
        if value is None:
            continue
        for letter in re.findall(r"[A-D]", match.group(1)):
            values[letter] = value

    direct = re.finditer(r"([A-D])\s*[.。:：、\-]?\s*(正确|错误|对|错|是|否|TRUE|FALSE)", normalized)
    for match in direct:
        value = _truth_value(match.group(2))
        if value is not None:
            values[match.group(1)] = value

    if not values:
        return None
    return ";".join(f"{letter}={values[letter]}" for letter in sorted(values))


def _extract_choice_letters(text: str) -> list[str]:
    normalized = text.upper()
    answer_match = re.search(r"(?:答案|最终答案|正确答案|选择|选项)\s*(?:是|为|:|：)?\s*([A-D](?:\s*[、,，/和及与]\s*[A-D])*)", normalized)
    if answer_match:
        return re.findall(r"[A-D]", answer_match.group(1))

    head = normalized[:80]
    head_letters = re.findall(r"(?<![A-Z])([A-D])(?![A-Z])", head)
    if head_letters:
        return head_letters

    return re.findall(r"(?<![A-Z])([A-D])(?![A-Z])", normalized)


def _extract_choices_by_option_text(text: str, question: str) -> list[str]:
    if not question:
        return []
    choices: list[str] = []
    for letter, option_text in _iter_question_options(question):
        candidates = _option_text_candidates(option_text)
        if any(candidate and candidate in text for candidate in candidates):
            choices.append(letter)
    return choices


def _iter_question_options(question: str) -> list[tuple[str, str]]:
    normalized = question.replace("Ａ", "A").replace("Ｂ", "B").replace("Ｃ", "C").replace("Ｄ", "D")
    pattern = re.compile(r"(?:^|\n)\s*([A-D])[\.\、．]\s*([^\n]+)")
    return [(match.group(1), match.group(2).strip()) for match in pattern.finditer(normalized)]


def _option_text_candidates(option_text: str) -> list[str]:
    head = re.split(r"[：:，,；;。]", option_text, maxsplit=1)[0].strip()
    candidates = []
    if len(head) >= 2:
        candidates.append(head)
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]*|[\u4e00-\u9fff]{2,}", head)
    candidates.extend(word for word in words if len(word) >= 2 and word not in GENERIC_OPTION_WORDS)
    return sorted(set(candidates), key=len, reverse=True)


def _extract_true_false(text: str) -> str | None:
    lowered = text.lower()
    if re.search(r"\bA\b", text.upper()):
        return "A"
    if re.search(r"\bB\b", text.upper()):
        return "B"
    if re.search(r"不正确|不对|错误|错|否", text) or re.search(r"\b(false|no|n)\b", lowered):
        return "B"
    if re.search(r"正确|对|是", text) or re.search(r"\b(true|yes|y)\b", lowered):
        return "A"
    for word in FALSE_WORDS:
        if word in lowered or word in text:
            return "B"
    for word in TRUE_WORDS:
        if word in lowered or word in text:
            return "A"
    return None


def _truth_value(word: str) -> str | None:
    lowered = word.lower()
    if word in TRUE_WORDS or lowered in TRUE_WORDS:
        return "1"
    if word in FALSE_WORDS or lowered in FALSE_WORDS:
        return "0"
    return None
