#!/usr/bin/env python
"""Prepare hecheng hard questions for the question acceptance pipeline."""

from __future__ import annotations

import json
from pathlib import Path


LABEL_RULES = [
    (
        "供应链金融与风险缓释",
        [
            "保险",
            "理赔",
            "仓单",
            "质押",
            "融资",
            "授信",
            "保价",
            "风险对冲",
            "财产险",
            "信用保险",
            "保函",
            "银行",
        ],
    ),
    (
        "战略保障与政策衔接",
        [
            "阻断办法",
            "歧视性限制",
            "母公司指令",
            "跨境合规",
            "合规冲突",
            "境内外法律",
            "数据出境",
            "PDPA",
            "GATS",
            "制裁合规",
            "OFAC",
        ],
    ),
    (
        "国际供应链协同与网络管理",
        [
            "银团贷款",
            "管辖权",
            "争议解决",
            "法律适用",
            "担保责任",
            "合同结构",
            "项目管理",
            "FIDIC",
            "EPC",
        ],
    ),
    (
        "国际物流与运输",
        [
            "提单",
            "运单",
            "承运人",
            "海商法",
            "船舶",
            "多式联运单证",
            "货权",
            "运输合同",
            "班列",
            "中欧班列",
            "海运",
            "铁路至",
            "航线",
        ],
    ),
    (
        "国内供应链（从口岸至终端）",
        [
            "国内",
            "城配",
            "配送",
            "口岸",
            "港区",
            "内河",
            "公路",
            "铁路公路",
            "终端",
            "仓库",
            "仓储",
            "退货",
            "逆向物流",
        ],
    ),
    (
        "决策支撑",
        [
            "调度",
            "优先级",
            "资源分配",
            "分流",
            "利用率",
            "预警",
            "决策模型",
            "路径切换",
            "方案选择",
            "评分矩阵",
        ],
    ),
    (
        "风险管理与供应链韧性",
        [
            "风险",
            "中断",
            "断供",
            "应急",
            "替代",
            "备选",
            "韧性",
            "危机",
            "预案",
            "制裁",
            "出口管制",
            "限产",
        ],
    ),
    (
        "国际贸易与商务执行",
        [
            "贸易术语",
            "CIF",
            "FOB",
            "DDP",
            "FCA",
            "进口",
            "出口",
            "报关",
            "关务",
            "海关",
            "原产地",
            "HS编码",
            "信用证",
            "合同",
            "采购",
            "招标",
        ],
    ),
]


def infer_primary_label(question: str) -> str:
    lower = question.lower()
    for label, keywords in LABEL_RULES:
        if any(keyword.lower() in lower for keyword in keywords):
            return label
    return "国际贸易与商务执行"


def main() -> int:
    root = Path(r"C:\Users\jiangbingjian\Documents\kuoyang")
    source_dir = root / "hecheng难题"
    input_path = source_dir / "all_hard_questions.jsonl"
    output_dir = source_dir / "pipeline_filter"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "pipeline_input.jsonl"

    counts: dict[str, int] = {}
    rows = 0
    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for idx, line in enumerate(fin):
            if not line.strip():
                continue
            obj = json.loads(line)
            question = str(obj.get("question", "")).strip()
            label = infer_primary_label(question)
            counts[label] = counts.get(label, 0) + 1
            row = dict(obj)
            row["sft_id"] = (
                obj.get("candidate_key") or obj.get("generated_id") or f"hecheng_hard_{idx}"
            )
            row["primary_label"] = label
            row["business_label"] = label
            row["evidence"] = question
            row["evidence_text"] = question
            row["source_dataset"] = "hecheng难题"
            row["source_file"] = str(input_path)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1

    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "rows": rows,
        "primary_label_distribution": counts,
    }
    (output_dir / "pipeline_input_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
