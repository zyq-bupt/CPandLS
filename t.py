
import os
import json
import math
from typing import Dict, List, Any

import pandas as pd

# =========================
# 1. 路径与配置
# =========================
ROOT_DIR = "/root/autodl-fs/zyq/datasets"
OUT_DIR = os.path.join(ROOT_DIR, "_model_metric_summary_by_dataset")
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = [
    "xsum",
    "cnn_dailymail",
    "ccsum",
    "wikihow",
    "reddit",
    "samsum", 
    "pubmed-article-summarization-dataset",
    "govreport-summarization"
]

MODELS = [
    "bart-large",
    "pegasus-large",
    "t5-large",
    "Llama-3.2-3B-Instruct",
    "Phi-4-mini-instruct",
    "Qwen3-4B",
    "Ministral-8B-Instruct-2410",
    "vicuna-7b-v1.5"
]

# 指标文件名映射，可按需增删
METRIC_FILES = {
    "bartscore": "hyp_syn_with_gold_bart.jsonl",
    "bertscore": "hyp_syn_with_gold_bertscore.jsonl",
    "rouge": "hyp_syn_with_gold_rouge.jsonl",
    "qafe": "hyp_syn_with_gold_qafe.jsonl",
    "refcheck": "hyp_syn_with_gold_refcheck.jsonl",
    "summac": "hyp_syn_with_gold_summac.jsonl",
    "summac_conv": "hyp_syn_with_gold_summac_conv.jsonl",
    "summac_conv_1": "hyp_syn_with_gold_summac_conv_1.jsonl",
    "tRep": "hyp_syn_with_gold_tRep.jsonl",
    "finesure": "hyp_syn_with_gold_finesure.jsonl",
    "merged_finesure": "hyp_syn_with_gold_merged_finesure.jsonl",
}

# 可选：更友好的数据集名，用于输出文件名
DATASET_LABEL_MAP = {
    "xsum": "XSum",
    "cnn_dailymail": "CNN_DM",
    "ccsum": "CCSUM",
    "wikihow": "WikiHow",
    "reddit": "Reddit",
    "samsum": "SAMSum",
    "pubmed-article-summarization-dataset": "PubMed",
    "govreport-summarization": "GovReport"
}


# =========================
# 2. 工具函数
# =========================
def is_number(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float)):
        if math.isnan(x) or math.isinf(x):
            return False
        return True
    return False


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except Exception as e:
                print(f"[Warning] JSON解析失败: {path}, line {line_idx}, err={e}")
    return data


def flatten_numeric_fields(obj: Any, prefix: str = "") -> Dict[str, float]:
    """
    递归提取json中的所有数值字段。
    """
    results = {}

    if isinstance(obj, dict):
        for k, v in obj.items():
            new_prefix = f"{prefix}.{k}" if prefix else k
            results.update(flatten_numeric_fields(v, new_prefix))

    elif isinstance(obj, list):
        # 若整个list都是数值，则取均值作为该字段值
        numeric_vals = [x for x in obj if is_number(x)]
        if len(obj) > 0 and len(numeric_vals) == len(obj):
            results[prefix] = float(sum(numeric_vals) / len(numeric_vals))
        else:
            for i, item in enumerate(obj):
                new_prefix = f"{prefix}[{i}]"
                results.update(flatten_numeric_fields(item, new_prefix))

    else:
        if is_number(obj):
            results[prefix] = float(obj)

    return results


def should_skip_field(field_name: str) -> bool:
    """
    过滤掉明显不是评价指标的字段。
    """
    low = field_name.lower()

    skip_keywords = [
        "docid", "id", "idx", "index", "rank",
        "layer", "position", "pos",
        "count", "num", "length",
    ]

    # 完全匹配或包含时过滤
    return any(k in low for k in skip_keywords)


def collect_metric_means(jsonl_path: str, metric_prefix: str) -> Dict[str, float]:
    """
    从单个jsonl文件中提取数值字段，并按字段求平均。
    返回：
        {
            "bertscore.f1": 0.89,
            "bertscore.precision": 0.88,
            ...
        }
    """
    records = read_jsonl(jsonl_path)
    if not records:
        return {}

    bucket: Dict[str, List[float]] = {}

    for item in records:
        flat = flatten_numeric_fields(item)
        for key, val in flat.items():
            if not key:
                continue
            if should_skip_field(key):
                continue
            full_key = f"{metric_prefix}.{key}"
            bucket.setdefault(full_key, []).append(val)

    means = {}
    for k, vals in bucket.items():
        if vals:
            means[k] = sum(vals) / len(vals)

    return means


# =========================
# 3. 主逻辑：按数据集输出
# =========================
for dataset in DATASETS:
    print(f"\n==============================")
    print(f"开始处理数据集: {dataset}")
    print(f"==============================")

    rows = []

    for model in MODELS:
        model_dir = os.path.join(ROOT_DIR, dataset, model)

        row = {
            "dataset": dataset,
            "model": model
        }

        if not os.path.isdir(model_dir):
            print(f"[Skip] 模型目录不存在: {model_dir}")
            rows.append(row)
            continue

        print(f"\n[Model] {model}")

        for metric_name, metric_file in METRIC_FILES.items():
            metric_path = os.path.join(model_dir, metric_file)

            if not os.path.exists(metric_path):
                print(f"  [Missing] {metric_file}")
                continue

            print(f"  [Read] {metric_file}")
            metric_means = collect_metric_means(metric_path, metric_name)

            if not metric_means:
                print(f"  [Warning] 未提取到数值字段: {metric_file}")
                continue

            row.update(metric_means)

        rows.append(row)

    df = pd.DataFrame(rows)

    # 排列列顺序
    fixed_cols = ["dataset", "model"]
    other_cols = sorted([c for c in df.columns if c not in fixed_cols])
    df = df[fixed_cols + other_cols]

    dataset_label = DATASET_LABEL_MAP.get(dataset, dataset)
    out_csv = os.path.join(OUT_DIR, f"{dataset_label}_model_metric_summary.csv")
    out_xlsx = os.path.join(OUT_DIR, f"{dataset_label}_model_metric_summary.xlsx")

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    df.to_excel(out_xlsx, index=False)

    print(f"\n[Saved CSV ] {out_csv}")
    print(f"[Saved XLSX] {out_xlsx}")

print("\n全部完成。")