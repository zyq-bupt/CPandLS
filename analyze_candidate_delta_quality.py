#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
candidate-level 分析脚本：
1) 单个 candidate 的 delta_center 与其自身 ROUGE / BERTScore 的相关性
2) 在同一个 sample 内，delta_top1 候选是否更接近 oracle

适配文件：
- merged_test_1k_cl_rerank.jsonl
  每行一个 sample，内部有 candidates 列表
- reference_file
  支持 txt（按行号对齐 doc_id）或 jsonl（包含 doc_id 和 reference/gold/target/summary）

输出：
- candidate_level_scores.csv
- sample_top1_oracle_analysis.csv
- summary.json
- 若干散点图

依赖：
pip install pandas numpy matplotlib rouge-score bert-score torch

用法：
python analyze_candidate_delta_quality.py \
  --merged_jsonl /path/to/merged_test_1k_cl_rerank.jsonl \
  --reference_file /path/to/test.target \
  --output_dir /path/to/candidate_analysis_out \
  --bertscore_model roberta-large

说明：
- ROUGE 使用 F1：rouge1 / rouge2 / rougeLsum
- BERTScore 默认使用 bertscore_f1，也会保存 P/R/F1
- oracle 定义：
    在一个 sample 内，某个指标最高的 candidate 视为该指标下的 oracle
- delta_top1 定义：
    在一个 sample 内，delta_center 最大的 candidate
"""

import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from rouge_score import rouge_scorer
except Exception:
    rouge_scorer = None

try:
    from bert_score import score as bertscore_score
except Exception:
    bertscore_score = None


# =========================================================
# 基础 I/O
# =========================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def read_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "doc_id" not in obj:
                obj["doc_id"] = line_id
            data.append(obj)
    return data


def first_existing_value(d, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def read_reference_file(path):
    suffix = Path(path).suffix.lower()
    ref_map = {}

    if suffix == ".jsonl":
        rows = read_jsonl(path)
        for x in rows:
            doc_id = str(x.get("doc_id"))
            ref = first_existing_value(x, ["reference", "gold", "target", "summary"], default="")
            ref_map[doc_id] = ref
    else:
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                ref_map[str(i)] = line.rstrip("\n")
    return ref_map


def safe_float(x, default=np.nan):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


# =========================================================
# 指标
# =========================================================

def get_rouge_scorer():
    if rouge_scorer is None:
        raise ImportError("未安装 rouge_score，请先执行: pip install rouge-score")
    return rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)


def compute_rouge(pred, ref, scorer):
    res = scorer.score(ref, pred)
    return {
        "rouge1": float(res["rouge1"].fmeasure),
        "rouge2": float(res["rouge2"].fmeasure),
        "rougeLsum": float(res["rougeLsum"].fmeasure),
    }


def compute_bertscore_batch(cands, refs, model_type="roberta-large", batch_size=32, lang="en"):
    if bertscore_score is None:
        raise ImportError("未安装 bert-score，请先执行: pip install bert-score")
    P, R, F1 = bertscore_score(
        cands,
        refs,
        lang=lang,
        model_type=model_type,
        batch_size=batch_size,
        verbose=True,
        rescale_with_baseline=False,
    )
    return P.cpu().numpy(), R.cpu().numpy(), F1.cpu().numpy()


# =========================================================
# 统计辅助
# =========================================================

def corr_pair(x, y):
    df = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 2:
        return {"pearson": np.nan, "spearman": np.nan, "n": int(len(df))}
    return {
        "pearson": float(df["x"].corr(df["y"], method="pearson")),
        "spearman": float(df["x"].corr(df["y"], method="spearman")),
        "n": int(len(df)),
    }


def rank_desc(values):
    s = pd.Series(values)
    # 值越大 rank 越靠前；best rank=1
    return s.rank(method="average", ascending=False)


def reciprocal_rank_from_scores(scores, selected_idx):
    """
    给定一组分数，selected_idx 的名次倒数。分数越大越好。
    """
    if selected_idx is None or len(scores) == 0:
        return np.nan
    ranks = rank_desc(scores)
    try:
        r = float(ranks.iloc[selected_idx])
        return 1.0 / r
    except Exception:
        return np.nan


def save_scatter(df, x_col, y_col, save_path, title):
    sub = df[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
    plt.figure(figsize=(6.5, 5.0))
    plt.scatter(sub[x_col], sub[y_col], alpha=0.5)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# =========================================================
# 主逻辑
# =========================================================

def build_candidate_rows(samples, ref_map, rouge_scorer_obj):
    rows = []
    cand_texts = []
    ref_texts = []

    for sample in samples:
        doc_id = str(sample.get("doc_id"))
        if doc_id not in ref_map:
            continue

        ref = ref_map[doc_id]
        candidates = sample.get("candidates", []) or []

        for cand_idx, cand in enumerate(candidates):
            text = cand.get("summary_text", "")
            delta = safe_float(cand.get("delta_center", np.nan), np.nan)
            cl_score = safe_float(cand.get("cl_score", np.nan), np.nan)
            lm_score = safe_float(cand.get("lm_score", np.nan), np.nan)
            valid_noun_count = cand.get("valid_noun_count", 0)

            rg = compute_rouge(text, ref, rouge_scorer_obj)

            row = {
                "doc_id": doc_id,
                "candidate_index": cand_idx,
                "summary_text": text,
                "reference": ref,
                "delta_center": delta,
                "cl_score": cl_score,
                "lm_score": lm_score,
                "valid_noun_count": valid_noun_count,
                "rouge1": rg["rouge1"],
                "rouge2": rg["rouge2"],
                "rougeLsum": rg["rougeLsum"],
            }
            rows.append(row)
            cand_texts.append(text)
            ref_texts.append(ref)

    return rows, cand_texts, ref_texts


def add_bertscore_to_candidate_df(candidate_df, model_type="roberta-large", batch_size=32, lang="en"):
    preds = candidate_df["summary_text"].tolist()
    refs = candidate_df["reference"].tolist()
    P, R, F1 = compute_bertscore_batch(preds, refs, model_type=model_type, batch_size=batch_size, lang=lang)
    candidate_df["bertscore_p"] = P
    candidate_df["bertscore_r"] = R
    candidate_df["bertscore_f1"] = F1
    return candidate_df


def analyze_top1_vs_oracle(candidate_df):
    """
    对每个 sample：
    - delta_top1: delta_center 最大的 candidate
    - oracle_{metric}: 该 metric 最高的 candidate
    统计 delta_top1 是否命中 oracle，以及 delta_top1 在 oracle metric 下的排名
    """
    sample_rows = []

    for doc_id, g in candidate_df.groupby("doc_id", sort=False):
        g = g.reset_index(drop=True)

        # ties: idxmax 取第一个最大值
        delta_top1_idx = int(g["delta_center"].idxmax() - g.index.min()) if len(g) > 0 else None

        oracle_r1_idx = int(g["rouge1"].idxmax() - g.index.min()) if len(g) > 0 else None
        oracle_r2_idx = int(g["rouge2"].idxmax() - g.index.min()) if len(g) > 0 else None
        oracle_rl_idx = int(g["rougeLsum"].idxmax() - g.index.min()) if len(g) > 0 else None
        oracle_bs_idx = int(g["bertscore_f1"].idxmax() - g.index.min()) if len(g) > 0 else None

        delta_top1 = g.iloc[delta_top1_idx]

        row = {
            "doc_id": doc_id,
            "num_candidates": int(len(g)),
            "delta_top1_index": int(delta_top1_idx),

            "delta_top1_delta_center": float(delta_top1["delta_center"]),
            "delta_top1_rouge1": float(delta_top1["rouge1"]),
            "delta_top1_rouge2": float(delta_top1["rouge2"]),
            "delta_top1_rougeLsum": float(delta_top1["rougeLsum"]),
            "delta_top1_bertscore_f1": float(delta_top1["bertscore_f1"]),

            "oracle_rouge1_index": int(oracle_r1_idx),
            "oracle_rouge2_index": int(oracle_r2_idx),
            "oracle_rougeLsum_index": int(oracle_rl_idx),
            "oracle_bertscore_f1_index": int(oracle_bs_idx),

            "hit_oracle_rouge1": int(delta_top1_idx == oracle_r1_idx),
            "hit_oracle_rouge2": int(delta_top1_idx == oracle_r2_idx),
            "hit_oracle_rougeLsum": int(delta_top1_idx == oracle_rl_idx),
            "hit_oracle_bertscore_f1": int(delta_top1_idx == oracle_bs_idx),

            "rr_in_rouge1": float(reciprocal_rank_from_scores(g["rouge1"].tolist(), delta_top1_idx)),
            "rr_in_rouge2": float(reciprocal_rank_from_scores(g["rouge2"].tolist(), delta_top1_idx)),
            "rr_in_rougeLsum": float(reciprocal_rank_from_scores(g["rougeLsum"].tolist(), delta_top1_idx)),
            "rr_in_bertscore_f1": float(reciprocal_rank_from_scores(g["bertscore_f1"].tolist(), delta_top1_idx)),
        }
        sample_rows.append(row)

    return pd.DataFrame(sample_rows)

def analyze_random_top1_vs_oracle(candidate_df, random_seed=42):
    """
    对每个 sample：
    - random_top1: 随机选一个 candidate
    - oracle_{metric}: 该 metric 最高的 candidate
    统计 random_top1 是否命中 oracle，以及 random_top1 在 oracle metric 下的排名
    """
    rng = np.random.default_rng(random_seed)
    sample_rows = []

    for doc_id, g in candidate_df.groupby("doc_id", sort=False):
        g = g.reset_index(drop=True)

        random_top1_idx = int(rng.integers(0, len(g))) if len(g) > 0 else None

        oracle_r1_idx = int(g["rouge1"].idxmax() - g.index.min()) if len(g) > 0 else None
        oracle_r2_idx = int(g["rouge2"].idxmax() - g.index.min()) if len(g) > 0 else None
        oracle_rl_idx = int(g["rougeLsum"].idxmax() - g.index.min()) if len(g) > 0 else None
        oracle_bs_idx = int(g["bertscore_f1"].idxmax() - g.index.min()) if len(g) > 0 else None

        random_top1 = g.iloc[random_top1_idx]

        row = {
            "doc_id": doc_id,
            "num_candidates": int(len(g)),
            "random_top1_index": int(random_top1_idx),

            "random_top1_delta_center": float(random_top1["delta_center"]),
            "random_top1_rouge1": float(random_top1["rouge1"]),
            "random_top1_rouge2": float(random_top1["rouge2"]),
            "random_top1_rougeLsum": float(random_top1["rougeLsum"]),
            "random_top1_bertscore_f1": float(random_top1["bertscore_f1"]),

            "oracle_rouge1_index": int(oracle_r1_idx),
            "oracle_rouge2_index": int(oracle_r2_idx),
            "oracle_rougeLsum_index": int(oracle_rl_idx),
            "oracle_bertscore_f1_index": int(oracle_bs_idx),

            "hit_oracle_rouge1": int(random_top1_idx == oracle_r1_idx),
            "hit_oracle_rouge2": int(random_top1_idx == oracle_r2_idx),
            "hit_oracle_rougeLsum": int(random_top1_idx == oracle_rl_idx),
            "hit_oracle_bertscore_f1": int(random_top1_idx == oracle_bs_idx),

            "rr_in_rouge1": float(reciprocal_rank_from_scores(g["rouge1"].tolist(), random_top1_idx)),
            "rr_in_rouge2": float(reciprocal_rank_from_scores(g["rouge2"].tolist(), random_top1_idx)),
            "rr_in_rougeLsum": float(reciprocal_rank_from_scores(g["rougeLsum"].tolist(), random_top1_idx)),
            "rr_in_bertscore_f1": float(reciprocal_rank_from_scores(g["bertscore_f1"].tolist(), random_top1_idx)),
        }
        sample_rows.append(row)

    return pd.DataFrame(sample_rows)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged_jsonl", type=str, required=True)
    parser.add_argument("--reference_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--bertscore_model", type=str, default="roberta-large")
    parser.add_argument("--bertscore_batch_size", type=int, default=32)
    parser.add_argument("--bertscore_lang", type=str, default="en")
    parser.add_argument("--random_seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dir(args.output_dir)

    samples = read_jsonl(args.merged_jsonl)
    ref_map = read_reference_file(args.reference_file)
    rouge_scorer_obj = get_rouge_scorer()

    # 1) 展开 candidate-level，并先计算 ROUGE
    rows, _, _ = build_candidate_rows(samples, ref_map, rouge_scorer_obj)
    candidate_df = pd.DataFrame(rows)

    if len(candidate_df) == 0:
        raise RuntimeError("没有成功对齐到任何 candidate，请检查 merged_jsonl 和 reference_file。")

    # 2) 计算 BERTScore
    candidate_df = add_bertscore_to_candidate_df(
        candidate_df,
        model_type=args.bertscore_model,
        batch_size=args.bertscore_batch_size,
        lang=args.bertscore_lang,
    )

    # 3) candidate-level 相关性
    corr_results = {
        "delta_vs_rouge1": corr_pair(candidate_df["delta_center"], candidate_df["rouge1"]),
        "delta_vs_rouge2": corr_pair(candidate_df["delta_center"], candidate_df["rouge2"]),
        "delta_vs_rougeLsum": corr_pair(candidate_df["delta_center"], candidate_df["rougeLsum"]),
        "delta_vs_bertscore_p": corr_pair(candidate_df["delta_center"], candidate_df["bertscore_p"]),
        "delta_vs_bertscore_r": corr_pair(candidate_df["delta_center"], candidate_df["bertscore_r"]),
        "delta_vs_bertscore_f1": corr_pair(candidate_df["delta_center"], candidate_df["bertscore_f1"]),
    }

    # 4) same-sample 内，delta_top1 是否更接近 oracle
    sample_top1_df = analyze_top1_vs_oracle(candidate_df)
    random_top1_df = analyze_random_top1_vs_oracle(candidate_df, random_seed=args.random_seed)

    top1_summary = {
        "hit_rate_oracle_rouge1": float(sample_top1_df["hit_oracle_rouge1"].mean()),
        "hit_rate_oracle_rouge2": float(sample_top1_df["hit_oracle_rouge2"].mean()),
        "hit_rate_oracle_rougeLsum": float(sample_top1_df["hit_oracle_rougeLsum"].mean()),
        "hit_rate_oracle_bertscore_f1": float(sample_top1_df["hit_oracle_bertscore_f1"].mean()),
        "mrr_in_rouge1": float(sample_top1_df["rr_in_rouge1"].mean()),
        "mrr_in_rouge2": float(sample_top1_df["rr_in_rouge2"].mean()),
        "mrr_in_rougeLsum": float(sample_top1_df["rr_in_rougeLsum"].mean()),
        "mrr_in_bertscore_f1": float(sample_top1_df["rr_in_bertscore_f1"].mean()),
    }

    random_top1_summary = {
        "hit_rate_oracle_rouge1": float(random_top1_df["hit_oracle_rouge1"].mean()),
        "hit_rate_oracle_rouge2": float(random_top1_df["hit_oracle_rouge2"].mean()),
        "hit_rate_oracle_rougeLsum": float(random_top1_df["hit_oracle_rougeLsum"].mean()),
        "hit_rate_oracle_bertscore_f1": float(random_top1_df["hit_oracle_bertscore_f1"].mean()),
        "mrr_in_rouge1": float(random_top1_df["rr_in_rouge1"].mean()),
        "mrr_in_rouge2": float(random_top1_df["rr_in_rouge2"].mean()),
        "mrr_in_rougeLsum": float(random_top1_df["rr_in_rougeLsum"].mean()),
        "mrr_in_bertscore_f1": float(random_top1_df["rr_in_bertscore_f1"].mean()),
    }

    # 5) 保存
    out_dir = Path(args.output_dir)
    candidate_csv = out_dir / "candidate_level_scores.csv"
    top1_csv = out_dir / "sample_top1_oracle_analysis.csv"
    random_top1_csv = out_dir / "sample_random_top1_oracle_analysis.csv"
    summary_json = out_dir / "summary.json"

    candidate_df.to_csv(candidate_csv, index=False, encoding="utf-8-sig")
    sample_top1_df.to_csv(top1_csv, index=False, encoding="utf-8-sig")
    random_top1_df.to_csv(random_top1_csv, index=False, encoding="utf-8-sig")

    summary = {
        "n_samples": int(sample_top1_df["doc_id"].nunique()),
        "n_candidates": int(len(candidate_df)),
        "bertscore_model": args.bertscore_model,
        "random_seed": args.random_seed,
        "candidate_level_correlations": corr_results,
        "delta_top1_vs_oracle": top1_summary,
        "random_top1_vs_oracle": random_top1_summary,
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 6) 图
    save_scatter(
        candidate_df,
        x_col="delta_center",
        y_col="rougeLsum",
        save_path=out_dir / "scatter_delta_vs_rougeLsum.png",
        title="delta_center vs rougeLsum",
    )
    save_scatter(
        candidate_df,
        x_col="delta_center",
        y_col="bertscore_f1",
        save_path=out_dir / "scatter_delta_vs_bertscore_f1.png",
        title="delta_center vs bertscore_f1",
    )

    print("=" * 80)
    print("分析完成")
    print(f"candidate_level_scores.csv: {candidate_csv}")
    print(f"sample_top1_oracle_analysis.csv: {top1_csv}")
    print(f"summary.json: {summary_json}")
    print("-" * 80)
    print("candidate-level 相关性：")
    for k, v in corr_results.items():
        print(f"{k}: {v}")
    print("-" * 80)
    print("delta_top1 vs oracle：")
    for k, v in top1_summary.items():
        print(f"{k}: {v}")

    print("-" * 80)
    print("random_top1 vs oracle：")
    for k, v in random_top1_summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
