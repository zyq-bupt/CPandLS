#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
专门适配 merged_test_1k_cl_rerank.jsonl 的分析脚本

功能：
1. 统计每个样本的上下位词扰动 coverage
2. 统计每个样本 candidate 内 delta_center 的离散程度
3. 分析 coverage 与 rerank 改进之间的关系

适配的数据格式：
- 每行一个 sample / doc
- 每个 sample 内部有 candidates 列表
- baseline 在 sample["baseline_best_summary"]
- rerank 在 sample["beta_rerank"]["beta_x.x"]["best_summary"]

依赖：
pip install pandas numpy matplotlib rouge-score

用法示例：
python analyze_merged_cl_rerank.py \
  --merged_jsonl /path/to/merged_test_1k_cl_rerank.jsonl \
  --reference_file /path/to/test.target \
  --output_dir /path/to/analysis_out \
  --rerank_beta 2.0

如果 reference_file 是 jsonl，支持字段：
- doc_id
- reference / gold / target / summary

如果 reference_file 是 txt，则默认按行号和 doc_id 对齐。
"""

import os
import re
import json
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from rouge_score import rouge_scorer
except Exception:
    rouge_scorer = None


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


def read_reference_file(path):
    """
    支持：
    1) txt: 一行一个 ref，doc_id = 行号
    2) jsonl: 每行一个对象，包含 doc_id 和 reference/gold/target/summary 之一
    """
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


# =========================================================
# 小工具
# =========================================================

def first_existing_value(d, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def safe_float(x, default=np.nan):
    try:
        if x is None:
            return default
        if isinstance(x, str) and x.lower() in {"inf", "infinity"}:
            return float("inf")
        return float(x)
    except Exception:
        return default


def safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def clean_token(x):
    if x is None:
        return ""
    return str(x).strip().lower()


def corr_pair(x, y):
    df = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 2:
        return {"pearson": np.nan, "spearman": np.nan, "n": int(len(df))}
    return {
        "pearson": float(df["x"].corr(df["y"], method="pearson")),
        "spearman": float(df["x"].corr(df["y"], method="spearman")),
        "n": int(len(df)),
    }


def make_quantile_buckets(series, q=3):
    s = pd.Series(series).replace([np.inf, -np.inf], np.nan)
    valid = s.dropna()
    if len(valid) == 0:
        return pd.Series([None] * len(s), index=s.index)

    nunique = valid.nunique()
    q = min(q, nunique)
    if q <= 1:
        return pd.Series(["all"] * len(s), index=s.index)

    labels = ["low", "mid", "high"][:q]
    bucket = pd.qcut(valid, q=q, labels=labels, duplicates="drop")
    out = pd.Series([None] * len(s), index=s.index, dtype=object)
    out.loc[valid.index] = bucket.astype(str)
    return out


# =========================================================
# ROUGE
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


# =========================================================
# sample 内部统计
# =========================================================

def summarize_candidate_coverage(candidates):
    """
    针对一个 sample 的 candidates 统计 coverage.

    输出的 coverage 指标：
    - num_candidates
    - num_candidates_with_valid_noun
    - coverage_candidate_hit_ratio
    - coverage_valid_noun_sum
    - coverage_valid_noun_mean
    - coverage_unique_tgt_words
    - coverage_hypernym_hits_sum
    - coverage_hypernym_hits_mean
    - coverage_synonym_hits_sum
    - coverage_synonym_hits_mean
    - coverage_nonzero_cl_ratio
    """
    num_candidates = len(candidates)
    valid_noun_counts = []
    tgt_words = set()
    hyper_hits = []
    syn_hits = []
    nonzero_cl = 0

    for cand in candidates:
        vn = safe_int(cand.get("valid_noun_count", 0), 0)
        valid_noun_counts.append(vn)

        cl_score = safe_float(first_existing_value(cand, ["cl_score", "delta_center"], default=0.0), 0.0)
        if not np.isnan(cl_score) and abs(cl_score) > 1e-12:
            nonzero_cl += 1

        noun_records = cand.get("noun_records", []) or []
        for nr in noun_records:
            tgt = clean_token(nr.get("tgt_word", ""))
            if tgt:
                tgt_words.add(tgt)

            metrics = nr.get("metrics", {}) or {}
            hyper_hits.append(safe_int(metrics.get("num_hypernym_hits", 0), 0))
            syn_hits.append(safe_int(metrics.get("num_synonym_hits", 0), 0))

    num_candidates_with_valid_noun = sum(1 for x in valid_noun_counts if x > 0)

    return {
        "num_candidates": num_candidates,
        "num_candidates_with_valid_noun": num_candidates_with_valid_noun,
        "coverage_candidate_hit_ratio": (
            num_candidates_with_valid_noun / num_candidates if num_candidates > 0 else np.nan
        ),
        "coverage_valid_noun_sum": int(sum(valid_noun_counts)) if valid_noun_counts else 0,
        "coverage_valid_noun_mean": float(np.mean(valid_noun_counts)) if valid_noun_counts else 0.0,
        "coverage_unique_tgt_words": int(len(tgt_words)),
        "coverage_hypernym_hits_sum": int(sum(hyper_hits)) if hyper_hits else 0,
        "coverage_hypernym_hits_mean": float(np.mean(hyper_hits)) if hyper_hits else 0.0,
        "coverage_synonym_hits_sum": int(sum(syn_hits)) if syn_hits else 0,
        "coverage_synonym_hits_mean": float(np.mean(syn_hits)) if syn_hits else 0.0,
        "coverage_nonzero_cl_ratio": (
            nonzero_cl / num_candidates if num_candidates > 0 else np.nan
        ),
    }


def summarize_delta_dispersion(candidates):
    deltas = [safe_float(c.get("delta_center", np.nan), np.nan) for c in candidates]
    arr = np.array([x for x in deltas if not np.isnan(x)], dtype=float)

    if len(arr) == 0:
        return {
            "delta_mean": np.nan,
            "delta_std": np.nan,
            "delta_min": np.nan,
            "delta_max": np.nan,
            "delta_range": np.nan,
            "delta_iqr": np.nan,
            "delta_nonzero_ratio": np.nan,
            "delta_positive_ratio": np.nan,
            "delta_negative_ratio": np.nan,
        }

    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))

    return {
        "delta_mean": float(np.mean(arr)),
        "delta_std": float(np.std(arr, ddof=0)),
        "delta_min": float(np.min(arr)),
        "delta_max": float(np.max(arr)),
        "delta_range": float(np.max(arr) - np.min(arr)),
        "delta_iqr": float(q75 - q25),
        "delta_nonzero_ratio": float(np.mean(np.abs(arr) > 1e-12)),
        "delta_positive_ratio": float(np.mean(arr > 1e-12)),
        "delta_negative_ratio": float(np.mean(arr < -1e-12)),
    }


def get_rerank_block(sample, beta):
    beta_key = f"beta_{beta}"
    beta_rerank = sample.get("beta_rerank", {}) or {}
    if beta_key not in beta_rerank:
        available = ", ".join(sorted(beta_rerank.keys()))
        raise KeyError(
            f"样本 doc_id={sample.get('doc_id')} 中找不到 {beta_key}。可用键：{available}"
        )
    return beta_rerank[beta_key]


def analyze_one_sample(sample, ref_text, scorer, rerank_beta="2.0"):
    doc_id = str(sample.get("doc_id"))
    article = sample.get("article", "")
    candidates = sample.get("candidates", []) or []

    coverage = summarize_candidate_coverage(candidates)
    delta_disp = summarize_delta_dispersion(candidates)

    baseline_summary = sample.get("baseline_best_summary", "")
    rerank_block = get_rerank_block(sample, rerank_beta)
    rerank_summary = rerank_block.get("best_summary", "")

    baseline_index = sample.get("baseline_best_index", None)
    rerank_index = rerank_block.get("best_index", None)

    baseline_scores = compute_rouge(baseline_summary, ref_text, scorer)
    rerank_scores = compute_rouge(rerank_summary, ref_text, scorer)

    row = {
        "doc_id": doc_id,
        "article_len_chars": len(article),
        "baseline_best_index": baseline_index,
        "rerank_best_index": rerank_index,
        "selection_changed": int(baseline_index != rerank_index),
        "num_candidates_before_merge": safe_int(sample.get("num_candidates_before_merge", 0), 0),
        "num_candidates_added": safe_int(sample.get("num_candidates_added", 0), 0),
        "num_candidates_after_merge": safe_int(sample.get("num_candidates_after_merge", len(candidates)), len(candidates)),
        **coverage,
        **delta_disp,
        "baseline_rouge1": baseline_scores["rouge1"],
        "baseline_rouge2": baseline_scores["rouge2"],
        "baseline_rougeLsum": baseline_scores["rougeLsum"],
        "rerank_rouge1": rerank_scores["rouge1"],
        "rerank_rouge2": rerank_scores["rouge2"],
        "rerank_rougeLsum": rerank_scores["rougeLsum"],
        "gain_rouge1": rerank_scores["rouge1"] - baseline_scores["rouge1"],
        "gain_rouge2": rerank_scores["rouge2"] - baseline_scores["rouge2"],
        "gain_rougeLsum": rerank_scores["rougeLsum"] - baseline_scores["rougeLsum"],
        "baseline_summary": baseline_summary,
        "rerank_summary": rerank_summary,
        "reference": ref_text,
    }
    return row


# =========================================================
# 分析与输出
# =========================================================

def analyze_bucket(df, bucket_col, gain_cols):
    rows = []
    for bucket, g in df.groupby(bucket_col):
        if bucket is None or pd.isna(bucket):
            continue
        row = {
            bucket_col: bucket,
            "n_samples": int(len(g)),
            "selection_changed_rate": float(g["selection_changed"].mean()) if len(g) else np.nan,
        }
        for base_col in [
            "coverage_candidate_hit_ratio",
            "coverage_valid_noun_sum",
            "coverage_unique_tgt_words",
            "coverage_hypernym_hits_sum",
            "coverage_synonym_hits_sum",
            "delta_std",
            "delta_range",
        ]:
            if base_col in g.columns:
                row[f"{base_col}_mean"] = float(g[base_col].mean())

        for gc in gain_cols:
            row[f"{gc}_mean"] = float(g[gc].mean())
            row[f"{gc}_median"] = float(g[gc].median())
            row[f"{gc}_win_rate"] = float((g[gc] > 0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def save_scatter(df, x_col, y_col, save_path, title):
    sub = df[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
    plt.figure(figsize=(6.5, 5.0))
    plt.scatter(sub[x_col], sub[y_col], alpha=0.6)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged_jsonl", type=str, required=True)
    parser.add_argument("--reference_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--rerank_beta", type=str, default="2.0")
    args = parser.parse_args()

    ensure_dir(args.output_dir)

    samples = read_jsonl(args.merged_jsonl)
    ref_map = read_reference_file(args.reference_file)
    scorer = get_rouge_scorer()

    rows = []
    missing_ref_doc_ids = []

    for sample in samples:
        doc_id = str(sample.get("doc_id"))
        if doc_id not in ref_map:
            missing_ref_doc_ids.append(doc_id)
            continue

        row = analyze_one_sample(
            sample=sample,
            ref_text=ref_map[doc_id],
            scorer=scorer,
            rerank_beta=args.rerank_beta,
        )
        rows.append(row)

    df = pd.DataFrame(rows)

    if len(df) == 0:
        raise RuntimeError("没有成功对齐任何 doc_id。请检查 merged_jsonl 和 reference_file。")

    # 相关性
    corr_results = {
        "coverage_candidate_hit_ratio_vs_gain_rougeLsum": corr_pair(df["coverage_candidate_hit_ratio"], df["gain_rougeLsum"]),
        "coverage_valid_noun_sum_vs_gain_rougeLsum": corr_pair(df["coverage_valid_noun_sum"], df["gain_rougeLsum"]),
        "coverage_unique_tgt_words_vs_gain_rougeLsum": corr_pair(df["coverage_unique_tgt_words"], df["gain_rougeLsum"]),
        "coverage_hypernym_hits_sum_vs_gain_rougeLsum": corr_pair(df["coverage_hypernym_hits_sum"], df["gain_rougeLsum"]),
        "coverage_synonym_hits_sum_vs_gain_rougeLsum": corr_pair(df["coverage_synonym_hits_sum"], df["gain_rougeLsum"]),
        "coverage_valid_noun_sum_vs_delta_std": corr_pair(df["coverage_valid_noun_sum"], df["delta_std"]),
        "coverage_unique_tgt_words_vs_delta_std": corr_pair(df["coverage_unique_tgt_words"], df["delta_std"]),
        "delta_std_vs_gain_rougeLsum": corr_pair(df["delta_std"], df["gain_rougeLsum"]),
        "delta_range_vs_gain_rougeLsum": corr_pair(df["delta_range"], df["gain_rougeLsum"]),
    }

    # 分桶：默认按 coverage_valid_noun_sum
    df["coverage_bucket"] = make_quantile_buckets(df["coverage_valid_noun_sum"], q=3)
    bucket_df = analyze_bucket(
        df=df,
        bucket_col="coverage_bucket",
        gain_cols=["gain_rouge1", "gain_rouge2", "gain_rougeLsum"],
    )

    # 保存表
    out_dir = Path(args.output_dir)
    sample_csv = out_dir / "sample_analysis.csv"
    bucket_csv = out_dir / "bucket_analysis.csv"
    summary_json = out_dir / "summary.json"

    df.to_csv(sample_csv, index=False, encoding="utf-8-sig")
    bucket_df.to_csv(bucket_csv, index=False, encoding="utf-8-sig")

    summary = {
        "rerank_beta": args.rerank_beta,
        "n_samples_total_in_merged": len(samples),
        "n_samples_aligned_with_reference": int(len(df)),
        "n_missing_reference": int(len(missing_ref_doc_ids)),
        "missing_reference_doc_ids_preview": missing_ref_doc_ids[:20],
        "global_means": {
            "selection_changed_rate": float(df["selection_changed"].mean()),
            "coverage_candidate_hit_ratio": float(df["coverage_candidate_hit_ratio"].mean()),
            "coverage_valid_noun_sum": float(df["coverage_valid_noun_sum"].mean()),
            "coverage_unique_tgt_words": float(df["coverage_unique_tgt_words"].mean()),
            "coverage_hypernym_hits_sum": float(df["coverage_hypernym_hits_sum"].mean()),
            "coverage_synonym_hits_sum": float(df["coverage_synonym_hits_sum"].mean()),
            "delta_std": float(df["delta_std"].mean()),
            "delta_range": float(df["delta_range"].mean()),
            "gain_rouge1": float(df["gain_rouge1"].mean()),
            "gain_rouge2": float(df["gain_rouge2"].mean()),
            "gain_rougeLsum": float(df["gain_rougeLsum"].mean()),
            "gain_rougeLsum_win_rate": float((df["gain_rougeLsum"] > 0).mean()),
        },
        "correlations": corr_results,
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 保存图
    save_scatter(
        df,
        x_col="coverage_valid_noun_sum",
        y_col="delta_std",
        save_path=out_dir / "scatter_coverage_validnoun_vs_delta_std.png",
        title="coverage_valid_noun_sum vs delta_std",
    )
    save_scatter(
        df,
        x_col="coverage_valid_noun_sum",
        y_col="gain_rougeLsum",
        save_path=out_dir / "scatter_coverage_validnoun_vs_gain_rougeLsum.png",
        title="coverage_valid_noun_sum vs gain_rougeLsum",
    )
    save_scatter(
        df,
        x_col="coverage_unique_tgt_words",
        y_col="gain_rougeLsum",
        save_path=out_dir / "scatter_unique_tgt_words_vs_gain_rougeLsum.png",
        title="coverage_unique_tgt_words vs gain_rougeLsum",
    )
    save_scatter(
        df,
        x_col="delta_std",
        y_col="gain_rougeLsum",
        save_path=out_dir / "scatter_delta_std_vs_gain_rougeLsum.png",
        title="delta_std vs gain_rougeLsum",
    )

    print("=" * 80)
    print("分析完成")
    print(f"sample_analysis.csv: {sample_csv}")
    print(f"bucket_analysis.csv: {bucket_csv}")
    print(f"summary.json: {summary_json}")
    print("-" * 80)
    print("总体均值：")
    for k, v in summary["global_means"].items():
        print(f"{k}: {v}")
    print("-" * 80)
    print("关键相关性：")
    for k, v in corr_results.items():
        print(f"{k}: {v}")
    print("=" * 80)


if __name__ == "__main__":
    main()
