#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np


def parse_beta_list(beta_str: str) -> List[float]:
    return [float(x.strip()) for x in beta_str.split(",") if x.strip()]


def zscore(xs: List[float]) -> List[float]:
    arr = np.array(xs, dtype=float)
    if arr.size == 0:
        return []
    mean = arr.mean()
    std = arr.std()
    if std < 1e-12:
        return [0.0 for _ in xs]
    return ((arr - mean) / std).tolist()


def rerank_by_delta_only(
    candidate_infos: List[Dict[str, Any]],
    beta_list: List[float],
    use_zscore: bool = False,
) -> Dict[str, Any]:
    """
    仅根据 delta_center 进行排序，不使用 lm_score。
    use_zscore=False: 直接按原始 delta_center 排序
    use_zscore=True : 先对一个样本内的 delta_center 做 zscore，再排序
    """
    delta_scores = [float(x.get("delta_center", 0.0)) for x in candidate_infos]

    if use_zscore:
        base_scores = zscore(delta_scores)
        score_field_name = "delta_center_z"
    else:
        base_scores = delta_scores
        score_field_name = "delta_center"

    # 写回 candidate，方便后续检查
    for i in range(len(candidate_infos)):
        candidate_infos[i]["delta_only_score"] = float(base_scores[i])

    best_idx = int(np.argmax(base_scores))

    out = {
        "delta_only_best_index": best_idx,
        "delta_only_best_summary": candidate_infos[best_idx]["summary_text"],
        "delta_only_best_score": float(base_scores[best_idx]),
        "delta_only_score_field": score_field_name,
        "delta_only_rerank": {},
        "candidates": candidate_infos,
    }

    # 为了兼容你原来的 beta 风格输出；但注意 beta>0 时通常不会改变排序
    for beta in beta_list:
        key = f"beta_{beta}"
        scaled_scores = [beta * s for s in base_scores]
        best_idx_beta = int(np.argmax(scaled_scores))
        out["delta_only_rerank"][key] = {
            "best_index": best_idx_beta,
            "best_summary": candidate_infos[best_idx_beta]["summary_text"],
            "best_combined_score": float(scaled_scores[best_idx_beta]),
            "best_delta_center": float(candidate_infos[best_idx_beta].get("delta_center", 0.0)),
        }

    return out


def main():
    parser = argparse.ArgumentParser(
        description="Rerank candidates only by delta_center using an existing rerank jsonl."
    )
    parser.add_argument("--input_path", type=str, required=True,
                        help="Input jsonl, e.g. merged_test_1k_cl_rerank_nonzero_delta.jsonl")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Output jsonl with delta-only reranking results")
    parser.add_argument("--beta_list", type=str, default="0.5,1.0,2.0",
                        help="Comma-separated beta values. For delta-only reranking, beta>0 usually won't change ranking.")
    parser.add_argument("--use_zscore", action="store_true",
                        help="If set, rank by z-scored delta_center within each sample instead of raw delta_center.")
    parser.add_argument("--replace_original_fields", action="store_true",
                        help="If set, overwrite baseline_best_index/beta_rerank with delta-only results.")
    args = parser.parse_args()

    beta_list = parse_beta_list(args.beta_list)
    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_samples = 0
    empty_candidate_samples = 0

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line_idx, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue

            total_samples += 1
            sample = json.loads(line)
            candidates = sample.get("candidates", [])

            if not candidates:
                empty_candidate_samples += 1
                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                continue

            reranked = rerank_by_delta_only(
                candidate_infos=candidates,
                beta_list=beta_list,
                use_zscore=args.use_zscore,
            )

            if args.replace_original_fields:
                # 用 delta-only 结果覆盖原始字段
                sample["baseline_best_index"] = reranked["delta_only_best_index"]
                sample["baseline_best_summary"] = reranked["delta_only_best_summary"]
                sample["beta_rerank"] = reranked["delta_only_rerank"]
            else:
                # 作为新增字段保留
                sample["delta_only_best_index"] = reranked["delta_only_best_index"]
                sample["delta_only_best_summary"] = reranked["delta_only_best_summary"]
                sample["delta_only_best_score"] = reranked["delta_only_best_score"]
                sample["delta_only_score_field"] = reranked["delta_only_score_field"]
                sample["delta_only_rerank"] = reranked["delta_only_rerank"]

            sample["candidates"] = reranked["candidates"]

            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print("=== Delta-only reranking finished ===")
    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Total samples: {total_samples}")
    print(f"Samples with empty candidates: {empty_candidate_samples}")
    print(f"Use zscore: {args.use_zscore}")
    print(f"Replace original fields: {args.replace_original_fields}")
    print(f"Beta list: {beta_list}")


if __name__ == "__main__":
    main()