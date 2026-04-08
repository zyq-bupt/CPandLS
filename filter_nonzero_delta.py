#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np


def is_zero_delta(x, eps=1e-12):
    try:
        return abs(float(x)) <= eps
    except Exception:
        return True


def zscore(xs: List[float]) -> List[float]:
    arr = np.array(xs, dtype=float)
    if arr.size == 0:
        return []
    mean = arr.mean()
    std = arr.std()
    if std < 1e-12:
        return [0.0 for _ in xs]
    return ((arr - mean) / std).tolist()


def parse_beta_list(beta_str: str) -> List[float]:
    return [float(x.strip()) for x in beta_str.split(",") if x.strip()]


def rerank_candidates(
    candidate_infos: List[Dict[str, Any]],
    alpha: float,
    beta_list: List[float],
) -> Dict[str, Any]:
    lm_scores = [float(x["lm_score"]) for x in candidate_infos]
    cl_scores = [float(x["delta_center"]) + alpha * float(x["w1"]) for x in candidate_infos]

    lm_z = zscore(lm_scores)
    cl_z = zscore(cl_scores)

    for i in range(len(candidate_infos)):
        candidate_infos[i]["cl_score"] = float(cl_scores[i])
        candidate_infos[i]["lm_score_z"] = float(lm_z[i])
        candidate_infos[i]["cl_score_z"] = float(cl_z[i])

    rerank_result = {}
    for beta in beta_list:
        score_name = f"beta_{beta}"
        combined = [lm_z[i] + beta * cl_z[i] for i in range(len(candidate_infos))]
        best_idx = int(np.argmax(combined))
        rerank_result[score_name] = {
            "best_index": best_idx,
            "best_summary": candidate_infos[best_idx]["summary_text"],
            "best_combined_score": float(combined[best_idx]),
            "best_lm_score": float(candidate_infos[best_idx]["lm_score"]),
            "best_cl_score": float(candidate_infos[best_idx]["cl_score"]),
        }

    reverse_result = {}
    for beta in beta_list:
        score_name = f"beta_{beta}"
        combined = [lm_z[i] - beta * cl_z[i] for i in range(len(candidate_infos))]
        best_idx = int(np.argmax(combined))
        reverse_result[score_name] = {
            "best_index": best_idx,
            "best_summary": candidate_infos[best_idx]["summary_text"],
            "best_combined_score": float(combined[best_idx]),
        }

    rng = np.random.default_rng(42)
    cl_rand = np.array(cl_z, dtype=float)
    rng.shuffle(cl_rand)

    random_result = {}
    for beta in beta_list:
        score_name = f"beta_{beta}"
        combined = [lm_z[i] + beta * float(cl_rand[i]) for i in range(len(candidate_infos))]
        best_idx = int(np.argmax(combined))
        random_result[score_name] = {
            "best_index": best_idx,
            "best_summary": candidate_infos[best_idx]["summary_text"],
            "best_combined_score": float(combined[best_idx]),
        }

    baseline_best_idx = int(np.argmax(lm_scores))

    return {
        "baseline_best_index": baseline_best_idx,
        "baseline_best_summary": candidate_infos[baseline_best_idx]["summary_text"],
        "beta_rerank": rerank_result,
        "beta_reverse_cl": reverse_result,
        "beta_random_cl": random_result,
        "candidates": candidate_infos,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Filter out candidates with delta_center == 0, drop empty samples, and recompute reranking."
    )
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="CL score = delta_center + alpha * w1")
    parser.add_argument("--beta_list", type=str, default="0,0.5,1.0,2.0",
                        help="comma-separated beta values")
    args = parser.parse_args()

    beta_list = parse_beta_list(args.beta_list)

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_samples_before = 0
    total_samples_after = 0
    removed_all_zero_samples = 0

    total_candidates_before = 0
    total_candidates_after = 0
    removed_zero_delta_candidates = 0

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line_idx, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue

            total_samples_before += 1
            sample = json.loads(line)

            candidates = sample.get("candidates", [])
            total_candidates_before += len(candidates)

            new_candidates = []
            for cand in candidates:
                delta = cand.get("delta_center", 0.0)
                if is_zero_delta(delta, eps=args.eps):
                    removed_zero_delta_candidates += 1
                else:
                    new_candidates.append(cand)

            if len(new_candidates) == 0:
                removed_all_zero_samples += 1
                continue

            total_candidates_after += len(new_candidates)
            total_samples_after += 1

            # 用过滤后的 candidates 重算 rerank
            reranked = rerank_candidates(
                candidate_infos=new_candidates,
                alpha=args.alpha,
                beta_list=beta_list,
            )

            # 保留原样本的其他字段
            preserved = {}
            for k, v in sample.items():
                if k not in {
                    "baseline_best_index",
                    "baseline_best_summary",
                    "beta_rerank",
                    "beta_reverse_cl",
                    "beta_random_cl",
                    "candidates",
                }:
                    preserved[k] = v

            preserved.update(reranked)
            preserved["num_candidates_before_filter"] = len(candidates)
            preserved["num_candidates_after_filter"] = len(new_candidates)

            fout.write(json.dumps(preserved, ensure_ascii=False) + "\n")

    print("=== Filtering + reranking finished ===")
    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Total samples before: {total_samples_before}")
    print(f"Total samples after: {total_samples_after}")
    print(f"Removed all-zero-delta samples: {removed_all_zero_samples}")
    print(f"Total candidates before: {total_candidates_before}")
    print(f"Total candidates after: {total_candidates_after}")
    print(f"Removed zero-delta candidates: {removed_zero_delta_candidates}")
    print(f"Zero-threshold eps: {args.eps}")
    print(f"Alpha: {args.alpha}")
    print(f"Beta list: {beta_list}")


if __name__ == "__main__":
    main()