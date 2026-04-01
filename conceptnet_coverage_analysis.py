import os
import json
from collections import defaultdict
import pandas as pd

DATA_DIR = "/root/autodl-fs/zyq/datasets"

datasets = [
    "xsum",
    "cnn_dailymail",
    "ccsum",
    "wikihow",
    "reddit",
    "samsum",
    "pubmed-article-summarization-dataset",
    "govreport-summarization",
]

modelnames = [
    "bart-large",
    "pegasus-large",
    "t5-large",
    "Llama-3.2-3B-Instruct",
    "Phi-4-mini-instruct",
    "Qwen3-4B",
    "Ministral-8B-Instruct-2410",
    "vicuna-7b-v1.5",
]

INPUT_NAME = "test_2k_noun.jsonl"
OUTPUT_NAME = "test_2k_hyp_and_syn_conceptnet_only.jsonl"

SAVE_CSV = "conceptnet_coverage_all.csv"
SAVE_JSON = "conceptnet_coverage_all.json"


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def count_total_targets_from_input(input_path):
    data = load_jsonl(input_path)
    total_docs = len(data)
    total_targets = 0

    for item in data:
        nouns = item.get("nouns", [])
        total_targets += len(nouns)

    return total_docs, total_targets


def analyze_conceptnet_output(output_path):
    """
    直接从已有的 hyp/syn 输出文件统计 coverage
    默认编码规则：
      hyp_dist_mat:
        1   -> hypernym match
        -2  -> both hyp and syn
        inf -> no match
        -1  -> invalid / no lesk
      syn_dist_mat:
        1   -> synonym match
        -2  -> both hyp and syn
        inf -> no match
        -1  -> invalid / no lesk
    """
    data = load_jsonl(output_path)
    stats = defaultdict(int)

    # 避免同一 doc_id + tgt_word 重复计数
    seen_targets = set()

    for item in data:
        doc_id = item.get("doc_id", None)
        nouns = item.get("nouns", [])

        stats["num_docs_in_output"] += 1

        for noun_info in nouns:
            tgt_word = noun_info.get("tgt_word", "").strip()
            hyp_dist_mat = noun_info.get("hyp_dist_mat", [])
            syn_dist_mat = noun_info.get("syn_dist_mat", [])

            target_key = (doc_id, tgt_word)
            if target_key in seen_targets:
                continue
            seen_targets.add(target_key)

            stats["num_targets_in_output"] += 1

            has_hyp_match = False
            has_syn_match = False
            has_any_rel_match = False

            num_hyp_matches = 0
            num_syn_matches = 0
            num_any_rel_matches = 0
            num_candidate_pairs = 0

            # hypernym
            for row in hyp_dist_mat:
                for v in row:
                    num_candidate_pairs += 1
                    if v == 1 or v == -2:
                        has_hyp_match = True
                        has_any_rel_match = True
                        num_hyp_matches += 1
                        num_any_rel_matches += 1

            # synonym
            for row in syn_dist_mat:
                for v in row:
                    if v == 1 or v == -2:
                        has_syn_match = True
                        has_any_rel_match = True
                        num_syn_matches += 1
                        num_any_rel_matches += 1

            if has_hyp_match:
                stats["num_targets_with_hyp_match"] += 1
            if has_syn_match:
                stats["num_targets_with_syn_match"] += 1
            if has_any_rel_match:
                stats["num_targets_with_any_rel_match"] += 1
            else:
                stats["num_targets_with_no_rel_match"] += 1

            stats["num_hyp_matches"] += num_hyp_matches
            stats["num_syn_matches"] += num_syn_matches
            stats["num_any_rel_matches"] += num_any_rel_matches
            stats["num_candidate_pairs"] += num_candidate_pairs

    return dict(stats)


def compute_one_pair(dataset, model):
    folder = os.path.join(DATA_DIR, dataset, model)
    input_path = os.path.join(folder, INPUT_NAME)
    output_path = os.path.join(folder, OUTPUT_NAME)
    
    if not os.path.exists(input_path):
        return {
            "dataset": dataset,
            "model": model,
            "status": f"missing {INPUT_NAME}"
        }

    if not os.path.exists(output_path):
        return {
            "dataset": dataset,
            "model": model,
            "status": f"missing {OUTPUT_NAME}"
        }

    total_docs_input, total_targets_input = count_total_targets_from_input(input_path)
    output_stats = analyze_conceptnet_output(output_path)

    num_targets_in_output = output_stats.get("num_targets_in_output", 0)
    num_targets_with_hyp_match = output_stats.get("num_targets_with_hyp_match", 0)
    num_targets_with_syn_match = output_stats.get("num_targets_with_syn_match", 0)
    num_targets_with_any_rel_match = output_stats.get("num_targets_with_any_rel_match", 0)

    num_hyp_matches = output_stats.get("num_hyp_matches", 0)
    num_syn_matches = output_stats.get("num_syn_matches", 0)
    num_any_rel_matches = output_stats.get("num_any_rel_matches", 0)
    num_candidate_pairs = output_stats.get("num_candidate_pairs", 0)

    results = {
        "dataset": dataset,
        "model": model,
        "status": "ok",

        "input_total_docs": total_docs_input,
        "input_total_targets": total_targets_input,

        "output_num_docs": output_stats.get("num_docs_in_output", 0),
        "output_num_targets": num_targets_in_output,

        "num_targets_with_hyp_match": num_targets_with_hyp_match,
        "num_targets_with_syn_match": num_targets_with_syn_match,
        "num_targets_with_any_rel_match": num_targets_with_any_rel_match,

        # 以原始输入总 target 为分母
        "target_hypernym_match_coverage_over_input": (
            num_targets_with_hyp_match / total_targets_input if total_targets_input else 0.0
        ),
        "target_synonym_match_coverage_over_input": (
            num_targets_with_syn_match / total_targets_input if total_targets_input else 0.0
        ),
        "target_any_relation_match_coverage_over_input": (
            num_targets_with_any_rel_match / total_targets_input if total_targets_input else 0.0
        ),

        # 以输出文件中的 target 为分母
        "target_hypernym_match_coverage_over_output": (
            num_targets_with_hyp_match / num_targets_in_output if num_targets_in_output else 0.0
        ),
        "target_synonym_match_coverage_over_output": (
            num_targets_with_syn_match / num_targets_in_output if num_targets_in_output else 0.0
        ),
        "target_any_relation_match_coverage_over_output": (
            num_targets_with_any_rel_match / num_targets_in_output if num_targets_in_output else 0.0
        ),

        "num_candidate_pairs": num_candidate_pairs,
        "num_hyp_matches": num_hyp_matches,
        "num_syn_matches": num_syn_matches,
        "num_any_rel_matches": num_any_rel_matches,

        "candidate_pair_hypernym_rate": (
            num_hyp_matches / num_candidate_pairs if num_candidate_pairs else 0.0
        ),
        "candidate_pair_synonym_rate": (
            num_syn_matches / num_candidate_pairs if num_candidate_pairs else 0.0
        ),
        "candidate_pair_any_relation_rate": (
            num_any_rel_matches / num_candidate_pairs if num_candidate_pairs else 0.0
        ),
    }

    return results


def main():
    all_results = []

    for dataset in datasets:
        for model in modelnames:
            print(f"Processing {dataset} | {model}")
            result = compute_one_pair(dataset, model)
            all_results.append(result)

    # 保存 json
    with open(SAVE_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 保存 csv
    df = pd.DataFrame(all_results)
    df.to_csv(SAVE_CSV, index=False, encoding="utf-8-sig")

    print(f"\nSaved JSON: {SAVE_JSON}")
    print(f"Saved CSV : {SAVE_CSV}")

    # 只显示成功结果的关键列
    df_ok = df[df["status"] == "ok"].copy()
    if len(df_ok) > 0:
        cols = [
            "dataset",
            "model",
            "input_total_targets",
            "output_num_targets",
            "target_hypernym_match_coverage_over_input",
            "target_synonym_match_coverage_over_input",
            "target_any_relation_match_coverage_over_input",
            "candidate_pair_any_relation_rate",
        ]
        print("\n=== Coverage summary (ok only) ===")
        print(df_ok[cols].to_string(index=False))
    else:
        print("\nNo valid results found.")


if __name__ == "__main__":
    main()