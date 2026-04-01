import os
import json
from collections import defaultdict
import pandas as pd

# =========================================================
# Configuration
# =========================================================
DATA_DIR = "/root/autodl-fs/zyq/datasets"

DATASETS = [
    "xsum",
    "cnn_dailymail",
    "ccsum",
    "wikihow",
    "reddit",
    "samsum",
    "pubmed-article-summarization-dataset",
    "govreport-summarization",
]

MODELS = [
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

# True: use test_2k_noun.jsonl as denominator (recommended for reviewer response)
# False: use output file target count as denominator
USE_INPUT_AS_DENOMINATOR = True

SAVE_CSV = "conceptnet_coverage_all.csv"
SAVE_JSON = "conceptnet_coverage_all.json"


# =========================================================
# Helpers
# =========================================================
def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def count_targets_from_input(input_path):
    """
    Count total target nouns from test_2k_noun.jsonl
    """
    data = load_jsonl(input_path)
    total_docs = len(data)
    total_targets = 0

    for item in data:
        total_targets += len(item.get("nouns", []))

    return total_docs, total_targets


def analyze_output_file(output_path):
    """
    Analyze test_2k_hyp_and_syn_conceptnet_only.jsonl

    Expected structure of each record:
    {
      "doc_id": ...,
      "article": "...",
      "candidate": "...",
      "nouns": [
        {
          "tgt_word": "...",
          "topk_candidate_words": [...],
          "hyp_dist_mat": [...],
          "syn_dist_mat": [...]
        }
      ]
    }

    Encoding:
      hyp_dist_mat:
        1   -> hypernym match
        -2  -> both hyp and syn
        inf -> no match
        -1  -> invalid / lesk failure
      syn_dist_mat:
        1   -> synonym match
        -2  -> both hyp and syn
        inf -> no match
        -1  -> invalid / lesk failure
    """
    data = load_jsonl(output_path)
    stats = defaultdict(int)

    # avoid duplicate counting of the same target within a document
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
            num_invalid_hyp_entries = 0
            num_invalid_syn_entries = 0

            # hypernym matrix
            for row in hyp_dist_mat:
                for v in row:
                    num_candidate_pairs += 1
                    if v == -1:
                        num_invalid_hyp_entries += 1
                    if v == 1 or v == -2:
                        has_hyp_match = True
                        has_any_rel_match = True
                        num_hyp_matches += 1
                        num_any_rel_matches += 1

            # synonym matrix
            for row in syn_dist_mat:
                for v in row:
                    if v == -1:
                        num_invalid_syn_entries += 1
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
            stats["num_invalid_hyp_entries"] += num_invalid_hyp_entries
            stats["num_invalid_syn_entries"] += num_invalid_syn_entries

    return dict(stats)


def compute_one_pair(dataset, model):
    folder = os.path.join(DATA_DIR, dataset, model)
    input_path = os.path.join(folder, INPUT_NAME)
    output_path = os.path.join(folder, OUTPUT_NAME)

    if not os.path.exists(output_path):
        return {
            "dataset": dataset,
            "model": model,
            "status": f"missing {OUTPUT_NAME}",
        }

    input_total_docs = None
    input_total_targets = None

    if USE_INPUT_AS_DENOMINATOR:
        if not os.path.exists(input_path):
            return {
                "dataset": dataset,
                "model": model,
                "status": f"missing {INPUT_NAME}",
            }
        input_total_docs, input_total_targets = count_targets_from_input(input_path)

    output_stats = analyze_output_file(output_path)

    output_num_targets = output_stats.get("num_targets_in_output", 0)
    num_targets_with_hyp_match = output_stats.get("num_targets_with_hyp_match", 0)
    num_targets_with_syn_match = output_stats.get("num_targets_with_syn_match", 0)
    num_targets_with_any_rel_match = output_stats.get("num_targets_with_any_rel_match", 0)

    num_hyp_matches = output_stats.get("num_hyp_matches", 0)
    num_syn_matches = output_stats.get("num_syn_matches", 0)
    num_any_rel_matches = output_stats.get("num_any_rel_matches", 0)
    num_candidate_pairs = output_stats.get("num_candidate_pairs", 0)

    denominator_targets = input_total_targets if USE_INPUT_AS_DENOMINATOR else output_num_targets

    results = {
        "dataset": dataset,
        "model": model,
        "status": "ok",
        "denominator_mode": "input_total_targets" if USE_INPUT_AS_DENOMINATOR else "output_num_targets",

        "input_total_docs": input_total_docs,
        "input_total_targets": input_total_targets,

        "output_num_docs": output_stats.get("num_docs_in_output", 0),
        "output_num_targets": output_num_targets,

        "num_targets_with_hyp_match": num_targets_with_hyp_match,
        "num_targets_with_syn_match": num_targets_with_syn_match,
        "num_targets_with_any_rel_match": num_targets_with_any_rel_match,
        "num_targets_with_no_rel_match": output_stats.get("num_targets_with_no_rel_match", 0),

        "target_hypernym_match_coverage": (
            num_targets_with_hyp_match / denominator_targets if denominator_targets else 0.0
        ),
        "target_synonym_match_coverage": (
            num_targets_with_syn_match / denominator_targets if denominator_targets else 0.0
        ),
        "target_any_relation_match_coverage": (
            num_targets_with_any_rel_match / denominator_targets if denominator_targets else 0.0
        ),

        "num_candidate_pairs": num_candidate_pairs,
        "num_hyp_matches": num_hyp_matches,
        "num_syn_matches": num_syn_matches,
        "num_any_rel_matches": num_any_rel_matches,
        "num_invalid_hyp_entries": output_stats.get("num_invalid_hyp_entries", 0),
        "num_invalid_syn_entries": output_stats.get("num_invalid_syn_entries", 0),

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

    for dataset in DATASETS:
        for model in MODELS:
            print(f"Processing {dataset} | {model}")
            result = compute_one_pair(dataset, model)
            all_results.append(result)

    with open(SAVE_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    df = pd.DataFrame(all_results)
    df.to_csv(SAVE_CSV, index=False, encoding="utf-8-sig")

    print(f"\nSaved JSON: {SAVE_JSON}")
    print(f"Saved CSV : {SAVE_CSV}")

    df_ok = df[df["status"] == "ok"].copy()
    if len(df_ok) > 0:
        cols = [
            "dataset",
            "model",
            "input_total_targets",
            "output_num_targets",
            "target_hypernym_match_coverage",
            "target_synonym_match_coverage",
            "target_any_relation_match_coverage",
            "candidate_pair_any_relation_rate",
        ]
        cols = [c for c in cols if c in df_ok.columns]
        print("\n=== Coverage summary (ok only) ===")
        print(df_ok[cols].to_string(index=False))
    else:
        print("\nNo valid results found.")


if __name__ == "__main__":
    main()
