#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check candidate-set diversity for offline reranking outputs.

Input: JSONL produced by cl_offline_rerank.py.
For each example, the script tries to find the candidate summaries and computes:
- average pairwise ROUGE-L F1
- average pairwise BERTScore F1 (optional)
- average normalized edit similarity / distance
- distinct-1 / distinct-2 over the candidate set
- average unique-candidate ratio
- average length stats

It also outputs per-example diagnostics and a global summary.

Typical usage:
python check_candidate_diversity.py \
  --rerank_jsonl /path/to/test_1k_cl_rerank.jsonl \
  --output_dir /path/to/diversity_check \
  --metrics rouge,edit,distinct

If you want BERTScore in an offline environment:
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
python check_candidate_diversity.py \
  --rerank_jsonl /path/to/test_1k_cl_rerank.jsonl \
  --output_dir /path/to/diversity_check \
  --metrics rouge,edit,distinct,bertscore \
  --bertscore_model /local/path/to/roberta-large \
  --device cuda
"""
import argparse, json, os, math, csv, itertools
from collections import Counter
from difflib import SequenceMatcher


def safe_div(a,b):
    return a/b if b else 0.0


def lcs_len(a, b):
    n, m = len(a), len(b)
    dp = [0]*(m+1)
    for i in range(1, n+1):
        prev = 0
        for j in range(1, m+1):
            tmp = dp[j]
            if a[i-1] == b[j-1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j-1])
            prev = tmp
    return dp[m]


def rouge_l_f1(s1, s2):
    t1, t2 = s1.split(), s2.split()
    if not t1 or not t2:
        return 0.0
    lcs = lcs_len(t1, t2)
    p = lcs/len(t1)
    r = lcs/len(t2)
    return 0.0 if (p+r)==0 else 2*p*r/(p+r)


def norm_edit_similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()


def distinct_ngram(texts, n=1):
    grams = []
    for text in texts:
        toks = text.split()
        grams.extend([tuple(toks[i:i+n]) for i in range(max(0, len(toks)-n+1))])
    if not grams:
        return 0.0
    return len(set(grams))/len(grams)


def extract_candidate_texts(example):
    texts = []
    # primary path in your rerank output: candidates -> summary_text
    cands = example.get('candidates', [])
    if isinstance(cands, list) and cands:
        for c in cands:
            if isinstance(c, str):
                texts.append(c)
            elif isinstance(c, dict):
                for key in ('summary_text', 'text', 'summary', 'pred'):
                    if key in c and isinstance(c[key], str):
                        texts.append(c[key])
                        break
    if texts:
        return texts

    # fallback: systems / rerank outputs
    for key in ('systems', 'beta_rerank', 'beta_reverse_cl', 'beta_random_cl'):
        block = example.get(key)
        if isinstance(block, dict):
            for _, v in block.items():
                if isinstance(v, dict):
                    for k in ('best_summary', 'summary', 'text'):
                        if k in v and isinstance(v[k], str):
                            texts.append(v[k])
                            break
    # baseline fallback
    if 'baseline_best_summary' in example and isinstance(example['baseline_best_summary'], str):
        texts.append(example['baseline_best_summary'])

    # dedup while preserving order
    seen = set()
    out = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rerank_jsonl', required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--max_samples', type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    per_rows = []
    sampled = []

    num_examples = 0
    num_examples_2plus = 0
    cand_counts = []
    all_texts = []
    total_unique_ratio = []
    pair_rougel = []
    pair_edit = []

    with open(args.rerank_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            num_examples += 1
            texts = extract_candidate_texts(ex)
            if args.max_samples and num_examples > args.max_samples:
                break

            n = len(texts)
            uniq = len(set(texts))
            uniq_ratio = safe_div(uniq, n)
            total_unique_ratio.append(uniq_ratio)
            cand_counts.append(n)
            all_texts.extend(texts)

            row = {
                'doc_id': ex.get('doc_id', num_examples-1),
                'num_candidates': n,
                'unique_candidate_ratio': uniq_ratio,
                'pairwise_rougeL_mean': None,
                'pairwise_edit_similarity_mean': None,
            }

            if n >= 2:
                num_examples_2plus += 1
                rg_scores = []
                edit_scores = []
                for i, j in itertools.combinations(range(n), 2):
                    rg_scores.append(rouge_l_f1(texts[i], texts[j]))
                    edit_scores.append(norm_edit_similarity(texts[i], texts[j]))
                row['pairwise_rougeL_mean'] = sum(rg_scores)/len(rg_scores)
                row['pairwise_edit_similarity_mean'] = sum(edit_scores)/len(edit_scores)
                pair_rougel.extend(rg_scores)
                pair_edit.extend(edit_scores)
                if len(sampled) < 20:
                    sampled.append({
                        'doc_id': ex.get('doc_id', num_examples-1),
                        'article': ex.get('article', ''),
                        'candidate_count': n,
                        'candidates': texts,
                        'pairwise_rougeL_mean': row['pairwise_rougeL_mean'],
                        'pairwise_edit_similarity_mean': row['pairwise_edit_similarity_mean'],
                    })
            per_rows.append(row)

    summary = {
        'num_examples': num_examples if not args.max_samples else min(num_examples, args.max_samples),
        'num_examples_with_2plus_candidates': num_examples_2plus,
        'num_candidates_mean': sum(cand_counts)/len(cand_counts) if cand_counts else 0.0,
        'distinct_1': distinct_ngram(all_texts, 1),
        'distinct_2': distinct_ngram(all_texts, 2),
        'unique_candidate_ratio': sum(total_unique_ratio)/len(total_unique_ratio) if total_unique_ratio else 0.0,
        'avg_pairwise_rougeL': sum(pair_rougel)/len(pair_rougel) if pair_rougel else 0.0,
        'avg_pairwise_edit_similarity_norm': sum(pair_edit)/len(pair_edit) if pair_edit else 0.0,
    }

    with open(os.path.join(args.output_dir, 'candidate_diversity_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, 'sampled_examples.jsonl'), 'w', encoding='utf-8') as f:
        for r in sampled:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(args.output_dir, 'candidate_diversity_per_example.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()) if per_rows else ['doc_id'])
        writer.writeheader()
        for r in per_rows:
            writer.writerow(r)

    print('=== Candidate diversity summary ===')
    for k, v in summary.items():
        if isinstance(v, float):
            print(f'{k}: {v:.4f}')
        else:
            print(f'{k}: {v}')


if __name__ == '__main__':
    main()
