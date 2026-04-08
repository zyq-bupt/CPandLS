#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Check how many examples are actually changed by reranking.

Input:
  JSONL output from cl_offline_rerank.py

What it reports:
  1) Switch rate of each reranking system vs baseline
  2) Optional pairwise switch rate vs another system family
  3) Optional text-level exact-match switch rate based on summaries
  4) Per-example switched records for later inspection

Expected JSONL schema from cl_offline_rerank.py:
  - baseline_best_index
  - baseline_best_summary
  - beta_rerank: {beta_x: {best_index, best_summary, ...}}
  - beta_reverse_cl: {...}
  - beta_random_cl: {...}
  - candidates: [{summary_text, lm_score, delta_center, w1, cl_score, ...}, ...]
"""

import os
import re
import csv
import json
import argparse
from collections import OrderedDict
from typing import Dict, Any, List, Optional


def load_jsonl(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def parse_beta_suffix(key: str) -> str:
    m = re.match(r"beta_(.+)", key)
    return m.group(1) if m else key


def normalize_text(s: str) -> str:
    return " ".join((s or "").strip().split())


def extract_system_outputs(rec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Return a flat dict:
      system_name -> {best_index, best_summary}
    """
    out: Dict[str, Dict[str, Any]] = OrderedDict()

    out['baseline'] = {
        'best_index': rec.get('baseline_best_index', None),
        'best_summary': rec.get('baseline_best_summary', ''),
    }

    for key, payload in rec.get('beta_rerank', {}).items():
        beta = parse_beta_suffix(key)
        out[f'cl_beta_{beta}'] = {
            'best_index': payload.get('best_index', None),
            'best_summary': payload.get('best_summary', ''),
        }

    for key, payload in rec.get('beta_reverse_cl', {}).items():
        beta = parse_beta_suffix(key)
        out[f'reverse_beta_{beta}'] = {
            'best_index': payload.get('best_index', None),
            'best_summary': payload.get('best_summary', ''),
        }

    for key, payload in rec.get('beta_random_cl', {}).items():
        beta = parse_beta_suffix(key)
        out[f'random_beta_{beta}'] = {
            'best_index': payload.get('best_index', None),
            'best_summary': payload.get('best_summary', ''),
        }

    return out


def get_candidate(rec: Dict[str, Any], idx: Optional[int]) -> Optional[Dict[str, Any]]:
    cands = rec.get('candidates', []) or []
    if idx is None or not isinstance(idx, int):
        return None
    if idx < 0 or idx >= len(cands):
        return None
    return cands[idx]


def compare_systems(records: List[Dict[str, Any]], left: str, right: str) -> Dict[str, Any]:
    total = 0
    switched_by_index = 0
    switched_by_text = 0
    valid_index_count = 0
    switched_examples = []

    for i, rec in enumerate(records):
        systems = extract_system_outputs(rec)
        if left not in systems or right not in systems:
            continue
        total += 1

        li = systems[left].get('best_index', None)
        ri = systems[right].get('best_index', None)
        lt = normalize_text(systems[left].get('best_summary', ''))
        rt = normalize_text(systems[right].get('best_summary', ''))

        # Index-based comparison
        if li is not None and ri is not None:
            valid_index_count += 1
            if li != ri:
                switched_by_index += 1

        # Text-based comparison
        if lt != rt:
            switched_by_text += 1
            switched_examples.append({
                'example_id': i,
                'left_system': left,
                'right_system': right,
                'left_best_index': li,
                'right_best_index': ri,
                'left_best_summary': systems[left].get('best_summary', ''),
                'right_best_summary': systems[right].get('best_summary', ''),
                'article': rec.get('article', ''),
                'left_candidate': get_candidate(rec, li),
                'right_candidate': get_candidate(rec, ri),
            })

    return {
        'left_system': left,
        'right_system': right,
        'num_examples_compared': total,
        'valid_index_count': valid_index_count,
        'switch_count_by_index': switched_by_index,
        'switch_rate_by_index': (switched_by_index / valid_index_count) if valid_index_count > 0 else None,
        'switch_count_by_text': switched_by_text,
        'switch_rate_by_text': (switched_by_text / total) if total > 0 else None,
        'switched_examples': switched_examples,
    }


def collect_all_system_names(records: List[Dict[str, Any]]) -> List[str]:
    seen = OrderedDict()
    for rec in records:
        for name in extract_system_outputs(rec).keys():
            seen[name] = True
    return list(seen.keys())


def summarize_against_baseline(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    systems = collect_all_system_names(records)
    rows = []
    for sys_name in systems:
        if sys_name == 'baseline':
            continue
        rows.append(compare_systems(records, 'baseline', sys_name))
    return rows


def save_summary_csv(rows: List[Dict[str, Any]], path: str):
    fields = [
        'left_system', 'right_system', 'num_examples_compared', 'valid_index_count',
        'switch_count_by_index', 'switch_rate_by_index',
        'switch_count_by_text', 'switch_rate_by_text'
    ]
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def save_switched_examples_jsonl(rows: List[Dict[str, Any]], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for row in rows:
        right = row['right_system']
        path = os.path.join(out_dir, f'switched_examples__baseline_vs__{right}.jsonl')
        with open(path, 'w', encoding='utf-8') as f:
            for ex in row['switched_examples']:
                f.write(json.dumps(ex, ensure_ascii=False) + '\n')


def pretty_rate(x: Optional[float]) -> str:
    if x is None:
        return 'NA'
    return f'{100.0 * x:.2f}%'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerank_jsonl', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--compare_left', type=str, default=None,
                        help='Optional custom pairwise comparison: left system name')
    parser.add_argument('--compare_right', type=str, default=None,
                        help='Optional custom pairwise comparison: right system name')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    records = load_jsonl(args.rerank_jsonl, max_samples=args.max_samples)

    if not records:
        raise ValueError('No records loaded from rerank_jsonl.')

    systems = collect_all_system_names(records)
    print('Detected systems:')
    for s in systems:
        print(f'  - {s}')

    rows = summarize_against_baseline(records)

    summary_json = os.path.join(args.output_dir, 'switch_rate_summary.json')
    summary_csv = os.path.join(args.output_dir, 'switch_rate_summary.csv')
    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    save_summary_csv(rows, summary_csv)
    save_switched_examples_jsonl(rows, os.path.join(args.output_dir, 'switched_examples'))

    print('\n=== Switch rate vs baseline ===')
    for row in rows:
        print(
            f"{row['right_system']}: "
            f"index_switch={row['switch_count_by_index']}/{row['valid_index_count']} ({pretty_rate(row['switch_rate_by_index'])}), "
            f"text_switch={row['switch_count_by_text']}/{row['num_examples_compared']} ({pretty_rate(row['switch_rate_by_text'])})"
        )

    if args.compare_left and args.compare_right:
        pair = compare_systems(records, args.compare_left, args.compare_right)
        pair_path = os.path.join(args.output_dir, f'pairwise__{args.compare_left}__vs__{args.compare_right}.json')
        with open(pair_path, 'w', encoding='utf-8') as f:
            json.dump(pair, f, ensure_ascii=False, indent=2)

        print('\n=== Custom pairwise comparison ===')
        print(
            f"{args.compare_left} vs {args.compare_right}: "
            f"index_switch={pair['switch_count_by_index']}/{pair['valid_index_count']} ({pretty_rate(pair['switch_rate_by_index'])}), "
            f"text_switch={pair['switch_count_by_text']}/{pair['num_examples_compared']} ({pretty_rate(pair['switch_rate_by_text'])})"
        )

    print(f'\nSaved summary to: {summary_json}')
    print(f'Saved csv to: {summary_csv}')
    print(f'Saved switched examples to: {os.path.join(args.output_dir, "switched_examples")}')


if __name__ == '__main__':
    main()
