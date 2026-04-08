#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Check 2: candidate-set score diagnostics for CL offline reranking.

What this script analyzes from cl_offline_rerank.py output:
1) Candidate-set variance / std of LM and CL scores for each example
2) How much the selected candidate differs from baseline in LM / CL score
3) Rank positions of selected candidates under LM and CL
4) Candidate-set correlation between LM score and CL score
5) Per-example records for switched examples, for manual inspection

Expected JSONL schema from cl_offline_rerank.py:
  - baseline_best_index
  - baseline_best_summary
  - beta_rerank: {beta_x: {best_index, best_summary, ...}}
  - beta_reverse_cl: {...}
  - beta_random_cl: {...}
  - candidates: [
      {
        summary_text, lm_score, delta_center, w1, cl_score, lm_score_z, cl_score_z,
        valid_noun_count, noun_records, ...
      }, ...
    ]
"""

import os
import re
import csv
import json
import math
import argparse
from collections import OrderedDict, defaultdict
from typing import Dict, Any, List, Optional, Tuple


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


def mean(xs: List[float]) -> Optional[float]:
    if not xs:
        return None
    return sum(xs) / len(xs)


def variance(xs: List[float]) -> Optional[float]:
    if not xs:
        return None
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


def stddev(xs: List[float]) -> Optional[float]:
    v = variance(xs)
    return math.sqrt(v) if v is not None else None


def covariance(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) == 0:
        return None
    mx = mean(xs)
    my = mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / len(xs)


def pearson_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    sx = stddev(xs)
    sy = stddev(ys)
    if sx is None or sy is None or sx < 1e-12 or sy < 1e-12:
        return None
    cov = covariance(xs, ys)
    return cov / (sx * sy)


def rankdata_average(values: List[float]) -> List[float]:
    """Average ranks, ascending order (smallest rank=1)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = rankdata_average(xs)
    ry = rankdata_average(ys)
    return pearson_corr(rx, ry)


def descending_rank_of_index(values: List[float], idx: int) -> Optional[int]:
    if idx is None or idx < 0 or idx >= len(values):
        return None
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    # rank = 1 is best / largest
    for r, j in enumerate(order, start=1):
        if j == idx:
            return r
    return None


SYSTEM_FAMILIES = [
    ('beta_rerank', 'cl_beta_{}'),
    ('beta_reverse_cl', 'reverse_beta_{}'),
    ('beta_random_cl', 'random_beta_{}'),
]


def extract_system_outputs(rec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = OrderedDict()
    out['baseline'] = {
        'best_index': rec.get('baseline_best_index', None),
        'best_summary': rec.get('baseline_best_summary', ''),
    }
    for field, pattern in SYSTEM_FAMILIES:
        for key, payload in rec.get(field, {}).items():
            beta = parse_beta_suffix(key)
            out[pattern.format(beta)] = {
                'best_index': payload.get('best_index', None),
                'best_summary': payload.get('best_summary', ''),
            }
    return out


def valid_candidates(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    return rec.get('candidates', []) or []


def get_candidate(rec: Dict[str, Any], idx: Optional[int]) -> Optional[Dict[str, Any]]:
    cands = valid_candidates(rec)
    if idx is None or not isinstance(idx, int):
        return None
    if idx < 0 or idx >= len(cands):
        return None
    return cands[idx]


def extract_scores(cands: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    lm = []
    cl = []
    delta = []
    w1 = []
    nouns = []
    for c in cands:
        lm.append(float(c.get('lm_score', 0.0)))
        if 'cl_score' in c:
            cl.append(float(c.get('cl_score', 0.0)))
        else:
            cl.append(float(c.get('delta_center', 0.0)) + float(c.get('w1', 0.0)))
        delta.append(float(c.get('delta_center', 0.0)))
        w1.append(float(c.get('w1', 0.0)))
        nouns.append(float(c.get('valid_noun_count', 0)))
    return {
        'lm_score': lm,
        'cl_score': cl,
        'delta_center': delta,
        'w1': w1,
        'valid_noun_count': nouns,
    }


def compute_example_diagnostics(rec: Dict[str, Any], system_name: str) -> Optional[Dict[str, Any]]:
    systems = extract_system_outputs(rec)
    if system_name not in systems or 'baseline' not in systems:
        return None

    cands = valid_candidates(rec)
    if not cands:
        return None

    scores = extract_scores(cands)
    lm_scores = scores['lm_score']
    cl_scores = scores['cl_score']
    delta_scores = scores['delta_center']
    w1_scores = scores['w1']
    noun_scores = scores['valid_noun_count']

    base_idx = systems['baseline'].get('best_index', None)
    sys_idx = systems[system_name].get('best_index', None)
    if base_idx is None or sys_idx is None:
        return None
    if base_idx < 0 or base_idx >= len(cands) or sys_idx < 0 or sys_idx >= len(cands):
        return None

    base_c = cands[base_idx]
    sys_c = cands[sys_idx]

    lm_corr_p = pearson_corr(lm_scores, cl_scores)
    lm_corr_s = spearman_corr(lm_scores, cl_scores)

    text_switched = normalize_text(systems['baseline'].get('best_summary', '')) != normalize_text(systems[system_name].get('best_summary', ''))
    index_switched = base_idx != sys_idx

    return {
        'doc_id': rec.get('doc_id', None),
        'system': system_name,
        'num_candidates': len(cands),
        'baseline_index': base_idx,
        'system_index': sys_idx,
        'index_switched': index_switched,
        'text_switched': text_switched,
        'baseline_summary': systems['baseline'].get('best_summary', ''),
        'system_summary': systems[system_name].get('best_summary', ''),
        'article': rec.get('article', ''),

        'candidate_lm_mean': mean(lm_scores),
        'candidate_lm_std': stddev(lm_scores),
        'candidate_cl_mean': mean(cl_scores),
        'candidate_cl_std': stddev(cl_scores),
        'candidate_delta_center_std': stddev(delta_scores),
        'candidate_w1_std': stddev(w1_scores),
        'candidate_valid_noun_count_std': stddev(noun_scores),
        'candidate_lm_cl_pearson': lm_corr_p,
        'candidate_lm_cl_spearman': lm_corr_s,

        'baseline_lm_score': float(base_c.get('lm_score', 0.0)),
        'baseline_cl_score': float(base_c.get('cl_score', float(base_c.get('delta_center', 0.0)) + float(base_c.get('w1', 0.0)))),
        'baseline_delta_center': float(base_c.get('delta_center', 0.0)),
        'baseline_w1': float(base_c.get('w1', 0.0)),
        'baseline_valid_noun_count': int(base_c.get('valid_noun_count', 0)),
        'baseline_lm_rank_desc': descending_rank_of_index(lm_scores, base_idx),
        'baseline_cl_rank_desc': descending_rank_of_index(cl_scores, base_idx),

        'system_lm_score': float(sys_c.get('lm_score', 0.0)),
        'system_cl_score': float(sys_c.get('cl_score', float(sys_c.get('delta_center', 0.0)) + float(sys_c.get('w1', 0.0)))),
        'system_delta_center': float(sys_c.get('delta_center', 0.0)),
        'system_w1': float(sys_c.get('w1', 0.0)),
        'system_valid_noun_count': int(sys_c.get('valid_noun_count', 0)),
        'system_lm_rank_desc': descending_rank_of_index(lm_scores, sys_idx),
        'system_cl_rank_desc': descending_rank_of_index(cl_scores, sys_idx),

        'delta_lm_score_system_minus_baseline': float(sys_c.get('lm_score', 0.0) - base_c.get('lm_score', 0.0)),
        'delta_cl_score_system_minus_baseline': float(
            (sys_c.get('cl_score', float(sys_c.get('delta_center', 0.0)) + float(sys_c.get('w1', 0.0)))) -
            (base_c.get('cl_score', float(base_c.get('delta_center', 0.0)) + float(base_c.get('w1', 0.0))))
        ),
        'delta_valid_noun_count_system_minus_baseline': int(sys_c.get('valid_noun_count', 0) - base_c.get('valid_noun_count', 0)),
    }


def aggregate_examples(rows: List[Dict[str, Any]], system_name: str) -> Dict[str, Any]:
    def collect(key: str, switched_only: bool = False) -> List[float]:
        xs = []
        for r in rows:
            if switched_only and not r['index_switched']:
                continue
            v = r.get(key, None)
            if v is None:
                continue
            xs.append(float(v))
        return xs

    total = len(rows)
    switched = sum(1 for r in rows if r['index_switched'])

    return {
        'system': system_name,
        'num_examples': total,
        'num_switched_examples': switched,
        'switch_rate': (switched / total) if total > 0 else None,

        'mean_candidate_lm_std': mean(collect('candidate_lm_std')),
        'mean_candidate_cl_std': mean(collect('candidate_cl_std')),
        'mean_candidate_delta_center_std': mean(collect('candidate_delta_center_std')),
        'mean_candidate_w1_std': mean(collect('candidate_w1_std')),
        'mean_candidate_valid_noun_count_std': mean(collect('candidate_valid_noun_count_std')),
        'mean_candidate_lm_cl_pearson': mean(collect('candidate_lm_cl_pearson')),
        'mean_candidate_lm_cl_spearman': mean(collect('candidate_lm_cl_spearman')),

        'mean_delta_lm_score_system_minus_baseline_all': mean(collect('delta_lm_score_system_minus_baseline')),
        'mean_delta_cl_score_system_minus_baseline_all': mean(collect('delta_cl_score_system_minus_baseline')),
        'mean_delta_valid_noun_count_system_minus_baseline_all': mean(collect('delta_valid_noun_count_system_minus_baseline')),

        'mean_delta_lm_score_system_minus_baseline_switched_only': mean(collect('delta_lm_score_system_minus_baseline', switched_only=True)),
        'mean_delta_cl_score_system_minus_baseline_switched_only': mean(collect('delta_cl_score_system_minus_baseline', switched_only=True)),
        'mean_delta_valid_noun_count_system_minus_baseline_switched_only': mean(collect('delta_valid_noun_count_system_minus_baseline', switched_only=True)),

        'mean_baseline_lm_rank_desc': mean(collect('baseline_lm_rank_desc')),
        'mean_baseline_cl_rank_desc': mean(collect('baseline_cl_rank_desc')),
        'mean_system_lm_rank_desc': mean(collect('system_lm_rank_desc')),
        'mean_system_cl_rank_desc': mean(collect('system_cl_rank_desc')),
        'mean_system_lm_rank_desc_switched_only': mean(collect('system_lm_rank_desc', switched_only=True)),
        'mean_system_cl_rank_desc_switched_only': mean(collect('system_cl_rank_desc', switched_only=True)),
    }


def collect_all_system_names(records: List[Dict[str, Any]]) -> List[str]:
    seen = OrderedDict()
    for rec in records:
        for name in extract_system_outputs(rec).keys():
            seen[name] = True
    return list(seen.keys())


def save_json(obj: Any, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_csv(rows: List[Dict[str, Any]], path: str):
    if not rows:
        return
    fields = []
    seen = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                fields.append(k)
                seen.add(k)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_switched_examples(rows: List[Dict[str, Any]], system_name: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'switched_examples__baseline_vs__{system_name}.jsonl')
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            if row['index_switched']:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')


def fmt(x: Optional[float], ndigits: int = 4) -> str:
    if x is None:
        return 'NA'
    return f'{x:.{ndigits}f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerank_jsonl', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--systems', type=str, default='all',
                        help='Comma-separated systems to analyze, or "all". Example: cl_beta_1.0,reverse_beta_1.0')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    records = load_jsonl(args.rerank_jsonl, max_samples=args.max_samples)
    if not records:
        raise ValueError('No records loaded from rerank_jsonl.')

    all_systems = collect_all_system_names(records)
    if args.systems.strip().lower() == 'all':
        target_systems = [s for s in all_systems if s != 'baseline']
    else:
        wanted = [x.strip() for x in args.systems.split(',') if x.strip()]
        target_systems = [s for s in wanted if s in all_systems and s != 'baseline']

    if not target_systems:
        raise ValueError('No valid target systems found.')

    print('Detected systems:')
    for s in all_systems:
        print(f'  - {s}')
    print('\nAnalyzing systems:')
    for s in target_systems:
        print(f'  - {s}')

    summary_rows = []
    per_system_dir = os.path.join(args.output_dir, 'per_system')
    os.makedirs(per_system_dir, exist_ok=True)
    switched_dir = os.path.join(args.output_dir, 'switched_examples')
    os.makedirs(switched_dir, exist_ok=True)

    for system_name in target_systems:
        per_example_rows = []
        for rec in records:
            row = compute_example_diagnostics(rec, system_name)
            if row is not None:
                per_example_rows.append(row)

        summary = aggregate_examples(per_example_rows, system_name)
        summary_rows.append(summary)

        save_json(per_example_rows, os.path.join(per_system_dir, f'{system_name}__per_example.json'))
        save_csv(per_example_rows, os.path.join(per_system_dir, f'{system_name}__per_example.csv'))
        save_switched_examples(per_example_rows, system_name, switched_dir)

    save_json(summary_rows, os.path.join(args.output_dir, 'candidate_score_diagnostics_summary.json'))
    save_csv(summary_rows, os.path.join(args.output_dir, 'candidate_score_diagnostics_summary.csv'))

    print('\n=== Candidate score diagnostics summary ===')
    for row in summary_rows:
        print(
            f"{row['system']}: "
            f"switch_rate={fmt(row['switch_rate'] * 100 if row['switch_rate'] is not None else None, 2)}%, "
            f"cand_lm_std={fmt(row['mean_candidate_lm_std'])}, "
            f"cand_cl_std={fmt(row['mean_candidate_cl_std'])}, "
            f"lm_cl_spear={fmt(row['mean_candidate_lm_cl_spearman'])}, "
            f"ΔLM(switched)={fmt(row['mean_delta_lm_score_system_minus_baseline_switched_only'])}, "
            f"ΔCL(switched)={fmt(row['mean_delta_cl_score_system_minus_baseline_switched_only'])}, "
            f"sys_lm_rank(switched)={fmt(row['mean_system_lm_rank_desc_switched_only'])}, "
            f"sys_cl_rank(switched)={fmt(row['mean_system_cl_rank_desc_switched_only'])}"
        )

    print(f"\nSaved summary JSON to: {os.path.join(args.output_dir, 'candidate_score_diagnostics_summary.json')}")
    print(f"Saved summary CSV to: {os.path.join(args.output_dir, 'candidate_score_diagnostics_summary.csv')}")
    print(f"Saved per-system per-example files to: {per_system_dir}")
    print(f"Saved switched examples to: {switched_dir}")


if __name__ == '__main__':
    main()
