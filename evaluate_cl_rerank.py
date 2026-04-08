#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate CL offline reranking outputs.

Expected input:
  - JSONL produced by cl_offline_rerank.py
  - reference summaries file (one summary per line)
  - optionally source documents file (for source-based factual metrics)

What it does:
  1) Extract predictions for multiple systems from rerank JSONL:
       - baseline
       - cl_beta_X
       - reverse_beta_X
       - random_beta_X
  2) Compute aggregate metrics for each system.
  3) Save:
       - per-example predictions
       - system-level score table (json + csv)

Supported metrics:
  - ROUGE-1 / ROUGE-2 / ROUGE-L (default if rouge_score is installed)
  - BERTScore (optional; requires bert_score)
  - BARTScore (optional; requires bart_score package or local implementation)
  - SummaC (optional; requires summac)
  - FineSurE (optional only if you provide your own scorer module; placeholder hook)

The script is robust to missing packages: unavailable metrics are skipped with warnings.
"""

import os
import re
import csv
import json
import math
import argparse
import importlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from tqdm import tqdm


# =========================
# Utility
# =========================

def read_lines(path: str, max_samples: Optional[int] = None) -> List[str]:
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            lines.append(line.rstrip("\n"))
            if max_samples is not None and len(lines) >= max_samples:
                break
    return lines


def load_jsonl(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def mean_or_nan(xs: List[float]) -> float:
    if not xs:
        return float("nan")
    return float(np.mean(xs))


# =========================
# Prediction extraction
# =========================

def parse_beta_suffix(key: str) -> str:
    # key like beta_0.5 -> 0.5
    m = re.match(r"beta_(.+)", key)
    return m.group(1) if m else key

def build_system_predictions(records: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    Returns dict system_name -> predictions aligned to records order.
    Systems include:
      baseline
      cl_beta_{x}
      reverse_beta_{x}
      random_beta_{x}
      delta_only
      delta_only_beta_{x}
    """
    systems = defaultdict(list)

    for rec in records:
        # baseline
        baseline = rec.get("baseline_best_summary", "")
        systems["baseline"].append(baseline)

        # CL rerank
        for key, payload in rec.get("beta_rerank", {}).items():
            beta = parse_beta_suffix(key)
            systems[f"cl_beta_{beta}"].append(payload.get("best_summary", ""))

        # reverse
        for key, payload in rec.get("beta_reverse_cl", {}).items():
            beta = parse_beta_suffix(key)
            systems[f"reverse_beta_{beta}"].append(payload.get("best_summary", ""))

        # random
        for key, payload in rec.get("beta_random_cl", {}).items():
            beta = parse_beta_suffix(key)
            systems[f"random_beta_{beta}"].append(payload.get("best_summary", ""))

        # delta-only single best
        if "delta_only_best_summary" in rec:
            systems["delta_only"].append(rec.get("delta_only_best_summary", ""))

        # delta-only beta sweep
        for key, payload in rec.get("delta_only_rerank", {}).items():
            beta = parse_beta_suffix(key)
            systems[f"delta_only_beta_{beta}"].append(payload.get("best_summary", ""))

    return dict(systems)


# =========================
# Metric loaders
# =========================

def is_module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@dataclass
class MetricConfig:
    rouge: bool = True
    bertscore: bool = False
    bartscore: bool = False
    summac: bool = False
    finesure: bool = False


# =========================
# ROUGE
# =========================

class RougeScorerWrapper:
    def __init__(self, use_stemmer: bool = True):
        from rouge_score import rouge_scorer
        self.scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=use_stemmer)

    def score_many(self, preds: List[str], refs: List[str]) -> Dict[str, List[float]]:
        out = {"rouge1": [], "rouge2": [], "rougeL": []}
        for p, r in zip(preds, refs):
            s = self.scorer.score(r, p)
            out["rouge1"].append(float(s["rouge1"].fmeasure))
            out["rouge2"].append(float(s["rouge2"].fmeasure))
            out["rougeL"].append(float(s["rougeLsum"].fmeasure))
        return out


# =========================
# BERTScore
# =========================

class BertScoreWrapper:
    def __init__(self, lang: str = "en", model_type: Optional[str] = None, batch_size: int = 16, device: Optional[str] = None):
        from bert_score import score as bert_score
        self.bert_score = bert_score
        self.lang = lang
        self.model_type = model_type
        self.batch_size = batch_size
        self.device = device

    def score_many(self, preds: List[str], refs: List[str]) -> Dict[str, List[float]]:
        P, R, F1 = self.bert_score(
            cands=preds,
            refs=refs,
            lang=self.lang,
            model_type=self.model_type,
            batch_size=self.batch_size,
            device=self.device,
            verbose=False,
        )
        return {
            "bertscore_p": [float(x) for x in P.cpu().tolist()],
            "bertscore_r": [float(x) for x in R.cpu().tolist()],
            "bertscore_f1": [float(x) for x in F1.cpu().tolist()],
        }


# =========================
# BARTScore
# =========================

class BartScoreWrapper:
    """
    Tries a few common import paths.
    You may need to adapt this wrapper to your local BARTScore implementation.
    """
    def __init__(self, device: str = "cuda", checkpoint: str = "facebook/bart-large-cnn", batch_size: int = 4):
        self.batch_size = batch_size
        self.device = device
        self.scorer = None
        import_errors = []

        # common path 1
        try:
            from bart_score import BARTScorer  # type: ignore
            self.scorer = BARTScorer(device=device, checkpoint=checkpoint)
            try:
                self.scorer.load(path=None)
            except Exception:
                pass
            return
        except Exception as e:
            import_errors.append(repr(e))

        # common path 2
        try:
            from BARTScore.bart_score import BARTScorer  # type: ignore
            self.scorer = BARTScorer(device=device, checkpoint=checkpoint)
            try:
                self.scorer.load(path=None)
            except Exception:
                pass
            return
        except Exception as e:
            import_errors.append(repr(e))

        raise ImportError(
            "Could not import BARTScorer. Checked bart_score and BARTScore.bart_score. "
            f"Errors: {import_errors}"
        )

    def score_many(self, preds: List[str], refs: List[str]) -> Dict[str, List[float]]:
        scores = []
        for i in tqdm(range(0, len(preds), self.batch_size), desc="BARTScore", leave=False):
            batch_preds = preds[i:i+self.batch_size]
            batch_refs = refs[i:i+self.batch_size]
            batch_scores = self.scorer.score(batch_preds, batch_refs, batch_size=len(batch_preds))
            scores.extend([float(x) for x in batch_scores])
        return {"bartscore": scores}


# =========================
# SummaC
# =========================

class SummaCWrapper:
    def __init__(self, model_name: str = "vitc", granularity: str = "sentence", use_cache: bool = True):
        from summac.model_summac import SummaCConv
        self.model = SummaCConv(models=[model_name], granularity=granularity, bins='percentile', nli_labels='e', device='cuda' if is_module_available('torch') else 'cpu', start_file='default', agg='mean', use_cache=use_cache)

    def score_many(self, preds: List[str], sources: List[str]) -> Dict[str, List[float]]:
        if len(preds) != len(sources):
            raise ValueError("SummaC requires aligned predictions and source documents.")
        scores = []
        for src, pred in tqdm(list(zip(sources, preds)), desc="SummaC", leave=False):
            out = self.model.score([src], [pred])
            # standard field is 'scores'
            s = out["scores"][0]
            scores.append(float(s))
        return {"summac": scores}


# =========================
# FineSurE hook
# =========================

class FineSurEWrapper:
    """
    Placeholder hook.
    If you already have a FineSurE scorer implementation, adapt the import below.
    Expected output: list[float] aligned to (source, pred).
    """
    def __init__(self):
        raise ImportError(
            "FineSurE wrapper is a placeholder. Please adapt this class to your local FineSurE implementation."
        )

    def score_many(self, preds: List[str], sources: List[str]) -> Dict[str, List[float]]:
        raise NotImplementedError


# =========================
# Evaluator
# =========================

class Evaluator:
    def __init__(self, metric_cfg: MetricConfig, args):
        self.metric_cfg = metric_cfg
        self.args = args
        self.rouge = None
        self.bertscore = None
        self.bartscore = None
        self.summac = None
        self.finesure = None
        self._init_metrics()

    def _init_metrics(self):
        if self.metric_cfg.rouge:
            if not is_module_available("rouge_score"):
                print("[WARN] rouge_score not installed. Skipping ROUGE.")
            else:
                self.rouge = RougeScorerWrapper(use_stemmer=True)

        if self.metric_cfg.bertscore:
            if not is_module_available("bert_score"):
                print("[WARN] bert_score not installed. Skipping BERTScore.")
            else:
                self.bertscore = BertScoreWrapper(
                    lang=self.args.bertscore_lang,
                    model_type=self.args.bertscore_model,
                    batch_size=self.args.bertscore_batch_size,
                    device=self.args.device,
                )

        if self.metric_cfg.bartscore:
            try:
                self.bartscore = BartScoreWrapper(
                    device=self.args.device,
                    checkpoint=self.args.bartscore_checkpoint,
                    batch_size=self.args.bartscore_batch_size,
                )
            except Exception as e:
                print(f"[WARN] BARTScore unavailable. Skipping. {e}")

        if self.metric_cfg.summac:
            if self.args.source_path is None:
                print("[WARN] SummaC requested but --source_path not provided. Skipping SummaC.")
            elif not is_module_available("summac"):
                print("[WARN] summac not installed. Skipping SummaC.")
            else:
                try:
                    self.summac = SummaCWrapper(model_name=self.args.summac_model, granularity=self.args.summac_granularity)
                except Exception as e:
                    print(f"[WARN] SummaC unavailable. Skipping. {e}")

        if self.metric_cfg.finesure:
            try:
                self.finesure = FineSurEWrapper()
            except Exception as e:
                print(f"[WARN] FineSurE unavailable. Skipping. {e}")

    def evaluate_system(self, name: str, preds: List[str], refs: List[str], sources: Optional[List[str]]) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
        per_example = {}
        agg = {}

        if self.rouge is not None:
            out = self.rouge.score_many(preds, refs)
            per_example.update(out)
            agg["rouge1"] = mean_or_nan(out["rouge1"])
            agg["rouge2"] = mean_or_nan(out["rouge2"])
            agg["rougeL"] = mean_or_nan(out["rougeL"])

        if self.bertscore is not None:
            out = self.bertscore.score_many(preds, refs)
            per_example.update(out)
            agg["bertscore_p"] = mean_or_nan(out["bertscore_p"])
            agg["bertscore_r"] = mean_or_nan(out["bertscore_r"])
            agg["bertscore_f1"] = mean_or_nan(out["bertscore_f1"])

        if self.bartscore is not None:
            out = self.bartscore.score_many(preds, refs)
            per_example.update(out)
            agg["bartscore"] = mean_or_nan(out["bartscore"])

        if self.summac is not None and sources is not None:
            out = self.summac.score_many(preds, sources)
            per_example.update(out)
            agg["summac"] = mean_or_nan(out["summac"])

        if self.finesure is not None and sources is not None:
            out = self.finesure.score_many(preds, sources)
            per_example.update(out)
            for k, v in out.items():
                agg[k] = mean_or_nan(v)

        return agg, per_example


# =========================
# Main
# =========================

def write_system_scores_csv(path: str, rows: List[Dict[str, Any]]):
    if not rows:
        return
    # union of keys preserving useful order
    key_order = ["system"]
    other_keys = []
    seen = set(key_order)
    for row in rows:
        for k in row.keys():
            if k not in seen:
                other_keys.append(k)
                seen.add(k)
    fieldnames = key_order + sorted(other_keys)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_per_example_predictions(path: str, systems: Dict[str, List[str]], refs: List[str], sources: Optional[List[str]], metric_details: Dict[str, Dict[str, List[float]]]):
    n = len(refs)
    system_names = list(systems.keys())
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            obj = {
                "id": i,
                "reference": refs[i],
            }
            if sources is not None:
                obj["source"] = sources[i]
            for sys_name in system_names:
                obj[f"pred::{sys_name}"] = systems[sys_name][i]
                for metric_name, values in metric_details.get(sys_name, {}).items():
                    if i < len(values):
                        obj[f"{metric_name}::{sys_name}"] = values[i]
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerank_jsonl", type=str, required=True, help="output from cl_offline_rerank.py")
    parser.add_argument("--reference_path", type=str, required=True, help="one reference summary per line")
    parser.add_argument("--source_path", type=str, default=None, help="one source document per line; needed for source-based metrics")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=None)

    parser.add_argument("--metrics", type=str, default="rouge,bertscore",
                        help="comma-separated subset of: rouge,bertscore,bartscore,summac,finesure")

    # bertscore
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--bertscore_lang", type=str, default="en")
    parser.add_argument("--bertscore_model", type=str, default=None)
    parser.add_argument("--bertscore_batch_size", type=int, default=16)

    # bartscore
    parser.add_argument("--bartscore_checkpoint", type=str, default="facebook/bart-large-cnn")
    parser.add_argument("--bartscore_batch_size", type=int, default=4)

    # summac
    parser.add_argument("--summac_model", type=str, default="vitc")
    parser.add_argument("--summac_granularity", type=str, default="sentence")

    args = parser.parse_args()
    ensure_dir(args.output_dir)

    requested = {x.strip().lower() for x in args.metrics.split(",") if x.strip()}
    metric_cfg = MetricConfig(
        rouge="rouge" in requested,
        bertscore="bertscore" in requested,
        bartscore="bartscore" in requested,
        summac="summac" in requested,
        finesure="finesure" in requested,
    )

    records = load_jsonl(args.rerank_jsonl, max_samples=args.max_samples)
    refs = read_lines(args.reference_path, max_samples=args.max_samples)
    sources = read_lines(args.source_path, max_samples=args.max_samples) if args.source_path else None

        # Align by doc_id instead of line index
    aligned_records = []
    aligned_refs = []
    aligned_sources = [] if sources is not None else None

    seen_doc_ids = set()
    for rec_idx, rec in enumerate(records):
        if "doc_id" not in rec:
            raise ValueError(f"Record at position {rec_idx} has no doc_id, cannot align by doc_id.")

        doc_id = rec["doc_id"]

        if not isinstance(doc_id, int):
            raise ValueError(f"Record at position {rec_idx} has non-integer doc_id={doc_id!r}")

        if doc_id in seen_doc_ids:
            raise ValueError(f"Duplicate doc_id found in rerank_jsonl: {doc_id}")
        seen_doc_ids.add(doc_id)

        if doc_id < 0 or doc_id >= len(refs):
            raise ValueError(
                f"doc_id={doc_id} out of range for references of length {len(refs)}"
            )

        if sources is not None and (doc_id < 0 or doc_id >= len(sources)):
            raise ValueError(
                f"doc_id={doc_id} out of range for sources of length {len(sources)}"
            )

        aligned_records.append(rec)
        aligned_refs.append(refs[doc_id])
        if sources is not None:
            aligned_sources.append(sources[doc_id])

    records = aligned_records
    refs = aligned_refs
    sources = aligned_sources
    
    if sources is not None and len(sources) != len(records):
        raise ValueError(
            f"Alignment error: aligned source_path={len(sources)} vs aligned rerank_jsonl={len(records)}"
        )

    systems = build_system_predictions(records)
    evaluator = Evaluator(metric_cfg, args)

    score_rows = []
    all_metric_details = {}

    print(f"[INFO] Loaded {len(records)} rerank records")
    print(f"[INFO] Loaded {len(refs)} aligned references")
    if sources is not None:
        print(f"[INFO] Loaded {len(sources)} aligned sources")
    print(f"[INFO] Evaluating {len(systems)} systems on {len(refs)} examples")
    for sys_name, preds in systems.items():
        print(f"[INFO] System: {sys_name}")
        agg, per_example = evaluator.evaluate_system(sys_name, preds, refs, sources)
        row = {"system": sys_name}
        row.update(agg)
        score_rows.append(row)
        all_metric_details[sys_name] = per_example

    # sort rows: baseline first, then cl, reverse, random
    def sort_key(row):
        name = row["system"]
        if name == "baseline":
            return (0, 0.0)
        if name == "delta_only":
            return (1, 0.0)
        m = re.match(r"(cl|reverse|random|delta_only)_beta_(.+)", name)
        if m:
            family = {
                "cl": 2,
                "reverse": 3,
                "random": 4,
                "delta_only": 1,
            }[m.group(1)]
            try:
                beta = float(m.group(2))
            except Exception:
                beta = 999.0
            return (family, beta)

        return (9, 999.0)
        
    score_rows = sorted(score_rows, key=sort_key)

    json_path = os.path.join(args.output_dir, "system_scores.json")
    csv_path = os.path.join(args.output_dir, "system_scores.csv")
    pred_path = os.path.join(args.output_dir, "per_example_predictions.jsonl")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(score_rows, f, ensure_ascii=False, indent=2)
    write_system_scores_csv(csv_path, score_rows)
    save_per_example_predictions(pred_path, systems, refs, sources, all_metric_details)

    print(f"[DONE] Wrote system scores to: {json_path}")
    print(f"[DONE] Wrote system scores csv to: {csv_path}")
    print(f"[DONE] Wrote per-example predictions to: {pred_path}")

    # nice console summary
    if score_rows:
        metric_names = [k for k in score_rows[0].keys() if k != "system"]
        print("\n=== Summary ===")
        for row in score_rows:
            vals = ", ".join([f"{k}={row[k]:.4f}" for k in metric_names if isinstance(row.get(k), (float, int)) and not math.isnan(row[k])])
            print(f"{row['system']}: {vals}")


if __name__ == "__main__":
    main()
