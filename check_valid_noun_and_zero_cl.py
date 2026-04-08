
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from statistics import mean, median
from pathlib import Path
def safe_mean(xs):
    return mean(xs) if xs else float("nan")

def safe_median(xs):
    return median(xs) if xs else float("nan")

def extract_selected_index(example, system_name):
    if system_name == "baseline":
        return example.get("baseline_best_index", None)

    if system_name.startswith("cl_beta_"):
        beta = system_name.replace("cl_beta_", "")
        node = example.get("beta_rerank", {}).get(f"beta_{beta}", {})
        return node.get("best_index", None)

    if system_name.startswith("reverse_beta_"):
        beta = system_name.replace("reverse_beta_", "")
        node = example.get("beta_reverse_cl", {}).get(f"beta_{beta}", {})
        return node.get("best_index", None)

    if system_name.startswith("random_beta_"):
        beta = system_name.replace("random_beta_", "")
        node = example.get("beta_random_cl", {}).get(f"beta_{beta}", {})
        return node.get("best_index", None)

    return None

def extract_all_systems(example):
    systems = ["baseline"]
    for outer, prefix in [
        ("beta_rerank", "cl_beta_"),
        ("beta_reverse_cl", "reverse_beta_"),
        ("beta_random_cl", "random_beta_"),
    ]:
        block = example.get(outer, {})
        for k in block.keys():
            if k.startswith("beta_"):
                systems.append(prefix + k.replace("beta_", ""))
    # keep stable order
    return systems

def summarize_distribution(xs):
    if not xs:
        return {
            "count": 0, "mean": None, "median": None, "min": None, "max": None
        }
    return {
        "count": len(xs),
        "mean": safe_mean(xs),
        "median": safe_median(xs),
        "min": min(xs),
        "max": max(xs),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerank_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--systems", type=str, default="")
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    examples = []
    with open(args.rerank_jsonl, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.max_samples and i >= args.max_samples:
                break
            line = line.strip()
            if not line:
                continue
            examples.append(json.loads(line))

    if not examples:
        raise ValueError("No examples loaded.")

    if args.systems.strip():
        systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    else:
        systems = extract_all_systems(examples[0])

    # Per-example diagnostics
    per_example_rows = []
    candidate_valid_counts = []
    candidate_zero_flags = []

    candidate_delta_zero_flags = []
    candidate_w1_zero_flags = []
    candidate_only_delta_zero_flags = []
    candidate_only_w1_zero_flags = []

    num_examples = 0
    all_zero_samples = 0
    any_nonzero_samples = 0
    examples_with_candidates = 0
    any_delta_zero_samples = 0
    any_w1_zero_samples = 0
    any_only_delta_zero_samples = 0
    any_only_w1_zero_samples = 0
    for ex_idx, ex in enumerate(examples):
        candidates = ex.get("candidates", [])
        if not candidates:
            continue
        examples_with_candidates += 1
        num_examples += 1
        


        valid_counts = []
        zero_flags = []
        
        valid_counts = []
        zero_flags = []
        delta_zero_flags = []
        w1_zero_flags = []
        only_delta_zero_flags = []
        only_w1_zero_flags = []
        for cand in candidates:
            valid_noun_count = int(cand.get("valid_noun_count", 0) or 0)
            delta = float(cand.get("delta_center", 0.0) or 0.0)
            w1 = float(cand.get("w1", 0.0) or 0.0)

            is_delta_zero = (delta == 0.0)
            is_w1_zero = (w1 == 0.0)
            is_zero_cl = (is_delta_zero and is_w1_zero)

            valid_counts.append(valid_noun_count)
            zero_flags.append(1 if is_zero_cl else 0)

            # 新增：example 内部的单项统计
            delta_zero_flags.append(1 if is_delta_zero else 0)
            w1_zero_flags.append(1 if is_w1_zero else 0)
            only_delta_zero_flags.append(1 if (is_delta_zero and not is_w1_zero) else 0)
            only_w1_zero_flags.append(1 if (is_w1_zero and not is_delta_zero) else 0)

            candidate_valid_counts.append(valid_noun_count)
            candidate_zero_flags.append(1 if is_zero_cl else 0)

            # 新增：全局 candidate 统计
            candidate_delta_zero_flags.append(1 if is_delta_zero else 0)
            candidate_w1_zero_flags.append(1 if is_w1_zero else 0)
            candidate_only_delta_zero_flags.append(1 if (is_delta_zero and not is_w1_zero) else 0)
            candidate_only_w1_zero_flags.append(1 if (is_w1_zero and not is_delta_zero) else 0)

        ex_all_zero = all(zero_flags) if zero_flags else False
        ex_any_nonzero = any(not bool(z) for z in zero_flags) if zero_flags else False
        ex_any_delta_zero = any(delta_zero_flags) if delta_zero_flags else False
        ex_any_w1_zero = any(w1_zero_flags) if w1_zero_flags else False
        ex_any_only_delta_zero = any(only_delta_zero_flags) if only_delta_zero_flags else False
        ex_any_only_w1_zero = any(only_w1_zero_flags) if only_w1_zero_flags else False

        if ex_all_zero:
            all_zero_samples += 1
        if ex_any_nonzero:
            any_nonzero_samples += 1
        if ex_any_delta_zero:
            any_delta_zero_samples += 1
        if ex_any_w1_zero:
            any_w1_zero_samples += 1
        if ex_any_only_delta_zero:
            any_only_delta_zero_samples += 1
        if ex_any_only_w1_zero:
            any_only_w1_zero_samples += 1

        row = {
            "example_index": ex_idx,
            "doc_id": ex.get("doc_id", ex_idx),
            "num_candidates": len(candidates),
            "valid_noun_count_mean": safe_mean(valid_counts),
            "valid_noun_count_median": safe_median(valid_counts),
            "valid_noun_count_min": min(valid_counts) if valid_counts else None,
            "valid_noun_count_max": max(valid_counts) if valid_counts else None,
            "zero_cl_candidate_ratio": safe_mean(zero_flags) if zero_flags else None,
            "all_candidates_zero_cl": int(ex_all_zero),
            "delta_zero_candidate_ratio": safe_mean(delta_zero_flags) if delta_zero_flags else None,
            "w1_zero_candidate_ratio": safe_mean(w1_zero_flags) if w1_zero_flags else None,
            "only_delta_zero_candidate_ratio": safe_mean(only_delta_zero_flags) if only_delta_zero_flags else None,
            "only_w1_zero_candidate_ratio": safe_mean(only_w1_zero_flags) if only_w1_zero_flags else None,
            "any_delta_zero": int(ex_any_delta_zero),
            "any_w1_zero": int(ex_any_w1_zero),
            "any_only_delta_zero": int(ex_any_only_delta_zero),
            "any_only_w1_zero": int(ex_any_only_w1_zero),
        }
        per_example_rows.append(row)

    # System-level selected-candidate diagnostics
    system_rows = []
    for system in systems:
        selected_valid_counts = []
        selected_zero_flags = []
        selected_delta = []
        selected_w1 = []

        valid_examples = 0
        missing_selected = 0

        for ex in examples:
            candidates = ex.get("candidates", [])
            if not candidates:
                continue
            idx = extract_selected_index(ex, system)
            if idx is None or not isinstance(idx, int) or idx < 0 or idx >= len(candidates):
                missing_selected += 1
                continue
            cand = candidates[idx]
            valid_examples += 1
            valid_noun_count = int(cand.get("valid_noun_count", 0) or 0)
            delta = float(cand.get("delta_center", 0.0) or 0.0)
            w1 = float(cand.get("w1", 0.0) or 0.0)
            is_zero_cl = (delta == 0.0 and w1 == 0.0)

            selected_valid_counts.append(valid_noun_count)
            selected_zero_flags.append(1 if is_zero_cl else 0)
            selected_delta.append(delta)
            selected_w1.append(w1)

        system_rows.append({
            "system": system,
            "num_selected_examples": valid_examples,
            "missing_selected_examples": missing_selected,
            "selected_valid_noun_count_mean": safe_mean(selected_valid_counts),
            "selected_valid_noun_count_median": safe_median(selected_valid_counts),
            "selected_valid_noun_count_min": min(selected_valid_counts) if selected_valid_counts else None,
            "selected_valid_noun_count_max": max(selected_valid_counts) if selected_valid_counts else None,
            "selected_zero_cl_ratio": safe_mean(selected_zero_flags),
            "selected_nonzero_cl_ratio": 1.0 - safe_mean(selected_zero_flags) if selected_zero_flags else None,
            "selected_delta_center_mean": safe_mean(selected_delta),
            "selected_w1_mean": safe_mean(selected_w1),
        })

    # Global summary
    valid_dist = summarize_distribution(candidate_valid_counts)
    zero_cl_candidate_ratio = safe_mean(candidate_zero_flags) if candidate_zero_flags else None

    counter = Counter(candidate_valid_counts)
    hist_rows = [{"valid_noun_count": k, "candidate_count": v} for k, v in sorted(counter.items())]

    candidate_delta_zero_ratio = safe_mean(candidate_delta_zero_flags) if candidate_delta_zero_flags else None
    candidate_w1_zero_ratio = safe_mean(candidate_w1_zero_flags) if candidate_w1_zero_flags else None
    candidate_only_delta_zero_ratio = safe_mean(candidate_only_delta_zero_flags) if candidate_only_delta_zero_flags else None
    candidate_only_w1_zero_ratio = safe_mean(candidate_only_w1_zero_flags) if candidate_only_w1_zero_flags else None

    summary = {
        "num_examples": num_examples,
        "examples_with_candidates": examples_with_candidates,

        "all_zero_samples": all_zero_samples,
        "all_zero_sample_ratio": (all_zero_samples / num_examples) if num_examples else None,
        "any_nonzero_samples": any_nonzero_samples,
        "any_nonzero_sample_ratio": (any_nonzero_samples / num_examples) if num_examples else None,

        "any_delta_zero_samples": any_delta_zero_samples,
        "any_delta_zero_sample_ratio": (any_delta_zero_samples / num_examples) if num_examples else None,
        "any_w1_zero_samples": any_w1_zero_samples,
        "any_w1_zero_sample_ratio": (any_w1_zero_samples / num_examples) if num_examples else None,
        "any_only_delta_zero_samples": any_only_delta_zero_samples,
        "any_only_delta_zero_sample_ratio": (any_only_delta_zero_samples / num_examples) if num_examples else None,
        "any_only_w1_zero_samples": any_only_w1_zero_samples,
        "any_only_w1_zero_sample_ratio": (any_only_w1_zero_samples / num_examples) if num_examples else None,

        "candidate_zero_cl_ratio": zero_cl_candidate_ratio,
        "candidate_delta_zero_ratio": candidate_delta_zero_ratio,
        "candidate_w1_zero_ratio": candidate_w1_zero_ratio,
        "candidate_only_delta_zero_ratio": candidate_only_delta_zero_ratio,
        "candidate_only_w1_zero_ratio": candidate_only_w1_zero_ratio,

        "candidate_valid_noun_count": valid_dist,
    }

    # Write files
    with open(outdir / "valid_noun_and_zero_cl_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "system_selected_summary": system_rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(outdir / "per_example_valid_noun_and_zero_cl.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_example_rows[0].keys()) if per_example_rows else [])
        if per_example_rows:
            writer.writeheader()
            writer.writerows(per_example_rows)

    with open(outdir / "system_selected_valid_noun_and_zero_cl.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(system_rows[0].keys()) if system_rows else [])
        if system_rows:
            writer.writeheader()
            writer.writerows(system_rows)

    with open(outdir / "candidate_valid_noun_histogram.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["valid_noun_count", "candidate_count"])
        writer.writeheader()
        writer.writerows(hist_rows)

    # Print summary
    print("=== Valid noun / zero-CL summary ===")
    print(f"num_examples: {summary['num_examples']}")
    print(f"candidate_zero_cl_ratio: {summary['candidate_zero_cl_ratio']:.4f}" if summary["candidate_zero_cl_ratio"] is not None else "candidate_zero_cl_ratio: NA")
    print(f"all_zero_sample_ratio: {summary['all_zero_sample_ratio']:.4f}" if summary["all_zero_sample_ratio"] is not None else "all_zero_sample_ratio: NA")
    print(f"any_nonzero_sample_ratio: {summary['any_nonzero_sample_ratio']:.4f}" if summary["any_nonzero_sample_ratio"] is not None else "any_nonzero_sample_ratio: NA")

    vd = summary["candidate_valid_noun_count"]
    print(
        "candidate_valid_noun_count: "
        f"mean={vd['mean']:.4f}, median={vd['median']:.4f}, min={vd['min']}, max={vd['max']}"
        if vd["count"] > 0 else
        "candidate_valid_noun_count: NA"
    )

    print("\n=== Selected candidate summary by system ===")
    for row in system_rows:
        zv = row["selected_zero_cl_ratio"]
        print(
            f"{row['system']}: "
            f"selected_zero_cl_ratio={zv:.4f}, "
            f"valid_noun_mean={row['selected_valid_noun_count_mean']:.4f}, "
            f"valid_noun_median={row['selected_valid_noun_count_median']:.4f}, "
            f"delta_center_mean={row['selected_delta_center_mean']:.4f}, "
            f"w1_mean={row['selected_w1_mean']:.4f}"
        )

if __name__ == "__main__":
    main()
