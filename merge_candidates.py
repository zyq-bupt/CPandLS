import argparse
import json
from pathlib import Path
from copy import deepcopy


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["_line_idx"] = line_idx
            data.append(obj)
    return data


def get_sample_key(obj, fallback_idx=None):
    """
    优先用 doc_id 对齐；如果没有，就退化到行号。
    """
    if "doc_id" in obj:
        return ("doc_id", obj["doc_id"])
    return ("line_idx", obj.get("_line_idx", fallback_idx))


def dedup_candidates(candidates):
    """
    按 summary_text 去重。
    若两个 candidate 的 summary_text 一样，则保留先出现的那个。
    """
    seen = set()
    merged = []
    for cand in candidates:
        key = cand.get("summary_text", None)
        if key is None:
            # 没有 summary_text 时，直接保留
            merged.append(cand)
            continue
        if key not in seen:
            seen.add(key)
            merged.append(cand)
    return merged


def merge_one_sample(obj_a, obj_b, source_a="file_a", source_b="file_b", dedup=True):
    """
    以 obj_a 为主，把 obj_b 的 candidates 合并进去。
    其他顶层字段默认保留 obj_a 的版本。
    """
    merged = deepcopy(obj_a)

    cands_a = deepcopy(obj_a.get("candidates", []))
    cands_b = deepcopy(obj_b.get("candidates", []))

    # 给 candidate 打来源标签，方便后续分析
    for c in cands_a:
        c["_source_file"] = source_a
    for c in cands_b:
        c["_source_file"] = source_b

    all_cands = cands_a + cands_b
    if dedup:
        all_cands = dedup_candidates(all_cands)

    merged["candidates"] = all_cands
    merged["num_candidates_before_merge"] = len(cands_a)
    merged["num_candidates_added"] = len(cands_b)
    merged["num_candidates_after_merge"] = len(all_cands)

    # 标记一下合并来源
    merged["_merged_from"] = [source_a, source_b]

    # 清理内部辅助字段
    merged.pop("_line_idx", None)
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_a", type=str, required=True,
                        help="如 test_1k_cl_rerank_diverse_beam.jsonl")
    parser.add_argument("--file_b", type=str, required=True,
                        help="如 test_1k_cl_rerank.jsonl")
    parser.add_argument("--output", type=str, required=True,
                        help="输出合并后的 jsonl")
    parser.add_argument("--no_dedup", action="store_true",
                        help="不按 summary_text 去重，直接拼接 candidates")
    args = parser.parse_args()

    file_a = load_jsonl(args.file_a)
    file_b = load_jsonl(args.file_b)

    map_a = {}
    map_b = {}

    for i, obj in enumerate(file_a):
        key = get_sample_key(obj, i)
        if key in map_a:
            raise ValueError(f"file_a 中出现重复样本键: {key}")
        map_a[key] = obj

    for i, obj in enumerate(file_b):
        key = get_sample_key(obj, i)
        if key in map_b:
            raise ValueError(f"file_b 中出现重复样本键: {key}")
        map_b[key] = obj

    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())

    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)
    common = sorted(keys_a & keys_b)

    print(f"file_a samples: {len(file_a)}")
    print(f"file_b samples: {len(file_b)}")
    print(f"common samples: {len(common)}")
    print(f"only in file_a: {len(only_a)}")
    print(f"only in file_b: {len(only_b)}")

    merged_rows = []

    # 先处理共有样本
    for key in common:
        obj_a = map_a[key]
        obj_b = map_b[key]
        merged = merge_one_sample(
            obj_a,
            obj_b,
            source_a=Path(args.file_a).name,
            source_b=Path(args.file_b).name,
            dedup=(not args.no_dedup),
        )
        merged_rows.append(merged)

    # 如果某个样本只在 file_a / file_b 中出现，也保留
    for key in only_a:
        obj = deepcopy(map_a[key])
        obj.pop("_line_idx", None)
        obj["_merged_from"] = [Path(args.file_a).name]
        obj["num_candidates_before_merge"] = len(obj.get("candidates", []))
        obj["num_candidates_added"] = 0
        obj["num_candidates_after_merge"] = len(obj.get("candidates", []))
        for c in obj.get("candidates", []):
            c["_source_file"] = Path(args.file_a).name
        merged_rows.append(obj)

    for key in only_b:
        obj = deepcopy(map_b[key])
        obj.pop("_line_idx", None)
        obj["_merged_from"] = [Path(args.file_b).name]
        obj["num_candidates_before_merge"] = len(obj.get("candidates", []))
        obj["num_candidates_added"] = 0
        obj["num_candidates_after_merge"] = len(obj.get("candidates", []))
        for c in obj.get("candidates", []):
            c["_source_file"] = Path(args.file_b).name
        merged_rows.append(obj)

    # 为了稳定输出顺序：优先按 doc_id，其次按原行号
    def sort_key(x):
        if "doc_id" in x:
            return (0, x["doc_id"])
        return (1, x.get("_line_idx", 10**18))

    merged_rows = sorted(merged_rows, key=sort_key)

    with open(args.output, "w", encoding="utf-8") as f:
        for row in merged_rows:
            row.pop("_line_idx", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"merged file written to: {args.output}")


if __name__ == "__main__":
    main()