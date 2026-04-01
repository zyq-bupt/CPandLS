import os
import math
import pandas as pd
import matplotlib.pyplot as plt

# ========= 1. 路径 =========
input_dir = "/root/autodl-fs/zyq/datasets/_model_metric_summary_by_dataset"
output_dir = os.path.join(input_dir, "barplot_figures")
os.makedirs(output_dir, exist_ok=True)

# ========= 2. 模型名映射 =========
model_name_map = {
    "bart-large": "BART",
    "pegasus-large": "PEGASUS",
    "t5-large": "T5",
    # "Llama-3.2-3B-Instruct": "LLaMA",
    # "Phi-4-mini-instruct": "Phi",
    "Qwen3-4B": "Qwen",
    # "Ministral-8B-Instruct-2410": "Ministral",
    # "vicuna-7b-v1.5": "Vicuna",
}

# model_order = ["BART", "PEGASUS", "T5", "LLaMA", "Phi", "Qwen", "Ministral", "Vicuna"]
model_order = ["BART", "PEGASUS","T5", "Qwen"]
model_color_map = {
    "BART": "#4C72B0",
    "PEGASUS": "#DD8452",
    "T5": "#55A868",
    "LLaMA": "#C44E52",
    "Phi": "#8172B3",
    "Qwen": "#937860",
    "Ministral": "#DA8BC3",
    "Vicuna": "#8C8C8C",
}
# ========= 3. 指标列 =========
# metric_cols_preferred = [
#     "bertscore.f1",
#     "rouge.rouge1",
#     "rouge.rouge2",
#     "rouge.rougeL",
#     "qafe.score",
#     "refcheck.score",
#     "summac.score",
#     "summac_conv.score",
#     "tRep.score",
#     "finesure.score",
#     "merged_finesure.score",
# ]
metric_cols_preferred = [
    "bartscore.bartscore",
    "bertscore.bertscore_f1",
    "summac.summac_score",
    "merged_finesure.finesure",
     "tRep.pct_repeat_1grams",
    "rouge.rouge-1",
    "rouge.rouge-2",
    "rouge.rouge-l",
    # "qafe.qafe",
    # "refcheck.factscore",
    
    # "summac_conv.summac_score",
    # "summac_conv_1.summac_score",
    
    # "finesure.faithfulness_score",
   
    # "tRep.pct_repeat_2grams",
    # "tRep.pct_repeat_3grams",
    # "tRep.pct_repeat_4grams",
]
metric_name_map = {
    "bartscore.bartscore": "BARTScore",
    "bertscore.bertscore_f1": "BERTScore",
    "rouge.rouge-1": "ROUGE-1",
    "rouge.rouge-2": "ROUGE-2",
    "rouge.rouge-l": "ROUGE-L",
    "qafe.qafe": "QAFE",
    "refcheck.factscore": "RefCheck",
    "summac.summac_score": "SummaC",
    "summac_conv.summac_score": "SummaC-Conv",
    "summac_conv_1.summac_score": "SummaC-Conv-1",
    "merged_finesure.finesure": "FineSurE",
    "finesure.faithfulness_score": "only-FineSurE",
    "tRep.pct_repeat_1grams": "T-Rep",
    "tRep.pct_repeat_2grams": "Rep-2",
    "tRep.pct_repeat_3grams": "Rep-3",
    "tRep.pct_repeat_4grams": "Rep-4",
}


# ========= 4. 遍历绘图 =========
for fname in os.listdir(input_dir):
    if not fname.endswith("_model_metric_summary.csv"):

        continue

    csv_path = os.path.join(input_dir, fname)
    df = pd.read_csv(csv_path)

    if "model" not in df.columns:
        print(f"[Skip] {fname} 缺少 model 列")
        continue

    metric_cols = [c for c in metric_cols_preferred if c in df.columns]
    if len(metric_cols) == 0:
        print(f"[Skip] {fname} 没有找到目标指标列")
        continue

    df["model_display"] = df["model"].map(model_name_map).fillna(df["model"])
    df["model_display"] = pd.Categorical(df["model_display"], categories=model_order, ordered=True)
    df = df[df["model_display"].notna()].copy()
    df = df.sort_values("model_display")

    n_metrics = len(metric_cols)
    ncols = 3
    nrows = math.ceil(n_metrics / ncols)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.2 * ncols, 4.0 * nrows))
    axes = axes.flatten() if n_metrics > 1 else [axes]

    for i, metric in enumerate(metric_cols):
        ax = axes[i]

        x = range(len(df))
        y = df[metric].values
        labels = df["model_display"].tolist()
        colors = [model_color_map.get(label, "#4C72B0") for label in labels]

        ax.bar(x, y, color=colors)
        ax.set_title(metric_name_map.get(metric, metric), fontsize=12)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Score")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        y_valid = pd.Series(y).dropna()
        if len(y_valid) > 0:
            y_min = y_valid.min()
            y_max = y_valid.max()
            margin = (y_max - y_min) * 0.15 if y_max > y_min else 0.05

            # 如果这一列全是负数（如 BARTScore），不要强行从 0 开始
            if y_max <= 0:
                ax.set_ylim(y_min - margin, y_max + margin)
            else:
                ax.set_ylim(max(0, y_min - margin), y_max + margin)

    for j in range(n_metrics, len(axes)):
        fig.delaxes(axes[j])

    dataset_name = df["dataset"].iloc[0] if "dataset" in df.columns and len(df) > 0 else fname.replace("_model_metric_summary.csv", "")
    fig.suptitle(f"{dataset_name}: Model Performance Across Metrics", fontsize=16, y=1.02)

    plt.tight_layout()

    out_png = os.path.join(output_dir, fname.replace(".csv", ".png"))
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[Saved] {out_png}")

print("全部绘制完成。")