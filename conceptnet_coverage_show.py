# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# import os

# # =========================
# # 1. 读入数据
# # =========================
# csv_path = "conceptnet_coverage_all.csv"   # 改成你的路径
# out_dir = "./coverage_figures"
# os.makedirs(out_dir, exist_ok=True)

# df = pd.read_csv(csv_path)

# # 只保留成功统计的结果
# df = df[df["status"] == "ok"].copy()

# # 只画这三个 coverage 比例字段
# coverage_cols = [
#     "target_hypernym_match_coverage",
#     "target_synonym_match_coverage",
#     "target_any_relation_match_coverage",
# ]

# coverage_labels = [
#     "Hypernym",
#     "Synonym",
#     "Any relation",
# ]

# # 可选：更美观的显示名称
# dataset_name_map = {
#     "xsum": "XSum",
#     "cnn_dailymail": "CNN/DM",
#     "ccsum": "CCSUM",
#     "wikihow": "WikiHow",
#     "reddit": "Reddit",
#     "samsum": "SAMSum",
#     "pubmed-article-summarization-dataset": "PubMed",
#     "govreport-summarization": "GovReport",
# }

# model_name_map = {
#     "bart-large": "BART",
#     "pegasus-large": "PEGASUS",
#     "t5-large": "T5",
#     "Llama-3.2-3B-Instruct": "LLaMA",
#     "Phi-4-mini-instruct": "Phi",
#     "Qwen3-4B": "Qwen",
#     "Ministral-8B-Instruct-2410": "Ministral",
#     "vicuna-7b-v1.5": "Vicuna",
# }

# df["dataset_label"] = df["dataset"].map(dataset_name_map).fillna(df["dataset"])
# df["model_label"] = df["model"].map(model_name_map).fillna(df["model"])


# # =========================
# # 2. 一个通用的分组柱状图函数
# # =========================
# def plot_grouped_coverage_bar(
#     data_df,
#     group_col,
#     group_labels_col,
#     save_path,
#     title,
#     figsize=(12, 5),
#     rotate_xticks=30
# ):
#     """
#     data_df: 已经聚合好的 DataFrame
#     group_col: 原始分组列名（仅排序或检查用）
#     group_labels_col: 显示用标签列名
#     """

#     x_labels = data_df[group_labels_col].tolist()
#     x = np.arange(len(x_labels))
#     width = 0.24

#     plt.figure(figsize=figsize)

#     for i, col in enumerate(coverage_cols):
#         plt.bar(
#             x + (i - 1) * width,
#             data_df[col].values,
#             width=width,
#             label=coverage_labels[i]
#         )

#     plt.xticks(x, x_labels, rotation=rotate_xticks, ha="right")
#     plt.ylabel("Coverage")
#     plt.ylim(0, max(0.35, data_df[coverage_cols].max().max() * 1.15))
#     plt.title(title)
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(save_path, dpi=300, bbox_inches="tight")
#     plt.show()


# # =========================
# # 3. 图1：按 dataset 平均
# # =========================
# df_dataset = (
#     df.groupby(["dataset", "dataset_label"], as_index=False)[coverage_cols]
#       .mean()
# )

# # 按你想要的顺序排
# dataset_order = ["XSum", "CNN/DM", "CCSUM", "WikiHow", "Reddit", "SAMSum", "PubMed", "GovReport"]
# df_dataset["order"] = df_dataset["dataset_label"].apply(lambda x: dataset_order.index(x) if x in dataset_order else 999)
# df_dataset = df_dataset.sort_values("order").reset_index(drop=True)

# plot_grouped_coverage_bar(
#     data_df=df_dataset,
#     group_col="dataset",
#     group_labels_col="dataset_label",
#     save_path=os.path.join(out_dir, "coverage_by_dataset_mean.png"),
#     title="ConceptNet coverage by dataset (mean across models)",
#     figsize=(12, 5),
#     rotate_xticks=25
# )


# # =========================
# # 4. 图2：按 model 平均
# # =========================
# df_model = (
#     df.groupby(["model", "model_label"], as_index=False)[coverage_cols]
#       .mean()
# )

# model_order = ["BART", "PEGASUS", "T5", "LLaMA", "Phi", "Qwen", "Ministral", "Vicuna"]
# df_model["order"] = df_model["model_label"].apply(lambda x: model_order.index(x) if x in model_order else 999)
# df_model = df_model.sort_values("order").reset_index(drop=True)

# plot_grouped_coverage_bar(
#     data_df=df_model,
#     group_col="model",
#     group_labels_col="model_label",
#     save_path=os.path.join(out_dir, "coverage_by_model_mean.png"),
#     title="ConceptNet coverage by model (mean across datasets)",
#     figsize=(12, 5),
#     rotate_xticks=20
# )


# # =========================
# # 5. 图3：全部 dataset-model 组合
# # =========================
# # 这个图会比较宽，适合 appendix
# df_pair = df.copy()
# df_pair["pair_label"] = df_pair["dataset_label"] + "\n" + df_pair["model_label"]

# # 排序：先按 dataset，再按 model
# df_pair["dataset_order"] = df_pair["dataset_label"].apply(lambda x: dataset_order.index(x) if x in dataset_order else 999)
# df_pair["model_order"] = df_pair["model_label"].apply(lambda x: model_order.index(x) if x in model_order else 999)
# df_pair = df_pair.sort_values(["dataset_order", "model_order"]).reset_index(drop=True)

# plot_grouped_coverage_bar(
#     data_df=df_pair,
#     group_col="pair_label",
#     group_labels_col="pair_label",
#     save_path=os.path.join(out_dir, "coverage_all_pairs.png"),
#     title="ConceptNet coverage for all dataset-model pairs",
#     figsize=(22, 6),
#     rotate_xticks=90
# )


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# =========================
# 1. 读入数据
# =========================
csv_path = "conceptnet_coverage_all.csv"   # 改成你的路径
out_dir = "./coverage_figures"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(csv_path)
df = df[df["status"] == "ok"].copy()

coverage_cols = [
    "target_hypernym_match_coverage",
    "target_synonym_match_coverage",
    "target_any_relation_match_coverage",
]

coverage_labels = [
    "Hypernym",
    "Synonym",
    "Any relation",
]

dataset_name_map = {
    "xsum": "XSum",
    "cnn_dailymail": "CNN/DM",
    "ccsum": "CCSUM",
    "wikihow": "WikiHow",
    "reddit": "Reddit",
    "samsum": "SAMSum",
    "pubmed-article-summarization-dataset": "PubMed",
    "govreport-summarization": "GovReport",
}

model_name_map = {
    "bart-large": "BART",
    "pegasus-large": "PEGASUS",
    "t5-large": "T5",
    "Llama-3.2-3B-Instruct": "LLaMA",
    "Phi-4-mini-instruct": "Phi",
    "Qwen3-4B": "Qwen",
    "Ministral-8B-Instruct-2410": "Ministral",
    "vicuna-7b-v1.5": "Vicuna",
}

df["dataset_label"] = df["dataset"].map(dataset_name_map).fillna(df["dataset"])
df["model_label"] = df["model"].map(model_name_map).fillna(df["model"])

dataset_order = ["XSum", "CNN/DM", "CCSUM", "WikiHow", "Reddit", "SAMSum", "PubMed", "GovReport"]
model_order = ["BART", "PEGASUS", "T5", "LLaMA", "Phi", "Qwen", "Ministral", "Vicuna"]


# =========================
# 2. 准备 pair 级别数据
# =========================
df_pair = df.copy()
df_pair["pair_label"] = df_pair["dataset_label"] + "\n" + df_pair["model_label"]

df_pair["dataset_order"] = df_pair["dataset_label"].apply(
    lambda x: dataset_order.index(x) if x in dataset_order else 999
)
df_pair["model_order"] = df_pair["model_label"].apply(
    lambda x: model_order.index(x) if x in model_order else 999
)

df_pair = df_pair.sort_values(["dataset_order", "model_order"]).reset_index(drop=True)


# =========================
# 3. 画图：带 dataset 背景分区
# =========================
x_labels = df_pair["pair_label"].tolist()
x = np.arange(len(x_labels))
width = 0.24

fig, ax = plt.subplots(figsize=(24, 7))

# ---- 先画交替背景色，按 dataset 分区 ----
dataset_spans = []
start_idx = 0
current_dataset = df_pair.loc[0, "dataset_label"]

for i in range(1, len(df_pair)):
    ds = df_pair.loc[i, "dataset_label"]
    if ds != current_dataset:
        dataset_spans.append((current_dataset, start_idx, i - 1))
        start_idx = i
        current_dataset = ds

dataset_spans.append((current_dataset, start_idx, len(df_pair) - 1))

# 交替底色
for j, (ds_name, start, end) in enumerate(dataset_spans):
    if j % 2 == 0:
        ax.axvspan(start - 0.5, end + 0.5, alpha=0.08)

    # 加 dataset 分隔线
    if end < len(df_pair) - 1:
        ax.axvline(end + 0.5, linewidth=0.8)

    # 在顶部标 dataset 名
    center = (start + end) / 2
    ax.text(
        center,
        1.02,   # 相对坐标，放在图上方
        ds_name,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=11
    )

# ---- 再画柱子 ----
for i, col in enumerate(coverage_cols):
    ax.bar(
        x + (i - 1) * width,
        df_pair[col].values,
        width=width,
        label=coverage_labels[i]
    )

ax.set_xticks(x)
ax.set_xticklabels(x_labels, rotation=90, ha="center")
ax.set_ylabel("Coverage")
ax.set_ylim(0, max(0.35, df_pair[coverage_cols].max().max() * 1.15))
# ax.set_title("ConceptNet coverage for all dataset-model pairs")
ax.legend()
plt.tight_layout()

save_path = os.path.join(out_dir, "coverage_all_pairs_with_dataset_bg.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", save_path)