

# README get_wordnet_features.py

## 📌 项目简介

本项目利用 **WordNet (NLTK)** 对 Pegasus 摘要任务中的候选名词进行 **语义关系分析**，判断候选词与目标名词之间的关系：

* **上位词 (Hypernym)**：判断候选词是否是目标名词的上位词，并记录路径距离；
* **同位词 (Co-hyponym)**：判断候选词是否与目标名词属于同一上位类别。

程序会在已有的 `*_noun.jsonl` 文件基础上，生成一个新的 `*_hyp_and_syn_pegasus.jsonl` 文件，保存词语的语义关系矩阵。

---

## 📂 核心功能

### 1. `fast_synsets(word)`

* 基于 `@lru_cache` 的缓存函数，快速查询 WordNet 的同义词集。
* 避免重复查词带来的性能问题。

### 2. `judge_hyp_syn(summary, tgt_word, candi_word_all_layer)`

* 输入：

  * `summary`：当前候选摘要
  * `tgt_word`：目标名词
  * `candi_word_all_layer`：目标名词在不同层和 beam 下的候选替换词集合
* 输出：

  * `hyp_dist_mat`：候选词是否是 `tgt_word` 的上位词，及路径距离（若不是则为 `inf`）
  * `syn_dist_mat`：候选词是否是 `tgt_word` 的同位词（若不是则为 `inf`）

### 3. `hypernym_syn_features_pegasus(data, filename)`

* 主流程：

  1. 遍历输入数据，提取目标名词及其候选词；
  2. 调用 `judge_hyp_syn` 计算上位词 / 同位词矩阵；
  3. 将结果写入 JSONL 文件。
* 输出文件格式：`pegasus_Defacto/{filename}_hyp_and_syn_pegasus.jsonl`

---

## 📑 输入输出格式

### 输入 (`val_noun.jsonl`)

```json
{
  "doc_id": "12345",
  "article": "A 16-year-old boy was abducted...",
  "candidate": "A 16-year-old boy was abducted...",
  "feedback": {
    "nouns": [
      {
        "candi_word": "boy",
        "topk_candidate_words": [["child", "kid", ...], ...]
      }
    ]
  }
}
```

### 输出 (`val_hyp_and_syn_pegasus.jsonl`)

```json
{
  "doc_id": "12345",
  "article": "A 16-year-old boy was abducted...",
  "candidate": "A 16-year-old boy was abducted...",
  "nouns": [
    {
      "candi_word": "boy",
      "topk_candidate_words": [["child", "kid", ...], ...],
      "hyp_dist_mat": [[0, 1, inf, ...], ...],
      "syn_dist_mat": [[1, inf, inf, ...], ...]
    }
  ]
}
```

说明：

* `hyp_dist_mat[i][j]` = `candi_word_all_layer[i][j]` 与 `candi_word` 的上位词距离（`inf` 表示不是上位词）。
* `syn_dist_mat[i][j]` = 1 表示候选词是 `candi_word` 的同位词；否则为 `inf`。

---

## ⚙️ 依赖环境

* Python 3.8+
* tqdm
* nltk (需要下载 WordNet 语料库)

安装依赖：

```bash
pip install nltk tqdm
python -m nltk.downloader wordnet omw-1.4
```

---

## 🚀 使用方法

1. 准备输入文件 `pegasus_Defacto/val_noun.jsonl`（来自上一阶段处理的输出）。
2. 运行主程序：

   ```bash
   python main.py
   ```
3. 程序会在 `pegasus_Defacto/` 目录下生成：

   ```
   val_hyp_and_syn_pegasus.jsonl
   ```

---

## 📌 注意事项

* 本代码使用 **Lesk 算法** (`nltk.wsd.lesk`) 进行词义消歧，结果依赖上下文摘要句子。
* 未找到词义时，距离值为 `inf`。
* 文件写入模式为 **追加写入 (`'a'`)**，如果想覆盖旧文件，请改为 `'w'`。

---