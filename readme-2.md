
# README

## get_cmlmfeature_pegasus.py  项目简介

本项目基于 **Pegasus (Google 提出的生成式摘要模型)**，对输入文本生成候选摘要，并对指定候选摘要中的 **名词 (Noun)** 进行分析。
核心目标是：

* 从 beam search 的候选摘要中提取指定 candidate 对应的 hidden states；
* 定位 candidate 中的 **实体 (名词)**，并获取其对应的 token 级 hidden state；
* 基于 hidden state 预测候选替换词（Top-K token）；
* 输出处理后的 JSON 文件，方便后续分析。

---

## 核心功能

1. **摘要生成与候选选择**

   * 使用 Pegasus 对输入文章生成多个候选摘要 (beam search)。
   * 匹配输入的 candidate（或默认选取第一个）。

2. **Hidden States 提取**

   * 函数 `get_beam_hs()`：追踪指定 beam 的 token 来源，提取该 beam 每一步的 decoder hidden state。

3. **词语到 tokens 对齐**

   * 在 candidate 中，逐词对齐 tokenizer 输出的子词，记录每个词对应的 token index 和 hidden states。

4. **名词识别**

   * 使用 **spaCy** 的 `en_core_web_sm` 模型，对 candidate 中的词进行词性标注，找到名词 (NOUN)。

5. **候选替换词预测**

   * 函数 `get_token_id()`：输入名词对应的 hidden states，通过 LM head 得到 Top-K 候选 token。
   * 函数 `id2token()`：将 token id 转换回 token 字符串。
   * 函数 `merge_tokens2word()`：将 token 组合成词，得到候选替换词。

6. **数据输入输出**

   * 输入：`*_1.jsonl` 文件，每行是一个字典，包含 `article`, `candidate`, `doc_id`, `feedback` 等字段。
   * 输出：`*_noun.jsonl` 文件，每行是一个字典，增加了 `feedback['nouns']`，其中包含每个名词的候选替换词。

---

## 文件说明

* `get_beam_hs(outputs, beam_id)`
  收集指定 beam 的 hidden states。
* `get_summary(src_text, candidate, tokenizer, model, device)`
  生成 candidate，并对其进行 token 对齐。
* `get_token_id(word_hidden_states, lm_head, device)`
  从 hidden state 预测 Top-K token。
* `id2token(topk_token_id, tokenizer)`
  将 token id 转换为 token。
* `merge_tokens2word(candidate_tokens)`
  将 token 组合为候选词。
* `main(data, model, tokenizer, lm_head, device)`
  主流程：生成 candidate → 找名词 → 获取替换候选词 → 输出 JSON。

---

## 输入输出格式

### 输入 (`test_1.jsonl`)

```json
{
  "article": "A 16-year-old boy was abducted and assaulted...",
  "candidate": "A 16-year-old boy was abducted...",
  "doc_id": "12345",
  "feedback": {}
}
```

### 输出 (`test_noun.jsonl`)

```json
{
  "article": "A 16-year-old boy was abducted and assaulted...",
  "candidate": "A 16-year-old boy was abducted...",
  "doc_id": "12345",
  "feedback": {
    "nouns": [
      {
        "candi_word": "boy",
        "topk_candidate_words": [
          ["man", "child", "kid", ...],
          ...
        ]
      }
    ]
  }
}
```

---

## 依赖环境

* Python 3.8+
* PyTorch
* HuggingFace Transformers
* spaCy
* tqdm

安装依赖：

```bash
pip install torch transformers spacy tqdm
python -m spacy download en_core_web_sm
```

---

## 运行方式

```bash
python main.py
```

程序会读取 `val_1.jsonl` 和 `test_1.jsonl`，输出处理结果到 `result/val_noun.jsonl` 和 `result/test_noun.jsonl`。

---

