
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CL-guided offline reranking for encoder-decoder summarization models.

This script implements the pipeline discussed in the paper revision:
Step 1. Generate an N-best list of candidate summaries.
Step 2. Compute a CL score for each candidate summary from hypernym/synonym matrices.
Step 3. Rerank candidates with normalized LM score + beta * normalized CL score.
Step 4. Support beta sweep and alpha for combining Delta_center and W1.
Step 5. Normalize LM/CL scores within each candidate set before reranking.

Designed to be consistent with the user's existing code:
- summary generation and word-level layer probing
- hypernym/synonym matrix construction
- CL metric computation (Delta_center and W1)

Current version targets encoder-decoder models such as BART / T5 / PEGASUS.
For decoder-only models, you would need a prompt-formatting + hidden-state extraction variant.
"""

import os
import json
import math
import argparse
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import spacy

# ========= external lexical-semantic tools =========
from nltk.corpus import wordnet as wn
from nltk.wsd import lesk
from functools import lru_cache
from conceptnet_lite import connect, Label, edges_between


# -----------------------------
# Global resources
# -----------------------------
NLP = None
_CN_CONNECTED = False


def load_spacy(model_name: str = "en_core_web_sm"):
    global NLP
    if NLP is None:
        NLP = spacy.load(model_name)
    return NLP


def ensure_conceptnet(db_path: str):
    global _CN_CONNECTED
    if not _CN_CONNECTED:
        connect(db_path)
        _CN_CONNECTED = True


@lru_cache(maxsize=100_000)
def _label_concepts(word: str):
    try:
        return frozenset(Label.get(text=word, language='en').concepts)
    except Exception:
        return frozenset()


@lru_cache(maxsize=200_000)
def _pair_relset(w1: str, w2: str):
    c1, c2 = _label_concepts(w1), _label_concepts(w2)
    if not c1 or not c2:
        return (False, False)

    es = list(edges_between(c1, c2, two_way=True))
    has_IsA = any(e.relation.name == 'is_a' and (e.start in c1) and (e.end in c2) for e in es)
    has_Syn = any(e.relation.name in ('synonym',) for e in es)
    return (has_IsA, has_Syn)


def judge_conceptnet_local(word1: str, word2: str):
    w1 = word1.strip().lower()
    w2 = word2.strip().lower()
    return _pair_relset(w1, w2)


# -----------------------------
# CL metric helpers
# -----------------------------
def col_distribution_from_LxK(M_lk: np.ndarray) -> Optional[np.ndarray]:
    """
    Input matrix shape: [L, K] = [layers, topk]
    We need a layer-wise distribution, so sum over K.
    """
    if M_lk.ndim != 2:
        raise ValueError(f"Matrix must be 2D, got shape={M_lk.shape}")
    layer_sum = M_lk.sum(axis=1)  # [L]
    total = layer_sum.sum()
    if total == 0:
        return None
    return layer_sum / total


def center_of_mass(p: np.ndarray) -> float:
    idx = np.arange(p.size, dtype=float)
    return float((idx * p).sum())


def normalized_w1_1d(p: np.ndarray, q: np.ndarray) -> float:
    if p.size <= 1:
        return 0.0
    cdf_p = np.cumsum(p)
    cdf_q = np.cumsum(q)
    return float(np.abs(cdf_p - cdf_q).sum()) / (p.size - 1)


def compute_cl_metrics_from_binary_mats(hyp_mat: List[List[float]],
                                        syn_mat: List[List[float]]) -> Optional[Dict[str, float]]:
    """
    hyp_mat, syn_mat: [L, K]
    Valid entries:
      1 -> relation present
      inf / -1 / -2 / anything else -> treated as absent
    """
    H = np.array(hyp_mat, dtype=object)
    S = np.array(syn_mat, dtype=object)

    H01 = np.where(H == 1, 1, 0).astype(np.uint8)
    S01 = np.where(S == 1, 1, 0).astype(np.uint8)

    pH = col_distribution_from_LxK(H01)
    pS = col_distribution_from_LxK(S01)
    if pH is None or pS is None:
        return None

    L = pH.size
    delta_center = (center_of_mass(pS) - center_of_mass(pH)) / (L - 1) if L > 1 else 0.0
    w1 = normalized_w1_1d(pH, pS)
    return {
        "delta_center": float(delta_center),
        "w1": float(w1),
        "num_hypernym_hits": int(H01.sum()),
        "num_synonym_hits": int(S01.sum()),
        "num_layers": int(H01.shape[0]),
        "topk": int(H01.shape[1]),
    }


def zscore(xs: List[float]) -> List[float]:
    arr = np.array(xs, dtype=float)
    if arr.size == 0:
        return []
    mean = arr.mean()
    std = arr.std()
    if std < 1e-12:
        return [0.0 for _ in xs]
    return ((arr - mean) / std).tolist()


# -----------------------------
# Candidate generation
# -----------------------------
def generate_nbest_candidates(
    src_text: str,
    tokenizer,
    model,
    device: str,
    num_beams: int = 5,
    num_return_sequences: int = 5,
    max_new_tokens: int = 128,
    min_new_tokens: int = 0,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    do_sample: bool = False,
    top_p: float = 1.0,
    top_k: int = 50,
    temperature: float = 1.0,
    num_beam_groups: int = 1,
    diversity_penalty: float = 0.0,
) -> List[Dict[str, Any]]:
    batch = tokenizer(
        src_text,
        truncation=True,
        padding="longest",
        return_tensors="pt"
    ).to(device)

    generate_kwargs = dict(
        **batch,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        length_penalty=length_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        output_scores=True,
        return_dict_in_generate=True,
    )

    # sampling
    if do_sample:
        generate_kwargs.update(
            dict(
                do_sample=True,
                top_p=top_p,
                top_k=top_k,
                temperature=temperature,
            )
        )
    else:
        generate_kwargs.update(
            dict(
                do_sample=False,
                early_stopping=True,
            )
        )

    # diverse beam
    if num_beam_groups > 1:
        generate_kwargs.update(
            dict(
                num_beam_groups=num_beam_groups,
                diversity_penalty=diversity_penalty,
            )
        )

    with torch.no_grad():
        outputs = model.generate(**generate_kwargs)

    seqs = outputs.sequences  # [N, T]
    seq_scores = getattr(outputs, "sequences_scores", None)
    if seq_scores is None:
        seq_scores = torch.zeros(seqs.size(0), device=seqs.device)

    candidates = []
    for i in range(seqs.size(0)):
        text = tokenizer.decode(seqs[i], skip_special_tokens=True).strip()
        candidates.append({
            "text": text,
            "beam_score": float(seq_scores[i].detach().cpu().item()),
            "sequence_ids": seqs[i].detach().cpu().tolist(),
        })
    return candidates
# -----------------------------
# Teacher-forced hidden-state extraction for one fixed summary
# -----------------------------
def shift_right_for_bart_like(model, labels: torch.Tensor) -> torch.Tensor:
    """
    Use the model's helper when available; otherwise generic shift-right.
    """
    if hasattr(model, "prepare_decoder_input_ids_from_labels"):
        return model.prepare_decoder_input_ids_from_labels(labels=labels)
    # generic fallback
    decoder_input_ids = labels.new_zeros(labels.shape)
    decoder_start_token_id = model.config.decoder_start_token_id
    if decoder_start_token_id is None:
        raise ValueError("decoder_start_token_id is None; cannot shift labels.")
    decoder_input_ids[:, 0] = decoder_start_token_id
    decoder_input_ids[:, 1:] = labels[:, :-1]
    return decoder_input_ids


def forward_summary_and_get_hidden(
    src_text: str,
    tgt_text: str,
    tokenizer,
    model,
    device: str,
    max_source_length: int = 1024,
    max_target_length: int = 256,
) -> Dict[str, Any]:
    """
    Run teacher-forced decoding on a fixed summary.
    Returns:
      - model_tokens: decoded token strings for the target summary
      - hidden_states_per_token: list of [num_layers, hidden_size] for each target token
      - avg_token_logprob: average token log probability of the target summary
      - tgt_input_ids: target token ids without special handling for word reconstruction
    """
    enc = tokenizer(
        src_text,
        truncation=True,
        max_length=max_source_length,
        padding=False,
        return_tensors="pt",
    ).to(device)

    with tokenizer.as_target_tokenizer():
        tgt = tokenizer(
            tgt_text,
            truncation=True,
            max_length=max_target_length,
            padding=False,
            return_tensors="pt",
        )

    labels = tgt["input_ids"].to(device)
    # Remove final EOS from the "predicted" positions we analyze later only if needed.
    decoder_input_ids = shift_right_for_bart_like(model, labels)

    with torch.no_grad():
        outputs = model(
            input_ids=enc["input_ids"],
            attention_mask=enc.get("attention_mask", None),
            decoder_input_ids=decoder_input_ids,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )

    # decoder_hidden_states: tuple(len = num_layers + 1[embedding]) each [1, T, H]
    dec_hs = outputs.decoder_hidden_states
    hidden = torch.stack([x[0] for x in dec_hs[1:]], dim=0)  # [L, T, H]
    hidden = hidden.permute(1, 0, 2).contiguous()  # [T, L, H]

    logits = outputs.logits[0]  # [T, V]
    target_ids = labels[0]      # [T]

    # token-level log-prob, ignoring first decoder position alignment issue by using standard teacher forcing:
    # outputs.logits[t] predicts labels[t]
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(1, target_ids.unsqueeze(1)).squeeze(1)

    # Ignore special tokens when averaging LM score
    special_ids = set(tokenizer.all_special_ids)
    valid_mask = torch.tensor(
        [int(tok.item() not in special_ids) for tok in target_ids],
        device=target_ids.device,
        dtype=torch.bool
    )
    if valid_mask.any():
        avg_token_logprob = float(token_log_probs[valid_mask].mean().detach().cpu().item())
    else:
        avg_token_logprob = float(token_log_probs.mean().detach().cpu().item())

    model_tokens = tokenizer.batch_decode(target_ids.unsqueeze(1), skip_special_tokens=True)
    # align hidden to token positions
    hidden_states_per_token = [hidden[t] for t in range(hidden.shape[0])]

    return {
        "model_tokens": model_tokens,
        "hidden_states_per_token": hidden_states_per_token,
        "avg_token_logprob": avg_token_logprob,
        "target_ids": target_ids.detach().cpu().tolist(),
    }


# -----------------------------
# Word reconstruction and noun selection
# -----------------------------
def map_summary_words_to_token_hidden(
    tgt_text: str,
    model_tokens: List[str],
    hidden_states_per_token: List[torch.Tensor],
) -> List[Dict[str, Any]]:
    """
    Reuse the user's original matching idea:
    - split summary by spaces
    - greedily merge decoded subword tokens until they form one whole word
    """
    spacy_tokens = tgt_text.split(" ")
    a_index = 0
    word_to_tokens_map = []

    for whole_word in spacy_tokens:
        word = whole_word
        toks = []
        token_index = []
        word_hidden_states = []

        while a_index < len(model_tokens):
            tok = model_tokens[a_index].strip()
            if word.startswith(tok) and tok not in ['', '<pad>', '</s>']:
                toks.append(model_tokens[a_index])
                word = word[len(tok):]
                token_index.append(a_index)
                word_hidden_states.append(hidden_states_per_token[a_index])
            a_index += 1
            if not word:
                break

        reconstructed = ''.join(toks).strip()
        if whole_word != reconstructed:
            # skip noisy mapping instead of failing the entire summary
            continue

        word_to_tokens_map.append({
            "word": whole_word,
            "subtokens": toks,
            "token_index": token_index,
            "word_hidden_states": word_hidden_states,  # list of [L, H], one per subtoken
        })
    return word_to_tokens_map


def is_noun(word: str) -> bool:
    doc = load_spacy()(word)
    return any(tok.pos_ == "NOUN" for tok in doc)


# -----------------------------
# Layerwise candidate words
# -----------------------------
def get_topk_token_ids_for_word(word_hidden_states: List[torch.Tensor],
                                lm_head,
                                device: str,
                                topk: int = 10) -> List[List[List[int]]]:
    """
    word_hidden_states: list over subtokens, each [L, H]
    returns:
      token_ids[subtoken_idx][layer_idx][rank_idx]
    """
    tokens_id = []
    for embeddings in word_hidden_states:
        per_subtoken = []
        for embedding in embeddings:  # iterate over layers
            lm_logits = lm_head(embedding.to(device)).squeeze()
            _, indices = torch.topk(lm_logits, topk, dim=-1)
            per_subtoken.append(indices.detach().cpu().tolist())
        tokens_id.append(per_subtoken)
    return tokens_id


def id2token(topk_token_id, tokenizer) -> List[List[List[str]]]:
    candidate_token1 = []
    for tokid in range(len(topk_token_id)):
        all_tokens = topk_token_id[tokid]
        candidate_token2 = []
        for layer_ind in range(len(all_tokens)):
            layer_tokens_id = all_tokens[layer_ind]
            tokens = tokenizer.batch_decode(layer_tokens_id, skip_special_tokens=True)
            candidate_token2.append(tokens)
        candidate_token1.append(candidate_token2)
    return candidate_token1


def merge_tokens2word(candidate_tokens: List[List[List[str]]]) -> List[List[str]]:
    """
    candidate_tokens[subtoken_idx][layer_idx][rank_idx]
    -> candidate_word[layer_idx][rank_idx]
    """
    token_num = len(candidate_tokens)
    if token_num == 0:
        return []
    layer_num = len(candidate_tokens[0])
    topk = len(candidate_tokens[0][0])

    candidate_word = [['' for _ in range(topk)] for _ in range(layer_num)]

    effective_token_num = token_num
    for i in range(len(candidate_tokens)):
        if candidate_tokens[i][0][0] in {".", ","}:
            effective_token_num -= 1

    for l in range(layer_num):
        for k in range(topk):
            candidate_word[l][k] = ''.join(
                [candidate_tokens[t][l][k] for t in range(effective_token_num)]
            )
    return candidate_word


# -----------------------------
# Hypernym / synonym matrix
# -----------------------------
def judge_hyp_syn_wordnet(summary: str, tgt_word: str, candi_word_all_layer: List[List[str]]):
    hyp_dist_mat = []
    syn_dist_mat = []

    syn1 = lesk(summary.split(), tgt_word, pos=wn.NOUN)
    if not syn1:
        return False, None, None

    for layer in range(len(candi_word_all_layer)):
        hyp_dist_layer = []
        syn_dist_layer = []

        for word2 in candi_word_all_layer[layer]:
            syn2 = lesk(summary.split(), word2.strip(), pos=wn.NOUN)

            if not syn2:
                hyp_dist_layer.append(-1)
                syn_dist_layer.append(-1)
                continue
            if syn2 == syn1:
                hyp_dist_layer.append(float('inf'))
                syn_dist_layer.append(float('inf'))
                continue

            isHyp, isSyn = judge_conceptnet_local(tgt_word, word2)

            if isHyp == 1 and isSyn == 1:
                hyp_dist_layer.append(-2)
                syn_dist_layer.append(-2)
            else:
                hyp_dist_layer.append(1 if isHyp == 1 else float('inf'))
                syn_dist_layer.append(1 if isSyn == 1 else float('inf'))

        hyp_dist_mat.append(hyp_dist_layer)
        syn_dist_mat.append(syn_dist_layer)

    return True, hyp_dist_mat, syn_dist_mat


# -----------------------------
# CL score for one summary
# -----------------------------
def compute_summary_cl_score(
    src_text: str,
    summary_text: str,
    tokenizer,
    model,
    lm_head,
    device: str,
    topk: int = 10,
) -> Dict[str, Any]:
    """
    Compute summary-level CL score by averaging noun-level CL metrics.
    Also returns avg token log-prob as LM score.
    """
    fw = forward_summary_and_get_hidden(
        src_text=src_text,
        tgt_text=summary_text,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )

    word_maps = map_summary_words_to_token_hidden(
        tgt_text=summary_text,
        model_tokens=fw["model_tokens"],
        hidden_states_per_token=fw["hidden_states_per_token"],
    )

    noun_records = []
    noun_metric_list = []

    for item in word_maps:
        word = item["word"]
        if not is_noun(word):
            continue

        topk_token_ids = get_topk_token_ids_for_word(
            word_hidden_states=item["word_hidden_states"],
            lm_head=lm_head,
            device=device,
            topk=topk,
        )
        candidate_tokens = id2token(topk_token_ids, tokenizer)
        candidate_words = merge_tokens2word(candidate_tokens)
        if len(candidate_words) == 0:
            continue

        success, hyp_mat, syn_mat = judge_hyp_syn_wordnet(
            summary=summary_text,
            tgt_word=word.strip(),
            candi_word_all_layer=candidate_words,
        )
        if not success:
            continue

        metrics = compute_cl_metrics_from_binary_mats(hyp_mat, syn_mat)
        if metrics is None:
            continue

        noun_metric_list.append(metrics)
        noun_records.append({
            "tgt_word": word,
            "topk_candidate_words": candidate_words,
            "hyp_dist_mat": hyp_mat,
            "syn_dist_mat": syn_mat,
            "metrics": metrics,
        })

    if len(noun_metric_list) == 0:
        summary_delta = 0.0
        summary_w1 = 0.0
        valid_noun_count = 0
    else:
        summary_delta = float(np.mean([x["delta_center"] for x in noun_metric_list]))
        summary_w1 = float(np.mean([x["w1"] for x in noun_metric_list]))
        valid_noun_count = len(noun_metric_list)

    return {
        "summary_text": summary_text,
        "lm_score": fw["avg_token_logprob"],
        "delta_center": summary_delta,
        "w1": summary_w1,
        "valid_noun_count": valid_noun_count,
        "noun_records": noun_records,
    }


# -----------------------------
# Reranking
# -----------------------------
def rerank_candidates(
    candidate_infos: List[Dict[str, Any]],
    alpha: float,
    beta_list: List[float],
) -> Dict[str, Any]:
    lm_scores = [x["lm_score"] for x in candidate_infos]
    cl_scores = [x["delta_center"] + alpha * x["w1"] for x in candidate_infos]

    lm_z = zscore(lm_scores)
    cl_z = zscore(cl_scores)

    for i in range(len(candidate_infos)):
        candidate_infos[i]["cl_score"] = float(cl_scores[i])
        candidate_infos[i]["lm_score_z"] = float(lm_z[i])
        candidate_infos[i]["cl_score_z"] = float(cl_z[i])

    rerank_result = {}
    for beta in beta_list:
        score_name = f"beta_{beta}"
        combined = [lm_z[i] + beta * cl_z[i] for i in range(len(candidate_infos))]
        best_idx = int(np.argmax(combined))
        rerank_result[score_name] = {
            "best_index": best_idx,
            "best_summary": candidate_infos[best_idx]["summary_text"],
            "best_combined_score": float(combined[best_idx]),
            "best_lm_score": float(candidate_infos[best_idx]["lm_score"]),
            "best_cl_score": float(candidate_infos[best_idx]["cl_score"]),
        }

    # control: reverse-CL reranking
    reverse_result = {}
    for beta in beta_list:
        score_name = f"beta_{beta}"
        combined = [lm_z[i] - beta * cl_z[i] for i in range(len(candidate_infos))]
        best_idx = int(np.argmax(combined))
        reverse_result[score_name] = {
            "best_index": best_idx,
            "best_summary": candidate_infos[best_idx]["summary_text"],
            "best_combined_score": float(combined[best_idx]),
        }

    # control: random CL reranking
    rng = np.random.default_rng(42)
    cl_rand = np.array(cl_z, dtype=float)
    rng.shuffle(cl_rand)
    random_result = {}
    for beta in beta_list:
        score_name = f"beta_{beta}"
        combined = [lm_z[i] + beta * float(cl_rand[i]) for i in range(len(candidate_infos))]
        best_idx = int(np.argmax(combined))
        random_result[score_name] = {
            "best_index": best_idx,
            "best_summary": candidate_infos[best_idx]["summary_text"],
            "best_combined_score": float(combined[best_idx]),
        }

    baseline_best_idx = int(np.argmax(lm_scores))

    return {
        "baseline_best_index": baseline_best_idx,
        "baseline_best_summary": candidate_infos[baseline_best_idx]["summary_text"],
        "beta_rerank": rerank_result,
        "beta_reverse_cl": reverse_result,
        "beta_random_cl": random_result,
        "candidates": candidate_infos,
    }


# -----------------------------
# Main pipeline
# -----------------------------
def process_one_source(
    src_text: str,
    tokenizer,
    model,
    lm_head,
    device: str,
    conceptnet_db_path: str,
    num_beams: int,
    num_return_sequences: int,
    max_new_tokens: int,
    min_new_tokens: int,
    length_penalty: float,
    no_repeat_ngram_size: int,
    do_sample: bool,
    top_p: float,
    top_k: int,
    temperature: float,
    num_beam_groups: int,
    diversity_penalty: float,
    topk: int,
    alpha: float,
    beta_list: List[float],
) -> Dict[str, Any]:
    ensure_conceptnet(conceptnet_db_path)

    candidates = generate_nbest_candidates(
        src_text=src_text,
        tokenizer=tokenizer,
        model=model,
        device=device,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        length_penalty=length_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        do_sample=do_sample,
        top_p=top_p,
        top_k=top_k,
        temperature=temperature,
        num_beam_groups=num_beam_groups,
        diversity_penalty=diversity_penalty,
    )

    candidate_infos = []
    seen = set()
    for cand in candidates:
        summary_text = cand["text"].strip()
        if not summary_text or summary_text in seen:
            continue
        seen.add(summary_text)

        info = compute_summary_cl_score(
            src_text=src_text,
            summary_text=summary_text,
            tokenizer=tokenizer,
            model=model,
            lm_head=lm_head,
            device=device,
            topk=topk,
        )
        info["beam_score"] = cand["beam_score"]
        candidate_infos.append(info)

    if len(candidate_infos) == 0:
        return {
            "article": src_text,
            "error": "No valid candidate summaries after CL processing."
        }

    reranked = rerank_candidates(candidate_infos, alpha=alpha, beta_list=beta_list)
    reranked["article"] = src_text
    return reranked

def load_source_texts(input_path: str, max_samples: Optional[int] = None) -> List[str]:
    texts = []
    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            texts.append(line.rstrip("\n"))
            if max_samples is not None and len(texts) >= max_samples:
                break
    return texts


def parse_beta_list(beta_str: str) -> List[float]:
    return [float(x.strip()) for x in beta_str.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="local path or HF model id")
    parser.add_argument("--input_path", type=str, required=True, help=".source file")
    parser.add_argument("--output_path", type=str, required=True, help="jsonl output path")
    parser.add_argument("--conceptnet_db_path", type=str, required=True)

    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_samples", type=int, default=None)

    # step 1: N-best generation
    parser.add_argument("--num_beams", type=int, default=5)
    parser.add_argument("--num_return_sequences", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--min_new_tokens", type=int, default=0)
    parser.add_argument("--length_penalty", type=float, default=1.0)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=0)
    # sampling / diverse decoding
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)

    parser.add_argument("--num_beam_groups", type=int, default=1)
    parser.add_argument("--diversity_penalty", type=float, default=0.0)

    # CL extraction
    parser.add_argument("--topk", type=int, default=10)

    # step 2-4: CL score and reranking
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="S_CL = delta_center + alpha * W1")
    parser.add_argument("--beta_list", type=str, default="0,0.5,1.0,2.0",
                        help="comma-separated beta values")

    args = parser.parse_args()

    beta_list = parse_beta_list(args.beta_list)
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    load_spacy()
    ensure_conceptnet(args.conceptnet_db_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path).to(args.device)
    model.eval()
    lm_head = model.get_output_embeddings()

    texts = load_source_texts(args.input_path, max_samples=args.max_samples)

    with open(args.output_path, "w", encoding="utf-8") as fout:
        for doc_id, src_text in enumerate(tqdm(texts, desc="CL offline reranking")):
            try:
                result = process_one_source(
                    src_text=src_text,
                    tokenizer=tokenizer,
                    model=model,
                    lm_head=lm_head,
                    device=args.device,
                    conceptnet_db_path=args.conceptnet_db_path,
                    num_beams=args.num_beams,
                    num_return_sequences=args.num_return_sequences,
                    max_new_tokens=args.max_new_tokens,
                    min_new_tokens=args.min_new_tokens,
                    length_penalty=args.length_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    do_sample=args.do_sample,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    temperature=args.temperature,
                    num_beam_groups=args.num_beam_groups,
                    diversity_penalty=args.diversity_penalty,
                    topk=args.topk,
                    alpha=args.alpha,
                    beta_list=beta_list,
                )
                result["doc_id"] = doc_id
            except Exception as e:
                result = {
                    "doc_id": doc_id,
                    "article": src_text,
                    "error": repr(e),
                }

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
