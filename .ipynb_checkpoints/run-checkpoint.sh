# python cl_offline_rerank.py \
#   --model_path /root/autodl-fs/zyq/models/bart-large \
#   --input_path /root/autodl-fs/zyq/datasets/xsum/test_1k.source \
#   --output_path /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank.jsonl \
#   --conceptnet_db_path /root/autodl-tmp/conceptnet.db \
#   --num_beams 1 \
#   --num_return_sequences 10 \
#   --do_sample \
#   --top_p 0.9 \
#   --temperature 0.8 \
#   --max_new_tokens 128 \
#   --alpha 0 \
#   --beta_list 0,0.5,1.0,2.0

# python cl_offline_rerank.py \
#   --model_path /root/autodl-fs/zyq/models/bart-large \
#   --input_path /root/autodl-fs/zyq/datasets/xsum/test_1k.source \
#   --output_path /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank_diverse_beam.jsonl \
#   --conceptnet_db_path /root/autodl-tmp/conceptnet.db \
#   --num_beams 10 \
#   --num_beam_groups 5 \
#   --diversity_penalty 0.8 \
#   --num_return_sequences 10 \
#   --max_new_tokens 128 \
#   --alpha 0 \
#   --beta_list 0,0.5,1.0,2.0

# python evaluate_cl_rerank.py \
#   --rerank_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank.jsonl \
#   --reference_path /root/autodl-fs/zyq/datasets/xsum/test_1k.target \
#   --source_path /root/autodl-fs/zyq/datasets/xsum/test_1k.source \
#   --output_dir /root/autodl-fs/zyq/datasets/xsum/bart-large/eval_cl_rerank \
#   --metrics rouge,bertscore \
#   --device cuda

#检查一：
# python check_rerank_switch_rate.py \
#   --rerank_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank-1.jsonl \
#   --output_dir ./linshi/check_switch_rate-1

# #检查二
# python check_candidate_score_diagnostics.py \
#   --rerank_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank-1.jsonl \
#   --output_dir ./linshi/check_candidate_diagnostics-1

#检查三:采样多样性
# python check_candidate_diversity.py \
#   --rerank_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank-1.jsonl \
#   --output_dir ./linshi/check_candidate_diversity-1 \

#检查四：检查 B：每个 summary 里有效 noun 数量
# 检查 A：有多少 candidate 是 “CL 全零” (delta_center==0 and w1==0)
python check_valid_noun_and_zero_cl.py \
  --rerank_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank.jsonl \
  --output_dir ./linshi/check_valid_noun_zero_cl