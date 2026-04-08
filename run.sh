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

#合并上面两个文件的候选摘要
# python merge_candidates.py \
#   --file_a /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank_diverse_beam.jsonl \
#   --file_b /root/autodl-fs/zyq/datasets/xsum/bart-large/test_1k_cl_rerank.jsonl \
#   --output /root/autodl-fs/zyq/datasets/xsum/bart-large/merged_test_1k_cl_rerank.jsonl

#剔除delta等于0的样本/候选摘要
# python filter_nonzero_delta.py \
#   --input_path /root/autodl-fs/zyq/datasets/xsum/bart-large/merged_test_1k_cl_rerank.jsonl \
#   --output_path /root/autodl-fs/zyq/datasets/xsum/bart-large/merged_test_1k_cl_rerank_nonzero_delta.jsonl \
#   --alpha 0.5 \
#   --beta_list 0,0.5,1.0,2.0

#根据detla重排序候选
# python rerank_by_delta_only.py \
# --input_path /root/autodl-fs/zyq/datasets/xsum/bart-large/merged_test_1k_cl_rerank_nonzero_delta.jsonl \
# --output_path /root/autodl-fs/zyq/datasets/xsum/bart-large/merged_test_1k_cl_rerank_nonzero_delta_deltaonly.jsonl

 #评估cl对候选摘要的排序作用
# python evaluate_cl_rerank.py \
#   --rerank_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large/merged_test_1k_cl_rerank_nonzero_delta_deltaonly.jsonl \
#   --reference_path /root/autodl-fs/zyq/datasets/xsum/test_1k.target \
#   --source_path /root/autodl-fs/zyq/datasets/xsum/test_1k.source \
#   --output_dir /root/autodl-fs/zyq/datasets/xsum/bart-large/eval_cl_rerank_nonzero_delta_deltaonly \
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
# python check_valid_noun_and_zero_cl.py \
#   --rerank_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large/merged_test_1k_cl_rerank.jsonl \
#   --output_dir ./linshi/check_valid_noun_zero_cl

#分析：
# 1. 统计每个样本的上下位词扰动 coverage
# 2. 统计每个样本 candidate 内 delta_center 的离散程度
# 3. 分析 coverage 与 rerank 改进之间的关系
# python analyze_merged_cl_rerank.py \
#   --merged_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large//merged_test_1k_cl_rerank_nonzero_delta_deltaonly.jsonl \
#   --reference_file /root/autodl-fs/zyq/datasets/xsum/test_merge.target \
#   --output_dir /root/autodl-fs/zyq/datasets/xsum/bart-large/analysis_out \
#   --rerank_beta 2.0

  
python analyze_candidate_delta_quality.py \
  --merged_jsonl /root/autodl-fs/zyq/datasets/xsum/bart-large//merged_test_1k_cl_rerank_nonzero_delta_deltaonly.jsonl \
  --reference_file /root/autodl-fs/zyq/datasets/xsum/test_merge.target \
  --output_dir /root/autodl-fs/zyq/datasets/xsum/bart-large/candidate_analysis_out \
  --bertscore_model /root/autodl-fs/zyq/models/roberta-large \
  --random_seed 50