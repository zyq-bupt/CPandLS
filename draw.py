import seaborn as sns
import matplotlib.pyplot as plt
import json
import numpy as np
import matplotlib.colors as mcolors
from scipy.stats import entropy
from dataset_stats import dataset_stats
import csv
import os

def clean_matrix(mat):
    """把 -1 和 inf 设置为 0"""
    mat[mat == -1] = 0
    mat[mat == -2] = 0
    mat[np.isinf(mat)] = 0
    mat[mat > 0] = 1
    return mat

def draw_heatmap(stacked_mat,outpath, pic_name):
                    
    fig = sns.heatmap(stacked_mat, cbar=True,cmap="RdBu_r",    
        center=0,annot=False,
        xticklabels=np.arange(1, stacked_mat.transpose().shape[0] + 1), 
        yticklabels=np.arange(1, stacked_mat.shape[0] + 1))

    # 双向颜色映射：蓝(负) ↔ 白(0) ↔ 红(正)
  
    scatter_fig = fig.get_figure()
    
    plt.xlabel("Layers")   # 横坐标标题
    plt.ylabel("TopK")      # 纵坐标标题
    plt.title(f'{pic_name}')
    scatter_fig.savefig(outpath + f'heatmap_{pic_name}.jpg', dpi = 400)
    scatter_fig.clf()


def draw_bar(stacked_mat, outpath, pic_name):
    #
    # 将 10 列叠加成 1 列
    collapsed_mat = np.sum(stacked_mat, axis=0)
    collapsed_mat = np.expand_dims(collapsed_mat, axis=1)  # (16, 1)

    # 横坐标从 1 开始
    x = np.arange(1, len(collapsed_mat) + 1)

    # 画柱状图
    plt.figure(figsize=(8, 5))
    plt.bar(x, collapsed_mat[:, 0])
    plt.xlabel('Layers')
    plt.ylabel('Sum Value')
    plt.title(f'{pic_name}')

    # 设置横坐标刻度为整数
    plt.xticks(x)

    # 保存图片
    plt.tight_layout()
    plt.savefig(outpath + f'bar_{pic_name}.jpg', dpi=400, bbox_inches='tight')
    plt.clf()

def compare_bars(stacked_hyp_mat, stacked__syn_mats, outpath):
    hyp_sum = np.sum(stacked_hyp_mat, axis=1)
    syn_sum = np.sum(stacked__syn_mats, axis=1)

    #topk
    # hyp_sum = np.sum(np.sum(all_mats, axis=1), axis=0)
    # syn_sum = np.sum(np.sum(all_syn_mats, axis=1), axis=0)

    # 横坐标从 1 开始
    x = np.arange(1, len(hyp_sum) + 1)

    width = 0.35

    plt.figure(figsize=(8,5))
    plt.bar(x - width/2, hyp_sum, width, label='Hypernym')
    plt.bar(x + width/2, syn_sum, width, label='Synonym')
    plt.xticks(x)
    plt.xlabel('Layers')
    plt.ylabel('Sum value')
    plt.title('Comparison of Hypernym vs Synonym Distributions')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath + 'bar_compare.jpg', dpi=400)
    plt.clf()



def compare_bars_normalized(stacked_hyp_mat, stacked__syn_mats, outpath):
    """
    绘制归一化后的 hypernym vs synonym 分布对比柱状图
    每个分布单独归一化到 [0,1]，便于比较形状差异
    """
    # 计算各自分布
    hyp_sum = np.sum(stacked_hyp_mat, axis=1)
    syn_sum = np.sum(stacked__syn_mats, axis=1)

    # 归一化（除以各自总和）
    hyp_norm = hyp_sum / np.sum(hyp_sum)
    syn_norm = syn_sum / np.sum(syn_sum)

    # 画图
    # 横坐标从 1 开始
    x = np.arange(1, len(hyp_sum) + 1)
    width = 0.35

    plt.figure(figsize=(8,5))
    plt.bar(x - width/2, hyp_norm, width, label='Hypernym (normalized)')
    plt.bar(x + width/2, syn_norm, width, label='Synonym (normalized)')

    plt.xticks(x)
    plt.xlabel('Layers')
    plt.ylabel('Normalized Frequency')
    plt.title('Normalized Comparison: Hypernym vs Synonym Distributions')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath + 'bar_compare_normalized.jpg', dpi=400)
    plt.clf()

    # print("✅ 已保存归一化分布对比图：", outpath + 'bar_compare_normalized.jpg')


def compare_distributions(all_mats, all_syn_mats):
    hyp_sum = np.sum(np.sum(all_mats, axis=0), axis=1)
    syn_sum = np.sum(np.sum(all_syn_mats, axis=0), axis=1)

    # Normalize
    p = hyp_sum / np.sum(hyp_sum)
    q = syn_sum / np.sum(syn_sum)

    corr = np.corrcoef(p, q)[0,1]
    kl = entropy(p, q)

    print("=== Distribution Comparison ===")
    print("Mean (hyp, syn):", np.mean(p), np.mean(q))
    print("Std (hyp, syn):", np.std(p), np.std(q))
    print("Pearson Corr:", corr)
    print("KL Divergence:", kl)

    return p, q

# 2. 不同层选出词的关系，上下位关系 
def draw_hypernym_and_lowest_common_hypernym(inputpath,outpath):

    all_hyp_mats = []
    all_syn_mats = []
    all_sub_mats = []
    stats_mats = []
    cc =0
    with open(inputpath, 'r') as f:
        for line in f:
            item = json.loads(line)
            nouns_list=item['nouns']
            
            for i, noun_dict in enumerate(nouns_list):
                
                tgt_word = noun_dict['tgt_word']
                topk_candidate_words = noun_dict['topk_candidate_words']
                hypernym_mat=np.array(noun_dict['hyp_dist_mat'])
                hypernym_mat = clean_matrix(hypernym_mat)
                syn_mat=np.array(noun_dict['syn_dist_mat'])
                syn_mat = clean_matrix(syn_mat)
                
                if np.any(hypernym_mat != 0) and np.any(syn_mat != 0):
                    cc+=1
                    all_hyp_mats.append(hypernym_mat)
                    all_syn_mats.append(syn_mat)
                    
                    sub_mat = hypernym_mat - syn_mat
                    all_sub_mats.append(sub_mat)

                    stats_mats.append((hypernym_mat.transpose(),syn_mat.transpose()))
    print(cc)
    # 叠加所有矩阵
    stacked_hyp_mats = np.sum(all_hyp_mats, axis=0).transpose()
    stacked_syn_mats = np.sum(all_syn_mats, axis=0).transpose() 
    stacked_sub_mats = np.sum(all_sub_mats, axis=0).transpose()
    # draw_heatmap(stacked_hyp_mats,outpath, 'hypernym')
    # draw_heatmap(stacked_syn_mats,outpath, 'synonym')
    draw_heatmap(stacked_sub_mats,outpath, 'hyp_sub_syn')
    draw_bar(stacked_sub_mats,outpath, 'hyp_sub_syn')
  
    # compare_bars(stacked_hyp_mats, stacked_syn_mats, outpath)
    # compare_bars_normalized(stacked_hyp_mats, stacked_syn_mats, outpath)   
    
    rows, summary = dataset_stats(stats_mats)
    # ===== 保存 summary 到 CSV =====
    csv_path = outpath + "stats_summary.csv"

    with open(csv_path, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in summary.items():
            writer.writerow([k, v])

    print("已保存统计结果到 CSV：", csv_path)
        
if __name__ == "__main__":
    datasets = ['xsum','cnn_dailymail','ccsum','wikihow','reddit','samsum','pubmed-article-summarization-dataset','govreport-summarization']#
    modelnames = ['bart-large','pegasus-large','t5-large','Llama-3.2-3B-Instruct']#,'Phi-4-mini-instruct','Qwen3-4B','Ministral-8B-Instruct-2410','vicuna-7b-v1.5'
    # datasets = ['xsum']#
    # modelnames = ['bart-large']#,
    for dataset in datasets:
        for model_name in modelnames:
            print(f'********{dataset},{model_name}***********************')
            input_path = f'/root/autodl-fs/zyq/datasets/{dataset}/{model_name}/hyp_and_syn_conceptnet_only.jsonl'
            save_path = f'/root/autodl-fs/zyq/datasets/{dataset}/{model_name}/figures_and_stats/'
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            draw_hypernym_and_lowest_common_hypernym(input_path,save_path)


    