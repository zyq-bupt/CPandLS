from tqdm import tqdm
import json, os
from nltk.corpus import wordnet as wn
from nltk.wsd import lesk
from functools import lru_cache
from conceptnet_lite import connect, Label, edges_between

# 第一次运行会自动准备 ConceptNet 数据库（大约几百 MB）
connect("/root/autodl-tmp/conceptnet.db")

@lru_cache(maxsize=200_000)
def fast_synsets(word, pos='n'):
    if pos == 'n':
        return wn.synsets(word, pos=wn.NOUN)
    return wn.synsets(word)

# ① 连接放在懒加载函数里，避免 import 即连接（利于多进程/多线程复用）
_CN_CONNECTED = False
def ensure_conceptnet(db_path="/root/autodl-tmp/conceptnet.db"):
    global _CN_CONNECTED
    if not _CN_CONNECTED:
        connect(db_path)
        _CN_CONNECTED = True

from functools import lru_cache

@lru_cache(maxsize=100_000)
def _label_concepts(word: str):
    ensure_conceptnet()
    try:
        return frozenset(Label.get(text=word, language='en').concepts)
    except Exception:
        return frozenset()

@lru_cache(maxsize=200_000)
def _pair_relset(w1: str, w2: str):
    """
    返回 (isHyp, isSyn) 所需的关系集合，缓存“标准化后词对”。
    统一按小写去空格；同时缓存双向结果，减少重复。
    """
    c1, c2 = _label_concepts(w1), _label_concepts(w2)
    if not c1 or not c2:
        return (False, False)

    # 只查一次，双向
    es = list(edges_between(c1, c2, two_way=True))
    has_IsA = any(e.relation.name == 'is_a' and (e.start in c1) and (e.end in c2) for e in es)
    has_Syn = any(e.relation.name in ('synonym') for e in es)
    return (has_IsA, has_Syn)

def judge_conceptnet_local(word1, word2, db_path="/root/autodl-tmp/conceptnet.db"):
    ensure_conceptnet(db_path)
    w1 = word1.strip().lower()
    w2 = word2.strip().lower()
    return _pair_relset(w1, w2)


def judge_hyp_syn_wordnet(summary,tgt_word,candi_word_all_layer):
    hyp_dist_mat=[]
    syn_dist_mat=[]
    
    syn1 = lesk(summary.split(), tgt_word, pos=wn.NOUN) #找到word1的所有上位词，及word1与每一个词的路径距离
    if not syn1:
        return False, None, None
    hypernym_dists = syn1.hypernym_distances()
    for layer in range(len(candi_word_all_layer)):
        hyp_dist_layer = []
        syn_dist_layer = []
        
        for word2 in candi_word_all_layer[layer]:
            syn2 = lesk(summary.split(), word2.strip(), pos=wn.NOUN)
            
            if not syn2:
                hyp_dist_layer.append(-1)
                syn_dist_layer.append(-1)
                continue
            if syn2==syn1:
                hyp_dist_layer.append(float('inf'))
                syn_dist_layer.append(float('inf'))
                continue

            isHyp = 0
            isSyn = 0
            # for hypernym, dist in hypernym_dists:   # 获取 syn1 的所有上位词及其距离
            #     if isHyp==1 or isSyn==1:
            #         break
            #     if hypernym == syn2 and syn2!=syn1 and isHyp!=1:                # word2 是 word1 的上位词
            #         isHyp = 1  
                    
            #     # 判断word1和word2是否同位词
            #     hyponyms = hypernym.hyponyms()      # 取这个上位词的下位词（所有子类）
            #     if syn2 in hyponyms and syn2!=syn1 and isSyn!=1:                  
            #         isSyn = 1
            
            #备用方式检测        
            
            # if isHyp ==0 and isSyn ==0:
            isHyp, isSyn = judge_conceptnet_local(tgt_word,word2)

            # # 1. 同时承认，可以同时是两种关系。
            # if isHyp ==1:
            #     hyp_dist_layer.append(1)        
            # else:
            #     hyp_dist_layer.append(float('inf'))
             
            # if isSyn ==1:
            #     syn_dist_layer.append(1)        
            # else:
            #     syn_dist_layer.append(float('inf'))
            
            #2. 先看上位词，如果是，那就一定不是同位词。
            # if isHyp ==1:
            #     hyp_dist_layer.append(1)
            #     syn_dist_layer.append(float('inf'))         
            # else:
            #     hyp_dist_layer.append(float('inf'))
            #     if isSyn ==1:
            #         syn_dist_layer.append(1)        
            #     else:
            #         syn_dist_layer.append(float('inf'))
            
            #3. 先看同位词，如果是，那就一定不是上位词。
            # if isSyn ==1:
            #     syn_dist_layer.append(1)
            #     hyp_dist_layer.append(float('inf'))         
            # else:
            #     syn_dist_layer.append(float('inf'))
            #     if isHyp ==1:
            #         hyp_dist_layer.append(1)        
            #     else:
            #         hyp_dist_layer.append(float('inf'))
            
            
            
            #4. 同时不承认，两种关系都有时，就不考虑这个词。
#             if isHyp ==1 and isSyn == 1:
#                 isHyp_wn = 0
#                 isSyn_wn = 0
#                 for hypernym, dist in hypernym_dists:   # 获取 syn1 的所有上位词及其距离
#                     if isHyp_wn==1 or isSyn_wn==1:
#                         isHyp = isHyp_wn
#                         isSyn = isSyn_wn
#                         break
#                     if hypernym == syn2 and syn2!=syn1 and isHyp_wn!=1:                # word2 是 word1 的上位词
#                         isHyp_wn = 1  
                        
#                     # 判断word1和word2是否同位词
#                     hyponyms = hypernym.hyponyms()      # 取这个上位词的下位词（所有子类）
#                     if syn2 in hyponyms and syn2!=syn1 and isSyn_wn!=1:                  
#                         isSyn_wn = 1
                
            if isHyp ==1 and isSyn == 1:
                hyp_dist_layer.append(-2)   
                syn_dist_layer.append(-2)
            else:
                if isHyp ==1:
                    hyp_dist_layer.append(1)        
                else:
                    hyp_dist_layer.append(float('inf'))

                if isSyn ==1:
                    syn_dist_layer.append(1)        
                else:
                    syn_dist_layer.append(float('inf'))

        hyp_dist_mat.append(hyp_dist_layer)
        syn_dist_mat.append(syn_dist_layer)
   
    return True, hyp_dist_mat, syn_dist_mat


def hypernym_syn_features_pegasus(data,save_path):
    nn=0
    new_data = []
    
    for item in tqdm(data):
        new_item = {
            'doc_id': item['doc_id'],
            'article':item['article'],
            'candidate': item['candidate'],
            'nouns':[]
        }
        
        nn+=1
        
        nouns = item['nouns']
        summary = item['candidate']
        for i in range(len(nouns)):

            word_dict=nouns[i]
            tgt_word=word_dict['tgt_word'].strip()
            candi_word_all_layer=word_dict['topk_candidate_words']#[17,10]

            success, hyp_dist_mat, syn_dist_mat = judge_hyp_syn_wordnet(summary,tgt_word,candi_word_all_layer)

            if success == True:
                new_item['nouns'].append({
                'tgt_word':tgt_word,
                'topk_candidate_words':candi_word_all_layer,
                'hyp_dist_mat':hyp_dist_mat,
                'syn_dist_mat':syn_dist_mat
                })
            else:
                pass
        if len(new_item['nouns']) !=0:
            new_data.append(new_item)

    
    # 如果文件存在，就先删除
    if os.path.exists(save_path):
        os.remove(save_path)
        print(f"⚠️ File already exists, removed: {save_path}")
    with open(save_path, 'a') as f:
        for record in new_data:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
               
if __name__ == "__main__":

    datasets = ['ccsum']#,'xsum','cnn_dailymail','ccsum','wikihow','reddit','samsum','pubmed-article-summarization-dataset','govreport-summarization'
    modelnames = ['Llama-3.2-3B-Instruct']#, 'bart-large','pegasus-large',,'Phi-4-mini-instruct','Qwen3-4B','Phi-4-mini-instruct', ,
    fnames = ['merge_informal_rewrite']#'merge_perturbed',
    for dataset in datasets:
        for model_name in modelnames:
            input_path = f'/root/autodl-fs/zyq/datasets/{dataset}/{model_name}'
            
            for filename in fnames:
                data=[]
                nn=0
                print(f'***************{dataset}, {model_name}, {filename}***************')
                save_path = f'/root/autodl-fs/zyq/datasets/{dataset}/{model_name}/hyp_and_syn_conceptnet_only_{filename}.jsonl'
                with open(input_path+f'/test_{filename}_noun.jsonl', encoding='utf-8') as file:
                    for line in file:
                        # if nn>10:break
                        nn+=1
                        json_obj = json.loads(line)
                        data.append(json_obj)

                hypernym_syn_features_pegasus(data,save_path)


            
