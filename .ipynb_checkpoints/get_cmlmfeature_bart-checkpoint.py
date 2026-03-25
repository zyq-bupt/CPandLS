from transformers import BartForConditionalGeneration, BartTokenizer
import torch
import json
from tqdm import tqdm
from langdetect import detect
import os
import spacy
nlp = spacy.load("en_core_web_sm")

def get_summary(src_text,tokenizer,model,device):
    
    batch = tokenizer(src_text, truncation=True, padding="longest", return_tensors="pt").to(device)
    outputs = model.generate(**batch,output_scores=True,return_dict_in_generate=True,output_hidden_states=True)
    
    # 分割句子为单词列表
    generated_seq = outputs.sequences[0][1:]  # 去掉最后一个 EOS token
    tgt_text = tokenizer.decode(generated_seq,skip_special_tokens=True)
    spacy_tokens = tgt_text.split(' ')
    model_tokens = tokenizer.batch_decode(generated_seq,skip_special_tokens=True)
    
    hidden_states_all = outputs.decoder_hidden_states 

    # 提取每个 step、每层 的 hidden 向量
    # 对于 BART，decoder_hidden_states 的结构: tuple[step][layer][batch=1, seq_len=1, hidden_size]
    hidden_states = torch.stack([
        torch.stack([
            layer_hs.squeeze(0).squeeze(0)
            for layer_hs in step_hs[1:]    # ← 跳过 embedding 层
        ])
        for step_hs in hidden_states_all
    ])

    # decoder_hidden_states 的第一个元素通常是初始状态，从第二个开始对应生成的 tokens
    # 所以需要跳过第一个 hidden state 以与 model_tokens 对齐
    
    if len(hidden_states) == len(model_tokens) + 1:
        hidden_states = hidden_states[1:]
    elif len(hidden_states) > len(model_tokens):
        hidden_states = hidden_states[1:len(model_tokens)+1]
    
    # 检查每个单词
    a_index = 0
    word_to_tokens_map = []
    
    start=0
    end=0
    for whole_word in spacy_tokens:
        # if not whole_word:  # 跳过空字符串
        #     continue
        word = whole_word
        toks = []
        token_index = []
        word_hidden_states = []
        end+=len(word)
        while a_index < len(model_tokens):
            tok = model_tokens[a_index].strip() 
            # if word != tok:
            #     print(word,'******',tok)
            if word.startswith(tok) and tok not in ['','<pad>', '</s>']:
                toks.append(model_tokens[a_index])
                word = word[len(tok):] # 更新剩余的单词部分
                token_index.append(a_index)
                word_hidden_states.append(hidden_states[a_index])
            a_index += 1
            if not word: # 如果已经匹配完整个单词
                break
        
        if whole_word != ''.join(toks).strip():
            return word_to_tokens_map, None
  
        start=end+1
        word_to_tokens_map.append([whole_word,start,end,toks,token_index,word_hidden_states])
    return word_to_tokens_map, tgt_text

def get_token_id(word_hidden_states,lm_head,device):

    topk_prob=[]
    tokens_id = []
    topk_prob_softmax=[]
    

    for embeddings in word_hidden_states:
        get_token_id=[]
        for embedding in embeddings:
            
            lm_logits=lm_head(torch.tensor(embedding).to(device)).squeeze()
        
            prob_softmax=torch.nn.functional.softmax(lm_logits, dim=-1)
            values_softmax,indices_softmax = torch.topk(prob_softmax ,10, dim=-1)
            topk_prob_softmax.append(values_softmax.detach().cpu().numpy().tolist())

            values,indices = torch.topk(lm_logits ,10, dim=-1)
            topk_prob.append(values.detach().cpu().numpy().tolist())
            get_token_id.append(indices.detach().cpu().numpy().tolist())
        tokens_id.append(get_token_id)
    return topk_prob,tokens_id,topk_prob_softmax

def id2token(topk_token_id,tokenizer):

    candidate_token1=[]
    for tokid in range(len(topk_token_id)):
        all_tokens = topk_token_id[tokid]
        candidate_token2=[]
        for layer_ind in range(len(all_tokens)):
            layer_tokens_id=all_tokens[layer_ind]
            tokens=tokenizer.batch_decode(layer_tokens_id,skip_special_tokens=True)
            candidate_token2.append(tokens)
        candidate_token1.append(candidate_token2)
    
    return candidate_token1

def merge_tokens2word(candidate_tokens):
    token_num=len(candidate_tokens)#n
    layer_num=len(candidate_tokens[0])#17
    topk=len(candidate_tokens[0][0])#20
    empty_list = [[] for _ in range(layer_num * topk)]
    candidate_word=[empty_list[i * topk:(i + 1) * topk] for i in range(layer_num)]
    token_num111 = token_num
    for i in range(len(candidate_tokens)):
        if candidate_tokens[i][0][0] in {".", ","}:
            token_num=token_num-1
     
    for l in range(layer_num):
        for k in range(topk):
            candidate_word[l][k]=''.join([candidate_tokens[t][l][k] for t in range(token_num)])
    # if token_num111>1:
    #     print(11)
    return candidate_word

def is_not_english(text):
    try:
        lang = detect(text)    # 返回 'en', 'zh-cn', 'fr' 等
        return lang != 'en'
    except:
        return True  # 检测失败就当作不是英文

def main(data,model,tokenizer,lm_head,device):
    data_process=[]
    nn=-1
    
    for article in tqdm(data):
        item = {}
        nn += 1
        # if nn !=6258: #[98,114,134,140,147]
        #     continue
        src_text = article
        item['article'] = src_text
        item['doc_id'] = nn
        if is_not_english(src_text):
            continue
        word_to_tokens_map, new_candidate = get_summary(src_text, tokenizer, model, device)
        if new_candidate == None:
            print(f'****skip the sample***{nn}****')
            continue
        item['candidate'] = new_candidate
        item['nouns'] = []

        for word_to_tokens in word_to_tokens_map:
            
            word = word_to_tokens[0]
            tag = 0
            doc = nlp(word)
            for token in doc:
                if token.pos_ == 'NOUN':
                    tag = 1
                
            if tag == 1:
                
                _,_,_,toks,token_index,word_hidden_states=word_to_tokens
                topk_logit,topk_token_ids,topk_prob=get_token_id(word_hidden_states,lm_head,device)
                candidate_tokens=id2token(topk_token_ids,tokenizer)
                topk_candidate_word=merge_tokens2word(candidate_tokens)
                candidate_word_dict = {'tgt_word':word,
                                        'topk_candidate_words':topk_candidate_word}
                item['nouns'].append(candidate_word_dict)

        data_process.append(item)
        
    return data_process

if __name__=='__main__':
    datasets = ['xsum']#,'cnn_dailymail','ccsum','wikihow','reddit','samsum','pubmed-article-summarization-dataset','govreport-summarization'
    filenames=['test_1k']
    
    model_name = 'bart-large'
    model_path = f"/root/autodl-fs/zyq/models/{model_name}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BartTokenizer.from_pretrained(model_path)
    model = BartForConditionalGeneration.from_pretrained(model_path).to(device)

    lm_head = model.get_output_embeddings()
    
    for dataset in datasets:
        print(f'*********开始{dataset},{model_name}********')
        
        input_path = f'/root/autodl-fs/zyq/datasets/{dataset}/'
        output_path = f'/root/autodl-fs/zyq/datasets/{dataset}/{model_name}'
        if not os.path.exists(output_path):
                os.makedirs(output_path)

        for filename in filenames:
            data=[]

            with open(f'{input_path}/{filename}.source', 'r', encoding='utf-8') as file:
                data = file.readlines()
            data_process=main(data,model,tokenizer,lm_head,device)
            # 打开文件以写入
            with open(f'{output_path}/{filename}_noun.jsonl', 'w', encoding='utf-8') as file:
                for record in data_process:
                    json_str = json.dumps(record)
                    file.write(json_str + '\n')             
    
        print(f'*********结束 {dataset},{model_name}********')

