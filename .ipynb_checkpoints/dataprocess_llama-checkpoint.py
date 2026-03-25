import json
from tqdm import tqdm
from transformers import LlamaForCausalLM, AutoTokenizer#AutoModelForCausalLM, 
import torch
import torch.nn as nn
import spacy
nlp = spacy.load("en_core_web_sm")



def get_summary(src_text,tokenizer,model,device, gen_kwargs):
    
    inputs = tokenizer.apply_chat_template([{"role": "system", "content": '你是一个专门生成文本摘要的人工智能, 我将为你输入一段英文文本, 你只需要返回给我它的摘要, 不需要返回其他任何内容'}, {"role": "user", "content": src_text}],
                                            add_generation_prompt=True,
                                            tokenize=True,
                                            return_tensors="pt",
                                           max_length=2000,
                                           truncation=True,
                                            # return_dict=True
                                            )

    inputs = inputs.to(device)
    
    with torch.no_grad():
        outputs = model.generate(inputs, **gen_kwargs,)
    
    generated=outputs['sequences']
    decoder_hidden_states=outputs['hidden_states']#86,33,1,266/1,4096
    
    sumLen=len(decoder_hidden_states)
    generated_seq=generated[0,-sumLen:]
    # 分割句子为单词列表
    tgt_text = tokenizer.decode(generated_seq,skip_special_tokens=True).lstrip()
    spacy_tokens = tgt_text.split(' ')
    model_tokens = tokenizer.batch_decode(generated_seq,skip_special_tokens=True)

    # 处理剩下的85个子元组
    stacked_other = []
    for i in range(1, len(decoder_hidden_states)):
        subtuple = decoder_hidden_states[i]
        stacked_subtuple = torch.stack(subtuple, dim=0)  # (33, 1, 1, 4096)
        stacked_other.append(stacked_subtuple)

    hidden_states = torch.stack(stacked_other, dim=0)  # (85, 33, 1, 1, 4096)
       
    '''测试代码'''
    # lm_head = model.get_output_embeddings()
    # logits=lm_head(hidden_states.to(device))
    # logits = logits.float()
    # probs = nn.functional.softmax(logits, dim=-1)
    # print(probs.size())
    # values,indices = torch.topk(probs ,20, dim=-1)
    # print(values.size(),indices.size())

    # print(len())
    # 检查每个单词
    a_index = 0
    word_to_tokens_map = []
    
    start=0
    end=0
    for whole_word in spacy_tokens:
        word = whole_word
        toks = []
        token_index = []
        word_hidden_states = []
        end+=len(word)
        while a_index < len(model_tokens):
            tok = model_tokens[a_index].lstrip(' ') # 获取并转换为小写
            # if word != tok:
            #     print(word,'******',tok)
            if word.startswith(tok) and tok not in ['<pad>', '</s>']:
                toks.append(model_tokens[a_index].lstrip(' '))
                word = word[len(tok):] # 更新剩余的单词部分
                token_index.append(a_index)
                word_hidden_states.append(hidden_states[a_index])
            a_index += 1
            if not word: # 如果已经匹配完整个单词
                break
        
        if whole_word != ''.join(toks):
            print(word,'=====',toks)
  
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

def main(data,model,tokenizer,lm_head,device,gen_kwargs):
    data_process=[]
    nn=-1
    
    for article in tqdm(data):
        item = {}
        nn += 1
        # if nn != 2: #[98,114,134,140,147]
        #     continue
        src_text = article
        item['article'] = src_text
        item['doc_id'] = nn
        word_to_tokens_map, new_candidate = get_summary(src_text, tokenizer, model, device,gen_kwargs)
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

    device = "cuda"
    model_path = "/root/autodl-fs/zyq/models/LLM-Research/Llama-3.2-1B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path,trust_remote_code=True)
    model = LlamaForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    ).to(device).eval()
    gen_kwargs = {"max_length": 2000,"max_new_tokens":100, "do_sample": True, "top_k": 1, "output_hidden_states":True, 'return_dict_in_generate':True, 'temperature':0.6,'top_p':0.9}

    lm_head = model.get_output_embeddings()
    filenames=['test']#[1727, 2762, 2285, 1405, 1626, 2194]，[144, 205, 275, 296, 446, 617, 1028, 1083, 1143, 1169, 1254, 1510, 1603, 1978, 2092, 2242, 2274, 2380, 2467, 2544, 2633, 2654]，[2908, 3742, 992, 3696, 1900, 3663, 544, 556, 3015, 2828, 2798]
    # xsum_datasets = load_dataset("EdinburghNLP/xsum")#'validation',,'train''test'

    for filename in filenames:
        data=[]
        with open(f'/root/autodl-fs/zyq/xsum/diverse/{filename}.source', 'r', encoding='utf-8') as file:
            data = file.readlines()
        
        data_process=main(data,model,tokenizer,lm_head,device,gen_kwargs)
        
        with open(f'/root/autodl-tmp/CPandLS/xsum/{filename}_noun_llama.jsonl', 'w', encoding='utf-8') as file:
            for record in data_process:
                json_str = json.dumps(record)
                file.write(json_str + '\n')   
        
        # print(not_eque)

   