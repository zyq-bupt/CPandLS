import json,re
from tqdm import tqdm
from transformers import LlamaForCausalLM, AutoTokenizer#AutoModelForCausalLM, 
import torch
import torch.nn as nn
import os
import spacy
nlp = spacy.load("en_core_web_sm")
import warnings

warnings.filterwarnings(
    "ignore",
    message="From v4.47 onwards, when a model cache is to be returned"
)


def get_summary(src_text,tokenizer,model,device, gen_kwargs):
    messages = [
    {
        "role": "system",
        "content": "You are an AI model specialized in text summarization. I will give you an English text, and you should return only its summary."
    },
    {
        "role": "user",
        "content": src_text
    }
    ]
    # ① 先生成字符串 prompt
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False        # ❗不要 tokenize
    )

    # ② 再用 tokenizer 编码（这一步才有 attention_mask）
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2000
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            **gen_kwargs
        )


#     inputs = tokenizer.apply_chat_template([{"role": "system", "content": "You are an AI model specialized in text summarization. I will give you an English text, and you should return only its summary, without any additional content."}
# , {"role": "user", "content": src_text}],
#                                             add_generation_prompt=True,
#                                             tokenize=True,
#                                             return_tensors="pt",
#                                            max_length=2000,
#                                            truncation=True,
#                                             # return_dict=True
#                                             )
#     inputs = inputs.to(device)
#     with torch.no_grad():
#         outputs = model.generate(inputs, **gen_kwargs,)
    
    generated=outputs['sequences']
    decoder_hidden_states=outputs['hidden_states']#86,33,1,266/1,4096
    
    sumLen=len(decoder_hidden_states)-1
    generated_seq=generated[0,-sumLen:]
    # 分割句子为单词列表
    tgt_text = tokenizer.decode(generated_seq,skip_special_tokens=True).lstrip()
    tgt_text = re.sub(r'[^a-zA-Z0-9\s=+\-*/(),.:;\'"<>]', '', tgt_text)
    spacy_tokens = tgt_text.split(' ')


    model_tokens = tokenizer.batch_decode(generated_seq,skip_special_tokens=True)

    if len(decoder_hidden_states) <= 1:
        print("Warning: decoder_hidden_states is empty or only has one layer, skipping.")
        return None, None

    stacked_other = []
    for i in range(1, len(decoder_hidden_states)):
        subtuple = decoder_hidden_states[i][1:]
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
            return None, None
  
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
            
            # lm_logits=lm_head(torch.tensor(embedding).to(device)).squeeze()
            lm_logits = lm_head(embedding.detach().to(device)).squeeze()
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
    nn_list = []
    for article in tqdm(data):
        item = {}
        nn += 1
        # if nn > 0: #[98,114,134,140,147]
        #     break
        # if nn !=1341: #[98,114,134,140,147]
        #     continue
        src_text = article
        item['article'] = src_text
        item['doc_id'] = nn
        word_to_tokens_map, new_candidate = get_summary(src_text, tokenizer, model, device,gen_kwargs)
        if new_candidate == None:
            print(f'****skip the sample***{nn}****')
            continue
        if word_to_tokens_map==None:
            nn_list.append(nn)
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
    print(nn_list)
    return data_process


if __name__=='__main__':

    datasets = ['ccsum']#'xsum','cnn_dailymail','ccsum','wikihow','reddit','samsum','pubmed-article-summarization-dataset','govreport-summarization'
    filenames=['test_merge_informal_rewrite']#'test_merge_perturbed',

    model_name = 'Llama-3.2-3B-Instruct'
    model_path = f"/root/autodl-fs/zyq/models/LLM-Research/{model_name}"
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path,trust_remote_code=True)
    # 如果没有 pad_token，用 eos 顶上
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = LlamaForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    ).to(device).eval()
    # 同步一下模型配置里的 pad_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    gen_kwargs = {"max_new_tokens":100, "do_sample": True, "top_k": 1, "output_hidden_states":True, 'return_dict_in_generate':True, 'temperature':0.6,'top_p':0.9,"pad_token_id": tokenizer.pad_token_id}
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
            data_process=main(data,model,tokenizer,lm_head,device,gen_kwargs)
            # 打开文件以写入
            with open(f'{output_path}/{filename}_noun.jsonl', 'w', encoding='utf-8') as file:
                for record in data_process:
                    json_str = json.dumps(record)
                    file.write(json_str + '\n')             
    
        print(f'*********结束 {dataset},{model_name}********')

   

   