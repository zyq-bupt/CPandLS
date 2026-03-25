from transformers import PegasusForConditionalGeneration, PegasusTokenizer
import torch
import json
from tqdm import tqdm
import spacy
nlp = spacy.load("en_core_web_sm")
def get_beam_hs(outputs, beam_id):
    """
    收集指定 beam 的 hidden states
    Args:
        outputs: generate 的返回值 (return_dict_in_generate=True, output_hidden_states=True)
        beam_id: 想要提取的 beam 序号
    Returns:
        beam_hidden_states: list[step][layer][hidden_size]
    """
    beam_trace = outputs.beam_indices[beam_id]       # [seq_len] 每一步的来源beam索引
    hidden_states_all = outputs.decoder_hidden_states  # [num_steps][num_layers][batch*num_beams, 1, hidden_size]

    beam_hidden_states = []  # 存储该beam的每一步hidden state

    # 遍历每一步生成
    for step in range(len(beam_trace)-1):
        beam_src = beam_trace[step]   # shift 对齐
        step_hs = []  # 每层hidden state
        for layer_hs in hidden_states_all[step]:  # 遍历每一层
            # layer_hs: [batch*num_beams, 1, hidden_size]
            hs = layer_hs[beam_src, 0, :].detach().cpu()
            step_hs.append(hs)
        beam_hidden_states.append(step_hs)

    return beam_hidden_states

def get_summary(src_text,candidate,tokenizer,model,device):
    
    batch = tokenizer(src_text, truncation=True, padding="longest", return_tensors="pt").to(device)
    outputs = model.generate(**batch,num_beams=8,num_return_sequences=8,output_scores=True,return_dict_in_generate=True,output_hidden_states=True)
    generated_seqs = outputs.sequences
    tgt_text = tokenizer.batch_decode(generated_seqs,skip_special_tokens=True)
    
    beam_id=-1
    for i in range(len(tgt_text)):
        if candidate==tgt_text[i]:
            beam_id=i
            new_candidate = candidate
            break

    if beam_id == -1:
        new_candidate = tgt_text[0]
        beam_id = 0

    beam_hidden_states = get_beam_hs(outputs, beam_id)
       
    # 分割句子为单词列表
    generated_right = generated_seqs[beam_id]
    model_tokens = tokenizer.batch_decode(generated_right,skip_special_tokens=True)
    spacy_tokens = new_candidate.split(' ')
    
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
            tok = model_tokens[a_index] # 获取并转换为小写
            # if word != tok:
            #     print(word,'******',tok)
            if word.startswith(tok) and tok not in ['','<pad>', '</s>']:
                toks.append(model_tokens[a_index])
                word = word[len(tok):] # 更新剩余的单词部分
                token_index.append(a_index)
                word_hidden_states.append(beam_hidden_states[a_index])
            a_index += 1
            if not word: # 如果已经匹配完整个单词
                break
        
        if whole_word != ''.join(toks):
            print(word,'=====',toks)
  
        start=end+1
        word_to_tokens_map.append([whole_word,start,end,toks,token_index,word_hidden_states])
    return word_to_tokens_map,new_candidate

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

def main(data,model,tokenizer,lm_head,device):
    '''
    举例：
    模型摘要"A 16-year-old boy was abducted and assaulted in a suspected honour-based attack in Blackburn."
    实体:16-year-old
    
    代码功能：
    1.对candidate分词,获得实体在candidate中的词位置;//1
    2.candidate变成tokens形式，获得实体的tokens位置;//[16,-,year,-,old]  2,3,4,5,6
    3.获得每个实体的embeding;(5,17,1024)
   
    输入 test_1.jsonl
    输出 test_2.jsonl
    '''

    data_process=[]
    nn=-1
    not_eque=[]
    for item in tqdm(data):
        nn += 1
        # if nn not in [11,12]: #[98,114,134,140,147]
        #     continue
        src_text = item['article']
        candidate = item['candidate']
        doc_id = item['doc_id']
        word_to_tokens_map, new_candidate = get_summary(src_text,candidate, tokenizer, model, device)#src_text,candidate,tokenizer,model,device
        
        if candidate == new_candidate:
            item['feedback']['nouns'] = []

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
                    item['feedback']['nouns'].append(candidate_word_dict)

            data_process.append(item)
        else:
            not_eque.append(doc_id)

    return data_process,not_eque

if __name__=='__main__':
    model_name = "/root/autodl-fs/zyq/models/pegasus-xsum"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = PegasusTokenizer.from_pretrained(model_name)
    model = PegasusForConditionalGeneration.from_pretrained(model_name).to(device)

    lm_head = model.get_output_embeddings()
    filenames=['val','test','train']
    for filename in filenames:
        data=[]

        with open(f'/root/autodl-tmp/CPandLS/pegasus_Defacto/{filename}.jsonl', 'r', encoding='utf-8') as file:
            for line in file:
                json_obj = json.loads(line)
                data.append(json_obj)
      
        data_process,not_eque=main(data,model,tokenizer,lm_head,device)
        # 打开文件以写入
        with open(f'/root/autodl-tmp/CPandLS/pegasus_Defacto/{filename}_noun.jsonl', 'w', encoding='utf-8') as file:
            for record in data_process:
                # 将字典转换为JSON字符串
                json_str = json.dumps(record)
                # 写入这个字符串到文件中，后面跟一个换行符
                file.write(json_str + '\n')             
    


