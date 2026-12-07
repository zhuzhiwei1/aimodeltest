from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from loguru import logger
from abc import ABC, abstractmethod


class ModelLoader:
    def __init__(self, model_path='./models', device='cpu'):
        self.model_path = model_path
        self.device = device
        self.load_model()
    
    def check_device_avalible(self):
        all_devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if self.device != 'cpu':
            # 需要使用GPU训练
            if not torch.cuda.is_available():
                logger.error(f"GPU资源不可用，请使用CPU")
                raise ValueError('GPU资源不可用')
            if self.device not in all_devices:
                logger.error(f'所选GPU资源不可用, 可用GPU资源列表为 {all_devices}')
                raise ValueError('所选设备不可用, 请检查')
        return True
    
    @abstractmethod
    def load_model(self):
        pass
    
class ChatLMMiniChineseLoader(ModelLoader):

    def load_model(self, model_id='charent/ChatLM-mini-Chinese'):
        self.check_device_avalible()
        # 尝试从魔搭社区 modelscope 下载模型文件
        from modelscope import snapshot_download
        model_id = snapshot_download(model_id, cache_dir=self.model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, trust_remote_code=True).to(self.device)
        self.model = model
        return model
    
    def check_model(self):
        
        txt = '你好'
        logger.info(f'输入为: {txt}')
        encode_ids = self.tokenizer([txt])
        input_ids, attention_mask = torch.LongTensor(encode_ids['input_ids']), torch.LongTensor(encode_ids['attention_mask'])

        outs = self.model.my_generate(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device),
            max_seq_len=256,
            search_type='beam',
        )

        outs_txt = self.tokenizer.batch_decode(outs.cpu().numpy(), skip_special_tokens=True, clean_up_tokenization_spaces=True)
        logger.info(f'输出为: {outs_txt[0]}')
        assert len(outs_txt[0]) > 0
        return True
    
    def chat(self, message: str):
        encode_ids = self.tokenizer([message])
        input_ids, attention_mask = torch.LongTensor(encode_ids['input_ids']), torch.LongTensor(encode_ids['attention_mask'])
        outs = self.model.my_generate(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device),
            max_seq_len=256,
            search_type='beam',
        )
        outs_txt = self.tokenizer.batch_decode(outs.cpu().numpy(), skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return outs_txt[0]

    def chatMulti(self, messages: list):
        inputs = ''
        for message in messages:
            inputs += message + '\n'*2
            res = self.chat(inputs)
            inputs += res + '\n'*2
        return inputs
    
if __name__=="__main__":
    model = ChatLMMiniChineseLoader()
    messages = ['现在开始你是小白', '你是谁']
    print(model.chatMulti(messages))