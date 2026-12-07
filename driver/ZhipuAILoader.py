from zhipuai import ZhipuAI
from uuid import uuid4
import jieba
from loguru import logger
from utils.ConfigParse import configs

class ZhipuAILoader:
    '''
    用于实现智谱AI模型接口的调用
    '''
    def __init__(self, model_type='glm-4-plus', api_key=configs.get('Settings', 'zhipuai_api_key')):
        self.client = ZhipuAI(api_key=api_key)
        self.model_type = model_type
        self.history = {}
    
    
    def get_message_jieba_tokens(self, messages):
        '''
        计算message中token数量
        ''' 
        token_count = 0   
        for message in messages:
            token_count += len(list(jieba.cut(message['content'])))
        return token_count
    
    def chat(self, messages, *args, **kwargs):
        '''
        需要模型发送的消息及相关配置参数
        '''
        logger.info(f'当前的消息为：{messages}')
        try:
            res = self.client.chat.completions.create(
                model=self.model_type,
                messages=messages,
                *args,
                **kwargs,
                timeout=120
            )
        except Exception as e:
            print(e)
            return None
        tmp = {}
        tmp['local_prompt_tokens'] = self.get_message_jieba_tokens(messages)         
        tmp['res_content'] = res.choices[0].message.content
        tmp['res_prompt_tokens'] = res.usage.prompt_tokens
        tmp['res_completion_tokens'] = res.usage.completion_tokens
        tmp['local_completion_tokens'] = len(list(jieba.cut(res.choices[0].message.content)))
        return tmp

    def chat_multi(self, uuid: str, messages: list, *args, **kwargs):
        '''
        需要向模型发送的消息，需要使用uuid作为对话标识
        '''
        if uuid not in self.history:
            self.history[uuid] = messages
        else:
            self.history[uuid].extend(messages)
        print(f'输入内容为: {self.history[uuid]}')
        try:
            res = self.client.chat.completions.create(
                request_id=uuid,
                model=self.model_type,
                messages=self.history[uuid],
                *args,
                **kwargs
            )
        except Exception as e:
            print(e)
            return None
        res_content = res.choices[0].message.content
        tmp = {}
        tmp['local_prompt_tokens'] = self.get_message_jieba_tokens(self.history[uuid])         
        tmp['res_content'] = res.choices[0].message.content
        tmp['res_prompt_tokens'] = res.usage.prompt_tokens
        tmp['res_completion_tokens'] = res.usage.completion_tokens
        self.history[uuid].append({"role": "assistant", "content": f"{res_content}"})

        return tmp


if __name__ == "__main__":
    zhipu = ZhipuAILoader()
    uuid1 = str(uuid4())
    message=[{"role": "user", "content": "从现在开始你的名字是小黑, 今天天气怎么样"}]
    res = zhipu.chat_multi(uuid1, message)
    print(res)
    message=[{"role": "user", "content": "你叫什么名字"}]
    res = zhipu.chat_multi(uuid1, message)
    print(res)
    # messages = [{'role': 'user', 'content': '作为一名数字金融专家，请判断以下两个句子是否有相同的语义, 并按照 a-b-c的形式输出, 其中a和b都是0-100之间的数字, a表示两个句子之间的语义相似度, 如果完全相似为100, b表示你做出相似度判断的门槛值, c表示判断结果只有1相似, 0不相似两个取值. 只需要输出打分结果, 不要输出任何其他内容'}, {'role': 'assistant', 'content': '当然，我会仔细分析您提供的两个句子并给出专业,准确的判断并严格按照您的要求输出判断结果'}, {'role': 'user', 'content': "句子1: 我的蚂蚁花呗支付金额怎么会有限制 句子2: 我到支付宝实体店消费用花呗支付受金额限制"}]
    # print(zhipu.chat(messages))