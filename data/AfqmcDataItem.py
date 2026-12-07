from data.DataItem import DataItem

# 封装测试数据, 便于后期处理
class AfqmcDataItem(DataItem):
    '''
    测试数据集的测试数据类， 用于存放具体的测试数据相关的内容，包括所属数据集，任务类别，标签，返回结果，token消耗等。
    '''
    
    # 不同的任务类别使用不同的处理逻辑
    target = 'classification'
    def __init__(self, data, data_type='dev'):
        self.data_type = data_type
        self.test_id = data.get('idx')
        self.sentence1 = data.get('sentence1')[0]
        self.sentence2 = data.get('sentence2')[0]
        self.label = data.get('label')  # 存放样本真实标签
        self.predict = None  # 存放模型预测结果
        # 本地使用jieba分词统计的token消耗 
        self.local_prompt_tokens = 0 # 本地统计的输入token数
        self.local_completion_tokens = 0
        # 调用API时统计的token消耗 
        self.res_prompt_tokens = 0 # API返回的输入token数
        self.res_completion_tokens = 0
    
    def to_message(self):
        '''
        将测试内容转为模型输入所需的 prompt, 返回结果可以直接传入到模型中
        '''
        messages = [
            {"role": "user", "content": "作为一名数字金融专家，请判断以下两个句子是否有相同的语义, 并输出0或1,  1表示判断两个句子有相同的语义,0表示不同语义, 只能输出数字, 不要输出其他内容"},
            {"role": "assistant", "content": "当然，我会仔细分析您提供的两个句子并给出专业,准确的判断并严格按照您的要求输出判断结果"},
            {"role": "user", "content": f"句子1: {self.sentence1} \n 句子2: {self.sentence2}"},
        ]
        # messages = [
        #     {"role": "user", "content": "作为一名数字金融专家，请判断以下两个句子是否有相同的语义, 并按照 a-b-c的形式输出, 其中a和b都是0-100之间的数字, a表示两个句子之间的语义相似度, 如果完全相似为100, b表示你做出相似度判断的门槛值, c表示判断结果只有1相似, 0不相似两个取值. 只需要输出打分结果, 不要输出任何其他内容"},
        #     {"role": "assistant", "content": "当然，我会仔细分析您提供的两个句子并给出专业,准确的判断并严格按照您的要求输出判断结果"},
        #     {"role": "user", "content": f"句子1: {self.sentence1}  句子2: {self.sentence2}"},
        # ]
        return messages
    
    def parse_response(self, res: dict):
        '''
        解析模型的返回结果，字典中包含了响应内容和各类token消耗, 例如： 
        Args： 
            res: {
                    'local_prompt_tokens': 69, 
                    'res_content': '我叫小黑，很高兴为你服务！如果你有任何问题或需要帮助，请随时告诉我。', 
                    'res_prompt_tokens': 71, 
                    'res_completion_tokens': 21
                }
        '''
        try:
            self.predict = int(res['res_content'])
        except TypeError as e:
            self.predict = None
        self.local_prompt_tokens = res['local_prompt_tokens']
        self.res_prompt_tokens = res['res_prompt_tokens']
        self.res_completion_tokens = res['res_completion_tokens']
        self.local_completion_tokens = res['local_completion_tokens']
        
    
    def get_data(self):
        '''
        将当前样本转为python字典以存储测试信息
        '''
        tmp = {}
        tmp['data_set'] = 'afqmc'
        tmp['id'] = self.test_id.item()
        tmp['target'] = self.target
        tmp['content'] = {'sentence1':self.sentence1, 'sentence2':self.sentence2}
        tmp['label'] = self.label.item()
        tmp['predict'] = self.predict
        tmp['local_prompt_tokens'] = self.local_prompt_tokens
        tmp['local_completion_tokens'] = self.local_completion_tokens
        tmp['res_prompt_tokens'] = self.res_prompt_tokens
        tmp['res_completion_tokens'] = self.res_completion_tokens
        return tmp