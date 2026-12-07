from abc import ABC, abstractmethod

class DataItem(ABC):
    '''
    测试样本基类，所有的测试数据类都需要继承这个基类
    '''
    target = ''
    
    def __init__(self, data, data_type='dev'):
        self.data = data
        self.data_type = data_type
    
    @abstractmethod
    def to_message(self):
        '''
        将测试样本转化为 Model 测试的 prompt messages
        '''
        pass
    
    @abstractmethod
    def parse_response(self):
        '''
        将模型返回的响应结果解析为测试结论
        '''
        pass
    
    @abstractmethod
    def get_data(self):
        '''
        将当前测试样本的值提取并返回, 作为测试记录
        '''
        pass