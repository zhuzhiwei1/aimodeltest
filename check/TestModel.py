from utils.FileReader import read_yaml, write_to_json
import importlib, json, os, time
from pathlib import Path
from loguru import logger
from data.DataSetLoder import DatasetLoader
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Thread
from queue import Queue, Empty
from uuid import uuid4

# 读取yaml信息,根据yaml中的定义内容执行测试
class TestModel:
    def __init__(self, file_path):
        self.test_result_collector = Queue() # 用于多线程运行的时候收集测试结果
        self.test = read_yaml(file_path)
        self.test_name = list(self.test.keys())[0] # 从yaml中获取测试名
        self.test_content = self.test[self.test_name] # 从yaml中获取测试内容
        self.model_name = self.test_content.get('model') # 模型名字（modelscope）
        self.data_sets = self.test_content['data_set']  # 测试集列表
    
    # 根据yaml中定义的模型名称动态加载对应的模型
    def get_model(self):
        '''
        实例化 YAML 中要进行测试的模型
        模型实例化使用动态导入的方法实现，模型类文件需要放在driver路径下，且文件名和类名一致
        '''
        model_dict = {
            'ZhipuAILoader':['glm-4-plus', 'glm-4']
        }
        for key, value in model_dict.items():
            if self.model_name in value:
                module = importlib.import_module('driver.'+key)
                cls_model = getattr(module, key) # 拿到模块中的key类（ZhipuAILoader类）
                if not cls_model:
                    raise ValueError(f'模块{key}中无法找到类{key}的相关信息, 请检查')
                return cls_model(self.model_name) # 返回key类的实例化、也就是model模型加载器实例， model_type = self.model_name
        raise ValueError(f'无法找到模型{self.model_name} 对应的loader信息')

    # 解析测试步骤
    def parse_test_steps(self):
        '''
        解析 YAML 中定义的测试步骤， 加载需要的对应数据集
        '''
        test_steps = []
        # 加载模型
        model = self.get_model()
        logger.info('模型加载成功 ...')
        logger.info(f'解析前的测试步骤为：{self.data_sets}')
        # 解析并加载测试YAML中的数据集配置
        for data_set in self.data_sets:
            current_step = {}
            try:
                testset_loader = DatasetLoader(data_set['dataset_name'], data_set['subset_name']) #实例化testset_loader获取测试数据
            except Exception as e:
                logger.error(f"加载数据集 {data_set['subset_name']} 出错, 跳过测试, 请检查")
                continue

            current_step['model'] = model
            current_step['threads'] = data_set['run_num']
            current_step['data_loader'] = testset_loader.data_loader    #获取testset的数据集
            current_step['data_set'] = data_set['subset_name']
            current_step['data_item_cls'] = testset_loader.data_item_cls    #获取testset的实例化class
            test_steps.append(current_step)
        logger.info(f'解析后的测试步骤为：{test_steps}')
        return test_steps

    def _run_step(self, **kwargs):
        '''
        执行单个测试数据集的测试
        '''
        def run_single_case(data_item):
            '''
            执行单条数据的测试
            '''
            logger.info(f"输入信息为: {data_item.to_message()}")
            res = kwargs.get("model").chat(messages = data_item.to_message(), 
                                           temperature=kwargs.get('temperature'),
                                           do_sample=kwargs.get('do_sample'),
                                           top_p=kwargs.get('top_p'),
                                           max_tokens=kwargs.get('max_tokens'),
                                           sensitive_word_check=kwargs.get('sensitive_word_check'),
                                           )
            data_item.parse_response(res)
            logger.info(f'判断结果为: {res}')     
            self.test_result_collector.put(data_item.get_data())
            return data_item
        
        # 调用线程池进行测试，只使用前100个用例用于测试
        with ThreadPoolExecutor(max_workers=kwargs.get('thread')) as executor:
            for index, data in enumerate(kwargs.get('data_loader')):
                if index < 100:
                    futures = [executor.submit(run_single_case, kwargs.get('data_item_cls')(data))]
                    try:
                        # 问题只有当所有的数据都执行结束后才能捕捉到这个异常
                        wait(futures)
                    except KeyboardInterrupt as e:  # 增加exception处理，方便 CTRL+C 随时停止
                        for future in futures:
                            future.cancel()
                        executor.shutdown()
                        raise e
    # 执行测试，并支持CTRL+C随时停止
    def _run_step_with_interrupt(self, **kwargs):
        '''
        执行测试，并支持CTRL+C随时停止
        '''
        def run_single_case(data_item):
            '''
            执行单条数据的测试
            '''
            logger.info(f"输入信息为: {data_item.to_message()}")
            res = kwargs.get("model").chat(messages = data_item.to_message(), 
                                           temperature=kwargs.get('temperature'),
                                           do_sample=kwargs.get('do_sample'),
                                           top_p=kwargs.get('top_p'),
                                           max_tokens=kwargs.get('max_tokens'),
                                           sensitive_word_check=kwargs.get('sensitive_word_check'),
                                           )
            data_item.parse_response(res)
            logger.info(f'判断结果为: {res}')     
            self.test_result_collector.put(data_item.get_data())
            return data_item

        with ThreadPoolExecutor(max_workers=kwargs.get('thread')) as executor:
            futures = []
            try:
                for index, data in enumerate(kwargs.get('data_loader')):
                    if index >= 100:
                        break
                    fut = executor.submit(run_single_case, kwargs.get('data_item_cls')(data))
                    futures.append(fut)
                wait(futures)
            except KeyboardInterrupt as e:  # 增加exception处理，方便 CTRL+C 随时停止
                for future in futures:
                    future.cancel()
                executor.shutdown(wait=False)
                raise e

    def run(self):
        '''
        根据 YAML 文件配置执行测试， 测试执行的入口
        '''
        run_uuid = str(uuid4())
        logger.info(f'本次测试的 uuid 为 {run_uuid}')
        RECORD_FLAG = True     # 线程同步信号，置为True的时候，测试结果收集线程会一直运行，置为False以后停止收集测试结果
           
        # 创建文件夹存放测试日志信息, 测试结果记录，测试配置
        model_dir = Path(os.path.join('tmp/', run_uuid))
        model_dir.mkdir(parents=True, exist_ok=True)
        log_file = Path.joinpath(model_dir, 'modelTest.log')
        running_config_file = Path.joinpath(model_dir, 'running_config.json')
        test_result_file = Path.joinpath(model_dir, 'test_results.jsonl')
        
        logger.add(log_file)
        
        # 单独开启一个线程用于收集测试结果并实时解析写文件, 这里不使用队列的阻塞方法取数据，方便随时停止
        def write_results_to_file(file_path):
            with open(file_path, 'a', encoding='utf-8') as f:
                while RECORD_FLAG:
                    try:
                        dataset_item = self.test_result_collector.get(timeout=5)
                    except Empty as e:
                        if RECORD_FLAG:
                            continue
                        else:
                            f.close()
                            break
                    f.write(json.dumps(dataset_item, ensure_ascii=False)+'\n')
        record_thread = Thread(target=write_results_to_file, args=(test_result_file,))
        record_thread.start()
        logger.info('日志收集线程启动成功， 开始收集测试日志信息 ...')
        
        # 解析测试步骤
        test_steps = self.parse_test_steps()
        running_config = {}
        running_config['uuid'] = run_uuid
        running_config['model'] = self.model_name
        running_config['start_time'] = time.time()
        # 执行解析后的测试步骤
        for step in test_steps:
            logger.info(f'当前测试步骤为：{step}')
            try:
                self._run_step(**step)
            except Exception as e:
                RECORD_FLAG = False
                logger.error(e)
                
        RECORD_FLAG = False
        running_config['end_time'] = time.time()
        # 将测试信息收集并记录
        write_to_json(running_config, running_config_file)
        record_thread.join()
        
        return run_uuid

if __name__ == "__main__":
    test = TestModel('tests/test_zhipu.yaml')
    test.run()