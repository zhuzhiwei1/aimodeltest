from utils.FileReader import read_yaml
from check.TestModel import TestModel
from report.TestModelReport import TestModelReport
from AiTestModel.yaml_reader import YamlReader  # 导入 YamlReader 类
from AiTestModel.PerformanceTest import ModelPerformanceTester  # 导入 ModelPerformanceTester 类
from loguru import logger

def main():
    '''
    使用已有数据集进行模型测试
    模型测试数据集相关信息在 tests 文件下使用 YAML 文件定义
    '''
    # 实例化模型测试实例
    zhipu_test = TestModel('tests/test_zhipu.yaml')
    
    # 调用run方法执行模型测试
    run_id = zhipu_test.run()
    
    # run_id = "3b14b151-97d3-4c50-8dee-73bd7aa5237c"
    logger.info('测试执行完成')

    # 读取配置文件
    yaml_reader = YamlReader()
    yaml_reader.read_yaml()

    # 获取配置内容
    model_path = yaml_reader.get_model_path()  # 获取模型路径
    test_data = yaml_reader.get_test_data()    # 获取测试数据
    device = yaml_reader.get_device()          # 获取设备类型

    # 初始化性能测试类
    profiler = ModelPerformanceTester(model_path=model_path, device=device)

    # 加载模型
    print("加载模型中...")
    profiler.load_model()

    # 测试性能
    print('开始测试性能数据...')
    profiler.test_performance(test_data)
    
    print('开始模型吞吐量测试')
    results=profiler.test_model_response_time_individual(test_data)
    # 打印所有结果
    for res in results:
        print(res)

    # 绘制性能折线图
    print("性能测试完成，正在绘制图表...")
    profiler.plot_performance()

    print("所有任务完成！开始制定报告")

    
    # 实例化测试报告
    TestModelReport(run_id).make_report()
    

if __name__ == "__main__":
    main()