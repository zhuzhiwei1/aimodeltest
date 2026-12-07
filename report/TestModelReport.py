from loguru import logger
from utils.FileReader import read_jsonl, read_json
import matplotlib.pyplot as plt
from driver.ZhipuAILoader import ZhipuAILoader
from docx import Document
from docx.oxml.ns import qn
from uuid import uuid4
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path
import os

class TestModelReport:
    '''
    根据测试结果生成测试报告
    '''
    def __init__(self, uuid):
        self.model = ZhipuAILoader()    # 使用 zhipu AI对数据集测试结果进行分析。
        self.report_uuid = uuid
        self.data_path = Path(f'tmp/{uuid}/')   # 测试数据所在路径
        self.running_config = read_json(self.data_path.joinpath('running_config.json'))
        self.test_results = read_jsonl(self.data_path.joinpath('test_results.jsonl'))
        self.all_statistic = {}
        
    def read_results(self):
        '''
        从测试结果中按照数据集进行测试结果统计
        '''
        for data in self.test_results:
            data_set = data['data_set']              
            if data_set not in self.all_statistic:
                self.all_statistic[data_set] = {'statistics':{'TP':0, 'FP':0, 'TN':0, 'FN':0, 'Empty':0}, 'total_local_tokens':0, 'total_remote_tokens':0}
            if data['label']==1 and data['predict'] == 1:
                self.all_statistic[data_set]['statistics']['TP'] += 1
            elif data['label']==0 and data['predict'] == 0:
                self.all_statistic[data_set]['statistics']['TN'] += 1
            elif data['label']==0 and data['predict'] == 1:
                self.all_statistic[data_set]['statistics']['FP'] += 1
            elif data['label']==1 and data['predict'] == 0:
                self.all_statistic[data_set]['statistics']['FN'] += 1
            else:
                self.all_statistic[data_set]['statistics']['FN'] += 1
            
            logger.info(f'the data is {data}')
            
            self.all_statistic[data_set]['total_local_tokens'] += data['local_prompt_tokens']
            self.all_statistic[data_set]['total_local_tokens'] += data['local_completion_tokens']
            self.all_statistic[data_set]['total_remote_tokens'] += data['res_prompt_tokens']
            self.all_statistic[data_set]['total_remote_tokens'] += data['res_completion_tokens']
    
    def eval_result(self):
        '''
        对测试结果统计进行计算和分析
        '''
        self.read_results()
        total_local_tokens = 0
        total_remote_tokens = 0
        # 如果是分类任务: 计算以下指标
        for data_set, results in self.all_statistic.items():
            # 计算准确率
            Accuracy = (results['statistics']['TP']+results['statistics']['TN']) / (results['statistics']['TP']+results['statistics']['FP']+results['statistics']['TN']+results['statistics']['FN'])
            # 计算精确率
            Precision = results['statistics']['TP'] / (results['statistics']['TP']+results['statistics']['FP'])
            # 计算召回率
            Recall = results['statistics']['TP'] / (results['statistics']['TP']+results['statistics']['FN'])
            # 计算F1分数
            F1_score = 2*((Precision*Recall)/(Precision+Recall))
            
            self.all_statistic[data_set]['eval'] = {'accuracy':Accuracy, 'precision':Precision, 'recall':Recall, 'f1_score':F1_score}
            
            total_local_tokens += self.all_statistic[data_set]['total_local_tokens']
            total_remote_tokens += self.all_statistic[data_set]['total_remote_tokens']
        self.all_statistic["total_local_tokens"] = total_local_tokens
        self.all_statistic["total_remote_tokens"] = total_remote_tokens
    
    def add_docx_for_single_set(self, doc: Document, data_set, data_set_info):
        '''
        为一个数据集新增一个文档段落
        '''
        doc.add_heading(f'{data_set.upper()}测试集', level=1)
        doc.add_paragraph(self.get_ai_intro_for_dataset(data_set))
        doc.add_paragraph('测试结果为:')
        
        # 向文档中添加图片
        para = doc.add_paragraph()
        run = para.add_run()
        run.add_picture(data_set_info['image_path'],width=Inches(5))
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER        
    
    def make_report(self):
        '''
        读取并分析所有的测试结果，生成最终的测试报告
        '''
        self.eval_result()
        report_doc = Document()
        report_doc.add_heading(f"{self.running_config['model']}模型测试报告", level=0)
        report_doc.add_heading("测试结果概览:", level=1)
        p = report_doc.add_paragraph('\n'.join([
            f'测试模型：{self.running_config["model"]}',
            '测试耗时：{:.2f}s'.format(self.running_config["end_time"]-self.running_config["start_time"]),
            f'本地计算总 token 消耗：{self.all_statistic["total_local_tokens"]}',
            f'云端统计总 token 消耗：{self.all_statistic["total_remote_tokens"]}'
        ]))

        # 给所有的数据集绘图, 添加描述
        for data_set, result in self.all_statistic.items():
            if type(result) == dict:
                image_path = self.plot_statistics(data_set)
                self.all_statistic[data_set]['image_path'] = image_path
                self.add_docx_for_single_set(report_doc, data_set, result)
                os.remove(image_path)

        # 添加性能测试部分的图片
        report_doc.add_heading("模型性能测试结果图表:", level=1)
        # 图片目录
        output_dir = "./AiTestModel/Report"
        throughput_image_path = os.path.join(output_dir, "throughput_and_response_time.png")
        metrics_image_path = os.path.join(output_dir, "performance_metrics.png")

        # 插入吞吐量与响应时间图
        if os.path.exists(throughput_image_path):
            report_doc.add_paragraph("模型吞吐量与响应时间图：")
            report_doc.add_picture(throughput_image_path, width=Inches(5))
        else:
            report_doc.add_paragraph("吞吐量与响应时间图未找到！")
        
        # 插入性能指标图
        if os.path.exists(metrics_image_path):
            report_doc.add_paragraph("模型性能占用指标图：")
            report_doc.add_picture(metrics_image_path, width=Inches(5))
        else:
            report_doc.add_paragraph("性能指标图未找到！")   
            
        report_doc.add_heading("模型测试结果分析:", level=1)
        report_doc.add_paragraph(self.get_ai_analysis_for_results())
        
        for para in report_doc.paragraphs:
            for run in para.runs:
                run.font.name='宋体'
                run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        
        report_doc.save('tmp/demo.docx')
    
    def get_ai_intro_for_dataset(self, data_set):
        '''
        调用AI结果获取测试集的介绍信息
        '''
        messages = [
            {"role": "user", "content": f"请使用一段文字简单介绍下中文模型语言能力测试数据集 {data_set}"},
        ]
        res = self.model.chat(messages)
        return res['res_content']

    def get_ai_analysis_for_results(self):
        '''
        调用AI接口对测试结果进行分析
        '''
        prompt = ''
        for data_set, result in self.all_statistic.items():
            if type(result) == dict:
                # 将模型的评估结果给AI进行分析
                prompt += '对于中文模型测试数据集 {} , 其文本分类评估结果为: 准确率:{:.2}, 精确率:{:.2}, 召回率: {:.2}, f1分数: {:.2} \n'.format(
                    data_set, 
                    result["eval"]["accuracy"],
                    result["eval"]["precision"],
                    result["eval"]["recall"],
                    result["eval"]["f1_score"]
                )
        messages = [
            {"role": "user", "content": "你是一个专业的大语言模型评测工程师, 请分析以下中文模型文本分类结果并进行简单的总结和评价, 使用 500 字以内的几段话进行表述"},
            {"role": "assistant", "content": "当然，我会仔细分析您提供的所有数据,准确的判断并严格按照您的要求输出判断结果"},
            {"role": "user", "content": f"{prompt}"},
        ]
        res = self.model.chat(messages)
        return res['res_content']
        
    def plot_statistics(self, data_set):
        '''
        根据测试结论绘制测试数据展示图
        '''
        uuid = str(uuid4())
        # 绘制数据图
        item_labels = ['Positive', 'Negative', 'Empty']
        items_sizes = [
            # 原始样本中正类的数量
            self.all_statistic[data_set]['statistics']['TP']+self.all_statistic[data_set]['statistics']['FN'],
            # 原始样本中负类的数量
            self.all_statistic[data_set]['statistics']['TN']+self.all_statistic[data_set]['statistics']['FP'],
            # 原始样本中返回出错的样本数量
            self.all_statistic[data_set]['statistics']['Empty']
        ]
        
        labels = ['TP', 'TN', 'FP', 'FN']
        sizes = [self.all_statistic[data_set]['statistics']['TP'], self.all_statistic[data_set]['statistics']['TN'], 
                 self.all_statistic[data_set]['statistics']['FP'], self.all_statistic[data_set]['statistics']['FN']]
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        axs[0].pie(items_sizes, labels = item_labels)
        axs[1].pie(sizes, labels=labels)
        fig.subplots_adjust(top=0.9, bottom=0.1)
        fig.savefig(f'tmp/{uuid}.png', )
        # 绘制精确率饼图

        # 绘制召回率饼图
        
        # 绘制F1分数图
        return f'tmp/{uuid}.png'    
        

if __name__ == "__main__":
    report = TestModelReport('68a76f54-d2d3-4b3b-a479-e032788d30a3')
    # report.read_results()
    report.make_report()
    # report.plot_statistics('afqmc')