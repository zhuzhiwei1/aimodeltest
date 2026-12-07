import threading
import torch
print("PyTorch version:", torch.__version__)  # 输出当前 PyTorch 版本
print("CUDA available:", torch.cuda.is_available())  # 检查是否支持 CUDA
print("CUDA version:", torch.version.cuda)  # 查看 CUDA 版本
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from AiTestModel.ResourceMonitor import PerformanceMonitor  
import matplotlib.pyplot as plt
from time import perf_counter
import os
from matplotlib import rcParams
import numpy as np
import time

class ModelPerformanceTester:
    '''
    测试模型每一层性能指标
    '''
    def __init__(self, model_path, device):
        """
        初始化方法，指定模型路径和设备（默认使用CUDA）。
        """
        self.model_path = model_path
        self.device = device
        self.model = None
        self.tokenizer = None
        self.performance_data = {"layers": [], "cpu_usage": [], "memory_usage": [], "execution_time": [],"gpu_usage":[],"gpu_memory_used_percentage": [],"throughput": [], "generation_time": []}

    def load_model(self):
        """
        加载模型和分词器，并将模型移动到指定设备（CPU 或 GPU）。
        """
        print(f"加载模型: {self.model_path} 到设备: {self.device}")
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        
        # 加载模型并移动到指定设备
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path, trust_remote_code=True).to(self.device)

    def test_performance(self, input_text):
        """
        使用分词器对输入文本进行编码后，测试每一层的性能。
        """
        if self.model is None or self.tokenizer is None:
            print("Model or tokenizer is not loaded!")
            return

        # 使用分词器对输入文本进行编码
        inputs = self.tokenizer(input_text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        input_ids = inputs["input_ids"].to(self.device)  # 确保输入是张量

        # 获取嵌入后的张量
        with torch.no_grad():
            encoder_outputs = self.model.encoder(input_ids=input_ids)
            input_data = encoder_outputs.last_hidden_state  # 嵌入后的张量

        # 遍历模型的每一层
        for name, layer in self.model.named_modules():
            print(f"Testing layer: {name}")
            monitor = None
            monitor_thread = None
            try:
                # 跳过非可执行的层（如 ModuleList 等容器层）
                if not hasattr(layer, "forward") or not callable(layer.forward):
                    print(f"Skipping layer: {name} (not callable)")
                    continue

                # 确保输入是张量
                if not isinstance(input_data, torch.Tensor):
                    input_data = torch.tensor(input_data, device=self.device)

                # 启动资源和性能监控线程
                monitor = PerformanceMonitor(layer, input_data)
                monitor_thread = threading.Thread(target=monitor.start_monitoring)
                monitor_thread.start()

                # 同步 GPU 操作，确保计时准确
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                # 开始计时
                start_time = perf_counter()

                # 同步 GPU 操作
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                # 结束计时
                end_time = perf_counter()

                # 停止资源监控
                monitor.stop_monitoring()
                monitor_thread.join()

                # 计算推理时间
                execution_time = end_time - start_time

                # 记录性能数据
                self.performance_data["layers"].append(name)
                self.performance_data["cpu_usage"].append(monitor.cpu_usage)
                self.performance_data["memory_usage"].append(monitor.memory_usage)
                self.performance_data["execution_time"].append(execution_time)
                self.performance_data["gpu_usage"].append(monitor.gpu_usage)
                self.performance_data["gpu_memory_used_percentage"].append(monitor.gpu_memory_used_percentage)

                print(f"Layer {name} inference time: {execution_time:.6f} seconds")
            except Exception as e:
                if monitor is not None:
                    monitor.stop_monitoring()
                if monitor_thread and monitor_thread.is_alive():
                    monitor_thread.join()
            finally:
                if monitor is not None:
                    monitor.stop_monitoring()
                if monitor_thread and monitor_thread.is_alive():
                    monitor_thread.join()

    def test_model_response_time_individual(self, test_data, max_length=512):
        """
        测试每条输入数据的响应时间和吞吐量，并实现流式输出。
        test_data: List[str] 输入文本列表
        max_length: int 生成的最大长度
        """
        if self.model is None or self.tokenizer is None:
            print("Model or tokenizer is not loaded!")
            return

        individual_results = []  # 存储每条数据的结果

        for idx, input_text in enumerate(test_data):
            # 使用分词器对输入文本进行编码
            inputs = self.tokenizer(input_text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            input_ids = inputs["input_ids"].to(self.device)  # 确保输入是张量

            # 初始化解码器输入
            decoder_input_ids = torch.full((input_ids.size(0), 1), self.tokenizer.pad_token_id, device=self.device)

            # 记录生成开始时间
            start_time = time.time()

            # 流式生成的文本
            generated_ids = input_ids
            output_text = ""

            print(f"\nInput {idx + 1}: {input_text}")
            print("Streamed Output:")

            # 流式生成：逐步生成每个 token
            for step in range(max_length):
                with torch.no_grad():
                    outputs = self.model(input_ids=input_ids, decoder_input_ids=decoder_input_ids)

                # 获取当前步骤生成的 token
                next_token_id = outputs.logits[:, -1, :].argmax(dim=-1)  # 最大概率 token

                # 将生成的 token 添加到解码器输入中
                decoder_input_ids = torch.cat((decoder_input_ids, next_token_id.unsqueeze(-1)), dim=-1)

                # 解码当前生成的文本
                token_text = self.tokenizer.decode(next_token_id[0], skip_special_tokens=True)
                output_text += token_text

                # 实时打印流式输出
                print(token_text, end="", flush=True)

                # 如果生成了结束符，提前终止
                if next_token_id.item() == self.tokenizer.eos_token_id:
                    break

            print("\n")  # 换行

            # 记录生成结束时间
            end_time = time.time()

            # 计算响应时间
            response_time = end_time - start_time

            # 统计生成文本的字数
            num_words = len(output_text.split())

            # 计算吞吐量（每秒生成字数）
            throughput = num_words / response_time if response_time > 0 else 0

            # 输出单条结果
            print(f"Final Output {idx + 1}: {output_text}")
            print(f"Response time: {response_time:.2f} seconds")
            print(f"Words generated: {num_words}")
            print(f"Throughput: {throughput:.2f} words/second")

            # 将单条结果存储到列表中
            individual_results.append({
                "input": input_text,
                "output": output_text,
                "response_time": response_time,
                "num_words": num_words,
                "throughput": throughput
            })

            # 将单条数据结果添加到 performance_data 字典中
            self.performance_data["generation_time"].append(response_time)
            self.performance_data["throughput"].append(throughput)

        return individual_results

    def plot_performance(self):
        """
        绘制性能折线图，包括 CPU、内存、执行时间，仅显示去重后的 block 层名字作为 X 轴标签。
        """
        # 设置中文字体
        rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体（SimHei）
        rcParams['axes.unicode_minus'] = False   # 正常显示负号

        layers = self.performance_data["layers"]
        cpu_usage = self.performance_data["cpu_usage"]
        memory_usage = self.performance_data["memory_usage"]
        execution_time = self.performance_data["execution_time"]
        gpu_usage = self.performance_data["gpu_usage"]
        gpu_memory_usage = self.performance_data["gpu_memory_used_percentage"]  # 获取 GPU 显存使用量
        throughput = self.performance_data["throughput"]
        generation_time = self.performance_data["generation_time"]

        # 处理 memory_usage 等数据，将零值或缺失值替换为 NaN
        memory_usage_filtered = [val if val > 0 else np.nan for val in memory_usage]
        gpu_usage_filtered = [val if val > 0 else np.nan for val in gpu_usage]
        gpu_memory_usage_filtered = [val if val > 0 else np.nan for val in gpu_memory_usage]
        throughput_filtered = [val if val > 0 else np.nan for val in throughput]
        generation_time_filtered = [val if val > 0 else np.nan for val in generation_time]

        # 创建第一个图：吞吐量与响应时间
        plt.figure(figsize=(15, 6))
        # 数据数量动态生成，对应的 x 轴标签是 1 到 len(数据)
        data_quantity = [i + 1 for i in range(len(throughput_filtered))]
        # 绘制吞吐量和响应时间
        plt.plot(data_quantity, throughput_filtered, label="吞吐量 (字/秒)", marker="^", linestyle=":", color="red")
        plt.plot(data_quantity, generation_time_filtered, label="响应时间 (秒)", marker="s", linestyle="-", color="blue")

        # 设置图例和标题
        plt.xlabel("数据数量", fontsize=14)
        plt.ylabel("性能指标", fontsize=14)
        plt.title("吞吐量与响应时间", fontsize=16)
        plt.legend(loc="upper left", fontsize=12)
        # 设置 x 轴刻度（以数据数量为标签）
        plt.xticks(ticks=data_quantity, labels=data_quantity)
        plt.tight_layout()

        # 确保 reports 文件夹存在
        output_dir = r"D:\AIModel\AIModelTestFrame\AiTestModel\Report"
        os.makedirs(output_dir, exist_ok=True)

        # 保存图表到 reports 文件夹
        output_path = os.path.join(output_dir, "throughput_and_response_time.png")
        plt.savefig(output_path, format="png")
        print(f"吞吐量与响应时间图保存到 {output_path}")

        # 创建第二个图：其他性能指标（CPU、内存、GPU等）
        plt.figure(figsize=(15, 5))


        # 绘制 CPU 使用率
        plt.plot(range(len(cpu_usage)), cpu_usage, label="CPU 使用率 (%)", marker="o", linestyle="-", color="blue")

        # 绘制内存使用量（过滤后的数据）
        plt.plot(range(len(memory_usage)), memory_usage_filtered, label="内存使用量 (%)", marker="s", linestyle="-", color="orange")

        # 绘制 GPU 使用率（过滤后的数据）
        plt.plot(range(len(gpu_usage)), gpu_usage_filtered, label="GPU 使用率 (%)", marker="d", linestyle="-.", color="purple")

        # 绘制 GPU 显存使用量（以百分比表示）
        plt.plot(range(len(gpu_memory_usage)), gpu_memory_usage_filtered, label="GPU 显存使用量 (%)", marker="x", linestyle="-", color="green")

        # 绘制推理时间
        plt.plot(range(len(execution_time)), execution_time, label="推理时间 (秒)", marker="v", linestyle=":", color="brown")

        # 设置图例和标签
        plt.xlabel("层名称", fontsize=14)
        plt.ylabel("性能指标", fontsize=14)
        plt.title("模型性能分析报告", fontsize=16)
        plt.legend(fontsize=12)

        # 提取 block 层的名字，例如 "encoder.block.1"、"decoder.block.2"
        display_layers = []
        display_indices = []  # 对应的索引，用于 X 轴刻度
        for i, layer_name in enumerate(layers):
            if "block" in layer_name:
                block_name = ".".join(layer_name.split(".")[:3])  # 只取到 "block.X"
                if block_name not in display_layers:  # 去重
                    display_layers.append(block_name)
                    display_indices.append(i)

        # 设置 X 轴的显示标签，仅显示去重后的 block 名称
        plt.xticks(ticks=display_indices, labels=display_layers, rotation=60, ha="right")

        # 调整布局，增加底部边距
        plt.subplots_adjust(bottom=0.25)

        # 自动调整布局
        plt.tight_layout()

        # 保存图表到 reports 文件夹
        output_path = os.path.join(output_dir, "performance_metrics.png")
        plt.savefig(output_path, format="png")
        print(f"性能指标图保存到 {output_path}")

        # 显示图表
        plt.show()





