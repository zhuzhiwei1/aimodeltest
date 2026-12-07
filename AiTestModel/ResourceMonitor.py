import time
import psutil
import GPUtil
import threading
import torch
import psutil
import GPUtil
import time
import threading
class PerformanceMonitor(threading.Thread):
    '''
    提供线程给模型进行监测各类性能
    '''
    def __init__(self, layer, input_data):
        super().__init__()
        self.layer = layer
        self.input_data = input_data
        self.layer_times = {}
        self.execution_time = 0  # 用于记录每一层的执行时间（单独保存）
        self.cpu_usage = 0
        self.memory_usage = 0
        self.gpu_usage = 0
        self.gpu_memory_used_percentage = 0
        self.running = True

    def start_monitoring(self):
        """启动资源监控"""
        process = psutil.Process()  # 获取当前进程
        while self.running:
            self.cpu_usage = psutil.cpu_percent(interval=1)
            memory_info = process.memory_info()  # 获取当前进程内存信息
            total_memory = psutil.virtual_memory().total  # 获取系统总内存
            self.memory_usage = (memory_info.rss / total_memory) * 100  # 转为百分比
            gpu_info = self.get_gpu_usage()
            self.gpu_usage = gpu_info["load"]
            #监控 GPU 使用情况
            self.gpu_memory_used_percentage = (gpu_info['memory_used'] / gpu_info['memory_total']) * 100
            print(f"CPU Usage: {self.cpu_usage}% | Memory Usage: {self.memory_usage:.2f}% "
                f"| GPU Usage: {self.gpu_usage}% | GPU Memory Used: {self.gpu_memory_used_percentage:.2f}% | GPU Total Memory: {gpu_info['memory_total']}MB")
            time.sleep(0.1)  # 每 0.1 秒采样一次

    def stop_monitoring(self):
        """停止资源监控"""
        self.running = False

    def get_gpu_usage(self):
        """获取当前 GPU 使用情况"""
        try:
            if torch.cuda.is_available():
                gpus = GPUtil.getGPUs()
                gpu = gpus[0]  # 假设使用第一个 GPU
                return {
                    "load": gpu.load * 100,  # GPU 使用率
                    "memory_used": gpu.memoryUsed,  # 已用显存（MB）
                    "memory_total": gpu.memoryTotal,  # 总显存（MB）
                }
            return {"load": 0, "memory_used": 0, "memory_total": 0}
        except Exception as e:
            print(f"Error getting GPU usage: {e}")
            return {"load": 0, "memory_used": 0, "memory_total": 0}

