AI 模型测试框架
概述
本框架是一款专为 AI 模型性能测试而设计的工具，旨在为开发者和研究人员提供全面的性能测试能力。基于分层架构设计，本框架能够高效地测试 AI 模型的多项关键性能指标，包括推理速度、算法表现、系统资源占用情况及接口响应能力等，并生成标准化的性能测试报告，帮助用户深入分析模型性能，优化算法，或进行模型间的对比研究。框架支持灵活的配置管理，用户可以通过 YAML 配置文件快速自定义测试参数，加载不同的模型和数据集，适应多种测试场景需求。此外，框架具有高度的自动化和模块化特性，开发者可以轻松扩展功能，集成新的算法模块，满足不断变化的需求。主要应用场景包括模型推理性能评估（如模型加载时间、推理时间及吞吐量测试）、算法优化验证（对比优化前后模型性能，评估改进效果）、多轮对话模型测试（验证对话模型的精度、逻辑性及一致性）、API 性能测试（分析接口的响应速度及吞吐量）以及资源占用分析（监控模型运行过程中的 CPU、GPU 及内存使用况）。通过本框架，用户能够快速识别性能瓶颈，优化模型设计，提升 AI 模型在实际应用场景中的效率和稳定性，为模型开发与部署提供有力支持。

AI 模型测试框架
├── 报告层：主观测试、客观测试、算法性能、API 性能等测试报告
├── 校验层：Unittest、日志记录、算法性能、API 性能数据等
├── 驱动层：线程池、模型调用、算法分层、API 性能脚本等
├── 参数层：单轮对话、多轮对话、精度、随机值等控制
└── 数据层：专业数据、安全数据、泛化数据、数据自动生成等

├── .vscode/                     # VSCode 工作区配置
├── AiModel/                     # 虚拟环境（建议将虚拟环境文件夹添加到 .gitignore）
├── AiTestModel/                 # 核心测试框架及脚本
│   ├── LoadModel.py             # 模型加载与初始化脚本
│   ├── PerformanceTest.py       # 性能测试主脚本
│   ├── ResourceMonitor.py       # 系统资源监控脚本
│   ├── yaml_reader.py           # YAML 配置文件读取辅助工具
│   ├── Report/                  # 性能测试报告相关模块
│       ├── TestModelReport.py   # 报告生成模块
│   ├── check/                   # 测试数据验证模块
│       ├── TestModel.py         # 测试模型正确性和输入数据有效性
├── data/                        # 数据管理模块
│   ├── config/                  # 数据相关配置文件
│   ├── AfqmcDataItem.py         # Afqmc 数据集处理脚本
│   ├── DataItem.py              # 通用数据处理模块
│   ├── DataSetLoder.py          # 数据加载模块
├── driver/                      # 驱动相关模块
│   ├── model_save/              # 测试或处理后的模型存储位置
├── tests/                       # 测试脚本和配置文件
│   ├── test_zhipu.yaml          # 智谱模型测试配置文件
├── utils/                       # 通用工具模块
│   ├── CudaTest.py              # CUDA 测试工具
│   ├── FileReader.py            # 文件读取和写入工具（如 YAML 和 JSON）
├── config.yaml                  # 测试参数配置文件
├── main.py                      # 项目主入口文件
├── requirements.txt             # 项目依赖文件
├── README.md                    # 文档（本文件）

#用法
pip install -r requirement.txt

python main.py





# AIModelTestFrame 项目分析

## 一、项目定位

AI 模型测试框架：用于对 AI 模型做性能与效果测试，支持推理速度、算法表现、资源占用、接口响应等，并生成测试报告。

技术栈：Python，无前端，偏脚本/命令行使用。

---

## 二、目录与分层结构

| 层级/目录             | 作用                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------- |
| 入口 main.py          | 用 tests/test_zhipu.yaml 跑智谱测试，再按 run_id 生成报告                                   |
| 校验层 check/         | TestModel.py：读 YAML、加载模型与数据集、多线程执行用例、写日志和结果                       |
| 报告层 report/        | TestModelReport.py：读结果、算 TP/FP/TN/FN、准确率/精确率/召回率/F1、生成 Word 报告和饼图   |
| 驱动层 driver/        | 模型/API 封装：ModelLoader（抽象+本地 ChatLM）、ZhipuAILoader（智谱 API）                   |
| 数据层 data/          | DataItem 基类、AfqmcDataItem（AFQMC 语义相似）、DataSetLoder 从 ModelScope 拉 CLUE 等数据集 |
| 核心脚本 AiTestModel/ | 模型加载、性能测试、资源监控、YAML 读取（当前主流程未直接用到）                             |
| 工具 utils/           | 配置解析 config.ini、YAML/JSON 读写、CUDA 检测等                                            |

整体是「配置驱动 + 分层」：YAML 定模型与数据集，驱动层调用模型，数据层提供样本格式，校验层跑用例，报告层统计并出报告。

---

## 三、主流程（从 main.py 出发）

1. TestModel('tests/test_zhipu.yaml')

* 解析 YAML：测试名、模型（如 glm-4-plus）、数据集列表（如 modelscope/clue + afqmc）、run_num 等。

1. TestModel.run()

* 生成 run_uuid，在 tmp/`<uuid>`/ 下写日志、running_config.json、test_results.jsonl。
* parse_test_steps()：根据 YAML 中的 model 从 driver 动态加载对应 Loader（如 ZhipuAILoader），并为每个数据集构造「模型 + 数据加载器 + DataItem 类」的 step。
* 对每个 step 用线程池（run_num 为线程数）跑数据：每条数据转成 messages → 调用 model.chat(...) → data_item.parse_response(res) → 结果放入队列，后台线程写入 test_results.jsonl。
* 当前实现里每个数据集只跑前 100 条（if index < 100）。

1. TestModelReport(run_id).make_report()

* 读 tmp/<run_id>/running_config.json 和 test_results.jsonl。
* 按数据集汇总 TP/FP/TN/FN，算准确率、精确率、召回率、F1；汇总 token（本地/远端）。
* 用智谱生成「数据集介绍」和「结果分析」文案，画饼图，写 Word（tmp/demo.docx），并尝试插入 AiTestModel/Report 下的性能图（若存在）。
