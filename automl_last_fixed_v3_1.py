# 修复失败使用接口调整
import json
import os
import subprocess
import sys
import traceback
import time
import re
import random
import shutil
from typing import Dict, Any, List, Set, Optional, Tuple
import requests
import pandas as pd
import numpy as np
from collections import deque
import yaml
import logging
from datetime import datetime

import data_splitter


# ========== 日志系统 ==========
class DualLogger:
    """双重日志记录器：同时输出到控制台和文件"""

    def __init__(self):
        # 创建日志目录
        self.log_dir = "automl_logs"
        os.makedirs(self.log_dir, exist_ok=True)

        # 生成带时间戳的日志文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file_path = os.path.join(self.log_dir, f"automl_{timestamp}.log")

        # 保存原始标准输出和错误
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr

        # 打开日志文件
        self.log_file = open(self.log_file_path, 'w', encoding='utf-8', buffering=1)

        print(f"日志系统已初始化，所有输出将同时保存到: {self.log_file_path}")

    def write(self, message):
        """写入消息到控制台和日志文件"""
        self.original_stdout.write(message)
        self.log_file.write(message)

    def flush(self):
        """刷新缓冲区"""
        self.original_stdout.flush()
        self.log_file.flush()

    def close(self):
        """关闭日志系统"""
        if self.log_file:
            self.log_file.flush()
            self.log_file.close()
            print(f"日志已保存到: {self.log_file_path}")

    def __del__(self):
        """析构函数确保文件关闭"""
        self.close()


# ========== 数据配置类 ==========
class DataConfig:
    """数据集配置类"""

    def __init__(self,
                 data_path: str,
                 target_column: str,
                 seq_len: int,
                 pred_len: int,
                 split_time: str,
                 task_description: str,
                 task_type: str = "multivariate_time_series",
                 data_freq: str = "H",
                 data_start_time: Optional[str] = None,
                 train_stride: Optional[int] = None,
                 test_stride: Optional[int] = None,
                 name: Optional[str] = None,
                 description: Optional[str] = None,
                 feature_columns: Optional[List[str]] = None,
                 val_split_ratio: float = 0.1,
                 default_batch_size: int = 32,
                 default_epochs: int = 5,

                 default_learning_rate: float = 0.001,

                 # ========== 新增：特征维度配置 ==========
                 n_features: Optional[int] = None,  # 特征维度（可选，可传入）
                 features_detected: bool = False,  # 特征是否已检测
                 metadata_path: Optional[str] = None,  # 元数据文件路径
                 auto_adjust_hyperparams: bool = True,  # 自动调整超参数

                 # ========== 新增：最优组件组合 ==========
                 best_components: Optional[List[str]] = None):  # 历史最优组件组合

        self.data_path = data_path
        self.target_column = target_column
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.split_time = split_time
        self.task_description = task_description
        self.task_type = task_type
        self.data_freq = data_freq
        self.data_start_time = data_start_time
        self.train_stride = train_stride if train_stride is not None else pred_len
        self.test_stride = test_stride if test_stride is not None else pred_len
        self.name = name if name else os.path.splitext(os.path.basename(data_path))[0]
        self.description = description if description else f"{self.name}数据集"
        self.feature_columns = feature_columns
        self.val_split_ratio = val_split_ratio
        self.default_batch_size = default_batch_size
        self.default_epochs = default_epochs

        self.default_learning_rate = default_learning_rate

        # ========== 新增属性 ==========
        self.n_features = n_features
        self.features_detected = features_detected
        self.metadata_path = metadata_path
        self.auto_adjust_hyperparams = auto_adjust_hyperparams
        self.best_components = best_components or []  # 新增：最优组件组合

        # 如果传入了特征数，标记为已检测
        if n_features is not None:
            self.features_detected = True


class DataConfigManager:
    """数据配置管理器"""

    def __init__(self, config_path: str = "data_config.yaml"):
        self.config_path = config_path
        self.configs = self._load_configs()

    def _load_configs(self) -> Dict[str, DataConfig]:
        """加载所有数据集配置"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"数据配置文件不存在: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)

        configs = {}
        for dataset_name, config_dict in config_data.items():
            try:
                configs[dataset_name] = DataConfig(**config_dict)
            except TypeError as e:
                print(f"创建数据集配置 '{dataset_name}' 时出错: {e}")
                print(f"配置字典: {config_dict}")
                raise

        return configs

    def get_config(self, dataset_name: str) -> Optional[DataConfig]:
        """获取指定数据集的配置"""
        return self.configs.get(dataset_name)

    def get_available_datasets(self) -> List[str]:
        """获取可用数据集列表"""
        return list(self.configs.keys())


# ========== 主AutoML管道类 ==========

class CompleteAutoMLPipeline:
    def __init__(self,
                 components_path: str,
                 dataset_name: str = "electricity",
                 data_config_path: str = "data_config.yaml"):
        """
        初始化完整的AutoML管道
        """
        # ========== 初始化日志系统 ==========
        self.logger = DualLogger()
        sys.stdout = self.logger
        sys.stderr = self.logger

        print("=" * 70)
        print("AutoML管道初始化开始")
        print("=" * 70)

        self.components_path = components_path
        self.components = self.load_components()
        self.component_dict = self._build_component_dict()
        self.all_component_ids = list(self.component_dict.keys())
        # 加载新增的JSON部分
        self.adapter_library = self.components.get('adapter_library', [])
        self.standard_formats = self.components.get('standard_formats', {})
        self.cross_framework_chains = self.components.get('cross_framework_chains', [])

        # 按框架和类别分组组件
        self.framework_components = self._group_components_by_framework()
        self.used_frameworks = set()
        self.category_components = self._group_components_by_category()

        print(f"组件库中共有 {len(self.all_component_ids)} 个组件")
        print(f"可用框架: {list(self.framework_components.keys())}")

        # 加载数据配置
        self.data_config_manager = DataConfigManager(data_config_path)
        self.dataset_config = self.data_config_manager.get_config(dataset_name)

        if not self.dataset_config:
            available = self.data_config_manager.get_available_datasets()
            raise ValueError(f"数据集 '{dataset_name}' 不存在。可用数据集: {available}")

        self.data_path = self.dataset_config.data_path
        self.task_description = self.dataset_config.task_description
        self.processed_data_path = f"./processed_data/{self.dataset_config.name}"

        print(f"使用数据集: {self.dataset_config.name}")
        print(f"数据路径: {self.data_path}")
        print(f"处理后的数据路径: {self.processed_data_path}")
        print(f"目标变量: {self.dataset_config.target_column}")

        # ========== 目录结构配置 ==========
        self.base_output_dir = "automl_results"
        self.current_iteration_dir = None
        self.current_predictions_file = None

        # ========== 原有配置 ==========
        self.generated_code_dir = "generated_pipelines"  # 仍然保留历史记录
        self.generated_code_file = "generated_pipeline.py"
        self.optimization_log_file = "optimization_log.txt"
        self.execution_history = []
        self.best_result = None
        self.current_optimization_cycle = 0

        # API配置
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        if not self.deepseek_api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")
        self.proxy_config = {}
        self.streaming_response = ""
        self._components_json_cache = None

        # ========== 记忆系统（保持原有逻辑） ==========
        self.conversation_memory = deque(maxlen=10)
        self.component_exploration_history = []
        self.component_performance_cache = {}
        self.optimization_path = []
        self.metric_expectation_status = {
            "mse_threshold": 5,
            "mae_threshold": 1.4,
            "successful_runs": 0,
            "failed_runs": 0
        }
        self.framework_compatibility_history = {}
        self.component_synergy_cache = {}

        # ========== 新增：性能历史记录 ==========
        self.performance_history = []  # 存储每次迭代的性能指标
        self.best_components_history = []  # 存储最佳组件组合历史
        # ========== 新增：Token统计 ==========
        self.token_usage_history = []  # 存储每次API调用的token使用情况
        self.total_tokens = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.api_call_count = 0  # API调用次数
        self.performance_token_records = []  # 存储每次迭代的R²和token消耗

        # 创建基础目录
        self._create_base_directories()
        self._initialize_memory_system()

        print("=" * 70)
        print("AutoML管道初始化完成")
        print("=" * 70)

    # ========== 目录管理方法 ==========

    def _create_base_directories(self):
        """创建基础目录结构"""
        # 创建主输出目录
        if not os.path.exists(self.base_output_dir):
            os.makedirs(self.base_output_dir)
            print(f"创建主输出目录: {self.base_output_dir}")

        # 创建组件历史目录（保留）
        if not os.path.exists(self.generated_code_dir):
            os.makedirs(self.generated_code_dir)
            print(f"创建组件历史目录: {self.generated_code_dir}")

    def _create_iteration_directory(self, cycle: int, components: List[str]) -> str:
        """为当前迭代创建独立目录（极简版，只保留周期号）"""
        # 创建目录名称（只包含周期号）
        dir_name = f"cycle_{cycle:03d}"  # 只有周期号
        iteration_dir = os.path.join(self.base_output_dir, dir_name)

        # 如果目录已存在，添加后缀
        counter = 1
        original_dir = iteration_dir
        while os.path.exists(iteration_dir):
            iteration_dir = f"{original_dir}_{counter:02d}"
            counter += 1

        # 创建目录
        os.makedirs(iteration_dir, exist_ok=True)

        # 创建子目录
        subdirs = ['code', 'predictions', 'evaluation', 'logs']
        for subdir in subdirs:
            os.makedirs(os.path.join(iteration_dir, subdir), exist_ok=True)

        print(f"创建迭代目录: {iteration_dir}")
        return iteration_dir

    def _archive_previous_run(self):
        """运行前把上一轮结果归档到 history/<时间>_<数据集>/，并写入本轮 run_meta.json"""
        # ---------- 归档上一轮 ----------
        if os.path.exists(self.base_output_dir) and os.listdir(self.base_output_dir):
            prev_dataset = self.dataset_config.name
            prev_stamp = time.strftime("%Y%m%d_%H%M%S")
            prev_log = None

            meta_path = os.path.join(self.base_output_dir, "run_meta.json")
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    prev_dataset = meta.get("dataset", prev_dataset)
                    ts = meta.get("timestamp", "")
                    if ts:
                        prev_stamp = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").strftime("%Y%m%d_%H%M%S")
                    prev_log = meta.get("log_file")
                except Exception as e:
                    print(f"读取上一轮 run_meta.json 失败: {e}")

            hist_root = "history"
            os.makedirs(hist_root, exist_ok=True)
            hist_dir = os.path.join(hist_root, f"{prev_stamp}_{prev_dataset}")
            i = 1
            while os.path.exists(hist_dir):
                hist_dir = os.path.join(hist_root, f"{prev_stamp}_{prev_dataset}_{i}")
                i += 1
            os.makedirs(hist_dir, exist_ok=True)

            # 移动 cycle_* / last_test / run_meta.json
            for name in os.listdir(self.base_output_dir):
                shutil.move(os.path.join(self.base_output_dir, name), os.path.join(hist_dir, name))

            # 移动 generated_pipelines
            if os.path.exists(self.generated_code_dir) and os.listdir(self.generated_code_dir):
                shutil.move(self.generated_code_dir, os.path.join(hist_dir, "generated_pipelines"))

            # 复制日志（优先 meta 记录的日志，否则取最新日志）
            log_to_copy = prev_log
            if not log_to_copy or not os.path.exists(log_to_copy):
                log_dir = "automl_logs"
                if os.path.isdir(log_dir):
                    current_log = os.path.abspath(getattr(self.logger, "log_file_path", ""))
                    candidates = [os.path.join(log_dir, n) for n in os.listdir(log_dir)
                                  if n.startswith("automl_") and n.endswith(".log")]
                    candidates = [p for p in candidates if os.path.abspath(p) != current_log]
                    if candidates:
                        log_to_copy = max(candidates, key=os.path.getmtime)
            if log_to_copy and os.path.exists(log_to_copy):
                shutil.copy2(log_to_copy, os.path.join(hist_dir, os.path.basename(log_to_copy)))
                print(f"已复制日志: {log_to_copy} -> {hist_dir}")

            os.makedirs(self.base_output_dir, exist_ok=True)
            os.makedirs(self.generated_code_dir, exist_ok=True)
            print(f"上一轮结果已归档: {hist_dir}")

        # ---------- 写入本轮元信息 ----------
        with open(os.path.join(self.base_output_dir, "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump({
                "dataset": self.dataset_config.name,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "components": self.components_path,
                "log_file": getattr(self.logger, "log_file_path", ""),
            }, f, ensure_ascii=False, indent=2)

    def _setup_iteration_environment(self, cycle: int, components: List[str]):
        """设置当前迭代的环境 - 简化路径"""
        # 创建迭代目录
        self.current_iteration_dir = self._create_iteration_directory(cycle, components)

        # 设置代码文件路径（固定）
        self.generated_code_file = os.path.join(self.current_iteration_dir, 'code', 'pipeline.py')

        # 【关键修改】预测文件路径直接放在代码目录下
        code_dir = os.path.dirname(self.generated_code_file)
        self.current_predictions_file = os.path.join(code_dir, 'predictions.npy')

        print(f"当前迭代目录: {self.current_iteration_dir}")
        print(f"代码文件: {self.generated_code_file}")
        print(f"预测文件（同一目录）: {self.current_predictions_file}")

    # ========== 其他方法（需要修改以使用迭代目录） ==========

    def _group_components_by_framework(self) -> Dict[str, List[str]]:
        """按框架分组组件"""
        framework_components = {}
        for comp_id, component in self.component_dict.items():
            if 'framework' in component:
                framework = component['framework']
            elif 'source_paper' in component:
                paper = component['source_paper']
                if any(fw in paper.lower() for fw in ['transformer', 'bert', 'gpt']):
                    framework = 'Transformer'
                elif any(fw in paper.lower() for fw in ['lstm', 'rnn', 'gru']):
                    framework = 'RNN'
                elif any(fw in paper.lower() for fw in ['cnn', 'convolution']):
                    framework = 'CNN'
                elif any(fw in paper.lower() for fw in ['tcn', 'temporal']):
                    framework = 'TCN'
                elif any(fw in paper.lower() for fw in ['attention', 'attn']):
                    framework = 'Attention'
                else:
                    framework = 'Other'
            else:
                framework = 'Unknown'

            if framework not in framework_components:
                framework_components[framework] = []
            framework_components[framework].append(comp_id)
        return framework_components

    def _group_components_by_category(self) -> Dict[str, List[str]]:
        """按类别分组组件"""
        category_components = {}
        for comp_id, component in self.component_dict.items():
            if 'category' in component:
                category = component['category']
            elif 'problem_category' in component:
                category = component['problem_category']
            else:
                if comp_id.startswith('dp_'):
                    category = 'data_preprocessing'
                elif comp_id.startswith('in_'):
                    category = 'input_interface'
                elif comp_id.startswith('fe_'):
                    category = 'feature_processor'
                elif comp_id.startswith('bb_'):
                    category = 'backbone'
                elif comp_id.startswith('oh_'):
                    category = 'output_head'
                elif comp_id.startswith('lf_'):
                    category = 'loss_function'
                elif comp_id.startswith('ts_'):
                    category = 'training_strategy'
                elif comp_id.startswith('inf_'):
                    category = 'inference'
                else:
                    category = 'unknown'

            if category not in category_components:
                category_components[category] = []
            category_components[category].append(comp_id)
        return category_components

    def load_components(self) -> Dict[str, Any]:
        """加载组件库"""
        with open(self.components_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, list):
            return {"component_library": data}
        elif isinstance(data, dict):
            if "component_library" in data:
                return data
            else:
                for key, value in data.items():
                    if isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
                        return {"component_library": value}
                return {"component_library": []}
        else:
            return {"component_library": []}

    def _build_component_dict(self) -> Dict[str, Dict]:
        """构建组件字典"""
        component_dict = {}
        component_list = self.components.get("component_library", [])
        for component in component_list:
            if isinstance(component, dict) and "id" in component:
                component_dict[component["id"]] = component
        return component_dict

    # ========== 记忆系统方法 ==========

    def _initialize_memory_system(self):
        """初始化记忆系统"""
        print("初始化记忆系统...")
        self._initialize_component_statistics()

    def _initialize_component_statistics(self):
        """初始化组件统计数据"""
        for comp_id in self.all_component_ids:
            self.component_performance_cache[comp_id] = {
                "usage_count": 0,
                "success_count": 0,
                "avg_mse": float('inf'),
                "best_mse": float('inf'),
                "frameworks_used_with": set(),
                "categories_used_in": set()
            }

    def _update_component_statistics(self, components: List[str], success: bool, metrics: Dict = None):
        """更新组件统计"""
        for comp_id in components:
            stats = self.component_performance_cache[comp_id]
            stats["usage_count"] += 1
            if success:
                stats["success_count"] += 1
                if metrics and 'mse' in metrics:
                    mse = metrics['mse']
                    if mse < stats["best_mse"]:
                        stats["best_mse"] = mse
                    # 更新平均MSE
                    if stats["avg_mse"] == float('inf'):
                        stats["avg_mse"] = mse
                    else:
                        stats["avg_mse"] = (stats["avg_mse"] * (stats["usage_count"] - 1) + mse) / stats["usage_count"]

    def _add_to_conversation_memory(self, role: str, content: str, summary: str = None):
        """添加到对话记忆"""
        if summary is None:
            summary = content[:100] + "..." if len(content) > 100 else content

        memory_entry = {
            "role": role,
            "content": content,
            "summary": summary,
            "timestamp": time.time()
        }
        self.conversation_memory.append(memory_entry)

    # ========== API和代码生成方法 ==========

    # def call_deepseek_api_stream(self, prompt: str) -> str:
    #     """调用DeepSeek API（修复的流式版本）"""
    #     url = "https://api.deepseek.com/chat/completions"
    #     headers = {
    #         "Authorization": f"Bearer {self.deepseek_api_key}",
    #         "Content-Type": "application/json"
    #     }
    #
    #     payload = {
    #         "model": "deepseek-chat",
    #         "messages": [
    #             {"role": "system",
    #              "content": "你是一个专业的Python程序员，专门负责生成时间序列分析的机器学习代码。你必须严格按照用户提供的组件库来生成代码，不能使用组件库以外的组件。"},
    #             {"role": "user", "content": prompt}
    #         ],
    #         "stream": True,
    #         "temperature": 0.1,
    #         "max_tokens": 8192
    #     }
    #
    #     try:
    #         self.streaming_response = ""
    #         print("开始接收API响应...")
    #         print("-" * 50)
    #
    #         response = requests.post(
    #             url,
    #             json=payload,
    #             headers=headers,
    #             proxies=self.proxy_config,
    #             stream=True,
    #             timeout=1200
    #         )
    #
    #         if response.status_code != 200:
    #             error_msg = f"API请求失败，状态码: {response.status_code}, 响应: {response.text}"
    #             print(f"错误: {error_msg}")
    #             return self.call_deepseek_api_regular(prompt)
    #
    #         response.raise_for_status()
    #
    #         full_content = ""
    #         for line in response.iter_lines():
    #             if line:
    #                 try:
    #                     line_text = line.decode('utf-8')
    #                     if line_text.startswith('data: '):
    #                         data_str = line_text[6:]
    #                         if data_str == '[DONE]':
    #                             break
    #
    #                         try:
    #                             data = json.loads(data_str)
    #                             if 'choices' in data and len(data['choices']) > 0:
    #                                 delta = data['choices'][0].get('delta', {})
    #                                 content = delta.get('content', '')
    #                                 if content:
    #                                     full_content += content
    #                                     print(content, end='', flush=True)
    #                         except json.JSONDecodeError as je:
    #                             print(f"JSON解析错误: {je}, 原始数据: {data_str[:100]}...")
    #                             continue
    #                 except UnicodeDecodeError as ue:
    #                     print(f"解码错误: {ue}")
    #                     continue
    #                 except Exception as e:
    #                     print(f"流式处理错误: {e}")
    #                     continue
    #
    #         print("\n" + "-" * 50)
    #         print("API响应完成！")
    #         return full_content
    #
    #     except requests.exceptions.Timeout:
    #         error_msg = "API请求超时"
    #         print(f"错误: {error_msg}")
    #         return self.call_deepseek_api_regular(prompt)
    #     except requests.exceptions.RequestException as e:
    #         error_msg = f"API请求异常: {str(e)}"
    #         print(f"错误: {error_msg}")
    #         return self.call_deepseek_api_regular(prompt)
    #     except Exception as e:
    #         error_msg = f"调用DeepSeek API流式接口时出错: {str(e)}"
    #         print(f"错误: {error_msg}")
    #         traceback.print_exc()
    #         return self.call_deepseek_api_regular(prompt)
    # def call_deepseek_api_stream(self, prompt: str) -> str:
    #     """调用DeepSeek API（非流式版本）- 简单稳定"""
    #     url = "https://api.deepseek.com/chat/completions"
    #     headers = {
    #         "Authorization": f"Bearer {self.deepseek_api_key}",
    #         "Content-Type": "application/json"
    #     }
    #
    #     payload = {
    #         "model": "deepseek-chat",
    #         "messages": [
    #             {"role": "system",
    #              "content": "你是一个专业的Python程序员，专门负责生成时间序列分析的机器学习代码。你必须严格按照用户提供的组件库来生成代码，不能使用组件库以外的组件。"},
    #             {"role": "user", "content": prompt}
    #         ],
    #         "stream": False,  # 【关键】非流式
    #         "temperature": 0.1,
    #         "max_tokens": 8192
    #     }
    #
    #     # 添加重试机制
    #     max_retries = 3
    #     for attempt in range(max_retries):
    #         try:
    #             print(f"开始请求API（非流式，尝试 {attempt + 1}/{max_retries}）...")
    #             print("-" * 50)
    #
    #             response = requests.post(
    #                 url,
    #                 json=payload,
    #                 headers=headers,
    #                 proxies=self.proxy_config,
    #                 timeout=900
    #             )
    #
    #             if response.status_code != 200:
    #                 print(f"API请求失败，状态码: {response.status_code}")
    #                 if attempt < max_retries - 1:
    #                     wait_time = 2 ** attempt
    #                     print(f"等待 {wait_time} 秒后重试...")
    #                     time.sleep(wait_time)
    #                     continue
    #                 return ""
    #
    #             response.raise_for_status()
    #
    #             result = response.json()
    #             content = result['choices'][0]['message']['content']
    #
    #             # 完整性检查
    #             if len(content) < 1000:
    #                 print(f"警告：响应太短 ({len(content)}字符)，可能不完整")
    #                 if attempt < max_retries - 1:
    #                     wait_time = 2 ** attempt
    #                     print(f"等待 {wait_time} 秒后重试...")
    #                     time.sleep(wait_time)
    #                     continue
    #
    #             # 打印内容摘要
    #             print("\n" + "-" * 50)
    #             print(content[:500] + "..." if len(content) > 500 else content)
    #             print("\n" + "-" * 50)
    #             print(f"API响应完成！总字符数: {len(content)}")
    #
    #             return content
    #
    #         except requests.exceptions.Timeout:
    #             print(f"请求超时 (尝试 {attempt + 1}/{max_retries})")
    #             if attempt < max_retries - 1:
    #                 wait_time = 2 ** attempt
    #                 print(f"等待 {wait_time} 秒后重试...")
    #                 time.sleep(wait_time)
    #             continue
    #
    #         except requests.exceptions.RequestException as e:
    #             print(f"请求异常: {e} (尝试 {attempt + 1}/{max_retries})")
    #             if attempt < max_retries - 1:
    #                 wait_time = 2 ** attempt
    #                 print(f"等待 {wait_time} 秒后重试...")
    #                 time.sleep(wait_time)
    #             continue
    #
    #         except Exception as e:
    #             print(f"未知错误: {e}")
    #             traceback.print_exc()
    #             if attempt < max_retries - 1:
    #                 wait_time = 2 ** attempt
    #                 print(f"等待 {wait_time} 秒后重试...")
    #                 time.sleep(wait_time)
    #             continue
    #
    #     print("所有重试都失败")
    #     return ""
    def call_deepseek_api_stream(self, prompt: str) -> str:
        """调用DeepSeek API（非流式版本）- 简单稳定，增加token统计"""
        url = "https://api.deepseek.com/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.deepseek_api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system",
                 "content": "你是一个专业的Python程序员，专门负责生成时间序列分析的机器学习代码。你必须严格按照用户提供的组件库来生成代码，不能使用组件库以外的组件。"},
                {"role": "user", "content": prompt}
            ],
            "stream": False,
            "temperature": 0.1,
            "max_tokens": 8192
        }

        # 添加重试机制
        max_retries = 3
        for attempt in range(max_retries):
            try:
                print(f"开始请求API（非流式，尝试 {attempt + 1}/{max_retries}）...")
                print("-" * 50)

                response = requests.post(
                    url,
                    json=payload,
                    headers=headers,
                    proxies=self.proxy_config,
                    timeout=300
                )

                if response.status_code != 200:
                    print(f"API请求失败，状态码: {response.status_code}")
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        print(f"等待 {wait_time} 秒后重试...")
                        time.sleep(wait_time)
                        continue
                    return ""

                response.raise_for_status()

                result = response.json()
                content = result['choices'][0]['message']['content']

                # ========== 新增：提取token使用信息 ==========
                usage = result.get('usage', {})
                prompt_tokens = usage.get('prompt_tokens', 0)
                completion_tokens = usage.get('completion_tokens', 0)
                total_tokens = usage.get('total_tokens', 0)

                # 更新总计
                self.api_call_count += 1
                self.total_prompt_tokens += prompt_tokens
                self.total_completion_tokens += completion_tokens
                self.total_tokens += total_tokens

                # 记录本次调用
                call_record = {
                    "call_id": self.api_call_count,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "cumulative_total": self.total_tokens,
                    "purpose": self._get_api_call_purpose()
                }
                self.token_usage_history.append(call_record)

                # 打印token统计
                print("\n" + "=" * 50)
                print(f"📊 Token统计 - 第 {self.api_call_count} 次API调用")
                print("=" * 50)
                print(f"  调用目的: {call_record['purpose']}")
                print(f"  本次Prompt tokens: {prompt_tokens:,}")
                print(f"  本次Completion tokens: {completion_tokens:,}")
                print(f"  本次Total tokens: {total_tokens:,}")
                print(f"  📈 累计Total tokens: {self.total_tokens:,}")
                print("=" * 50)

                # 保存到日志文件
                self._save_token_log(call_record)

                # 完整性检查
                if len(content) < 1000:
                    print(f"警告：响应太短 ({len(content)}字符)，可能不完整")
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        print(f"等待 {wait_time} 秒后重试...")
                        time.sleep(wait_time)
                        continue

                # 打印内容摘要
                print("\n" + "-" * 50)
                print(content[:500] + "..." if len(content) > 500 else content)
                print("\n" + "-" * 50)
                print(f"API响应完成！总字符数: {len(content)}")

                return content

            except requests.exceptions.Timeout:
                print(f"请求超时 (尝试 {attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                continue

            except requests.exceptions.RequestException as e:
                print(f"请求异常: {e} (尝试 {attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                continue

            except Exception as e:
                print(f"未知错误: {e}")
                traceback.print_exc()
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                continue

        print("所有重试都失败")
        return ""

    def _get_api_call_purpose(self) -> str:
        """根据调用上下文获取API调用目的"""
        import inspect
        # 获取调用栈
        stack = inspect.stack()

        # 遍历调用栈，找到第一个非call_deepseek_api_stream的方法
        for frame_info in stack[1:]:  # 跳过当前方法
            caller_name = frame_info.function
            if caller_name not in ['call_deepseek_api_stream', '_get_api_call_purpose']:
                # 映射到可读的目的名称
                purpose_map = {
                    "get_initial_components_from_interface": "初始组件推荐",
                    "get_incremental_improvement": "增量优化推荐",
                    "fix_code_with_interface": "代码修复",
                    "_handle_execution_failure": "执行失败修复",
                    "_handle_evaluation_failure": "评估失败修复",
                    "generate_pipeline_code": "代码生成",
                    "_build_improvement_prompt": "构建优化提示词",
                    "_build_failure_repair_prompt": "构建修复提示词"
                }
                return purpose_map.get(caller_name, f"API调用 ({caller_name})")

        return "未知调用"

    def _save_token_log(self, call_record: Dict):
        """保存token使用记录到日志文件"""
        try:
            log_dir = "automl_logs"
            os.makedirs(log_dir, exist_ok=True)

            # 生成token日志文件名（带时间戳）
            timestamp = datetime.now().strftime("%Y%m%d")
            token_log_file = os.path.join(log_dir, f"token_usage_{timestamp}.json")

            # 读取已有记录
            existing_records = []
            if os.path.exists(token_log_file):
                try:
                    with open(token_log_file, 'r', encoding='utf-8') as f:
                        existing_records = json.load(f)
                except:
                    existing_records = []

            # 添加新记录
            existing_records.append(call_record)

            # 写入文件
            with open(token_log_file, 'w', encoding='utf-8') as f:
                json.dump(existing_records, f, ensure_ascii=False, indent=2)

            # 同时保存汇总信息
            summary_file = os.path.join(log_dir, f"token_summary_{timestamp}.json")
            summary = {
                "total_api_calls": self.api_call_count,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_tokens,
                "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "history": self.token_usage_history[-10:]  # 只保留最近10条
            }
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

        except Exception as e:
            print(f"保存token日志失败: {e}")

    def print_token_summary(self):
        """打印最终的token使用汇总"""
        print("\n" + "=" * 60)
        print("📊 Token使用汇总报告")
        print("=" * 60)
        print(f"  总API调用次数: {self.api_call_count}")
        print(f"  总Prompt tokens: {self.total_prompt_tokens:,}")
        print(f"  总Completion tokens: {self.total_completion_tokens:,}")
        print(f"  📈 总Tokens: {self.total_tokens:,}")
        print("=" * 60)

        # 按目的分组统计
        purpose_stats = {}
        for record in self.token_usage_history:
            purpose = record.get('purpose', '未知')
            if purpose not in purpose_stats:
                purpose_stats[purpose] = {
                    'count': 0,
                    'total_tokens': 0,
                    'prompt_tokens': 0,
                    'completion_tokens': 0
                }
            purpose_stats[purpose]['count'] += 1
            purpose_stats[purpose]['total_tokens'] += record['total_tokens']
            purpose_stats[purpose]['prompt_tokens'] += record['prompt_tokens']
            purpose_stats[purpose]['completion_tokens'] += record['completion_tokens']

        if purpose_stats:
            print("\n  按调用目的统计:")
            for purpose, stats in purpose_stats.items():
                print(f"    • {purpose}:")
                print(f"      - 调用次数: {stats['count']}")
                print(f"      - 总tokens: {stats['total_tokens']:,}")

        # 保存最终汇总到日志
        try:
            log_dir = "automl_logs"
            final_summary_file = os.path.join(log_dir,
                                              f"final_token_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
            final_summary = {
                "total_api_calls": self.api_call_count,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_tokens,
                "by_purpose": purpose_stats,
                "full_history": self.token_usage_history,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            with open(final_summary_file, 'w', encoding='utf-8') as f:
                json.dump(final_summary, f, ensure_ascii=False, indent=2)
            print(f"\n  最终汇总已保存到: {final_summary_file}")
        except Exception as e:
            print(f"保存最终汇总失败: {e}")

    def call_deepseek_api_regular(self, prompt: str) -> str:
        """普通API调用（备用方案）"""
        url = "https://api.deepseek.com/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.deepseek_api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": "你是一个专业的Python程序员，专门负责生成时间序列分析的机器学习代码。"},
                {"role": "user", "content": prompt}
            ],
            "stream": False,
            "temperature": 0.1,
            "max_tokens": 8192
        }

        try:
            print("使用普通API调用...")
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                proxies=self.proxy_config,
                timeout=300
            )

            if response.status_code != 200:
                error_msg = f"普通API请求失败，状态码: {response.status_code}, 响应: {response.text}"
                print(f"错误: {error_msg}")
                return ""

            response.raise_for_status()

            result = response.json()
            content = result['choices'][0]['message']['content']
            print(content)
            print("\n" + "-" * 50)
            print("API响应完成！")
            return content

        except Exception as e:
            error_msg = f"调用DeepSeek API时出错: {str(e)}"
            print(f"错误: {error_msg}")
            traceback.print_exc()
            return ""

    def validate_api_connection(self) -> bool:
        """验证API连接"""
        try:
            print("验证DeepSeek API连接...")
            response = requests.post(
                "https://api.deepseek.com/chat/completions",
                json={
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "test"}],
                    "max_tokens": 10
                },
                headers={"Authorization": f"Bearer {self.deepseek_api_key}"},
                timeout=10
            )
            if response.status_code == 200:
                print("API连接正常")
                return True
            else:
                print(f"API连接失败，状态码: {response.status_code}")
                return False
        except Exception as e:
            print(f"API连接异常: {str(e)}")
            return False

    # ========== 智能组件选择方法 ==========
    # def get_initial_components_from_interface(self) -> List[str]:
    #     """
    #     从接口获取初始组件组合 - 基于数据特性、任务描述和特征数量的智能推荐
    #     """
    #     print("正在基于数据配置获取初始组件组合...")
    #
    #     # 从数据配置中获取关键信息
    #     dataset_config = self.dataset_config
    #
    #     # 获取任务描述和特征数量
    #     task_description = dataset_config.task_description
    #     n_features = dataset_config.n_features
    #
    #     print(f"使用数据配置中的信息:")
    #     print(f"  • 数据集: {dataset_config.name}")
    #     print(f"  • 任务描述: {task_description}")
    #     print(f"  • 特征数量: {n_features if n_features else '未指定'}")
    #
    #     # 检查是否有历史最优组合
    #     has_best_components = hasattr(dataset_config, 'best_components') and dataset_config.best_components
    #
    #     # 分析数据特征（现在会返回详细的统计特征）
    #     data_characteristics = self.analyze_data_characteristics()
    #
    #     # 打印详细的数据特征信息
    #     print("\n数据特征分析结果:")
    #     print(
    #         f"  • 数据维度: {data_characteristics.get('row_count', '未知')}行 × {data_characteristics.get('column_count', '未知')}列")
    #
    #     if 'mean' in data_characteristics:
    #         print(f"  • 目标变量统计:")
    #         print(f"    - 均值: {data_characteristics['mean']:.4f}")
    #         print(f"    - 方差: {data_characteristics['variance']:.4f}")
    #         print(f"    - 标准差: {data_characteristics['std_deviation']:.4f}")
    #         print(f"    - 最小值: {data_characteristics['min_value']:.4f}")
    #         print(f"    - 最大值: {data_characteristics['max_value']:.4f}")
    #         print(f"    - 中位数: {data_characteristics['median']:.4f}")
    #
    #         if data_characteristics['skewness'] != "scipy未安装":
    #             print(f"    - 偏度: {data_characteristics['skewness']:.4f}")
    #             print(f"    - 峰度: {data_characteristics['kurtosis']:.4f}")
    #
    #     if 'trend_strength' in data_characteristics:
    #         print(f"  • 趋势特征:")
    #         print(f"    - 趋势强度: {data_characteristics['trend_strength']:.4f}")
    #         print(f"    - 趋势方向: {data_characteristics['trend_direction']}")
    #
    #     if 'seasonality_detected' in data_characteristics:
    #         print(f"  • 季节性特征:")
    #         print(f"    - 检测到季节性: {data_characteristics['seasonality_detected']}")
    #         if data_characteristics['seasonality_period']:
    #             print(f"    - 周期长度: {data_characteristics['seasonality_period']}")
    #             print(f"    - 季节性强度: {data_characteristics['seasonality_strength']:.4f}")
    #
    #     if 'is_stationary' in data_characteristics:
    #         print(f"  • 平稳性: {data_characteristics['is_stationary']}")
    #
    #     if 'outlier_ratio' in data_characteristics:
    #         print(f"  • 异常值比例: {data_characteristics['outlier_ratio'] * 100:.2f}%")
    #
    #     if 'data_sample' in data_characteristics:
    #         sample_size = len(data_characteristics['data_sample'])
    #         print(f"  • 数据样本: {sample_size}个采样点")
    #
    #     # 获取详细组件库信息
    #     detailed_components_info = self._get_detailed_components_info()
    #
    #     # 获取历史性能参考
    #     history_summary = self._get_performance_history_summary()
    #     print(history_summary)
    #
    #     # 获取最优组合信息（如果有）
    #     best_components_info = ""
    #     if has_best_components:
    #         best_components_info = f"""
    #         ============================================
    #         历史最优组件组合（参考）：
    #         ============================================
    #         {', '.join(dataset_config.best_components)}
    #
    #         建议：您可以基于此组合进行优化
    #         """
    #
    #     # 构造数据样本信息
    #     data_sample_info = ""
    #     if 'data_sample' in data_characteristics and data_characteristics['data_sample']:
    #         sample_data = data_characteristics['data_sample']
    #         sample_indices = data_characteristics.get('data_sample_indices', list(range(len(sample_data))))
    #
    #         # 格式化数据样本，显示索引和值
    #         sample_pairs = []
    #         for i, (idx, val) in enumerate(zip(sample_indices, sample_data)):
    #             if i < 20:  # 只显示前20个样本点
    #                 sample_pairs.append(f"    [{idx}] = {val:.6f}")
    #             elif i == 20:
    #                 sample_pairs.append(f"    ... (共{len(sample_data)}个采样点)")
    #                 break
    #
    #         sample_text = "\n".join(sample_pairs)
    #
    #         data_sample_info = f"""
    #         ============================================
    #         【数据样本（均匀采样，共{len(sample_data)}个点，显示前20个）】
    #         ============================================
    # {sample_text}
    #
    #         完整数据样本可用于分析：
    #         - 数据分布特征
    #         - 局部波动模式
    #         - 异常值情况
    #         - 尺度范围
    #         """
    #
    #     # 构造统计特征摘要
    #     stats_summary = ""
    #     if 'mean' in data_characteristics:
    #         stats_summary = f"""
    #         ============================================
    #         【详细统计特征摘要】
    #         ============================================
    #         基本统计量:
    #         - 均值 (Mean): {data_characteristics['mean']:.6f}
    #         - 方差 (Variance): {data_characteristics['variance']:.6f}
    #         - 标准差 (Std Dev): {data_characteristics['std_deviation']:.6f}
    #         - 最小值 (Min): {data_characteristics['min_value']:.6f}
    #         - 最大值 (Max): {data_characteristics['max_value']:.6f}
    #         - 范围 (Range): {data_characteristics['range']:.6f}
    #         - 中位数 (Median): {data_characteristics['median']:.6f}
    #         - 第一四分位数 (Q1): {data_characteristics['quartile_1']:.6f}
    #         - 第三四分位数 (Q3): {data_characteristics['quartile_3']:.6f}
    #
    #         分布形态:
    #         - 偏度 (Skewness): {data_characteristics['skewness']}
    #         - 峰度 (Kurtosis): {data_characteristics['kurtosis']}
    #
    #         趋势分析:
    #         - 趋势系数: {data_characteristics.get('trend_coefficient', 'N/A'):.6f}
    #         - 趋势强度: {data_characteristics.get('trend_strength', 'N/A'):.4f}
    #         - 趋势方向: {data_characteristics.get('trend_direction', 'N/A')}
    #
    #         季节性分析:
    #         - 检测到季节性: {data_characteristics.get('seasonality_detected', 'N/A')}
    #         - 周期长度: {data_characteristics.get('seasonality_period', 'N/A')}
    #         - 季节性强度: {data_characteristics.get('seasonality_strength', 'N/A'):.4f}
    #         - 显著滞后: {data_characteristics.get('significant_lags', [])}
    #
    #         平稳性检验:
    #         - 是否平稳: {data_characteristics.get('is_stationary', 'N/A')}
    #         - ADF统计量: {data_characteristics.get('adf_statistic', 'N/A')}
    #         - ADF p值: {data_characteristics.get('adf_pvalue', 'N/A')}
    #
    #         异常值检测:
    #         - 异常值数量: {data_characteristics.get('outlier_count', 'N/A')}
    #         - 异常值比例: {data_characteristics.get('outlier_ratio', 'N/A'):.2%}
    #         - 下界 (Lower bound): {data_characteristics.get('lower_bound', 'N/A'):.6f}
    #         - 上界 (Upper bound): {data_characteristics.get('upper_bound', 'N/A'):.6f}
    #         """
    #
    #     # 定义可用框架列表
    #     available_frameworks = ['patchtst', 'tsrm', 'lightts', 'dlinear', 'fedformer', 'wpmixer', 'nhits']
    #         # ,'MC-ANN','TimeMixer', 'iTransformer', 'TimesNet']
    #     # available_frameworks = ['patchtst', 'tsrm', 'lightts', 'dlinear', 'fedformer', 'wpmixer', 'nhits', "MC-ANN",
    #     #                         "TimeMixer", "iTransformer", "TimesNet",  "TimeFilter","SCINet"]
    #
    #     # 定义8个必要类别
    #     required_categories = [
    #         'data_preprocessing',  # dp
    #         'input_interface',  # in
    #         'feature_processor',  # fe
    #         'backbone',  # bb
    #         'output_head',  # oh
    #         'loss_function',  # lf
    #         'training_strategy',  # ts
    #         'inference'  # inf
    #     ]
    #
    #     # 构造智能推荐提示词 - 包含详细的数据特征
    #     prompt = f"""
    #     ============================================
    #     任务：为时间序列预测任务推荐最优组件组合
    #     ============================================
    #
    #     【重要提示 - 必须严格遵守】：
    #     1. 你必须从以下组件库中选择组件
    #     2. 不能使用组件库以外的任何组件
    #     3. 每个组件ID必须完全匹配组件库中的ID
    #     4. 【类别唯一性要求】最终8个组件必须分别对应以下8个不同的类别，每个类别只能有1个组件：
    #        {', '.join(required_categories)}
    #     5. 【框架多样性要求】：
    #        - 可以从7个框架中自由选择：{', '.join(available_frameworks)}
    #        - 同一个框架可以在多个类别中出现（例如：patchtst框架可以贡献dp和in两个组件）
    #        - 但每个类别只能选择一个框架的组件
    #        - 鼓励框架多样性，但不强制要求每个框架只出现一次
    #     6. 【组件命名规则】组件ID格式应为：[类别前缀]_[框架名]_[编号]，例如：
    #        - dp_patchtst_01（数据预处理-patchtst框架）
    #        - in_tsrm_01（输入接口-tsrm框架）
    #        - bb_lightts_01（主干网络-lightts框架）
    #        - lf_fedformer_01（损失函数-fedformer框架）
    #
    #     ============================================
    #     【关键数据集信息】
    #     ============================================
    #     - 数据集名称: {dataset_config.name}
    #     - 任务描述: {task_description}
    #     - 特征数量: {n_features if n_features else '未知'}
    #     - 目标变量: {dataset_config.target_column}
    #     - 历史序列长度: {dataset_config.seq_len}
    #     - 预测长度: {dataset_config.pred_len}
    #     - 数据频率: {dataset_config.data_freq}
    #     - 数据行数: {data_characteristics.get('row_count', '未知')}
    #     - 数据列数: {data_characteristics.get('column_count', '未知')}
    #
    #     {best_components_info if has_best_components else ""}
    #
    #     {stats_summary}
    #
    #     {data_sample_info}
    #
    #     ============================================
    #     【详细组件库信息（共{len(self.all_component_ids)}个组件）】
    #     ============================================
    #     {detailed_components_info}
    #
    #     ============================================
    #     【历史性能参考】
    #     ============================================
    #     {history_summary}
    #
    #     ============================================
    #     【该数据集的数据特征】
    #     ============================================
    #     1. 数据分布特征:
    #        - 均值={data_characteristics.get('mean', '未知')}, 方差={data_characteristics.get('variance', '未知')}
    #        - 偏度={data_characteristics.get('skewness', '未知')}, 峰度={data_characteristics.get('kurtosis', '未知')}
    #
    #     2. 趋势特征:
    #        - 趋势强度={data_characteristics.get('trend_strength', '未知')}
    #        - 趋势方向={data_characteristics.get('trend_direction', '未知')}
    #
    #     3. 季节性特征:
    #        - 周期长度={data_characteristics.get('seasonality_period', '未知')}
    #        - 季节性强度={data_characteristics.get('seasonality_strength', '未知')}
    #
    #     4. 平稳性:
    #        - 是否平稳={data_characteristics.get('is_stationary', '未知')}
    #
    #     5. 异常值:
    #        - 异常值比例={data_characteristics.get('outlier_ratio', '未知')}
    #
    #     6. 数据样本:
    #        - 样本点数量={len(data_characteristics.get('data_sample', []))}
    #
    #     ============================================
    #     【组合规则总结】
    #     ============================================
    #     - ✅ 每个类别只能选1个组件（8个类别各1个）
    #     - ✅ 同一个框架可以出现在多个类别中
    #     - ✅ 框架选择范围：{', '.join(available_frameworks)}
    #     - ✅ 组件ID必须符合格式：[类别]_[框架]_[编号]
    #
    #     ============================================
    #     【输出格式要求】
    #     ============================================
    #     请严格按照以下格式返回：
    #
    #     选择的框架分布:
    #     - data_preprocessing: [框架名]
    #     - input_interface: [框架名]
    #     - feature_processor: [框架名]
    #     - backbone: [框架名]
    #     - output_head: [框架名]
    #     - loss_function: [框架名]
    #     - training_strategy: [框架名]
    #     - inference: [框架名]
    #
    #     组件组合: [组件ID1], [组件ID2], [组件ID3], [组件ID4], [组件ID5], [组件ID6], [组件ID7], [组件ID8]
    #
    #     选择理由:
    #     1. 框架选择策略: [解释为什么这样分配框架到各个类别]
    #     2. 数据分布适配: [根据均值、方差、偏度、峰度选择的原因]
    #     3. 趋势特征适配: [根据趋势强度和方向选择的原因]
    #     4. 季节性特征适配: [根据周期长度和强度选择的原因]
    #     5. 平稳性适配: [根据是否平稳选择的原因]
    #     6. 异常值处理: [根据异常值比例选择的原因]
    #
    #     """
    #
    #     # 调用DeepSeek API获取智能推荐
    #     print(f"\n正在请求API进行智能组件推荐...")
    #     print(f"传递给API的关键信息:")
    #     print(f"  • 任务描述: {task_description}")
    #     print(f"  • 特征数量: {n_features if n_features else '未知'}")
    #     print(f"  • 序列配置: {dataset_config.seq_len}→{dataset_config.pred_len}")
    #     print(f"  • 数据特征: 已包含详细统计特征和样本")
    #
    #     if has_best_components:
    #         print(f"  • 参考历史组合: {', '.join(dataset_config.best_components)}")
    #
    #     interface_response = self.call_deepseek_api_stream(prompt)
    #     print("接口返回:")
    #     print(interface_response)
    #
    #     # 处理接口响应
    #     components = self._parse_interface_response_with_validation(interface_response)
    #
    #     # 如果API没有给出有效组合，使用最优组合或备选方案
    #     if not components and has_best_components:
    #         print("API未返回有效组合，使用历史最优组合...")
    #         components = dataset_config.best_components.copy()
    #
    #     # 确保包含必要的组件类别
    #     components = self._ensure_component_categories(components)
    #
    #     return components
    def get_initial_components_from_interface(self) -> List[str]:
        """
        从接口获取初始组件组合 - 基于数据特性、任务描述和特征数量的智能推荐
        """
        forced = os.environ.get("AUTOML_FORCED_COMPONENTS", "").strip()
        if forced:
            forced_list = [c.strip() for c in forced.split(",") if c.strip()]
            missing = [c for c in forced_list if c not in self.component_dict]
            if missing:
                print(f"强制组件不存在: {missing}")
            else:
                print(f"使用强制组件组合: {forced_list}")
                return forced_list

        print("正在基于数据配置获取初始组件组合...")

        # 从数据配置中获取关键信息
        dataset_config = self.dataset_config

        # 获取任务描述和特征数量
        task_description = dataset_config.task_description
        n_features = dataset_config.n_features

        print(f"使用数据配置中的信息:")
        print(f"  • 数据集: {dataset_config.name}")
        print(f"  • 任务描述: {task_description}")
        print(f"  • 特征数量: {n_features if n_features else '未指定'}")

        # 检查是否有历史最优组合
        has_best_components = hasattr(dataset_config, 'best_components') and dataset_config.best_components

        # 分析数据特征（现在会返回详细的统计特征）
        data_characteristics = self.analyze_data_characteristics()

        # 打印详细的数据特征信息
        print("\n数据特征分析结果:")
        print(
            f"  • 数据维度: {data_characteristics.get('row_count', '未知')}行 × {data_characteristics.get('column_count', '未知')}列")

        if 'mean' in data_characteristics:
            print(f"  • 目标变量统计:")
            print(f"    - 均值: {data_characteristics['mean']:.4f}")
            print(f"    - 方差: {data_characteristics['variance']:.4f}")
            print(f"    - 标准差: {data_characteristics['std_deviation']:.4f}")
            print(f"    - 最小值: {data_characteristics['min_value']:.4f}")
            print(f"    - 最大值: {data_characteristics['max_value']:.4f}")
            print(f"    - 中位数: {data_characteristics['median']:.4f}")

            if data_characteristics['skewness'] != "scipy未安装":
                print(f"    - 偏度: {data_characteristics['skewness']:.4f}")
                print(f"    - 峰度: {data_characteristics['kurtosis']:.4f}")

        if 'trend_strength' in data_characteristics:
            print(f"  • 趋势特征:")
            print(f"    - 趋势强度: {data_characteristics['trend_strength']:.4f}")
            print(f"    - 趋势方向: {data_characteristics['trend_direction']}")

        if 'seasonality_detected' in data_characteristics:
            print(f"  • 季节性特征:")
            print(f"    - 检测到季节性: {data_characteristics['seasonality_detected']}")
            if data_characteristics['seasonality_period']:
                print(f"    - 周期长度: {data_characteristics['seasonality_period']}")
                print(f"    - 季节性强度: {data_characteristics['seasonality_strength']:.4f}")

        if 'is_stationary' in data_characteristics:
            print(f"  • 平稳性: {data_characteristics['is_stationary']}")

        if 'outlier_ratio' in data_characteristics:
            print(f"  • 异常值比例: {data_characteristics['outlier_ratio'] * 100:.2f}%")

        if 'data_sample' in data_characteristics:
            sample_size = len(data_characteristics['data_sample'])
            print(f"  • 数据样本: {sample_size}个采样点")

        # 获取详细组件库信息
        detailed_components_info = self._get_detailed_components_info()

        # 获取历史性能参考
        history_summary = self._get_performance_history_summary()
        print(history_summary)

        # 获取最优组合信息（如果有）
        best_components_info = ""
        if has_best_components:
            best_components_info = f"""
               ============================================
               历史最优组件组合（参考）：
               ============================================
               {', '.join(dataset_config.best_components)}

               建议：您可以基于此组合进行优化
               """

        # 构造数据样本信息
        data_sample_info = ""
        if 'data_sample' in data_characteristics and data_characteristics['data_sample']:
            sample_data = data_characteristics['data_sample']
            sample_indices = data_characteristics.get('data_sample_indices', list(range(len(sample_data))))

            # 格式化数据样本，显示索引和值
            sample_pairs = []
            for i, (idx, val) in enumerate(zip(sample_indices, sample_data)):
                if i < 20:  # 只显示前20个样本点
                    sample_pairs.append(f"    [{idx}] = {val:.6f}")
                elif i == 20:
                    sample_pairs.append(f"    ... (共{len(sample_data)}个采样点)")
                    break

            sample_text = "\n".join(sample_pairs)

            data_sample_info = f"""
               ============================================
               【数据样本（均匀采样，共{len(sample_data)}个点，显示前20个）】
               ============================================
       {sample_text}

               完整数据样本可用于分析：
               - 数据分布特征
               - 局部波动模式
               - 异常值情况
               - 尺度范围
               """

        # 构造统计特征摘要
        stats_summary = ""
        if 'mean' in data_characteristics:
            stats_summary = f"""
               ============================================
               【详细统计特征摘要】
               ============================================
               基本统计量:
               - 均值 (Mean): {data_characteristics['mean']:.6f}
               - 方差 (Variance): {data_characteristics['variance']:.6f}
               - 标准差 (Std Dev): {data_characteristics['std_deviation']:.6f}
               - 最小值 (Min): {data_characteristics['min_value']:.6f}
               - 最大值 (Max): {data_characteristics['max_value']:.6f}
               - 范围 (Range): {data_characteristics['range']:.6f}
               - 中位数 (Median): {data_characteristics['median']:.6f}
               - 第一四分位数 (Q1): {data_characteristics['quartile_1']:.6f}
               - 第三四分位数 (Q3): {data_characteristics['quartile_3']:.6f}

               分布形态:
               - 偏度 (Skewness): {data_characteristics['skewness']}
               - 峰度 (Kurtosis): {data_characteristics['kurtosis']}

               趋势分析:
               - 趋势系数: {data_characteristics.get('trend_coefficient', 'N/A'):.6f}
               - 趋势强度: {data_characteristics.get('trend_strength', 'N/A'):.4f}
               - 趋势方向: {data_characteristics.get('trend_direction', 'N/A')}

               季节性分析:
               - 检测到季节性: {data_characteristics.get('seasonality_detected', 'N/A')}
               - 周期长度: {data_characteristics.get('seasonality_period', 'N/A')}
               - 季节性强度: {data_characteristics.get('seasonality_strength', 'N/A'):.4f}
               - 显著滞后: {data_characteristics.get('significant_lags', [])}

               平稳性检验:
               - 是否平稳: {data_characteristics.get('is_stationary', 'N/A')}
               - ADF统计量: {data_characteristics.get('adf_statistic', 'N/A')}
               - ADF p值: {data_characteristics.get('adf_pvalue', 'N/A')}

               异常值检测:
               - 异常值数量: {data_characteristics.get('outlier_count', 'N/A')}
               - 异常值比例: {data_characteristics.get('outlier_ratio', 'N/A'):.2%}
               - 下界 (Lower bound): {data_characteristics.get('lower_bound', 'N/A'):.6f}
               - 上界 (Upper bound): {data_characteristics.get('upper_bound', 'N/A'):.6f}
               """
        # 定义8个必要类别
        required_categories = [
            'data_preprocessing',  # dp
            'input_interface',  # in
            'feature_processor',  # fe
            'backbone',  # bb
            'output_head',  # oh
            'loss_function',  # lf
            'training_strategy',  # ts
            'inference'  # inf
        ]

        # 构造智能推荐提示词 - 包含详细的数据特征
        prompt = f"""
    ============================================================
    任务：为时间序列预测任务推荐最优组件组合
    ============================================================

    【核心设计原则 - 必须严格遵守】
    1.  标准化一致性 (关键约束):
        - 重点data_preprocessing (dp) 和 output_head (oh) 必须来自同一个框架
        - 例如：dp_dlinear_01 必须搭配 oh_dlinear_01
        - 原因：这两个组件处理数据的归一化和反归一化，必须使用相同的统计量

    2.  跨框架自由组合:
        - input_interface (in)、feature_processor (fe)、backbone (bb) 可以自由选择其他框架
        - loss_function (lf)、training_strategy (ts)、inference (inf) 可以自由选择其他框架
        - 例如：in_wpmixer_01 + fe_wpmixer_01 + bb_wpmixer_01 (骨干用WPMixer)
        - 例如：lf_fedformer_01 + ts_fedformer_01 + inf_fedformer_01 (策略用FEDformer)

   3. 验证过的成功模式：
    以下组合已被验证成功运行：
    dp_dlinear_01
    in_wpmixer_01
    fe_wpmixer_01
    bb_wpmixer_01
    oh_dlinear_01
    lf_fedformer_01
    ts_fedformer_01
    inf_fedformer_01

    4.  基本要求:
        - 必须从组件库中选择组件
        - 每个组件ID必须完全匹配组件库中的ID
        - 8个类别必须各选1个，不能重复
        - dp 和 oh 必须来自同一框架（norm_stats 标准化一致性）
        - in、fe、bb、lf、ts、inf 可以来自不同框架；当 rep_in / rep_out 不一致时，必须通过接口适配器转换
        - 优先选择 rep_out 与下一环节 rep_in 相同的组件；不一致时使用适配器（SEQ<->TOK、C->D、D->D、norm_stats 透传）
        - 禁止将 patch_len * n_vars 展平，禁止使用 Linear(seq_len * d_model, pred_len * n_vars) 巨型线性层

    接口表示说明：
        - SEQ: [batch, seq_len, n_vars]（DLinear、iTransformer、TimeMixer、FEDformer、TimeFilter 等）
        - TOK: [batch, n_patches, d_model]（PatchTST、WPMixer 等）
        - MULTI: 多尺度/列表表示（TimesNet、NHITS、SCINet、LightTS、MC-ANN）

    ### 规则1：选择 dp 和 oh（必须配对，同框架）

    | 数据特征 | dp + oh 组合 |
    |----------|--------------|
    | 趋势强度 > 0.3 且 季节性强度 > 0.5 | dp_dlinear_01 + oh_dlinear_01 |
    | 偏度 > 1 或 峰度 > 3 | dp_mc_01 + oh_mc_01 |
    | 周期长度 = 1 或 周期不明显 | dp_dlinear_01 + oh_dlinear_01 |
    | 非平稳 | dp_wpmixer_01 + oh_wpmixer_01 |
    | 多变量 > 10 且变量相关性强 | dp_itr_01 + oh_itr_01 |
    | 周期长度明确 > 4 | dp_tsn_01 + oh_tsn_01 |

    ### 规则2：选择 in / fe / bb（可跨框架）

    - 根据数据特征从候选框架中选择；必须满足 rep 兼容或可适配
    - 若 in 的 rep_in 与 dp 的 rep_out 不同（例如 dp_dlinear 输出 SEQ，in_patchtst 需要 TOK），必须使用 SEQ->TOK 适配器
    - 若 bb 的 rep_out 与 oh 的 rep_in 不同（例如 PatchTST 输出 TOK，oh_dlinear 需要 SEQ/FEAT），必须使用 TOK->SEQ 适配器

    | 数据特征 | 推荐方向 |
    |----------|----------|
    | 周期长度 = 1 / 趋势明显 | PatchTST 或 DLinear 系 |
    | 偏度 > 1 | MC-ANN 系 |
    | 多变量 > 5 | iTransformer 系 |
    | 多尺度重要 | TimeMixer / TimesNet / WPMixer 系 |
    | 周期纹理明显 | TimesNet 系 |
    | 需要长距离依赖 | PatchTST / FEDformer 系 |

    ### 规则3：选择 lf / ts / inf（可跨框架）

    - 可以使用任意框架的对应组件，或 lf_general_01 / ts_general_01 / inf_general_01
    - 损失函数必须使用所选 lf_* 组件（不能用 nn.MSELoss 替代）
    - 训练策略必须使用所选 ts_* 组件
    - 推理必须使用所选 inf_* 组件（负责反标准化与保存）

    ============================================================
    【关键数据集信息】
    ============================================================
    - 数据集名称: {dataset_config.name}
    - 任务描述: {task_description}
    - 特征数量: {n_features if n_features else '未知'}
    - 目标变量: {dataset_config.target_column}
    - 历史序列长度: {dataset_config.seq_len}
    - 预测长度: {dataset_config.pred_len}
    - 数据频率: {dataset_config.data_freq}
    - 数据行数: {data_characteristics.get('row_count', '未知')}
    - 数据列数: {data_characteristics.get('column_count', '未知')}

    {best_components_info if has_best_components else ""}

    {stats_summary}

    {data_sample_info}

    ============================================================
    【详细组件库信息（共{len(self.all_component_ids)}个组件）】
    ============================================================
    {detailed_components_info}

    ============================================================
    【历史性能参考】
    ============================================================
    {history_summary}

    ============================================================
    【该数据集的数据特征】
    ============================================================
    1. 数据分布特征:
       - 均值={data_characteristics.get('mean', '未知')}, 方差={data_characteristics.get('variance', '未知')}
       - 偏度={data_characteristics.get('skewness', '未知')}, 峰度={data_characteristics.get('kurtosis', '未知')}

    2. 趋势特征:
       - 趋势强度={data_characteristics.get('trend_strength', '未知')}
       - 趋势方向={data_characteristics.get('trend_direction', '未知')}

    3. 季节性特征:
       - 周期长度={data_characteristics.get('seasonality_period', '未知')}
       - 季节性强度={data_characteristics.get('seasonality_strength', '未知')}

    4. 平稳性:
       - 是否平稳={data_characteristics.get('is_stationary', '未知')}

    5. 异常值:
       - 异常值比例={data_characteristics.get('outlier_ratio', '未知')}

    6. 数据样本:
       - 样本点数量={len(data_characteristics.get('data_sample', []))}

    ============================================================
    【输出格式要求】
    ============================================================
    请严格按照以下格式返回：

    选择的框架分布:
    - data_preprocessing: [框架名]
    - input_interface: [框架名]
    - feature_processor: [框架名]
    - backbone: [框架名]
    - output_head: [框架名]
    - loss_function: [框架名]
    - training_strategy: [框架名]
    - inference: [框架名]

    组件组合: [组件ID1], [组件ID2], [组件ID3], [组件ID4], [组件ID5], [组件ID6], [组件ID7], [组件ID8]

    选择理由:
    1. 标准化一致性: [说明选择的dp和oh来自哪个框架，为什么]
    2. 骨干网络选择: [说明选择的in/fe/bb框架如何适配数据特征]
    3. 训练策略选择: [说明选择的lf/ts/inf框架如何提升训练效果]
    4. 趋势特征适配: [根据趋势强度和方向选择的原因]
    5. 季节性特征适配: [根据周期长度和强度选择的原因]
    6. 异常值处理: [根据异常值比例选择的原因]
    """
        # 调用DeepSeek API获取智能推荐
        print(f"\n正在请求API进行智能组件推荐...")
        print(f"传递给API的关键信息:")
        print(f"  • 任务描述: {task_description}")
        print(f"  • 特征数量: {n_features if n_features else '未知'}")
        print(f"  • 序列配置: {dataset_config.seq_len}→{dataset_config.pred_len}")
        print(f"  • 数据特征: 已包含详细统计特征和样本")

        if has_best_components:
            print(f"  • 参考历史组合: {', '.join(dataset_config.best_components)}")

        interface_response = self.call_deepseek_api_stream(prompt)
        print("接口返回:")
        print(interface_response)

        # 处理接口响应
        components = self._parse_interface_response_with_validation(interface_response)

        # 如果API没有给出有效组合，使用最优组合或备选方案
        if not components and has_best_components:
            print("API未返回有效组合，使用历史最优组合...")
            components = dataset_config.best_components.copy()

        # 确保包含必要的组件类别
        components = self._ensure_component_categories(components)

        return components

    def _get_detailed_components_info(self) -> str:
        """获取详细的组件库信息 - 包含完整组件信息（实现代码、描述、兼容性等）"""
        info_lines = []

        # ========== 统计信息 ==========
        info_lines.append("=" * 60)
        info_lines.append("【组件库统计信息】")
        info_lines.append("=" * 60)
        info_lines.append(f"总组件数: {len(self.all_component_ids)}")

        for framework, comps in self.framework_components.items():
            info_lines.append(f"  {framework}: {len(comps)}个组件")

        # ========== 按类别分组统计 ==========
        info_lines.append("\n" + "=" * 60)
        info_lines.append("【按类别统计】")
        info_lines.append("=" * 60)
        for category, comps in self.category_components.items():
            info_lines.append(f"  {category}: {len(comps)}个组件")

        # ========== 提供完整组件信息 ==========
        info_lines.append("\n" + "=" * 60)
        info_lines.append("【【【 所有组件完整信息（实现代码、描述、兼容性等） 】】】")
        info_lines.append("=" * 60)

        # 按类别分组显示完整组件信息
        for category in sorted(self.category_components.keys()):
            info_lines.append(f"\n{'=' * 50}")
            info_lines.append(f"▶ 类别: {category}")
            info_lines.append(f"{'=' * 50}")

            comps_in_category = sorted(self.category_components[category])
            for comp_id in comps_in_category:
                component = self.component_dict.get(comp_id, {})

                # 基本信息
                info_lines.append(f"\n【组件ID】: {comp_id}")
                info_lines.append(f"  名称: {component.get('name', comp_id)}")
                info_lines.append(f"  框架: {component.get('framework', 'Unknown')}")
                info_lines.append(f"  问题类别: {component.get('problem_category', 'N/A')}")

                # 描述信息
                description = component.get('description', '无描述')
                if len(description) > 800:
                    description = description[:800] + "..."
                info_lines.append(f"  描述: {description}")

                # 兼容性规则
                compatibility = component.get('compatibility_rules', {})
                if compatibility:
                    info_lines.append(f"  兼容性规则:")
                    if isinstance(compatibility, dict):
                        for key, value in compatibility.items():
                            info_lines.append(f"    - {key}: {value}")
                    else:
                        info_lines.append(f"    {compatibility}")

                # 输入输出要求
                inputs = component.get('inputs', {})
                if inputs:
                    info_lines.append(f"  输入要求:")
                    if isinstance(inputs, dict):
                        for key, value in inputs.items():
                            info_lines.append(f"    - {key}: {value}")

                outputs = component.get('outputs', {})
                if outputs:
                    info_lines.append(f"  输出格式:")
                    if isinstance(outputs, dict):
                        for key, value in outputs.items():
                            info_lines.append(f"    - {key}: {value}")

                # 【关键】组件实现代码
                implementation = component.get('implementation', '')
                if implementation:
                    info_lines.append(f"  【实现代码】:")
                    # 缩进实现代码
                    impl_lines = implementation.strip().split('\n')
                    for line in impl_lines:
                        if line.strip():
                            info_lines.append(f"    {line}")
                else:
                    info_lines.append(f"  【警告】: 该组件没有实现代码！")

                # 添加分隔线
                info_lines.append(f"  " + "-" * 40)

        # ========== 提供所有组件ID列表（快速参考） ==========
        info_lines.append("\n" + "=" * 60)
        info_lines.append("【所有组件ID（逗号分隔，快速参考）】")
        info_lines.append("=" * 60)
        all_ids_str = ", ".join(sorted(self.all_component_ids))
        info_lines.append(all_ids_str)

        # ========== 按框架分组ID列表 ==========
        info_lines.append("\n" + "=" * 60)
        info_lines.append("【按框架分组的组件ID】")
        info_lines.append("=" * 60)
        for framework, comps in sorted(self.framework_components.items()):
            info_lines.append(f"\n▶ {framework}:")
            comps_str = ", ".join(sorted(comps))
            # 每行显示一定数量的ID，避免行过长
            if len(comps_str) > 100:
                for i in range(0, len(comps_str), 100):
                    info_lines.append(f"  {comps_str[i:i + 100]}...")
            else:
                info_lines.append(f"  {comps_str}")

        # ========== 组件使用统计（如果有历史记录） ==========
        if hasattr(self, 'component_performance_cache') and self.component_performance_cache:
            info_lines.append("\n" + "=" * 60)
            info_lines.append("【组件历史表现统计】")
            info_lines.append("=" * 60)

            # 找出使用过的组件
            used_components = []
            for comp_id, stats in self.component_performance_cache.items():
                if stats.get('usage_count', 0) > 0:
                    used_components.append((comp_id, stats))

            if used_components:
                # 按使用次数排序
                used_components.sort(key=lambda x: x[1]['usage_count'], reverse=True)

                for comp_id, stats in used_components[:10]:  # 显示前10个
                    usage = stats.get('usage_count', 0)
                    success = stats.get('success_count', 0)
                    success_rate = (success / usage * 100) if usage > 0 else 0
                    best_mse = stats.get('best_mse', float('inf'))

                    info_lines.append(f"\n  {comp_id}:")
                    info_lines.append(f"    使用次数: {usage}")
                    info_lines.append(f"    成功率: {success_rate:.1f}%")
                    if best_mse < float('inf'):
                        info_lines.append(f"    最佳MSE: {best_mse:.6f}")
            else:
                info_lines.append("\n  暂无组件使用历史")

        return '\n'.join(info_lines)

    def analyze_data_characteristics(self) -> Dict[str, Any]:
        """分析数据特征 - 修改为使用已处理的数据，添加序列统计特征"""
        try:
            # 首先尝试读取已处理的数据
            processed_data_path = f"{self.processed_data_path}/{self.dataset_config.name}_train.npy"

            characteristics = {
                "target_column": self.dataset_config.target_column,
                "dataset_name": self.dataset_config.name,
                "seq_len": self.dataset_config.seq_len,
                "pred_len": self.dataset_config.pred_len,
                "data_source": "unknown"
            }

            if os.path.exists(processed_data_path):
                # 加载已处理的数据
                train_data = np.load(processed_data_path)

                # 基础统计信息
                characteristics.update({
                    "row_count": int(len(train_data)),
                    "column_count": int(train_data.shape[1] if len(train_data.shape) > 1 else 1),
                    "missing_values": 0,  # 已处理数据通常没有缺失值
                    "missing_rate": 0.0,
                    "data_types": {"float32": int(train_data.shape[1] if len(train_data.shape) > 1 else 1)},
                    "numeric_columns": int(train_data.shape[1] if len(train_data.shape) > 1 else 1),
                    "categorical_columns": 0,
                    "data_source": "processed_npy"
                })

                # 提取目标列数据（假设目标列是最后一列）
                if train_data.shape[1] > 1:
                    target_data = train_data[:, -1]  # 假设目标列是最后一列
                else:
                    target_data = train_data.flatten()

                # 序列基本统计特征
                # 均值、方差、标准差
                mean_val = np.mean(target_data)
                var_val = np.var(target_data)
                std_val = np.std(target_data)

                # 最大值、最小值、范围
                max_val = np.max(target_data)
                min_val = np.min(target_data)
                range_val = max_val - min_val

                # 分位数
                q1 = np.percentile(target_data, 25)
                q2 = np.percentile(target_data, 50)  # 中位数
                q3 = np.percentile(target_data, 75)

                # 偏度和峰度（衡量分布形态）
                try:
                    from scipy import stats
                    skewness = float(stats.skew(target_data))
                    kurtosis = float(stats.kurtosis(target_data))
                except ImportError:
                    skewness = "scipy未安装"
                    kurtosis = "scipy未安装"

                # 趋势分析
                # 使用线性回归检测趋势强度
                try:
                    from sklearn.linear_model import LinearRegression
                    x = np.arange(len(target_data)).reshape(-1, 1)
                    y = target_data.reshape(-1, 1)
                    model = LinearRegression()
                    model.fit(x, y)
                    trend_coef = float(model.coef_[0][0])  # 趋势系数
                    trend_strength = abs(trend_coef) * len(target_data) / (max_val - min_val) if (
                                                                                                         max_val - min_val) != 0 else 0
                    trend_strength = min(trend_strength, 1.0)  # 归一化到[0,1]
                except:
                    trend_coef = 0
                    trend_strength = 0

                # 季节性检测（使用自相关函数）
                try:
                    from statsmodels.tsa.stattools import acf
                    # 计算自相关系数，检测可能的周期
                    acf_values = acf(target_data, nlags=min(len(target_data) // 2, 50), fft=True)
                    # 找到显著的峰值（排除lag=0）
                    significant_lags = []
                    for lag in range(1, len(acf_values)):
                        if acf_values[lag] > 0.3:  # 自相关系数阈值
                            significant_lags.append(lag)

                    # 检测是否存在明显的周期
                    if len(significant_lags) > 0:
                        # 寻找最小的显著lag作为潜在周期
                        potential_period = significant_lags[0]
                        seasonality_strength = acf_values[potential_period]
                    else:
                        potential_period = None
                        seasonality_strength = 0
                except:
                    potential_period = None
                    seasonality_strength = 0
                    acf_values = []

                # 平稳性检测（使用ADF检验）
                try:
                    from statsmodels.tsa.stattools import adfuller
                    adf_result = adfuller(target_data, autolag='AIC')
                    is_stationary = adf_result[1] < 0.05  # p值 < 0.05 认为是平稳的
                    adf_statistic = float(adf_result[0])
                    adf_pvalue = float(adf_result[1])
                except:
                    is_stationary = None
                    adf_statistic = None
                    adf_pvalue = None

                # 异常值检测（使用IQR方法）
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outliers = target_data[(target_data < lower_bound) | (target_data > upper_bound)]
                outlier_count = len(outliers)
                outlier_ratio = outlier_count / len(target_data) if len(target_data) > 0 else 0

                # 数据样本（取前100个数据点作为样本，如果序列太长）
                sample_size = min(100, len(target_data))
                if len(target_data) > 0:
                    # 均匀采样，确保覆盖整个序列
                    if len(target_data) > sample_size:
                        indices = np.linspace(0, len(target_data) - 1, sample_size, dtype=int)
                        data_sample = target_data[indices].tolist()
                    else:
                        data_sample = target_data.tolist()
                else:
                    data_sample = []

                # 添加所有统计特征
                characteristics.update({
                    # 基本统计量
                    "mean": float(mean_val),
                    "variance": float(var_val),
                    "std_deviation": float(std_val),
                    "max_value": float(max_val),
                    "min_value": float(min_val),
                    "range": float(range_val),
                    "median": float(q2),
                    "quartile_1": float(q1),
                    "quartile_3": float(q3),
                    "skewness": skewness,
                    "kurtosis": kurtosis,

                    # 趋势特征
                    "trend_coefficient": trend_coef,
                    "trend_strength": trend_strength,
                    "trend_direction": "上升" if trend_coef > 0 else "下降" if trend_coef < 0 else "无明显趋势",

                    # 季节性特征
                    "seasonality_detected": potential_period is not None,
                    "seasonality_period": int(potential_period) if potential_period else None,
                    "seasonality_strength": float(seasonality_strength),
                    "significant_lags": [int(lag) for lag in
                                         significant_lags[:5]] if 'significant_lags' in locals() else [],

                    # 平稳性特征
                    "is_stationary": bool(is_stationary) if is_stationary is not None else None,
                    "adf_statistic": adf_statistic,
                    "adf_pvalue": adf_pvalue,

                    # 异常值特征
                    "outlier_count": int(outlier_count),
                    "outlier_ratio": float(outlier_ratio),
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound),

                    # 数据样本
                    "data_sample": data_sample,
                    "data_sample_indices": list(range(len(data_sample))),
                })

            else:
                # 如果已处理数据不存在，返回基础信息
                characteristics.update({
                    "row_count": "未知",
                    "column_count": "未知",
                    "data_source": "config_only"
                })

            return characteristics

        except Exception as e:
            print(f"数据分析失败: {e}")
            return {
                "target_column": self.dataset_config.target_column,
                "dataset_name": self.dataset_config.name,
                "seq_len": self.dataset_config.seq_len,
                "pred_len": self.dataset_config.pred_len,
                "data_source": "error",
                "error": str(e)
            }

    def _get_performance_history_summary(self) -> str:
        """获取性能历史摘要"""
        if not self.performance_history:
            return "暂无历史性能记录，这是第一次尝试。"

        summary_lines = ["历史性能记录（最近3次）:"]

        for i, perf in enumerate(self.performance_history[-3:], 1):
            cycle = perf.get("cycle", "N/A")
            success = perf.get("execution_success", False)
            metrics = perf.get("metrics", {})

            if success and metrics:
                mse = metrics.get('mse', 'N/A')
                mae = metrics.get('mae', 'N/A')
                summary_lines.append(
                    f"{i}. 迭代{cycle}: MSE={mse:.6f if isinstance(mse, float) else mse}, MAE={mae:.6f if isinstance(mae, float) else mae}")
            else:
                summary_lines.append(f"{i}. 迭代{cycle}: 执行失败")

        if self.best_result:
            best_cycle = self.best_result.get("cycle", "N/A")
            best_mse = self.best_result.get("metrics", {}).get("mse", "N/A")
            summary_lines.append(
                f"\n最佳结果: 迭代{best_cycle}, MSE={best_mse:.6f if isinstance(best_mse, float) else best_mse}")

        return "\n".join(summary_lines)

    def _parse_interface_response_with_validation(self, response: str) -> List[str]:
        """解析接口响应并进行验证（修复：支持‘推荐组合:’并优先按该行解析）"""
        print("正在解析并验证API响应...")

        if not response:
            print("API响应为空，使用备选方案")
            return self._get_innovative_fallback_components()

        components: List[str] = []

        # ========== 方式1：优先查找“明确给出的组件列表行” ==========
        # 增加对“推荐组合:”的支持，避免误抓“优化建议”中的旧组件
        trigger_phrases = [
            "组件组合:", "组件选择:", "selected components:",
            "推荐组合:", "推荐组件:", "recommended components:",
            "推荐组合：", "组件组合：", "组件选择：",
            "【推荐组合】:", "【组件组合】:", "【推荐组件】:"  # 增加带方括号的版本
        ]

        lines = response.split("\n")
        for line in lines:
            low = line.lower()
            if any(tp.lower() in low for tp in trigger_phrases):
                # 取冒号后的部分（兼容中英文冒号）
                if ":" in line:
                    comps_str = line.split(":", 1)[1].strip()
                elif "：" in line:
                    comps_str = line.split("：", 1)[1].strip()
                else:
                    comps_str = line

                # 从这一行提取组件ID（只认组件库中存在的）
                for match in re.findall(r"[a-zA-Z][a-zA-Z0-9_]+", comps_str):
                    if match in self.component_dict and match not in components:
                        components.append(match)

                # 命中明确行就直接结束，不再全文扫描
                if components:
                    break

        # ========== 方式2：如果没有命中明确行，再做全文搜索（兜底） ==========
        if not components:
            print("未找到明确的组件列表标记（如'推荐组合:'），尝试在整个响应中搜索...")
            all_matches = re.findall(r"[a-zA-Z][a-zA-Z0-9_]+", response)
            for match in all_matches:
                if match in self.component_dict and match not in components:
                    components.append(match)
                    if len(components) >= 8:
                        break

        # ========== 方式3：组件不够就补齐 ==========
        if len(components) < 6:
            print(f"只找到{len(components)}个组件，使用智能备选补充...")
            components = self._get_smart_fallback_components(components)

        # ========== 校验有效性 ==========
        valid_components = []
        for comp_id in components:
            if comp_id in self.component_dict:
                valid_components.append(comp_id)
            else:
                print(f"警告: 组件ID '{comp_id}' 不在组件库中")

        if len(valid_components) < 6:
            print(f"有效组件太少({len(valid_components)}个)，使用创新备选方案")
            return self._get_innovative_fallback_components()

        print(f"成功解析到{len(valid_components)}个有效组件")
        return valid_components[:12]

    def _ensure_component_categories(self, components: List[str]) -> List[str]:
        """确保包含必要的组件类别"""
        required_categories = {
            'data_preprocessing': '数据预处理',
            'input_interface': '输入接口',
            'backbone': '主干网络',
            'output_head': '输出头',
            'loss_function': '损失函数'
        }

        # 检查当前组件覆盖的类别
        covered_categories = set()
        for comp_id in components:
            component = self.component_dict.get(comp_id, {})
            category = component.get('category', 'unknown')
            covered_categories.add(category)

        # 补充缺失的必要类别
        new_components = components.copy()
        for required_cat, desc in required_categories.items():
            if required_cat not in covered_categories:
                # 寻找该类别的组件
                candidates = [cid for cid in self.category_components.get(required_cat, [])
                              if cid not in new_components]
                if candidates:
                    # 优先选择简单的、兼容性好的组件
                    selected = candidates[0]  # 取第一个
                    new_components.append(selected)
                    print(f"补充缺失的{desc}类别组件: {selected}")
                    covered_categories.add(required_cat)

        return new_components

    def _extract_reasoning_from_response(self, response: str) -> str:
        """从API响应中提取选择理由"""
        lines = response.split('\n')
        reasoning_lines = []

        for i, line in enumerate(lines):
            if '选择理由:' in line or '选择原因:' in line or 'reasoning:' in line.lower():
                # 提取理由部分
                for j in range(i, min(i + 5, len(lines))):
                    reasoning_lines.append(lines[j])
                break

        return '\n'.join(reasoning_lines) if reasoning_lines else "未提供详细理由"

    def _get_frameworks_of_components(self, components: List[str]) -> List[str]:
        """获取组件所属的框架列表"""
        frameworks = set()
        for comp_id in components:
            component = self.component_dict.get(comp_id, {})
            framework = component.get('framework', 'Unknown')
            frameworks.add(framework)
        return list(frameworks)

    def _get_smart_fallback_components(self, existing_components: List[str]) -> List[str]:
        """智能备选组件补充"""
        print("使用智能备选补充组件...")

        # 获取现有组件的类别和框架
        existing_categories = set()
        existing_frameworks = set()

        for comp_id in existing_components:
            component = self.component_dict.get(comp_id, {})
            existing_categories.add(component.get('category', 'unknown'))
            existing_frameworks.add(component.get('framework', 'Unknown'))

        # 需要的基本类别
        required_categories = ['data_preprocessing', 'input_interface', 'feature_processor',
                               'backbone', 'output_head', 'loss_function', 'training_strategy', 'inference']

        # 确保每个必要类别都有组件
        new_components = existing_components.copy()

        for category in required_categories:
            if category not in existing_categories:
                # 找出该类别的组件
                category_comps = self.category_components.get(category, [])
                if category_comps:
                    # 优先选择新框架的组件
                    candidates = []
                    for comp_id in category_comps:
                        if comp_id not in new_components:
                            component = self.component_dict.get(comp_id, {})
                            framework = component.get('framework', 'Unknown')
                            if framework not in existing_frameworks:
                                candidates.insert(0, comp_id)  # 新框架优先
                            else:
                                candidates.append(comp_id)

                    if candidates:
                        selected = candidates[0]
                        new_components.append(selected)
                        existing_categories.add(category)
                        existing_frameworks.add(self.component_dict.get(selected, {}).get('framework', 'Unknown'))
                        print(f"补充{category}类别组件: {selected}")

        # 确保至少8个组件
        if len(new_components) < 8:
            needed = 8 - len(new_components)
            print(f"需要额外补充{needed}个组件")

            # 随机选择一些不在当前列表中的组件
            all_comps = [cid for cid in self.all_component_ids if cid not in new_components]
            if all_comps:
                additional = random.sample(all_comps, min(needed, len(all_comps)))
                new_components.extend(additional)
                print(f"随机补充组件: {', '.join(additional)}")

        return new_components

    def _get_innovative_fallback_components(self) -> List[str]:
        """创新备选组件组合"""
        print("使用创新备选组件组合...")

        # 确保包含所有必要类别
        required_categories = ['data_preprocessing', 'input_interface', 'feature_processor',
                               'backbone', 'output_head', 'loss_function', 'training_strategy', 'inference']

        selected_components = []
        selected_frameworks = set()

        for category in required_categories:
            # 从该类别中选择组件
            category_comps = self.category_components.get(category, [])
            if category_comps:
                # 优先选择新框架的组件
                candidates = []
                for comp_id in category_comps:
                    if comp_id not in selected_components:
                        component = self.component_dict.get(comp_id, {})
                        framework = component.get('framework', 'Unknown')
                        # 给新框架更高分数
                        score = 2 if framework not in selected_frameworks else 1
                        candidates.append((comp_id, score, framework))

                if candidates:
                    candidates.sort(key=lambda x: x[1], reverse=True)
                    selected = candidates[0][0]
                    selected_components.append(selected)
                    selected_frameworks.add(candidates[0][2])
                    print(f"选择{category}类别组件: {selected} (框架: {candidates[0][2]})")

        return selected_components[:12]

    # def _build_improvement_prompt(self, current_components: List[str],
    #                               execution_result: Dict[str, Any],
    #                               metrics: Dict[str, float]) -> str:
    #     """
    #     构建增量改进的提示词 - 统一使用R²作为性能度量标准
    #     """
    #     # 获取当前组件详细信息
    #     current_components_info = []
    #     for comp_id in current_components:
    #         component = self.component_dict.get(comp_id, {})
    #         current_components_info.append({
    #             "id": comp_id,
    #             "name": component.get('name', comp_id),
    #             "category": component.get('category', 'unknown'),
    #             "framework": component.get('framework', 'Unknown'),
    #             "description": component.get('description', '无描述')[:100] + "..." if len(
    #                 component.get('description', '')) > 100 else component.get('description', '无描述')
    #         })
    #
    #     # 分析当前组件的框架多样性
    #     frameworks_used = set()
    #     framework_categories = {}
    #     for comp_info in current_components_info:
    #         framework = comp_info['framework']
    #         category = comp_info['category']
    #         frameworks_used.add(framework)
    #         if framework not in framework_categories:
    #             framework_categories[framework] = []
    #         framework_categories[framework].append(category)
    #
    #     diversity_analysis = self._analyze_framework_diversity(frameworks_used, framework_categories)
    #
    #     # 获取组件历史表现 - 统一使用R²
    #     component_history = []
    #     high_performance_components = []  # 识别高表现组件
    #     for comp_id in current_components:
    #         stats = self.component_performance_cache.get(comp_id, {})
    #         usage_count = stats.get('usage_count', 0)
    #         success_count = stats.get('success_count', 0)
    #
    #         history_str = f"使用{usage_count}次"
    #         if usage_count > 0:
    #             success_rate = success_count / usage_count
    #             history_str += f"，成功率{success_rate:.1%}"
    #
    #             # 统一使用平均R²（跨数据集标准化指标）
    #             avg_r2 = stats.get('avg_r2', float('-inf'))
    #             if avg_r2 > float('-inf'):
    #                 history_str += f"，平均R²: {avg_r2:.4f}"
    #
    #                 # 根据R²判断性能水平（R²是跨数据集可比的）
    #                 if avg_r2 > 0.8:
    #                     performance_level = "优秀"
    #                 elif avg_r2 > 0.5:
    #                     performance_level = "良好"
    #                 elif avg_r2 > 0.2:
    #                     performance_level = "一般"
    #                 else:
    #                     performance_level = "较差"
    #
    #                 history_str += f" ({performance_level})"
    #
    #                 # 标记高表现组件（R²>0.8且使用次数>2）
    #                 if avg_r2 > 0.8 and usage_count > 2:
    #                     high_performance_components.append(comp_id)
    #                     history_str += " (⭐ 稳定高表现)"
    #
    #         component_history.append(f"- {comp_id}: {history_str}")
    #
    #     # 分析失败原因（如果失败）
    #     failure_analysis = ""
    #     if not execution_result.get("success", False):
    #         error_details = self._get_error_details(execution_result)
    #         failure_analysis = self._analyze_failure_reason(error_details, current_components)
    #         if failure_analysis:
    #             failure_analysis = f"【失败原因分析】: {failure_analysis}"
    #
    #     # 获取详细的组件库信息
    #     detailed_components_info = self._get_detailed_components_info()
    #
    #     # 获取数据配置信息
    #     config = self.dataset_config
    #     task_description = config.task_description
    #     n_features = config.n_features
    #     dataset_name = config.name
    #
    #     # 从metrics中提取R²（如果是第一次执行可能没有）
    #     current_r2 = metrics.get('r2', None) if metrics else None
    #
    #     # R²基准判断
    #     r2_benchmark = ""
    #     if current_r2 is not None:
    #         if current_r2 > 0.8:
    #             r2_benchmark = "优秀 (R² > 0.8) - 模型解释了80%以上的方差，效果很好"
    #         elif current_r2 > 0.5:
    #             r2_benchmark = "良好 (0.5 < R² ≤ 0.8) - 模型解释了50%-80%的方差，效果不错"
    #         elif current_r2 > 0.2:
    #             r2_benchmark = "一般 (0.2 < R² ≤ 0.5) - 模型解释了20%-50%的方差，有改进空间"
    #         elif current_r2 > 0:
    #             r2_benchmark = "较差 (0 < R² ≤ 0.2) - 模型解释力不足，需要大幅改进"
    #         else:
    #             r2_benchmark = "很差 (R² ≤ 0) - 模型不如简单均值预测，必须改进"
    #
    #     # 构建提示词
    #     prompt = f"""
    # ============================================
    # 任务：基于历史表现进行组件优化推荐
    # ============================================
    #
    # 【重要提示】：
    # 1. 你必须从以下组件库中选择组件
    # 2. 不能使用组件库以外的任何组件
    # 3. 每个组件ID必须完全匹配组件库中的组件
    #
    # 【数据集核心信息】:
    # - 数据集: {dataset_name}
    # - 任务描述: {task_description}
    # - 特征数量: {n_features if n_features else '未知'}
    # - 目标变量: {config.target_column}
    # - 序列配置: {config.seq_len}历史 → {config.pred_len}预测
    # - 优化周期: 第{self.current_optimization_cycle}次迭代
    # - 执行状态: {'✓ 成功' if execution_result.get('success', False) else '✗ 失败'}
    #
    # {failure_analysis}
    #
    # 【当前性能指标 - 统一使用R²度量】:
    # """
    #
    #     if metrics:
    #         # 优先显示R²，其他指标作为辅助
    #         if 'r2' in metrics:
    #             prompt += f"\n📊 R² (决定系数): {metrics['r2']:.6f}"
    #             prompt += f"\n   【评估】: {r2_benchmark}"
    #
    #         # 显示其他指标作为辅助（但不作为主要判断依据）
    #         auxiliary_metrics = []
    #         for metric_name, value in metrics.items():
    #             if metric_name != 'r2' and isinstance(value, float):
    #                 auxiliary_metrics.append(f"{metric_name.upper()}: {value:.6f}")
    #
    #         if auxiliary_metrics:
    #             prompt += f"\n\n【辅助指标】: {', '.join(auxiliary_metrics)}"
    #     else:
    #         prompt += "\n- 无有效指标\n"
    #
    #     prompt += f"""
    # ============================================
    # 【当前组件组合 ({len(current_components)}个) - 框架多样性分析】
    # ============================================
    # {diversity_analysis}
    #
    # 【当前使用的框架】:
    # {', '.join(frameworks_used) if frameworks_used else '无'}
    #
    # 【各框架负责的组件类别】:
    # """
    #
    #     for framework, categories in framework_categories.items():
    #         prompt += f"\n  {framework}: {', '.join(categories)}"
    #
    #     prompt += f"""
    #
    # ============================================
    # 【当前组件详细信息】
    # ============================================
    # """
    #
    #     for i, comp_info in enumerate(current_components_info, 1):
    #         prompt += f"\n{i}. {comp_info['id']} ({comp_info['name']})"
    #         prompt += f"\n   框架: {comp_info['framework']}"
    #         prompt += f"\n   类别: {comp_info['category']}"
    #         prompt += f"\n   描述: {comp_info['description']}"
    #
    #     prompt += f"""
    #
    # ============================================
    # 【组件历史表现 - 统一使用R²度量】
    # ============================================
    # {chr(10).join(component_history)}
    #
    # ============================================
    # 【整体性能历史（最近5次迭代）- 按R²排序】
    # ============================================
    # """
    #
    #     if self.performance_history:
    #         # 按R²降序排序
    #         valid_performances = []
    #         for perf in self.performance_history:
    #             if perf.get("execution_success", False):
    #                 perf_metrics = perf.get("metrics", {})
    #                 r2 = perf_metrics.get('r2', float('-inf'))
    #                 if r2 > float('-inf'):
    #                     valid_performances.append((r2, perf))
    #
    #         # 显示最佳R²
    #         if valid_performances:
    #             valid_performances.sort(reverse=True)  # 按R²降序
    #             best_r2, best_perf = valid_performances[0]
    #             best_cycle = best_perf.get("cycle", "N/A")
    #             prompt += f"\n🏆 历史最佳R²: {best_r2:.6f} (迭代{best_cycle})"
    #
    #         # 显示最近5次迭代
    #         recent_history = self.performance_history[-5:] if len(
    #             self.performance_history) > 5 else self.performance_history
    #         for i, perf in enumerate(recent_history, 1):
    #             cycle = perf.get("cycle", "N/A")
    #             success = perf.get("execution_success", False)
    #             perf_metrics = perf.get("metrics", {})
    #
    #             if success and perf_metrics:
    #                 r2 = perf_metrics.get('r2', 'N/A')
    #                 if isinstance(r2, float):
    #                     r2_str = f"{r2:.6f}"
    #                     # R²评级
    #                     if r2 > 0.8:
    #                         level = "优秀"
    #                     elif r2 > 0.5:
    #                         level = "良好"
    #                     elif r2 > 0.2:
    #                         level = "一般"
    #                     else:
    #                         level = "较差"
    #                     prompt += f"\n{i}. 迭代{cycle}: ✓ 成功, R²={r2_str} ({level})"
    #                 else:
    #                     prompt += f"\n{i}. 迭代{cycle}: ✓ 成功, 但无R²指标"
    #             else:
    #                 prompt += f"\n{i}. 迭代{cycle}: ✗ 失败"
    #     else:
    #         prompt += "\n暂无历史记录"
    #
    #     if self.best_result:
    #         best_cycle = self.best_result.get("cycle", "N/A")
    #         best_metrics = self.best_result.get("metrics", {})
    #         best_r2 = best_metrics.get('r2', 'N/A')
    #         if isinstance(best_r2, float):
    #             best_r2_str = f"{best_r2:.6f}"
    #         else:
    #             best_r2_str = str(best_r2)
    #         prompt += f"\n\n📈 历史最佳R²记录: {best_r2_str} (迭代{best_cycle})"
    #
    #     prompt += f"""
    #
    # ============================================
    # 【详细组件库信息】
    # ============================================
    # {detailed_components_info}
    #
    # ============================================
    # 【核心优化原则 - 基于R²的决策框架】
    # ============================================
    #
    # ⚠️ 关键约束：
    # 1. 【保守替换】每次最多替换 1-2 个组件，保持整体架构稳定性
    # 2. 【框架多样性】必须保留当前多框架组合的优势，至少保持 {len(frameworks_used)} 个不同框架
    # 3. 【稳定组件保留】标记为"⭐ 稳定高表现"(R²>0.8)的组件原则上必须保留
    # 4. 【渐进改进】避免激进的重构，每次只做最小必要改动
    #
    # ============================================
    # 【基于R²的优化决策逻辑】
    # ============================================
    #
    # 请根据当前R²水平决定优化策略：
    #
    # 📊 R² > 0.8 (优秀)
    #    - 策略：微调优化
    #    - 改动：最多替换1个组件
    #    - 目标：探索潜在的小幅提升，保持稳定性优先
    #
    # 📊 0.5 < R² ≤ 0.8 (良好)
    #    - 策略：针对性改进
    #    - 改动：可替换1-2个组件
    #    - 目标：识别瓶颈组件，提升解释力到0.8以上
    #
    # 📊 0.2 < R² ≤ 0.5 (一般)
    #    - 策略：重点突破
    #    - 改动：可替换2个组件，考虑引入新框架
    #    - 目标：大幅提升核心建模能力
    #
    # 📊 R² ≤ 0.2 (较差)
    #    - 策略：重构关键部分
    #    - 改动：可替换2个核心组件（主干网络、输入接口等）
    #    - 目标：彻底改变建模方式，突破性能瓶颈
    #
    # ===========================================
    # 【基于任务和特征的优化目标】
    # ===========================================
    #
    # 请根据以下信息提供优化建议：
    #
    # 1. 【任务适配】针对"{task_description}"任务：
    #    - 分析当前组件是否适合该任务类型
    #    - 基于R²判断适配程度
    #    - 如果R²低，优先替换主干网络
    #
    # 2. 【特征适配】针对{n_features if n_features else '未知'}个特征：
    #    - 评估当前特征处理组件的充分性
    #    - 如需改进，最多建议替换1个特征相关组件
    #
    # 3. 【执行状态指导】:
    # """
    #
    #     # 根据执行结果和R²添加不同的优化建议
    #     if not execution_result.get("success", False):
    #         prompt += """
    #    - **如果执行失败**：
    #      • 精确诊断：定位导致失败的单一组件（通常是尺寸不匹配或类型错误）
    #      • 最小化修复：只替换那个导致失败的组件，其余全部保留
    #      • 稳定替代：选择同类别、同框架的稳定替代品
    #      • 框架一致：尽量保持被替换组件的框架不变，避免引入新框架
    # """
    #     elif current_r2 is not None:
    #         if current_r2 > 0.8:
    #             prompt += """
    #    - **R²优秀 (>0.8)**：
    #      • 微调策略：最多替换1个组件进行探索
    #      • 保留核心：所有⭐组件和主干网络保持不变
    #      • 实验对象：替换非核心组件（如训练策略、损失函数）
    #      • 风险控制：如果新组合R²下降超过0.05，立即回退
    # """
    #         elif current_r2 > 0.5:
    #             prompt += """
    #    - **R²良好 (0.5-0.8)**：
    #      • 针对性改进：识别可能成为瓶颈的1-2个组件
    #      • 优先考虑：主干网络、输入接口等核心组件
    #      • 保持优势：保留⭐组件和表现良好的组件
    #      • 目标：将R²提升到0.8以上
    # """
    #         elif current_r2 > 0.2:
    #             prompt += """
    #    - **R²一般 (0.2-0.5)**：
    #      • 重点突破：替换2个核心组件（如主干网络和特征处理器）
    #      • 框架升级：考虑专门处理此类任务的新框架
    #      • 多样性保护：保留至少2个原有框架，保持多样性
    #      • 目标：R²提升0.2以上
    # """
    #         else:
    #             prompt += """
    #    - **R²较差 (≤0.2)**：
    #      • 重构策略：替换2个最重要的核心组件
    #      • 框架革新：考虑完全不同的建模范式
    #      • 全盘检查：评估所有组件的适用性
    #      • 目标：R²翻倍或达到0.5以上
    # """
    #     else:
    #         prompt += """
    #    - **执行成功但无R²指标**：
    #      • 检查输出相关组件（输出头、损失函数）
    #      • 最多替换1个输出相关组件来修复评估问题
    #      • 保持其他所有组件不变
    # """
    #
    #     prompt += f"""
    # 4. 【框架多样性保护】：
    #    - 当前组合使用了 {len(frameworks_used)} 个框架 ({', '.join(frameworks_used)})
    #    - 替换组件时，优先考虑：
    #      a) 替换到已有框架（保持框架数量）
    #      b) 如果必须引入新框架，最多引入1个新框架，同时保持至少3个原有框架
    #    - 避免只使用1-2个框架的组合，这会损失多样性带来的鲁棒性
    #
    # 5. 【R²改进目标】：
    #    - 根据当前R²水平设定合理目标
    #    - 优秀水平：保持稳定，探索±0.02改进
    #    - 良好水平：目标提升0.1-0.2
    #    - 一般水平：目标提升0.2-0.3
    #    - 较差水平：目标提升0.3以上
    #
    # ============================================
    # 【输出格式要求】
    # ============================================
    #
    # 请严格按照以下格式返回：
    #
    # 【任务分析】: [针对"{task_description}"任务的分析，50字内]
    # 【特征分析】: [针对{n_features if n_features else '未知'}个特征的分析，50字内]
    #
    # 【当前R²评估】: [当前R²={current_r2 if current_r2 else '未知'}，属于什么水平，需要什么程度的改进]
    #
    # 【当前组合评估】: [评估当前组合的优势和待改进点，强调其框架多样性价值]
    #
    # 【优化建议】:
    # 1. [保留哪些组件，为什么 - 至少说明保留所有⭐组件和框架多样性价值]
    # 2. [替换哪些组件，为什么 - 最多2个，说明替换的精确理由，以及与R²改进目标的关联]
    # 3. [新增哪些组件，为什么 - 最多1个，说明新增的必要性]
    #
    # 【推荐组合】: [组件ID1], [组件ID2], [组件ID3], [组件ID4], [组件ID5], [组件ID6], [组件ID7], [组件ID8]
    #
    # 【框架多样性分析】: [说明新组合使用了哪些框架，是否保持了多样性优势]
    # 【改动统计】: [共替换_X_个组件，新增_Y_个组件，总改动_Z_个]
    #
    # 【R²改进预期】: [基于当前R²水平，预期新组合能达到的R²范围，如"从0.65提升到0.70-0.75"]
    #
    # ============================================
    # 【示例输出 - 基于R²的决策】
    # ============================================
    #
    # 【任务分析】: 电力负荷预测需要捕捉日周期和周周期，当前组合基本覆盖
    # 【特征分析】: 321个特征当前只用简单聚合，处理不够充分
    #
    # 【当前R²评估】: 当前R²=0.62属于良好水平，需要针对性提升到0.8以上
    #
    # 【当前组合评估】: 组合使用PyTorch、TimesNet、LightTS三个框架，多样性好；预处理和输入组件稳定高表现(R²>0.8)；但主干网络处理多周期能力不足限制R²
    #
    # 【优化建议】:
    # 1. 保留所有⭐组件（dp_standard_scaler, in_patch_embedding）和框架多样性基础
    # 2. 替换主干网络从bb_timesnet_basic到bb_timesnet_multiscale（同框架升级），增强多周期捕捉能力，预计提升R² 0.1-0.15
    # 3. 新增特征处理器fe_lightTS_period提取周期特征，补充主干网络能力
    #
    # 【推荐组合】: dp_standard_scaler, in_patch_embedding, fe_lightTS_period, bb_timesnet_multiscale, oh_linear_projection, lf_huber, ts_adamw, inf_direct_multi
    #
    # 【框架多样性分析】: 新组合继续使用PyTorch、TimesNet、LightTS三个框架，通过fe_lightTS_period增强了LightTS框架的作用，多样性优势保持
    # 【改动统计】: 共替换_1_个组件，新增_1_个组件，总改动_2_个
    #
    # 【R²改进预期】: 预期R²从0.62提升到0.72-0.78，接近优秀水平
    # """
    #
    #     return prompt
    # def _build_improvement_prompt(self, current_components: List[str],
    #                               execution_result: Dict[str, Any],
    #                               metrics: Dict[str, float]) -> str:
    #     """
    #     构建增量改进的提示词 - 支持多种优化策略
    #     """
    #     # 获取当前组件详细信息
    #     current_components_info = []
    #     component_details = {}
    #     for comp_id in current_components:
    #         component = self.component_dict.get(comp_id, {})
    #         component_details[comp_id] = component
    #         current_components_info.append({
    #             "id": comp_id,
    #             "name": component.get('name', comp_id),
    #             "category": component.get('category', 'unknown'),
    #             "framework": component.get('framework', 'Unknown'),
    #             "requires": component.get('compatibility_rules', {}).get('requires', []),
    #             "provides": component.get('compatibility_rules', {}).get('provides', []),
    #             "compatible_with": component.get('compatibility_rules', {}).get('compatible_with', []),
    #             "description": component.get('description', '无描述')[:100] + "..." if len(
    #                 component.get('description', '')) > 100 else component.get('description', '无描述')
    #         })
    #
    #     # 分析当前组件的框架多样性
    #     frameworks_used = set()
    #     framework_categories = {}
    #     for comp_info in current_components_info:
    #         framework = comp_info['framework']
    #         category = comp_info['category']
    #         frameworks_used.add(framework)
    #         if framework not in framework_categories:
    #             framework_categories[framework] = []
    #         framework_categories[framework].append(category)
    #
    #     # 识别 dp 和 oh 组件
    #     dp_component = next((comp for comp in current_components_info if comp['category'] == 'data_preprocessing'),
    #                         None)
    #     oh_component = next((comp for comp in current_components_info if comp['category'] == 'output_head'), None)
    #
    #     # 识别骨干网络组件
    #     bb_components = [comp for comp in current_components_info if comp['category'] == 'backbone_core']
    #     in_components = [comp for comp in current_components_info if comp['category'] == 'input_interface']
    #     fe_components = [comp for comp in current_components_info if comp['category'] == 'feature_processor']
    #
    #     dp_oh_frameworks = set()
    #     if dp_component:
    #         dp_oh_frameworks.add(dp_component['framework'])
    #     if oh_component:
    #         dp_oh_frameworks.add(oh_component['framework'])
    #
    #     diversity_analysis = self._analyze_framework_diversity(frameworks_used, framework_categories)
    #
    #     # 获取当前R²
    #     current_r2 = metrics.get('r2', None) if metrics else None
    #
    #     # 构建提示词
    #     prompt = f"""
    # ============================================
    # 任务：基于组件依赖关系的智能优化
    # ============================================
    #
    # 【数据集核心信息】:
    # - 数据集: {self.dataset_config.name}
    # - 任务描述: {self.dataset_config.task_description}
    # - 特征数量: {self.dataset_config.n_features}
    # - 目标变量: {self.dataset_config.target_column}
    # - 当前R²: {current_r2 if current_r2 else 'N/A'}
    #
    # ============================================
    # 【当前组件组合分析】
    # ============================================
    # 当前组合 ({len(current_components)}个):
    # {', '.join(current_components)}
    #
    # 【框架使用情况】:
    # {', '.join(frameworks_used) if frameworks_used else '无'}
    #
    # 【关键组件识别】:
    # - 数据预处理 (dp): {dp_component['id'] if dp_component else '未识别'}
    # - 输出头 (oh): {oh_component['id'] if oh_component else '未识别'}
    # - 骨干网络 (bb): {', '.join([c['id'] for c in bb_components]) if bb_components else '未识别'}
    #
    # ============================================
    # 【基于R²的优化策略选择】
    # ============================================
    # 当前R²: {current_r2 if current_r2 else '未知'}
    #
    # 请根据R²水平选择优化策略：
    #
    # 📊 R² > 0.8 (优秀)
    #    - 【策略1: 独立组件替换】替换1个非核心组件
    #    - 改动最小，保持稳定性
    #
    # 📊 0.5 ≤ R² < 0.8 (良好)
    #    - 【策略2: 两框架融合】替换或新增1-2个组件，引入新框架能力
    #    - 保持核心链不变，融合特定能力
    #
    # 📊 0.2 ≤ R² < 0.5 (一般)
    #    - 【策略3: 两bb融合】新增1个骨干网络，与原骨干并行
    #    - 增加建模能力，风险可控
    #
    # 📊 R² < 0.2 (较差)
    #    - 【策略4: 完整链替换】替换核心处理链 (in+fe+bb)
    #    - 彻底改变建模方式
    #
    # ============================================
    # 【可用的优化操作类型】
    # ============================================
    #
    # 1. 【独立组件替换】 - 低风险
    #    - 只替换1个独立组件（dp、lf、ts、inf）
    #    - 不涉及核心链改动
    #    - 示例: dp_itr_01 → dp_tsn_01
    #
    # 2. 【两框架融合】 - 中低风险
    #    - 替换1个核心组件（fe 或 bb）到新框架
    #    - 保持其他组件不变
    #    - 示例: bb_itr_01 → bb_tsn_01
    #
    # 3. 【两bb融合】 - 中风险
    #    - 新增1个骨干网络，与原骨干并行
    #    - 需要添加融合层
    #    - 示例: in_itr_01 + fe_itr_01 + [bb_itr_01, bb_tsn_01] + oh_itr_01
    #
    # 4. 【完整链替换】 - 高风险
    #    - 替换整个核心链 (in+fe+bb) 到新框架
    #    - 需要确保接口完全兼容
    #    - 示例: in_itr_01+fe_itr_01+bb_itr_01 → in_tsn_01+fe_tsn_01+bb_tsn_01
    #
    # ============================================
    # 【优化建议生成要求】
    # ============================================
    #
    # 请根据当前R²水平和组件分析，生成优化建议：
    #
    # 1. 【策略选择】说明选择哪种优化策略及其理由
    #
    # 2. 【具体操作】详细说明：
    #    - 保留哪些组件
    #    - 替换/新增哪些组件
    #    - 如果是两bb融合，需要说明如何融合
    #
    # 3. 【风险控制】说明如何确保新组合的兼容性
    #
    # 4. 【预期效果】基于当前R²，预期提升多少
    #
    # ============================================
    # 【输出格式要求】
    # ============================================
    #
    # 【R²分析】: [当前R²水平分析]
    #
    # 【策略选择】: [选择的优化策略及理由]
    #
    # 【优化建议】:
    # 1. 保留组件: [列表]
    # 2. 替换组件: [列表] (如果是两bb融合，说明新增的bb)
    # 3. 融合方式: [如果是两bb融合，说明融合方法]
    #
    # 【推荐组合】: [组件ID1], [组件ID2], [组件ID3], [组件ID4], [组件ID5], [组件ID6], [组件ID7], [组件ID8]
    #
    # 【改动分析】:
    # - 改动类型: [独立替换/两框架融合/两bb融合/链替换]
    # - 改动组件数: [X个]
    # - 预期R²提升: [目标范围]
    # """
    #     return prompt

    # def _build_improvement_prompt(self, current_components: List[str],
    #                                   execution_result: Dict[str, Any],
    #                                   metrics: Dict[str, float]) -> str:
    #         """
    #         构建增量改进的提示词 - 支持多种优化策略
    #         """
    #         # 获取当前组件详细信息
    #         current_components_info = []
    #         component_details = {}
    #         for comp_id in current_components:
    #             component = self.component_dict.get(comp_id, {})
    #             component_details[comp_id] = component
    #             current_components_info.append({
    #                 "id": comp_id,
    #                 "name": component.get('name', comp_id),
    #                 "category": component.get('category', 'unknown'),
    #                 "framework": component.get('framework', 'Unknown'),
    #                 "requires": component.get('compatibility_rules', {}).get('requires', []),
    #                 "provides": component.get('compatibility_rules', {}).get('provides', []),
    #                 "compatible_with": component.get('compatibility_rules', {}).get('compatible_with', []),
    #                 "description": component.get('description', '无描述')[:100] + "..." if len(
    #                     component.get('description', '')) > 100 else component.get('description', '无描述')
    #             })
    #
    #         # 分析当前组件的框架多样性
    #         frameworks_used = set()
    #         framework_categories = {}
    #         category_count = {}
    #
    #         for comp_info in current_components_info:
    #             framework = comp_info['framework']
    #             category = comp_info['category']
    #             frameworks_used.add(framework)
    #
    #             # 统计每个类别出现的次数
    #             if category not in category_count:
    #                 category_count[category] = 0
    #             category_count[category] += 1
    #
    #             if framework not in framework_categories:
    #                 framework_categories[framework] = []
    #             framework_categories[framework].append(category)
    #
    #         # 识别 dp 和 oh 组件
    #         dp_component = next((comp for comp in current_components_info if comp['category'] == 'data_preprocessing'),
    #                             None)
    #         oh_component = next((comp for comp in current_components_info if comp['category'] == 'output_head'), None)
    #
    #         # 识别各个类别的组件
    #         component_by_category = {
    #             'data_preprocessing': [comp for comp in current_components_info if
    #                                    comp['category'] == 'data_preprocessing'],
    #             'input_interface': [comp for comp in current_components_info if comp['category'] == 'input_interface'],
    #             'feature_processor': [comp for comp in current_components_info if
    #                                   comp['category'] == 'feature_processor'],
    #             'backbone_core': [comp for comp in current_components_info if comp['category'] == 'backbone_core'],
    #             'output_head': [comp for comp in current_components_info if comp['category'] == 'output_head'],
    #             'loss_function': [comp for comp in current_components_info if comp['category'] == 'loss_function'],
    #             'training_strategy': [comp for comp in current_components_info if
    #                                   comp['category'] == 'training_strategy'],
    #             'inference': [comp for comp in current_components_info if comp['category'] == 'inference']
    #         }
    #
    #         # 检查8个核心类别是否都有
    #         missing_categories = []
    #         for category in ['data_preprocessing', 'input_interface', 'feature_processor', 'backbone_core',
    #                          'output_head', 'loss_function', 'training_strategy', 'inference']:
    #             if not component_by_category[category]:
    #                 missing_categories.append(category)
    #
    #         dp_oh_frameworks = set()
    #         if dp_component:
    #             dp_oh_frameworks.add(dp_component['framework'])
    #         if oh_component:
    #             dp_oh_frameworks.add(oh_component['framework'])
    #
    #         diversity_analysis = self._analyze_framework_diversity(frameworks_used, framework_categories)
    #
    #         # 获取当前R²
    #         current_r2 = metrics.get('r2', None) if metrics else None
    #
    #         # 构建提示词
    #         prompt = f"""
    # ============================================================
    # 任务：基于组件依赖关系的智能优化
    # ============================================================
    #
    # 【数据集核心信息】:
    # - 数据集: {self.dataset_config.name}
    # - 任务描述: {self.dataset_config.task_description}
    # - 特征数量: {self.dataset_config.n_features}
    # - 目标变量: {self.dataset_config.target_column}
    # - 当前R²: {current_r2 if current_r2 else 'N/A'}
    #
    # ============================================================
    # 【当前组件组合分析】
    # ============================================================
    # 当前组合 ({len(current_components)}个):
    # {', '.join(current_components)}
    #
    # 【框架使用情况】:
    # {', '.join(frameworks_used) if frameworks_used else '无'}
    #
    # 【8个核心类别覆盖情况】:
    # - data_preprocessing (dp): {'✓' if component_by_category['data_preprocessing'] else '✗'} ({len(component_by_category['data_preprocessing'])}个)
    # - input_interface (in): {'✓' if component_by_category['input_interface'] else '✗'} ({len(component_by_category['input_interface'])}个)
    # - feature_processor (fe): {'✓' if component_by_category['feature_processor'] else '✗'} ({len(component_by_category['feature_processor'])}个)
    # - backbone_core (bb): {'✓' if component_by_category['backbone_core'] else '✗'} ({len(component_by_category['backbone_core'])}个)
    # - output_head (oh): {'✓' if component_by_category['output_head'] else '✗'} ({len(component_by_category['output_head'])}个)
    # - loss_function (lf): {'✓' if component_by_category['loss_function'] else '✗'} ({len(component_by_category['loss_function'])}个)
    # - training_strategy (ts): {'✓' if component_by_category['training_strategy'] else '✗'} ({len(component_by_category['training_strategy'])}个)
    # - inference (inf): {'✓' if component_by_category['inference'] else '✗'} ({len(component_by_category['inference'])}个)
    #
    # 【关键组件识别】:
    # - 数据预处理 (dp): {dp_component['id'] if dp_component else '未识别'}
    # - 输出头 (oh): {oh_component['id'] if oh_component else '未识别'}
    # - 骨干网络 (bb): {', '.join([c['id'] for c in component_by_category['backbone_core']]) if component_by_category['backbone_core'] else '未识别'}
    #
    # ============================================================
    # 【基于R²的优化策略选择】
    # ============================================================
    # 当前R²: {current_r2 if current_r2 else '未知'}
    #
    # 请根据R²水平选择优化策略：
    #
    # R² > 0.8 (优秀)
    #    - 【策略1: 独立组件替换】替换1个非核心组件
    #    - 改动最小，保持稳定性
    #    - 必须确保8个核心类别完整
    #
    # 0.5 ≤ R² < 0.8 (良好)
    #    - 【策略2: 两框架融合】替换或新增1-2个组件，引入新框架能力
    #    - 保持核心链不变，融合特定能力
    #    - 可以新增组件（如新增一个bb），但必须保留原有8个核心类别
    #
    # 0.2 ≤ R² < 0.5 (一般)
    #    - 【策略3: 双骨干融合】新增1个骨干网络，与原骨干并行
    #    - 增加建模能力，风险可控
    #    - 重要：新增bb组件后，总组件数变为9个，但8个核心类别仍然完整
    #
    # R² < 0.2 (较差)
    #    - 【策略4: 完整链替换】替换核心处理链 (in+fe+bb)
    #    - 彻底改变建模方式
    #    - 必须确保替换后8个核心类别完整
    #
    # ============================================================
    # 【可用的优化操作类型】
    # ============================================================
    #
    # 1. 【独立组件替换】 - 低风险
    #    - 只替换1个独立组件（dp、lf、ts、inf）
    #    - 不涉及核心链改动
    #    - 示例: dp_itr_01 → dp_tsn_01
    #    - 8个核心类别保持不变，数量不变
    #
    # 2. 【两框架融合】 - 中低风险
    #    - 替换1个核心组件（fe 或 bb）到新框架
    #    - 保持其他组件不变
    #    - 示例: bb_itr_01 → bb_tsn_01
    #    - 8个核心类别保持不变，数量不变
    #
    # 3. 【双骨干融合】 - 中风险
    #    - 新增1个骨干网络，与原骨干并行
    #    - 需要添加融合层处理两个骨干的输出
    #    - 示例: in_itr_01 + fe_itr_01 + [bb_itr_01, bb_tsn_01] + oh_itr_01
    #    - 重要：新增bb后，总组件数变为9个，但8个核心类别仍然完整
    #    - dp, in, fe, oh, lf, ts, inf 各1个，bb 变为2个
    #
    # 4. 【完整链替换】 - 高风险
    #    - 替换整个核心链 (in+fe+bb) 到新框架
    #    - 需要确保接口完全兼容
    #    - 示例: in_itr_01+fe_itr_01+bb_itr_01 → in_tsn_01+fe_tsn_01+bb_tsn_01
    #    - 8个核心类别保持不变，数量不变
    #
    # ============================================================
    # 【核心约束 - 必须严格遵守】
    # ============================================================
    #
    # 1. 【8类完整性】优化后的组件组合必须包含以下8个核心类别，每个至少1个：
    #    - data_preprocessing (dp)
    #    - input_interface (in)
    #    - feature_processor (fe)
    #    - backbone_core (bb)
    #    - output_head (oh)
    #    - loss_function (lf)
    #    - training_strategy (ts)
    #    - inference (inf)
    #
    # 2. 【允许扩展】可以增加组件，但不能减少核心类别：
    #    - 可以新增bb组件（双骨干融合）
    #    - 可以新增其他类别的组件
    #    - 但不能删除任何核心类别
    #
    # 3. 【标准化一致性】dp 和 oh 必须来自同一框架
    #
    # ============================================================
    # 【优化建议生成要求】
    # ============================================================
    #
    # 请根据当前R²水平和组件分析，生成优化建议：
    #
    # 1. 【策略选择】说明选择哪种优化策略及其理由
    #
    # 2. 【具体操作】详细说明：
    #    - 保留哪些组件
    #    - 替换/新增哪些组件
    #    - 如果是双骨干融合，需要说明如何融合两个bb的输出
    #
    # 3. 【完整性验证】验证8个核心类别是否完整：
    #    - 列出优化后的8个核心类别及其组件
    #    - 确认每个类别至少有一个组件
    #
    # 4. 【风险控制】说明如何确保新组合的兼容性
    #
    # 5. 【预期效果】基于当前R²，预期提升多少
    #
    # ============================================================
    # 【输出格式要求】
    # ============================================================
    #
    # 【R²分析】: [当前R²水平分析]
    #
    # 【策略选择】: [选择的优化策略及理由]
    #
    # 【优化建议】:
    # 1. 保留组件: [列表]
    # 2. 替换/新增组件: [列表] (如果是双骨干融合，说明新增的bb)
    # 3. 融合方式: [如果是双骨干融合，说明融合方法]
    #
    # 【8类完整性验证】:
    # - data_preprocessing: [组件ID]
    # - input_interface: [组件ID]
    # - feature_processor: [组件ID]
    # - backbone_core: [组件ID1, 组件ID2] (如果是双骨干)
    # - output_head: [组件ID]
    # - loss_function: [组件ID]
    # - training_strategy: [组件ID]
    # - inference: [组件ID]
    # (确认8个类别完整)
    #
    # 【推荐组合】: [组件ID1], [组件ID2], [组件ID3], [组件ID4], [组件ID5], [组件ID6], [组件ID7], [组件ID8], [组件ID9] (如果是双骨干)
    #
    # 【改动分析】:
    # - 改动类型: [独立替换/两框架融合/双骨干融合/链替换]
    # - 改动组件数: [X个]
    # - 新增组件数: [X个]
    # - 8类完整性: [是/否]
    # - 预期R²提升: [目标范围]
    # """
    #         return prompt
    #
    # def _analyze_fusion_opportunities(self, current_components_info):
    #     """分析两bb融合的机会"""
    #     analysis = "【两bb融合机会分析】\n"
    #
    #     # 找出当前的骨干网络
    #     current_bb = [c for c in current_components_info if c['category'] == 'backbone_core']
    #     if not current_bb:
    #         return analysis + "当前无骨干网络组件\n"
    #
    #     current_bb_ids = [c['id'] for c in current_bb]
    #     current_bb_frameworks = [c['framework'] for c in current_bb]
    #
    #     analysis += f"当前骨干网络: {', '.join(current_bb_ids)}\n"
    #     analysis += f"当前骨干框架: {', '.join(set(current_bb_frameworks))}\n\n"
    #
    #     # 查找可用的其他骨干网络
    #     available_bb = []
    #     for comp_id, comp in self.component_dict.items():
    #         if (comp.get('category') == 'backbone_core' and
    #                 comp.get('framework') not in current_bb_frameworks and
    #                 comp_id not in current_bb_ids):
    #             available_bb.append(f"{comp_id} ({comp.get('framework')})")
    #
    #     if available_bb:
    #         analysis += "可新增的骨干网络:\n"
    #         for bb in available_bb[:3]:  # 只显示前3个
    #             analysis += f"  - {bb}\n"
    #     else:
    #         analysis += "无可用的其他框架骨干网络\n"
    #
    #     return analysis
    #
    # def _suggest_fusion_strategy(self, current_r2, current_components):
    #     """根据R²推荐融合策略"""
    #     if current_r2 is None:
    #         return "独立组件替换"
    #
    #     if current_r2 > 0.8:
    #         return "独立组件替换"
    #     elif current_r2 >= 0.5:
    #         return "两框架融合"
    #     elif current_r2 >= 0.2:
    #         return "两bb融合"
    #     else:
    #         return "完整链替换"
    # #上面版本为   明确四种优化策略：独立替换、两框架融合、两bb融合、链替换
    def _build_improvement_prompt(self, current_components: List[str],
                                  execution_result: Dict[str, Any],
                                  metrics: Dict[str, float],
                                  history: List[Dict] = None) -> str:
        """
        构建增量改进的提示词 - LLM完全自主决策优化
        """
        # 如果没有提供history，则从self.performance_history获取
        if history is None and hasattr(self, 'performance_history'):
            history = self.performance_history

        # 获取当前组件详细信息 - 包含新增的格式字段
        current_components_info = []
        component_details = {}
        for comp_id in current_components:
            component = self.component_dict.get(comp_id, {})
            component_details[comp_id] = component
            current_components_info.append({
                "id": comp_id,
                "name": component.get('name', comp_id),
                "category": component.get('category', 'unknown'),
                "framework": component.get('framework', 'Unknown'),
                "output_format": component.get('output_format', 'unknown'),
                "output_shape": component.get('output_shape', []),
                "standardized_output": component.get('standardized_output', False),
                "paired_dp": component.get('paired_dp', []),
                "paired_oh": component.get('paired_oh', []),
                "needs_adapter": component.get('needs_adapter', False),
                "requires": component.get('compatibility_rules', {}).get('requires', []),
                "provides": component.get('compatibility_rules', {}).get('provides', []),
                "compatible_with": component.get('compatibility_rules', {}).get('compatible_with', []),
                "description": component.get('description', '无描述')[:500] if component.get('description') else '无描述'
            })

        # 分析当前组件的框架多样性
        frameworks_used = set()
        framework_categories = {}
        for comp_info in current_components_info:
            framework = comp_info['framework']
            category = comp_info['category']
            frameworks_used.add(framework)
            if framework not in framework_categories:
                framework_categories[framework] = []
            framework_categories[framework].append(category)

        # 识别 dp 和 oh 组件
        dp_component = next((comp for comp in current_components_info if comp['category'] == 'data_preprocessing'),
                            None)
        oh_component = next((comp for comp in current_components_info if comp['category'] == 'output_head'), None)

        # 识别骨干网络组件
        bb_components = [comp for comp in current_components_info if comp['category'] == 'backbone_core']

        # 获取当前R²
        current_r2 = metrics.get('r2', None) if metrics else None

        # 格式化历史记录
        history_text = ""
        if history and len(history) > 0:
            valid_performances = []
            for perf in history:
                if perf.get('execution_success', False):
                    perf_metrics = perf.get('metrics', {})
                    r2 = perf_metrics.get('r2')
                    if r2 is not None and isinstance(r2, (int, float)):
                        valid_performances.append((r2, perf))

            if valid_performances:
                valid_performances.sort(reverse=True, key=lambda x: x[0])
                best_r2, best_perf = valid_performances[0]
                best_cycle = best_perf.get('cycle', 'N/A')
                history_text += f"\n历史最佳R²: {best_r2:.6f} (迭代{best_cycle})\n"

            recent_history = history[-5:] if len(history) > 5 else history
            for i, perf in enumerate(recent_history, 1):
                cycle = perf.get('cycle', 'N/A')
                success = perf.get('execution_success', False)
                perf_metrics = perf.get('metrics', {})
                comps = perf.get('components', [])

                if success and perf_metrics:
                    r2 = perf_metrics.get('r2', 'N/A')
                    if isinstance(r2, float):
                        r2_str = f"{r2:.6f}"
                        if r2 > 0.8:
                            level = "优秀"
                        elif r2 > 0.5:
                            level = "良好"
                        elif r2 > 0.2:
                            level = "一般"
                        else:
                            level = "较差"
                        history_text += f"\n  {i}. 迭代{cycle}: 成功, R²={r2_str} ({level})\n"
                        comps_str = ', '.join(comps[:4])
                        if len(comps) > 4:
                            comps_str += "..."
                        history_text += f"     组件: {comps_str}\n"
                    else:
                        history_text += f"\n  {i}. 迭代{cycle}: 成功, 但无R²指标\n"
                else:
                    history_text += f"\n  {i}. 迭代{cycle}: 执行失败\n"
        else:
            history_text = "\n暂无历史记录，这是第一次尝试。\n"

        # ========== 先获取所有辅助方法的返回值 ==========
        data_chars = self._format_data_characteristics()

        # 格式化当前组件详情（包含格式信息）
        comps_info = ""
        for comp in current_components_info:
            comps_info += f"\n  [{comp['id']}] ({comp['framework']})\n"
            comps_info += f"    名称: {comp['name']}\n"
            comps_info += f"    类别: {comp['category']}\n"
            # 新增格式信息
            if comp.get('output_format'):
                comps_info += f"    输出格式: {comp['output_format']} (标准化: {'是' if comp['standardized_output'] else '否'})\n"
            if comp.get('paired_dp'):
                comps_info += f"    可配对的dp: {comp['paired_dp']}\n"
            if comp.get('paired_oh'):
                comps_info += f"    可配对的oh: {comp['paired_oh']}\n"
            if comp.get('needs_adapter'):
                comps_info += f"    需要适配器: 是\n"
            comps_info += f"    依赖: {comp['requires'] if comp['requires'] else '无'}\n"
            comps_info += f"    提供: {comp['provides'] if comp['provides'] else '无'}\n"
            comps_info += f"    兼容: {comp['compatible_with'] if comp['compatible_with'] else '无'}\n"
            comps_info += f"    描述: {comp['description']}\n"

        # 格式化框架类别分布
        framework_cats = ""
        for fw, cats in framework_categories.items():
            framework_cats += f"  - {fw}: {', '.join(cats)}\n"

        # ========== 获取完整组件库信息 ==========
        full_component_library = self._get_full_component_library_detailed()

        # ========== 获取适配器信息 ==========
        adapter_info = self._get_adapter_info()

        # ========== 获取标准格式定义 ==========
        standard_formats_info = self._get_standard_formats_info()

        # ========== 获取跨框架链路示例 ==========
        cross_chain_examples = self._get_cross_chain_examples()

        # ========== 安全构建 metrics_str ==========
        mse_val = metrics.get('mse', 'N/A')
        mse_str = f"{mse_val:.4f}" if isinstance(mse_val, (int, float)) else str(mse_val)
        rmse_val = metrics.get('rmse', 'N/A')
        rmse_str = f"{rmse_val:.4f}" if isinstance(rmse_val, (int, float)) else str(rmse_val)
        mae_val = metrics.get('mae', 'N/A')
        mae_str = f"{mae_val:.4f}" if isinstance(mae_val, (int, float)) else str(mae_val)
        mape_val = metrics.get('mape', 'N/A')
        mape_str = f"{mape_val:.2f}%" if isinstance(mape_val, (int, float)) else str(mape_val)
        smape_val = metrics.get('smape', 'N/A')
        smape_str = f"{smape_val:.2f}%" if isinstance(smape_val, (int, float)) else str(smape_val)
        bias_val = metrics.get('bias', 'N/A')
        bias_str = f"{bias_val:.4f}" if isinstance(bias_val, (int, float)) else str(bias_val)
        r2_str = f"{current_r2:.4f}" if current_r2 is not None and isinstance(current_r2, (int, float)) else 'N/A'

        metrics_str = f"""
            - R² (决定系数): {r2_str}
            - MSE: {mse_str}
            - RMSE: {rmse_str}
            - MAE: {mae_str}
            - MAPE: {mape_str}
            - SMAPE: {smape_str}
            - BIAS: {bias_str}
        """

        # 构建框架分布字符串
        frameworks_str = f"- 使用的框架: {', '.join(frameworks_used) if frameworks_used else '无'}\n- 各框架使用类别: \n{framework_cats}"

        # 构建关键组件字符串
        dp_str = dp_component['id'] if dp_component else '无'
        dp_framework_str = dp_component['framework'] if dp_component else 'N/A'
        dp_format = dp_component.get('output_format', 'N/A') if dp_component else 'N/A'
        dp_standardized = dp_component.get('standardized_output', False) if dp_component else False
        oh_str = oh_component['id'] if oh_component else '无'
        oh_framework_str = oh_component['framework'] if oh_component else 'N/A'

        consistency = '一致' if dp_component and oh_component and dp_component['framework'] == oh_component[
            'framework'] else '不一致'

        # 根据R²确定优化策略
        if current_r2 is not None:
            if current_r2 > 0.9:
                strategy_guide = """
    ======================================================================
    R² > 0.9 - 顶尖水平 - 微调优化
    ======================================================================

    【优化目标】微小提升，保持稳定性（R²提升 < 0.02）

    【允许的操作】
    - 替换1个非核心组件（lf、ts、inf）
    - 保持现有dp-oh配对不变
    - 保持现有骨干网络(bb)不变

    【禁止的操作】
    - 替换骨干网络(bb)
    - 替换dp或oh
    - 新增组件（双骨干融合）
    - 同时替换多个组件

    【选择原则】
    - 优先替换训练策略(ts)或损失函数(lf)
    - 选择同框架的其他变体，保持兼容性
    """
            elif current_r2 > 0.8:
                strategy_guide = """
    ======================================================================
    0.8 < R² ≤ 0.9 - 优秀水平 - 双骨干融合
    ======================================================================

    【优化目标】通过融合互补优势，突破到0.9以上（R²提升 0.02-0.05）

    【允许的操作】
    - 保留全部现有8个组件
    - 新增1个不同框架的骨干网络(bb)
    - 添加融合层（加权平均或注意力融合）

    【禁止的操作】
    - 替换或删除现有任何组件
    - 更换dp-oh配对

    【新骨干选择原则】
    - 框架必须与原骨干不同（避免同质化）
    - 建模范式应互补
    - 参考数据特征选择：
      * 强季节性(强度>0.7) → TimesNet、FEDformer
      * 长程依赖 → iTransformer
      * 多尺度模式 → WPMixer、TimeMixer
      * 线性趋势 → DLinear

    【融合方式】
    final_output = alpha * output_bb1 + (1-alpha) * output_bb2
    alpha为可学习参数或固定值（如0.5）
    """
            elif current_r2 > 0.5:
                strategy_guide = """
    ======================================================================
    0.5 < R² ≤ 0.8 - 良好水平 - 针对性改进
    ======================================================================

    【优化目标】提升R² 0.05-0.15

    【允许的操作】
    - 可替换1-2个组件
    - 可替换1个核心组件（fe或bb）到同框架的更优版本
    - 可尝试双骨干融合（新增1个bb）
    - 保持dp-oh配对不变

    【选择原则】
    - 分析当前R²水平，识别瓶颈组件
    - 如果R²接近0.8，优先双骨干融合
    - 如果R²接近0.5，优先替换骨干网络
    """
            elif current_r2 > 0.2:
                strategy_guide = """
    ======================================================================
    0.2 < R² ≤ 0.5 - 一般水平 - 核心链替换
    ======================================================================

    【优化目标】提升R² 0.15-0.3

    【允许的操作】
    - 替换核心处理链(in+fe+bb)到新框架
    - 可同时更换dp-oh配对到新框架（必须成对更换）
    - 可尝试完全不同的建模范式

    【选择原则】
    - dp和oh必须来自同一框架
    - 新框架应针对数据特征选择：
      * 强季节性 → TimesNet、FEDformer
      * 长程依赖 → iTransformer
      * 多尺度模式 → WPMixer、TimeMixer
    - 保留训练策略(ts)和损失函数(lf)可先不变
    """
            else:
                strategy_guide = """
    ======================================================================
    R² ≤ 0.2 - 较差水平 - 完整替换
    ======================================================================

    【优化目标】R²翻倍或达到0.5以上

    【允许的操作】
    - 全部替换到新框架
    - dp-oh配对必须来自同一新框架
    - 完全改变建模范式

    【选择原则】
    - 选择专门针对此类数据设计的框架
    - 强季节性 → TimesNet、FEDformer
    - 复杂模式 → iTransformer、WPMixer
    - 简单线性 → DLinear
    """
        else:
            strategy_guide = """
    ======================================================================
    R²未知 - 探索性优化
    ======================================================================

    【建议】
    - 保守替换1-2个组件
    - 保持dp-oh配对不变
    - 优先优化骨干网络
    """

        # 构建最终提示词
        prompt = f"""
    ============================================================
    任务：智能优化时间序列预测模型组合
    ============================================================

    【核心原则】
    1. 优化目标：最大化 R² (决定系数)
    2. 约束条件：
       - 必须包含8个核心类别：dp, in, fe, bb, oh, lf, ts, inf
       - dp 和 oh 必须来自同一框架（标准化一致性）
       - 可以增加组件（如双骨干融合），但不能删除核心类别
    3. 自主决策：你完全自主决定如何优化，基于数据特征和历史表现

    {strategy_guide}

    ============================================================
    【跨框架组合规则 - 基于组件格式定义】
    ============================================================

    1. 【标准化一致性】dp 和 oh 必须来自同一框架，通过 paired_oh / paired_dp 字段识别

    2. 【格式兼容性】
       - 标准格式组件（standardized_output: true）输出 [batch, seq_len, n_vars] 格式
       - 标准格式dp可以直接接入任何标准in组件
       - 特殊格式组件（standardized_output: false）需要先经过适配器转换

    3. 【可用适配器】
    {adapter_info}

    4. 【标准格式定义】
    {standard_formats_info}

    5. 【跨框架链路示例】
    {cross_chain_examples}

    ============================================================
    【数据集信息】
    ============================================================
    - 数据集: {self.dataset_config.name}
    - 任务描述: {self.dataset_config.task_description}
    - 特征数量: {self.dataset_config.n_features}
    - 目标变量: {self.dataset_config.target_column}
    - 历史长度(seq_len): {self.dataset_config.seq_len}
    - 预测长度(pred_len): {self.dataset_config.pred_len}
    - 数据频率: {self.dataset_config.data_freq}

    ============================================================
    【数据特征分析】（来自训练集）
    ============================================================
    {data_chars}

    ============================================================
    【当前组合表现】
    ============================================================
    当前组合 ({len(current_components)}个组件):
    {', '.join(current_components)}

    当前评估指标:
    {metrics_str}

    {history_text}

    ============================================================
    【当前组件详细信息】（包含格式和配对信息）
    ============================================================
    {comps_info}

    ============================================================
    【当前组合框架分布】
    ============================================================
    {frameworks_str}

    【关键组件】:
    - 数据预处理 (dp): {dp_str} (框架: {dp_framework_str}, 输出格式: {dp_format}, 标准化: {'是' if dp_standardized else '否'})
    - 输出头 (oh): {oh_str} (框架: {oh_framework_str})
    - 标准化一致性: {consistency}
    - 当前骨干网络: {', '.join([c['id'] for c in bb_components]) if bb_components else '无'}

    ============================================================
    【完整组件库（共{len(self.component_dict)}个组件）】
    ============================================================
    {full_component_library}

    ============================================================
    【优化任务 - 你完全自主决策，但必须遵守上述策略】
    ============================================================

    请基于以上信息，严格遵守R²分级策略，自主决定如何优化组件组合。

    你需要：
    1. 分析当前R²水平，严格按照策略指导选择优化幅度和类型
    2. 分析数据特征，确定哪些方面需要改进
    3. 参考历史记录，避免重复尝试失败的组合
    4. 从完整组件库中选择合适的组件，设计新的组件组合，期望提升R²

    ============================================================
    【输出格式要求 - 严格按照以下格式】
    ============================================================

    【R²分析】: [分析当前R²水平，说明属于哪个等级，应采用的策略]

    【优化决策】: [说明选择的具体优化操作，必须符合R²等级的策略要求]

    【优化后的组件】:
    - data_preprocessing: [组件ID]
    - input_interface: [组件ID]
    - feature_processor: [组件ID]
    - backbone_core: [组件ID] (如果是双骨干融合，写为 [原骨干ID, 新骨干ID])
    - output_head: [组件ID]
    - loss_function: [组件ID]
    - training_strategy: [组件ID]
    - inference: [组件ID]

    【推荐组合】: [组件ID1], [组件ID2], [组件ID3], [组件ID4], [组件ID5], [组件ID6], [组件ID7], [组件ID8] (如果是双骨干融合则9个)

    【改动说明】:
    - 改动类型: [微调/双骨干融合/针对性改进/核心链替换/完整替换]
    - 替换组件数: [X个]
    - 新增组件数: [X个]
    - 是否更换dp-oh配对: [是/否]
    - 是否双骨干融合: [是/否]
    - 是否使用适配器: [是/否] (如果需要跨格式转换)
    - 新骨干框架: [框架名] (如果是双骨干融合)
    - 融合方式: [加权平均/注意力融合] (如果是双骨干融合)

    【预期效果】: [预期R²提升范围，必须符合策略要求]
    """
        return prompt

    def _get_adapter_info(self) -> str:
        """获取适配器信息"""
        if not hasattr(self, 'adapter_library'):
            return "无可用适配器"

        text = ""
        for adapter in self.adapter_library:
            text += f"\n  - {adapter['id']}: {adapter['description'][:200]}"
        return text

    def _get_standard_formats_info(self) -> str:
        """获取标准格式定义"""
        if not hasattr(self, 'standard_formats'):
            return "无标准格式定义"

        text = ""
        for fmt_name, fmt_info in self.standard_formats.items():
            text += f"\n  - {fmt_name}: {fmt_info['name']} - 形状: {fmt_info['shape']}"
        return text

    def _get_cross_chain_examples(self) -> str:
        """获取跨框架链路示例"""
        if not hasattr(self, 'cross_framework_chains'):
            return "无预定义跨框架链路"

        text = ""
        for chain in self.cross_framework_chains[:3]:  # 只显示前3个示例
            text += f"\n  - {chain['name']}: {chain.get('note', '')}"
        return text

    def _get_adapter_info(self) -> str:
        """获取适配器信息"""
        adapters = self.adapter_library if hasattr(self, 'adapter_library') else []
        if not adapters:
            return "无可用适配器"

        text = ""
        for adapter in adapters:
            text += f"\n  - {adapter['id']}: {adapter.get('description', '无描述')[:200]}"
        return text

    def _get_standard_formats_info(self) -> str:
        """获取标准格式定义"""
        formats = self.standard_formats if hasattr(self, 'standard_formats') else {}
        if not formats:
            return "无标准格式定义"

        text = ""
        for fmt_name, fmt_info in formats.items():
            shape_str = str(fmt_info.get('shape', []))
            text += f"\n  - {fmt_name}: {fmt_info.get('name', '')} - 形状: {shape_str}"
        return text

    def _get_cross_chain_examples(self) -> str:
        """获取跨框架链路示例"""
        chains = self.cross_framework_chains if hasattr(self, 'cross_framework_chains') else []
        if not chains:
            return "无预定义跨框架链路"

        text = ""
        for chain in chains[:3]:
            text += f"\n  - {chain.get('name', '')}: {chain.get('note', '')}"
        return text

    def _get_full_component_library_detailed(self) -> str:
        """获取完整组件库详细信息，包含所有组件的完整描述"""
        # 按框架分组
        frameworks = {}
        for comp_id, component in self.component_dict.items():
            framework = component.get('framework', 'Unknown')
            category = component.get('category', 'unknown')
            name = component.get('name', comp_id)
            description = component.get('description', '无描述')

            if framework not in frameworks:
                frameworks[framework] = {
                    'dp': [], 'in': [], 'fe': [], 'bb': [], 'oh': [], 'lf': [], 'ts': [], 'inf': []
                }

            cat_key = ''
            if 'data_preprocessing' in category:
                cat_key = 'dp'
            elif 'input_interface' in category:
                cat_key = 'in'
            elif 'feature_processor' in category:
                cat_key = 'fe'
            elif 'backbone_core' in category:
                cat_key = 'bb'
            elif 'output_head' in category:
                cat_key = 'oh'
            elif 'loss_function' in category:
                cat_key = 'lf'
            elif 'training_strategy' in category:
                cat_key = 'ts'
            elif 'inference' in category:
                cat_key = 'inf'

            if cat_key:
                frameworks[framework][cat_key].append({
                    'id': comp_id,
                    'name': name,
                    'desc': description
                })

        # 构建文本 - 显示所有组件，不截断
        text_parts = []
        for framework, comps in frameworks.items():
            if any(comps.values()):
                text_parts.append(f"\n{'=' * 60}")
                text_parts.append(f"【{framework}】")
                text_parts.append('=' * 60)

                if comps['dp']:
                    text_parts.append("\n[数据预处理 - dp]")
                    for c in comps['dp']:
                        text_parts.append(f"  {c['id']}: {c['name']}")
                        text_parts.append(f"    描述: {c['desc']}")

                if comps['in']:
                    text_parts.append("\n[输入接口 - in]")
                    for c in comps['in']:
                        text_parts.append(f"  {c['id']}: {c['name']}")
                        text_parts.append(f"    描述: {c['desc']}")

                if comps['fe']:
                    text_parts.append("\n[特征处理器 - fe]")
                    for c in comps['fe']:
                        text_parts.append(f"  {c['id']}: {c['name']}")
                        text_parts.append(f"    描述: {c['desc']}")

                if comps['bb']:
                    text_parts.append("\n[骨干网络 - bb]")
                    for c in comps['bb']:
                        text_parts.append(f"  {c['id']}: {c['name']}")
                        text_parts.append(f"    描述: {c['desc']}")

                if comps['oh']:
                    text_parts.append("\n[输出头 - oh]")
                    for c in comps['oh']:
                        text_parts.append(f"  {c['id']}: {c['name']}")
                        text_parts.append(f"    描述: {c['desc']}")

                if comps['lf']:
                    text_parts.append("\n[损失函数 - lf]")
                    for c in comps['lf']:
                        text_parts.append(f"  {c['id']}: {c['name']}")
                        text_parts.append(f"    描述: {c['desc']}")

                if comps['ts']:
                    text_parts.append("\n[训练策略 - ts]")
                    for c in comps['ts']:
                        text_parts.append(f"  {c['id']}: {c['name']}")
                        text_parts.append(f"    描述: {c['desc']}")

                if comps['inf']:
                    text_parts.append("\n[推理引擎 - inf]")
                    for c in comps['inf']:
                        text_parts.append(f"  {c['id']}: {c['name']}")
                        text_parts.append(f"    描述: {c['desc']}")

        return '\n'.join(text_parts)

    def _format_data_characteristics(self) -> str:
        """格式化数据特征为可读文本"""
        try:
            data_characteristics = self.analyze_data_characteristics()
            text_parts = []

            # 数据维度
            if 'row_count' in data_characteristics or 'column_count' in data_characteristics:
                text_parts.append("【数据维度】")
                text_parts.append(
                    f"  - 数据维度: {data_characteristics.get('row_count', '未知')}行 × {data_characteristics.get('column_count', '未知')}列\n")

            # 目标变量统计
            if 'mean' in data_characteristics:
                text_parts.append("【目标变量统计】")
                text_parts.append(f"  - 均值: {data_characteristics['mean']:.4f}")
                text_parts.append(f"  - 方差: {data_characteristics['variance']:.4f}")
                text_parts.append(f"  - 标准差: {data_characteristics['std_deviation']:.4f}")
                text_parts.append(f"  - 最小值: {data_characteristics['min_value']:.4f}")
                text_parts.append(f"  - 最大值: {data_characteristics['max_value']:.4f}")
                text_parts.append(f"  - 中位数: {data_characteristics['median']:.4f}")

                skewness = data_characteristics.get('skewness')
                if skewness is not None and skewness != "scipy未安装":
                    text_parts.append(f"  - 偏度: {skewness:.4f}")
                    kurtosis = data_characteristics.get('kurtosis')
                    if kurtosis is not None:
                        text_parts.append(f"  - 峰度: {kurtosis:.4f}")
                text_parts.append("")

            # 趋势特征
            if 'trend_strength' in data_characteristics:
                text_parts.append("【趋势特征】")
                text_parts.append(f"  - 趋势强度: {data_characteristics['trend_strength']:.4f}")
                text_parts.append(f"  - 趋势方向: {data_characteristics.get('trend_direction', 'N/A')}")
                text_parts.append("")

            # 季节性特征
            if 'seasonality_detected' in data_characteristics:
                text_parts.append("【季节性特征】")
                text_parts.append(f"  - 检测到季节性: {data_characteristics['seasonality_detected']}")
                if data_characteristics.get('seasonality_period'):
                    text_parts.append(f"  - 周期长度: {data_characteristics['seasonality_period']}")
                if 'seasonality_strength' in data_characteristics:
                    text_parts.append(f"  - 季节性强度: {data_characteristics['seasonality_strength']:.4f}")
                text_parts.append("")

            # 平稳性
            if 'is_stationary' in data_characteristics:
                text_parts.append("【平稳性】")
                text_parts.append(f"  - 是否平稳: {data_characteristics['is_stationary']}")
                text_parts.append("")

            # 异常值检测
            if 'outlier_ratio' in data_characteristics:
                text_parts.append("【异常值检测】")
                text_parts.append(f"  - 异常值比例: {data_characteristics['outlier_ratio'] * 100:.2f}%")
                text_parts.append("")

            if not text_parts:
                return "无法获取详细数据特征，将基于默认配置进行推荐。\n"

            return '\n'.join(text_parts)

        except Exception as e:
            return f"数据特征分析出错: {str(e)}\n"

    def _format_components_info(self, components_info: List[Dict]) -> str:
        """格式化组件信息"""
        text = ""
        for comp in components_info:
            text += f"\n  [{comp['id']}] ({comp['framework']})\n"
            text += f"    类别: {comp['category']}\n"
            desc = comp['description'][:100] if len(comp['description']) > 100 else comp['description']
            text += f"    描述: {desc}...\n"
        return text

    def _format_framework_categories(self, components_info: List[Dict]) -> str:
        """格式化框架类别分布"""
        framework_cats = {}
        for comp in components_info:
            framework = comp['framework']
            category = comp['category']
            if framework not in framework_cats:
                framework_cats[framework] = []
            framework_cats[framework].append(category)

        text = ""
        for fw, cats in framework_cats.items():
            text += f"  - {fw}: {', '.join(cats)}\n"
        return text

    def _format_available_components(self) -> str:
        """格式化可用的组件库（精简版）"""
        frameworks = {}
        for comp_id, component in self.component_dict.items():
            framework = component.get('framework', 'Unknown')
            category = component.get('category', 'unknown')
            if framework not in frameworks:
                frameworks[framework] = {'dp': [], 'in': [], 'fe': [], 'bb': [], 'oh': [], 'lf': [], 'ts': [],
                                         'inf': []}

            cat_key = ''
            if 'data_preprocessing' in category:
                cat_key = 'dp'
            elif 'input_interface' in category:
                cat_key = 'in'
            elif 'feature_processor' in category:
                cat_key = 'fe'
            elif 'backbone_core' in category:
                cat_key = 'bb'
            elif 'output_head' in category:
                cat_key = 'oh'
            elif 'loss_function' in category:
                cat_key = 'lf'
            elif 'training_strategy' in category:
                cat_key = 'ts'
            elif 'inference' in category:
                cat_key = 'inf'

            if cat_key:
                frameworks[framework][cat_key].append(comp_id)

        text = ""
        for fw, comps in frameworks.items():
            if any(comps.values()):
                text += f"\n【{fw}】\n"
                if comps['dp']:
                    text += f"  dp: {', '.join(comps['dp'][:2])}\n"
                if comps['in']:
                    text += f"  in: {', '.join(comps['in'][:2])}\n"
                if comps['fe']:
                    text += f"  fe: {', '.join(comps['fe'][:2])}\n"
                if comps['bb']:
                    text += f"  bb: {', '.join(comps['bb'][:2])}\n"
                if comps['oh']:
                    text += f"  oh: {', '.join(comps['oh'][:2])}\n"
                if comps['lf']:
                    text += f"  lf: {', '.join(comps['lf'][:2])}\n"
                if comps['ts']:
                    text += f"  ts: {', '.join(comps['ts'][:2])}\n"
                if comps['inf']:
                    text += f"  inf: {', '.join(comps['inf'][:2])}\n"

        return text

    # 上面版本增加历史记录和完全的LLM自主决策能力
    def _analyze_framework_diversity(self, frameworks_used, framework_categories):
        """分析框架多样性"""
        num_frameworks = len(frameworks_used)

        if num_frameworks >= 4:
            diversity_level = "优秀"
            advice = "保持了很好的框架多样性，应该继续保持"
        elif num_frameworks == 3:
            diversity_level = "良好"
            advice = "框架多样性良好，替换组件时尽量维持这个水平"
        elif num_frameworks == 2:
            diversity_level = "一般"
            advice = "框架多样性一般，考虑在替换组件时引入新的框架"
        else:
            diversity_level = "较差"
            advice = "框架多样性较差，应该引入至少2个新框架来改善多样性"

        return f"多样性水平: {diversity_level} - {advice}"

    def save_generated_code(self, code):
        """保存生成的代码到当前迭代的代码文件"""
        print(f"开始保存代码到 {self.generated_code_file}...")

        try:
            if not code:
                print("警告：代码为空，使用模拟代码...")
                code = ""

            # 如果code是列表，转换为字符串
            if isinstance(code, list):
                print("警告：code是列表类型，转换为字符串")
                code = '\n'.join(code)

            # 清理代码
            if isinstance(code, str):
                final_code = self._clean_generated_code(code)
            else:
                print(f"警告：code类型为 {type(code)}，转换为字符串")
                final_code = str(code)

            if not final_code or len(final_code.strip()) < 100:
                print("警告：清理后代码太短，使用原始代码...")
                final_code = str(code) if code else ""

            # 确保目录存在
            os.makedirs(os.path.dirname(self.generated_code_file), exist_ok=True)

            with open(self.generated_code_file, 'w', encoding='utf-8') as f:
                f.write(final_code)

            print(f"代码已保存到:  {self.generated_code_file} (长度: {len(final_code)} 字符)")

            self._ensure_proper_ending()

        except Exception as e:
            print(f"保存代码时发生错误: {e}")
            traceback.print_exc()

    def _ensure_proper_ending(self):
        """确保代码文件以正确的两行结束"""
        try:
            if not os.path.exists(self.generated_code_file):
                print("文件不存在，无法检查结尾")
                return False

            with open(self.generated_code_file, 'r', encoding='utf-8') as f:
                content = f.read()
                lines = content.rstrip('\n').split('\n')  # 移除末尾换行符再分割

            if len(lines) < 2:
                print("代码行数不足，添加标准结尾")
                with open(self.generated_code_file, 'a', encoding='utf-8') as f:
                    f.write('\n\nif __name__ == "__main__":\n')
                    f.write('    main()\n')
                return True

            # 检查最后两行（去除首尾空格）
            last_line = lines[-1].strip()
            second_last_line = lines[-2].strip()

            # 检查是否已经是正确的结尾
            is_correct = (
                    second_last_line == 'if __name__ == "__main__":' and
                    last_line == 'main()'
            )

            if is_correct:
                print("代码结尾正确，无需修改")
                return True

            # 如果结尾不正确，进行修复
            print(f"代码结尾不符合要求")
            print(f"倒数第二行: {second_last_line}")
            print(f"最后一行: {last_line}")
            print("正在修正...")

            # 移除可能存在的不完整或错误的 if __name__ 块
            cleaned_lines = []
            skip_next = False

            for i, line in enumerate(lines):
                stripped = line.strip()

                # 如果当前行是 if __name__，检查是否是最后的两行
                if 'if __name__' in stripped:
                    # 如果不是倒数第二行，或者下一行不是 main()，则跳过
                    if i == len(lines) - 2 and i + 1 < len(lines):
                        next_line = lines[i + 1].strip()
                        if 'main()' in next_line:
                            # 这是正确的结尾，保留
                            cleaned_lines.append(line)
                            skip_next = True
                            continue
                    # 否则跳过这个不完整的 if __name__ 块
                    continue

                # 如果是 main() 调用，检查是否应该保留
                if skip_next and 'main()' in stripped:
                    cleaned_lines.append(line)
                    skip_next = False
                    continue

                # 单独的 main() 调用（不在 if __name__ 块中）也跳过
                if stripped == 'main()':
                    continue

                cleaned_lines.append(line)

            # 写回文件，添加正确的结尾
            with open(self.generated_code_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(cleaned_lines))
                f.write('\n\nif __name__ == "__main__":\n')
                f.write('    main()\n')

            print("已修正为标准结尾")
            return True

        except Exception as e:
            print(f"检查代码结尾时出错:  {e}")
            traceback.print_exc()
            return False

    def execute_pipeline(self) -> Dict[str, Any]:
        """执行管道代码 - 在代码保存目录执行"""
        try:
            print(f"执行代码文件: {self.generated_code_file}")

            # 验证文件存在
            if not os.path.exists(self.generated_code_file):
                return {"success": False, "error": f"文件不存在: {self.generated_code_file}"}

            # 【关键】确定代码目录
            code_dir = os.path.dirname(self.generated_code_file)
            print(f"代码目录: {code_dir}")
            print(f"执行命令将在代码目录中运行")

            # 切换到代码目录执行
            original_cwd = os.getcwd()
            os.chdir(code_dir)

            print(f"切换到代码目录: {os.getcwd()}")

            try:
                # 执行代码
                result = subprocess.run(
                    [sys.executable, "-u", "pipeline.py"],
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=900
                )
            finally:
                os.chdir(original_cwd)

            print(f"返回码: {result.returncode}")
            print(f"标准输出长度: {len(result.stdout)}")
            print(f"标准错误长度: {len(result.stderr)}")

            # 【关键】简化成功判断
            success = (result.returncode == 0) and ("Traceback" not in result.stderr)

            return {
                "success": success,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode
            }

        except subprocess.TimeoutExpired:
            error_msg = "执行超时（180秒）"
            print(f"错误: {error_msg}")
            return {"success": False, "error": error_msg}
        except Exception as e:
            error_msg = f"执行异常: {str(e)}"
            print(f"错误: {error_msg}")
            traceback.print_exc()
            return {"success": False, "error": error_msg}

    def ensure_successful_execution(
            self,
            components: List[str],
            max_fix_attempts: int = 8,
            tuning_params: Dict = None,
    ) -> Dict[str, Any]:
        """
        确保代码能够成功执行，失败则自动修复

        成功标准：当前迭代目录内存在 predictions.npy
        流程：生成代码 -> 执行 -> 如果没找到 predictions.npy，修复 -> 循环
        """
        import os
        import time
        import shutil

        print(f"\n{'=' * 60}")
        print("确保代码成功执行（判断标准：存在predictions.npy文件）")
        print(f"{'=' * 60}")

        iteration_dir = self.current_iteration_dir
        if not iteration_dir:
            print("警告: current_iteration_dir 为空，使用 generated_code_file 所在目录作为搜索根目录")
            iteration_dir = os.path.dirname(self.generated_code_file)

        code_dir = os.path.join(iteration_dir, "code")
        expected_predictions_path = os.path.join(code_dir, "predictions.npy")

        print(f"当前迭代目录: {iteration_dir}")
        print(f"期望的预测文件位置: {expected_predictions_path}")
        print(f"最大修复尝试次数: {max_fix_attempts}")

        # 第一次生成代码
        print("正在生成代码...")
        current_code = self.generate_pipeline_code(components, tuning_params)

        # 保存代码
        self.save_code_to_history(components, current_code, self.current_optimization_cycle, tuning_params)
        self.save_generated_code(current_code)

        # 开始尝试循环
        fix_attempt = 0
        last_execution_result = None
        current_error_info = ""

        while fix_attempt < max_fix_attempts:
            fix_attempt += 1
            print(f"\n{'=' * 60}")
            print(f"执行尝试 #{fix_attempt}/{max_fix_attempts}")
            print(f"{'=' * 60}")

            # 删除旧 predictions.npy（确保是本次生成的）
            if os.path.exists(expected_predictions_path):
                try:
                    os.remove(expected_predictions_path)
                    print("已删除旧的 predictions.npy")
                except Exception as e:
                    print(f"警告: 删除旧 predictions.npy 失败: {e}")

            # 执行代码
            print("正在执行代码...")
            execution_result = self.execute_pipeline()
            last_execution_result = execution_result

            # 等待写入完成
            time.sleep(2)

            # 搜索 predictions.npy
            print("正在搜索 predictions.npy 文件...")
            predictions_found = False
            predictions_path = None

            for root, _, files in os.walk(iteration_dir):
                if "predictions.npy" in files:
                    predictions_found = True
                    predictions_path = os.path.join(root, "predictions.npy")
                    print(f"找到 predictions.npy: {predictions_path}")
                    break

            # 如果找到 predictions.npy，处理并返回成功
            if predictions_found and predictions_path:
                try:
                    file_size = os.path.getsize(predictions_path)
                    print(f"预测文件大小: {file_size} 字节")

                    # 如果不在期望位置，则移动
                    if os.path.abspath(predictions_path) != os.path.abspath(expected_predictions_path):
                        print(f"预测文件不在期望位置，移动到: {expected_predictions_path}")
                        os.makedirs(code_dir, exist_ok=True)

                        try:
                            shutil.copy2(predictions_path, expected_predictions_path)
                            os.remove(predictions_path)
                            predictions_path = expected_predictions_path
                            print(f"已移动 predictions.npy 到: {expected_predictions_path}")
                        except Exception as e:
                            print(f"警告: 移动 predictions.npy 失败: {e}")

                    # 更新状态 - 成功！
                    self.current_predictions_file = predictions_path
                    execution_result["success"] = True
                    execution_result["predictions_file"] = predictions_path
                    execution_result["predictions_size"] = file_size
                    execution_result["fix_attempts"] = fix_attempt

                    print(f"代码执行成功，生成了 predictions.npy (尝试 #{fix_attempt})")
                    return execution_result

                except Exception as e:
                    print(f"处理预测文件时出错: {e}")
                    # 出错也继续修复

            # 没找到 predictions.npy，收集错误信息
            print(f"未找到 predictions.npy 文件 (尝试 #{fix_attempt})")

            # 收集错误信息用于修复
            error_info = "未生成predictions.npy文件"
            if execution_result.get("stderr"):
                error_info += f"\n错误输出:\n{execution_result['stderr']}"
            if execution_result.get("stdout"):
                error_lines = [
                    line for line in execution_result["stdout"].split("\n")
                    if any(kw in line.lower() for kw in ["error", "exception", "traceback", "runtimeerror"])
                ]
                if error_lines:
                    error_info += "\n输出中的错误:\n" + "\n".join(error_lines[-5:])

            current_error_info = error_info

            # 如果不是最后一次尝试，进行修复
            if fix_attempt < max_fix_attempts:
                print(f"\n开始第 {fix_attempt} 次修复...")

                # 调用修复函数，每次只尝试一次修复
                fixed_result = self.fix_code_with_interface(
                    error_info=current_error_info,
                    current_components=components,
                    max_fix_attempts=1  # 每次只修复一次
                )

                # 检查修复结果
                if fixed_result.get("success", False):
                    # 修复函数返回成功，说明它内部执行成功了
                    # 但我们需要验证是否真的生成了 predictions.npy
                    time.sleep(2)

                    # 重新搜索 predictions.npy
                    predictions_found = False
                    for root, _, files in os.walk(iteration_dir):
                        if "predictions.npy" in files:
                            predictions_found = True
                            predictions_path = os.path.join(root, "predictions.npy")
                            print(f"修复后找到 predictions.npy: {predictions_path}")
                            break

                    if predictions_found:
                        # 处理预测文件
                        try:
                            file_size = os.path.getsize(predictions_path)

                            if os.path.abspath(predictions_path) != os.path.abspath(expected_predictions_path):
                                print(f"移动到: {expected_predictions_path}")
                                os.makedirs(code_dir, exist_ok=True)
                                shutil.copy2(predictions_path, expected_predictions_path)
                                os.remove(predictions_path)
                                predictions_path = expected_predictions_path

                            self.current_predictions_file = predictions_path
                            fixed_result["success"] = True
                            fixed_result["predictions_file"] = predictions_path
                            fixed_result["predictions_size"] = file_size
                            fixed_result["fix_attempts"] = fix_attempt

                            print(f"修复成功！生成了 predictions.npy (尝试 #{fix_attempt})")
                            return fixed_result
                        except Exception as e:
                            print(f"处理预测文件时出错: {e}")
                            # 继续下一次修复
                    else:
                        print(f" 修复函数返回成功，但未找到 predictions.npy")
                        # 更新错误信息，继续下一次修复
                        current_error_info = "修复后代码执行成功但未生成predictions.npy文件"
                else:
                    # 修复失败，更新错误信息
                    current_error_info = fixed_result.get("stderr", "") or fixed_result.get("error", "未知错误")
                    print(f"修复尝试 #{fix_attempt} 失败")

        # 所有尝试都失败
        print(f"\n{'=' * 60}")
        print(f"经过 {max_fix_attempts} 次尝试后仍未能生成 predictions.npy 文件")
        print(f"{'=' * 60}")

        # 返回失败结果
        if last_execution_result:
            last_execution_result["success"] = False
            last_execution_result["error"] = f"经过{max_fix_attempts}次尝试后仍未生成预测文件"
            last_execution_result["stderr"] = current_error_info
            return last_execution_result

        return {
            "success": False,
            "error": f"经过{max_fix_attempts}次尝试后仍然无法生成预测文件",
            "stderr": current_error_info
        }

    def _read_generated_code(self) -> str:
        """读取当前生成的代码"""
        try:
            with open(self.generated_code_file, 'r', encoding='utf-8') as f:
                return f.read()
        except:
            return ""

    def save_code_to_history(self, components: List[str], code: str, cycle: int, tuning_params: Dict = None):
        """保存代码到历史文件和当前迭代目录"""
        # 保存到历史目录（保留原有功能）
        if tuning_params:
            filename = f"pipeline_cycle{cycle}_tuning_{time.strftime('%H%M%S')}.py"
        else:
            filename = f"pipeline_cycle{cycle}.py"
        filepath = os.path.join(self.generated_code_dir, filename)

        # 清理代码中的多余内容
        cleaned_code = self._clean_generated_code(code)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(cleaned_code)

        # 同时保存组件信息到历史目录
        info_file = f"pipeline_cycle{cycle}_info.json"
        if tuning_params:
            info_file = f"pipeline_cycle{cycle}_tuning_info_{time.strftime('%H%M%S')}.json"
        info_path = os.path.join(self.generated_code_dir, info_file)

        info_data = {
            "cycle": cycle,
            "components": components,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "file": filename,
            "iteration_dir": self.current_iteration_dir,
            "predictions_file": self.current_predictions_file
        }

        if tuning_params:
            info_data["tuning_params"] = tuning_params

        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info_data, f, ensure_ascii=False, indent=2)

        # 保存到当前迭代的logs目录
        if self.current_iteration_dir:
            iteration_logs_dir = os.path.join(self.current_iteration_dir, 'logs')
            os.makedirs(iteration_logs_dir, exist_ok=True)

            # 保存代码副本
            iteration_code_path = os.path.join(iteration_logs_dir, f"pipeline_cycle{cycle}.py")
            with open(iteration_code_path, 'w', encoding='utf-8') as f:
                f.write(cleaned_code)

            # 保存组件信息
            iteration_info_path = os.path.join(iteration_logs_dir, f"components_info.json")
            with open(iteration_info_path, 'w', encoding='utf-8') as f:
                json.dump(info_data, f, ensure_ascii=False, indent=2)

            print(f"已保存到迭代目录: {iteration_logs_dir}")

        print(f"已保存代码到历史目录: {filepath}")
        return filepath

    def _clean_generated_code(self, code: str) -> str:
        """清理生成的代码 - 只清理，不添加入口"""
        if not code:
            return ""

        lines = code.split('\n')
        cleaned_lines = []
        in_code_block = False

        for line in lines:
            # 移除代码块标记
            if line.strip().startswith('```python'):
                in_code_block = True
                continue
            elif line.strip() == '```' and in_code_block:
                in_code_block = False
                continue

            # 如果不在代码块中，但看起来像代码，也保留
            if not in_code_block:
                stripped = line.strip()
                if (stripped.startswith('import ') or
                        stripped.startswith('from ') or
                        stripped.startswith('def ') or
                        stripped.startswith('class ') or
                        stripped.startswith('if ') or
                        stripped.startswith('for ') or
                        stripped.startswith('while ') or
                        stripped == '' or
                        stripped.startswith('#') or
                        stripped.startswith('print(')):
                    cleaned_lines.append(line)
            else:
                cleaned_lines.append(line)

        # 移除末尾的空行
        while cleaned_lines and cleaned_lines[-1].strip() == '':
            cleaned_lines.pop()

        # 【重要】不再强行添加入口，让 _ensure_proper_ending 处理
        result = '\n'.join(cleaned_lines)
        return result

    # ========== 代码生成方法 ==========

    def _get_reference_code(self, max_len: int = 12000) -> str:
        """获取一份已知成功的 pipeline 代码作为 few-shot 参考
        优先从最近的执行成功记录中取代码，否则用内置参考（weather 成功 cycle）
        """
        ref = 'model_test/automl_weather_run/cycle_003/code/pipeline.py'
        for perf in reversed(self.performance_history):
            if perf.get('execution_success') and perf.get('iteration_dir'):
                candidate = os.path.join(perf['iteration_dir'], 'code', 'pipeline.py')
                if os.path.exists(candidate):
                    ref = candidate
                    break
        if os.path.exists(ref):
            with open(ref, 'r', encoding='utf-8') as f:
                code = f.read()
            if len(code) > max_len:
                code = code[:max_len] + "\n# ...(参考代码已截断)..."
            return code
        return ""

    def generate_pipeline_code(self, components: List[str], tuning_params: Dict = None) -> str:
        """
        根据组件组合生成代码 - 强制预测文件和代码在同一个目录
        修复重点：生成的代码使用验证集进行评估
        """
        import os

        # 获取组件详细信息
        components_info = []
        for comp_id in components:
            component = self.component_dict.get(comp_id, {})
            full_component_info = {
                "id": comp_id,
                "name": component.get("name", comp_id),
                "category": component.get("category", "unknown"),
                "problem_category": component.get("problem_category", "unknown"),
                "description": component.get("description", "无描述"),
                "framework": component.get("framework", ""),
                "compatibility_rules": component.get("compatibility_rules", {}),
                "implementation": component.get("implementation", ""),
                "input_interface": component.get("input_interface", {}),
                "output_interface": component.get("output_interface", {}),
                "rep_in": component.get("rep_in", ""),
                "rep_out": component.get("rep_out", ""),
            }
            components_info.append(full_component_info)

        # 直接使用参数
        config = self.dataset_config
        seq_len = config.seq_len
        pred_len = config.pred_len
        target_column = config.target_column
        task_description = config.task_description
        dataset_name = config.name
        batch_size = config.default_batch_size
        epochs = config.default_epochs
        learning_rate = config.default_learning_rate
        n_features = config.n_features if config.n_features else "动态获取"
        cycle_number = self.current_optimization_cycle
        seed = os.environ.get("AUTOML_SEED", "42")

        # 预测文件路径：使用相对路径（工作目录=代码目录）
        code_dir = os.path.dirname(self.generated_code_file)
        predictions_path = "predictions.npy"
        self.current_predictions_file = predictions_path

        print(f"代码目录: {code_dir}")
        print(f"预测文件将保存在: {predictions_path}")

        # 数据相对路径（相对 pipeline.py 所在目录）
        data_relative_path = "../../../processed_data"

        # ========== 维度检查提示 ==========
        dimension_safety_prompt = f"""
        {'=' * 80}
        【【【 维度安全指南 - 必须遵守 】】】
        {'=' * 80}


        重要：预防 "The size of tensor a (X) must match the size of tensor b (Y)" 错误

        【1. 基础维度规则】：
           - 输入维度: (batch_size, seq_len={seq_len}, n_features)
           - 输出维度: (batch_size, pred_len={pred_len}, n_features)
           - 所有中间层必须保持维度一致性

        【2. 多骨架融合维度处理】：
           当融合多个骨架（如不同周期的TimesNet输出）时：

           a) 【方法1：填充对齐】
              def align_dimensions(self, tensors, target_len=None):
                  '''对齐多个张量的时间维度'''
                  aligned_tensors = []
                  target_len = target_len or max(t.shape[1] for t in tensors)

                  for t in tensors:
                      if t.shape[1] < target_len:
                          pad_size = target_len - t.shape[1]
                          padding = t[:, -1:, :].repeat(1, pad_size, 1)
                          aligned_t = torch.cat([t, padding], dim=1)
                      elif t.shape[1] > target_len:
                          aligned_t = t[:, :target_len, :]
                      else:
                          aligned_t = t
                      aligned_tensors.append(aligned_t)
                  return aligned_tensors

           b) 【方法2：投影对齐】
              class DimensionProjection(nn.Module):
                  '''将不同维度的张量投影到统一维度'''
                  def __init__(self, in_dim, out_dim):
                      super().__init__()
                      self.proj = nn.Linear(in_dim, out_dim)

                  def forward(self, x):
                      return self.proj(x)

           c) 【方法3：自适应池化】
              def adaptive_pool_align(tensors, target_len):
                  aligned = []
                  for t in tensors:
                      t_pool = F.adaptive_avg_pool1d(
                          t.transpose(1, 2),
                          target_len
                      ).transpose(1, 2)
                      aligned.append(t_pool)
                  return aligned

        【3. 融合操作前的维度检查】：
           def safe_fusion(self, tensor_a, tensor_b, fusion_type='add'):
               print(f"融合前维度检查: A {{tensor_a.shape}}, B {{tensor_b.shape}}")

               if tensor_a.shape[1] != tensor_b.shape[1]:
                   aligned = self.align_dimensions([tensor_a, tensor_b])
                   tensor_a, tensor_b = aligned[0], aligned[1]

               if tensor_a.shape[2] != tensor_b.shape[2]:
                   if not hasattr(self, 'feature_proj'):
                       self.feature_proj = nn.Linear(tensor_b.shape[2], tensor_a.shape[2]).to(tensor_b.device)
                   tensor_b = self.feature_proj(tensor_b)

               if fusion_type == 'add':
                   return tensor_a + tensor_b
               elif fusion_type == 'concat':
                   return torch.cat([tensor_a, tensor_b], dim=-1)
               elif fusion_type == 'attention':
                   scores = torch.matmul(tensor_a, tensor_b.transpose(-2, -1))
                   weights = F.softmax(scores, dim=-1)
                   return torch.matmul(weights, tensor_b)

        【4. 模型初始化时的维度验证】：
           def verify_dimensions(self):
               test_input = torch.randn(2, {seq_len}, 1)
               try:
                   with torch.no_grad():
                       output = self(test_input)
                   print(f"前向传播成功: {{test_input.shape}} -> {{output.shape}}")
                   return True
               except Exception as e:
                   print(f"维度验证失败: {{e}}")
                   return False

        {'=' * 80}
        【【【 矩阵乘法安全指南 - 必须遵守 】】】
        {'=' * 80}

        重要：预防/修复 "mat1 and mat2 shapes cannot be multiplied (A x B and C x D)" 错误

        该错误本质：进行 Linear/MatMul/Attention 时，最后一维（in_features）不匹配。
        常见触发点：
        1) nn.Linear(in_features=?, out_features=?) 的 in_features 与输入张量最后一维不一致
        2) torch.matmul(A, B) 中 A 的最后一维 != B 的倒数第二维
        3) 注意力中 Q/K/V 的投影维度不一致或 head_dim 不整除

        【1. 必须在关键算子前打印维度】
        在 forward 中对以下操作前必须打印 shape：
        - 进入任意 nn.Linear 之前
        - torch.matmul / bmm 之前
        - attention 计算 scores 之前
        示例：
        print("before linear:", x.shape)
        print("Q,K shapes:", q.shape, k.shape)

        【2. 统一的 Linear 安全包装（必须使用/可直接复制）】
        class SafeLinear(nn.Module):
            '''
            自动处理输入最后一维与 Linear in_features 不一致的问题：
            - 若不一致：先用一个投影层把输入投到期望维度，再做线性层
            适用：组件串联、骨架融合、head 前后特征维度变化
            '''
            def __init__(self, expected_in: int, out_features: int, bias: bool = True):
                super().__init__()
                self.expected_in = expected_in
                self.out_features = out_features
                self.linear = nn.Linear(expected_in, out_features, bias=bias)
                self.adapter = None  # 延迟创建，避免提前不知道输入维度

            def forward(self, x):
                # x: (..., in_dim)
                in_dim = x.shape[-1]
                if in_dim != self.expected_in:
                    # 延迟创建并绑定到正确 device/dtype
                    if self.adapter is None or self.adapter.in_features != in_dim:
                        self.adapter = nn.Linear(in_dim, self.expected_in).to(x.device)
                    x = self.adapter(x)
                return self.linear(x)

        【3. MatMul 安全检查函数（必须在 torch.matmul 前调用）】
        def assert_matmul_compatible(a: torch.Tensor, b: torch.Tensor, name="matmul"):
            '''
            a @ b 的兼容性要求：
            - a.shape[-1] == b.shape[-2]
            '''
            if a.shape[-1] != b.shape[-2]:
                raise RuntimeError(
                    f"[{{name}}] matmul incompatible: "
                    f"a{{tuple(a.shape)}} last_dim={{a.shape[-1]}} "
                    f"!= b{{tuple(b.shape)}} second_last_dim={{b.shape[-2]}}"
                )

        【4. 必须的对齐策略（推荐做法）】
        当需要做 a @ b，但维度不匹配时，必须显式对齐：
        - 对齐 a 的 last_dim 到 b 的 second_last_dim（或反过来）
        示例（投影对齐）：
        target = b.shape[-2]
        proj = nn.Linear(a.shape[-1], target).to(a.device)
        a = proj(a)
        assert_matmul_compatible(a, b)

        【5. 注意力(QKV)维度强约束】
        若实现 attention：
        - q: (B, T, D), k: (B, T, D), v: (B, T, D) 必须 D 相同
        - scores = q @ k.transpose(-2, -1) 前先 assert_matmul_compatible(q, k.transpose(-2, -1))

        【6. 强制要求（写进生成/修复规则）】
        - 所有 nn.Linear 必须使用 SafeLinear 或在构造时确保 in_features 与实际输入最后一维一致
        - 所有 torch.matmul 必须先 assert_matmul_compatible
        - 若不兼容，必须使用投影/对齐后再 matmul，禁止"随便 reshape/view"硬凑维度

        【7. 标准化/反标准化（norm_stats）形状强约束 - 必须遵守】：
           - 所有 dp_* 组件输出的 norm_stats 必须是 (batch, n_vars, 2)，即每个变量一组 (mean, std)
           - 正确构造（必须照抄）：
               mean = x.mean(dim=1, keepdim=True)          # (B,1,C)
               std  = x.std(dim=1, keepdim=True) + 1e-5    # (B,1,C)
               norm_stats = torch.stack([mean.squeeze(1), std.squeeze(1)], dim=-1)  # (B,C,2)
           - 禁止 torch.cat([mean, std], dim=-1)（会得到 (B,1,2C)，反标准化必错）
           - 输出头反标准化（必须照抄）：
               mean = norm_stats[..., 0].unsqueeze(1)      # (B,1,C)
               std  = norm_stats[..., 1].unsqueeze(1)      # (B,1,C)
               x = x * std + mean
           - 可学习仿射 affine_weight / affine_bias 形状必须是 (1,1,C)

        【8. 跨框架接口适配器（表示不同时必须使用）】：
           - 当相邻组件的 rep_out / rep_in 不同，必须插入标准适配器，禁止随意 reshape：
             a) SEQ [B,L,C] -> TOK [B,N,D]：unfold 切补丁 + 逐通道 Linear(patch_len, d_model)，拼接通道后 Linear(C*d_model, d_model) 投影；**禁止 mean(dim=1)**
             b) TOK [B,N,D] -> SEQ [B,L,C]：逐通道 Linear(d_model, patch_len) + fold 重叠相加
             c) C->D / D->C / D->D：使用 SafeLinear 逐时间步投影
             d) dp 的 norm_stats [B,C,2] 必须透传到 oh 用于反标准化
             e) 必须同时使用 trend 和 seasonal（分别 patchify 或 trend 作为残差加回），禁止丢弃 trend
           - 标准适配器代码（必须按此实现）：
                class PatchifyAdapter(nn.Module):
                    def __init__(self, patch_len, stride, d_model, n_vars):
                        super().__init__()
                        self.patch_len = patch_len; self.stride = stride
                        self.proj = nn.ModuleList([nn.Linear(patch_len, d_model) for _ in range(n_vars)])
                    def forward(self, x):
                        b, l, c = x.shape
                        patches = x.unfold(1, self.patch_len, self.stride)
                        patches = patches.permute(0, 3, 1, 2)
                        feats = torch.stack([self.proj[i](patches[:, i]) for i in range(c)], dim=0)
                        return feats.permute(1, 2, 0, 3).mean(dim=2)

                class FoldAdapter(nn.Module):
                    def __init__(self, patch_len, stride, d_model, n_vars):
                        super().__init__()
                        self.patch_len = patch_len; self.stride = stride
                        self.proj = nn.ModuleList([nn.Linear(d_model, patch_len) for _ in range(n_vars)])
                    def forward(self, x, seq_len):
                        b, n, d = x.shape
                        parts = torch.stack([self.proj[i](x) for i in range(len(self.proj))], dim=1)
                        out = torch.zeros(b, len(self.proj), seq_len, device=x.device)
                        cnt = torch.zeros(b, 1, seq_len, device=x.device)
                        for k in range(n):
                            s = k * self.stride
                            out[:, :, s:s+self.patch_len] += parts[:, :, k]
                            cnt[:, :, s:s+self.patch_len] += 1
                        return (out / cnt.clamp_min(1)).transpose(1, 2)
        """.strip()

        # ========== NaN 防护指南（避免训练/预测输出 NaN）==========
        nan_safety_warning = f"""
        {'=' * 80}
        【【【 NaN 防护指南 - 必须遵守（预测不得为 NaN/Inf） 】】】
        {'=' * 80}
        目标：避免训练/预测出现 NaN 或 Inf（尤其高特征数数据如 n_features={n_features}）

        【1. 标准化防除零】：
           - 所有标准化（RevIN / z-score / LayerNorm 前）必须在标准差上加 eps：std = std + 1e-5
           - 对高维数据，若某特征为常量（std≈0），必须用 eps 兜底，禁止除零

        【2. 损失与输出检查】：
           - 计算 loss 前检查：if torch.isnan(loss): 打印统计并降低学习率
           - 训练循环中若 loss 为 NaN，停止该 epoch
           - 模型输出可 clamp 到合理范围（如 [-1e4, 1e4]）

        【3. 梯度稳定】：
           - 使用梯度裁剪：torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
           - 学习率默认 1e-3，若 NaN 则降为 5e-4

        【4. 数据检查】：
           - 输入数据若含 NaN/Inf，先填充（ffill / 0），再标准化
           - 反标准化用训练集的 mean/std（加 eps），禁止除零
        """.strip()

        # TimesNet 关键提示
        critical_notes = ""
        for comp_id in components:
            if "tsn" in comp_id.lower() or "timesnet" in comp_id.lower():
                critical_notes += """
        IMPORTANT FOR TimesNet COMPONENTS:
        1. For nn.Embedding layers, ensure input indices are LONG type integers
        2. Do NOT feed float values directly to Embedding layers
        3. Use proper index generation, e.g., torch.arange(period_length).long()
        4. Check dimension compatibility between components
        5. When fusing multiple periods, always use the alignment functions above
        """.rstrip()

        warning_banner = f"""
        {'=' * 80}
        【【【【【【【【【【 代码生成规则 】】】】】】】】】】
        {'=' * 80}
        """.strip()

        # ========== 数据加载模板（简化版） ==========
        data_loading_template = f'''
        def load_processed_data():
            """加载训练和验证数据，内部从训练集再划分"""
            import numpy as np
            import os

            data_dir = "{data_relative_path}/{dataset_name}"

            train_file = os.path.join(data_dir, "{dataset_name}_train.npy")
            val_file = os.path.join(data_dir, "{dataset_name}_val.npy")  # 用于最终预测

            print("=" * 60)
            print("【数据加载配置】")
            print(f"数据集: {dataset_name}")
            print(f"当前循环: 第{cycle_number}次迭代")
            print("=" * 60)

            # 加载数据
            full_train_data = np.load(train_file)
            external_val_data = np.load(val_file)  # 外部的验证集，用于预测

            print(f"完整训练数据: {{full_train_data.shape}}")
            print(f"外部验证数据: {{external_val_data.shape}}")

            # 从训练数据内部划分（最后20%作为内部验证）
            val_ratio = 0.2
            val_size = int(len(full_train_data) * val_ratio)
            train_size = len(full_train_data) - val_size

            internal_train = full_train_data[:train_size]  # 用于训练
            internal_val = full_train_data[train_size:]    # 用于训练过程中的验证

            print(f"内部训练数据: {{internal_train.shape}}")
            print(f"内部验证数据: {{internal_val.shape}}")

            n_features = full_train_data.shape[-1]
            print(f"特征维度: {{n_features}}")

            # 返回：
            # - internal_train: 用于模型训练
            # - internal_val: 用于训练过程中的验证（每个epoch后评估）
            # - external_val_data: 用于最终预测（优化选择）
            return internal_train, internal_val, external_val_data, n_features
        '''.rstrip()

        # ========== 预测保存模板 ==========
        save_predictions_template = f'''
        def save_predictions(predictions, predictions_path="{predictions_path}"):
            """保存预测结果到当前工作目录（代码目录）"""
            import numpy as np
            import os

            np.save(predictions_path, predictions)
            print(f"预测已保存到: {{predictions_path}}")

            if os.path.exists(predictions_path):
                print(f"验证: 预测文件存在，大小: {{os.path.getsize(predictions_path)}} 字节")
            else:
                raise RuntimeError(f"错误: 预测文件未保存成功: {{predictions_path}}")
        '''.strip()

        # ========== 简化后的 main 函数模板 ==========
        main_function_template = f'''
        def main():
            """主函数 - 内部训练/验证，外部验证集预测"""
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from torch.utils.data import DataLoader, TensorDataset
            import numpy as np
            import os

            # 设置随机种子
            torch.manual_seed({seed})
            np.random.seed({seed})

            print("=" * 60)
            print(f"数据集: {dataset_name}")
            print(f"当前循环: 第{cycle_number}次迭代")
            print(f"预测保存路径: {predictions_path}")
            print("=" * 60)

            # 加载数据
            internal_train, internal_val, external_val, n_features = load_processed_data()

            def create_sequences(data, seq_len, pred_len):
                X, y = [], []
                for i in range(len(data) - seq_len - pred_len + 1):
                    X.append(data[i:i+seq_len])
                    y.append(data[i+seq_len:i+seq_len+pred_len, -1])  # 只取目标变量
                return np.array(X), np.array(y)

            # 创建序列
            X_train, y_train = create_sequences(internal_train, seq_len, pred_len)
            X_internal_val, y_internal_val = create_sequences(internal_val, seq_len, pred_len)
            X_external_val, y_external_val = create_sequences(external_val, seq_len, pred_len)

            print(f"训练样本: {{len(X_train)}}")
            print(f"内部验证样本: {{len(X_internal_val)}}")
            print(f"外部验证样本: {{len(X_external_val)}}")

            # 转换为张量
            X_train = torch.FloatTensor(X_train)
            y_train = torch.FloatTensor(y_train)
            X_internal_val = torch.FloatTensor(X_internal_val)
            y_internal_val = torch.FloatTensor(y_internal_val)
            X_external_val = torch.FloatTensor(X_external_val)

            # 数据加载器
            train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(X_internal_val, y_internal_val), batch_size=batch_size, shuffle=False)

            # 创建模型
            model = CompleteModel(n_features=n_features)
            print(f"可训练参数: {{sum(p.numel() for p in model.parameters() if p.requires_grad)}}")

            # 优化器和损失函数
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            criterion = nn.MSELoss()
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = model.to(device)

            # ========== 训练循环 ==========
            print("\\n开始训练...")
            best_val_loss = float('inf')
            best_model_path = "best_model.pth"

            for epoch in range(epochs):
                # 训练
                model.train()
                train_loss = 0
                for batch_X, batch_y in train_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(batch_X), batch_y)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()

                # 内部验证
                model.eval()
                val_loss = 0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        loss = criterion(model(batch_X), batch_y)
                        val_loss += loss.item()

                avg_train_loss = train_loss / len(train_loader)
                avg_val_loss = val_loss / len(val_loader)

                # 保存最优模型
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    torch.save(model.state_dict(), best_model_path)
                    print(f"  → Epoch {{epoch+1}}: 保存最优模型 (验证损失: {{avg_val_loss:.6f}})")

                if (epoch + 1) % 5 == 0:
                    print(f"Epoch {{epoch+1}}/{{epochs}}, Train Loss: {{avg_train_loss:.6f}}, Val Loss: {{avg_val_loss:.6f}}")

            # ========== 加载最优模型预测外部验证集 ==========
            print("\\n加载最优模型，在外部验证集上预测...")

            if os.path.exists(best_model_path):
                model.load_state_dict(torch.load(best_model_path))
                print(f"已加载最优模型 (验证损失: {{best_val_loss:.6f}})")

            model.eval()
            with torch.no_grad():
                X_external_val = X_external_val.to(device)
                predictions = model(X_external_val).cpu().numpy()

            print(f"预测形状: {{predictions.shape}}")

            # ===== 反归一化处理 =====
            # 如果数据预处理组件使用了标准化/归一化（如dp_patchtst_01、dp_revin_01等），
            # 请在此处添加对应的反标准化/反归一化代码，将预测值恢复到原始数据尺度
            # 例如：
            # train_mean = X_train.mean().item()
            # train_std = X_train.std().item()
            # predictions = predictions * train_std + train_mean
            # ======================

            # 保存预测结果
            save_predictions(predictions, predictions_path="{predictions_path}")

            print("预测完成！")
        '''.rstrip()

        # ========== 构建 prompt ==========
        prompt = f"""
        ============================================
        【强制指令】必须严格按照以下要求生成代码！
        ============================================
        【强制要求】只返回生成的Python代码，不要任何解释,注释

        【重要】直接使用下面提供的参数，禁止读取任何配置文件！

        数据集: {dataset_name}
        特征数: {n_features}
        任务描述: {task_description}
        目标变量: {target_column}
        当前循环: 第{cycle_number}次迭代

        【直接提供的配置参数】：
        - 序列长度 (seq_len): {seq_len} ← 必须直接使用这个值！
        - 预测长度 (pred_len): {pred_len} ← 必须直接使用这个值！
        - 批次大小 (batch_size): {batch_size} ← 必须直接使用这个值！
        - 训练轮数 (epochs): {epochs} ← 必须直接使用这个值！
        - 学习率 (learning_rate): {learning_rate} ← 直接使用这个值！


        {'=' * 80}
        【【【 文件保存位置 - 必须严格遵守 】】】
        {'=' * 80}

        代码文件位置: {code_dir}/pipeline.py
        预测文件位置: {predictions_path} 【必须保存在同一个目录】

        【必须使用】以下代码保存预测:
        np.save("{predictions_path}", predictions)
        print(f"预测已保存到: {{{{predictions_path}}}}")

        {'=' * 80}
        【【【 数据加载路径 - 训练用训练集，预测用验证集 】】】
        {'=' * 80}

        数据加载路径:
        - 训练数据: {data_relative_path}/{dataset_name}/{dataset_name}_train.npy
        - 验证数据: {data_relative_path}/{dataset_name}/{dataset_name}_val.npy  ← 用于预测评估
        - 测试数据: {data_relative_path}/{dataset_name}/{dataset_name}_test.npy  ← 只在最终评估时使用

        流程：
        1. 使用训练数据训练模型
        2. 训练完成后，在验证集上进行预测
        3. 将验证集的预测结果保存到 predictions.npy
        4. 后续评估基于验证集结果

        找到最优模型后，只需将代码中的 _val.npy 改为 _test.npy，重新运行即可得到测试集结果！

        【绝对禁止】:
        禁止读取任何CSV文件
        禁止使用 pandas.read_csv()
        禁止创建示例数据
        禁止重新划分数据

        {'=' * 80}
        【【【 组件组合 ({len(components)}个) 】】】
        {'=' * 80}
        {', '.join(components)}

        【组件详细信息】:
        """.lstrip()

        for i, comp_info in enumerate(components_info, 1):
            prompt += (
                f"\n{i}. {comp_info['name']} (ID: {comp_info['id']})"
                f"\n   类别: {comp_info['category']}"
                f"\n   问题类别: {comp_info.get('problem_category', 'N/A')}"
                f"\n   框架: {comp_info['framework']}"
                f"\n   描述: {comp_info['description']}"
                f"\n   输入接口(张量规格): {json.dumps(comp_info.get('input_interface', {}), ensure_ascii=False)}"
                f"\n   输出接口(张量规格): {json.dumps(comp_info.get('output_interface', {}), ensure_ascii=False)}"
                f"\n   兼容性规则: {comp_info['compatibility_rules']}\n"
            )

        prompt += f"""
        生成代码前对所有组件确保描述正确执行,严格注意标准化,反标准化

        {dimension_safety_prompt}

        {nan_safety_warning}

        {'=' * 80}
        【【【 成功参考代码（few-shot，必须模仿其结构与维度处理） 】】】
        {'=' * 80}
        以下是一份已经成功训练并产生有效预测的参考代码。注意：参考代码的特征数/序列长度可能不同，
        请按当前任务的 seq_len/pred_len/n_features 替换，但【组件串联结构、维度对齐方式、标准化与反标准化逻辑、训练循环结构】请严格模仿。
        ============================================
        {self._get_reference_code()}
        ============================================

        {'=' * 80}
        【【【 数据加载函数模板（必须原样使用/可复制运行） 】】】
        {'=' * 80}
        {data_loading_template}

        {'=' * 80}
        【【【 预测保存函数模板（必须原样使用/可复制运行） 】】】
        {'=' * 80}
        {save_predictions_template}

        {'=' * 80}
        【【【 main 函数模板（main 函数模板可以根据数据预处理组件的是否标准化,选择是否需要添加反标准化逻辑，其他部分必须保持不变.一定要注意反标准化,反归一化） 】】】
        {'=' * 80}
        {main_function_template}

        {'=' * 80}
        【【【 代码生成要求（必须严格遵守） 】】】
        {'=' * 80}

        你必须按照以下步骤生成代码：

        1. 【必须实现所有组件】
           - 为每个组件生成相应的Python类实现
           - 确保类名清晰，与组件ID相关联
           - 根据组件描述实现forward方法
           - 【关键】每个组件必须有至少一个可训练参数（nn.Parameter）

        2. 【必须创建完整模型】
           - 将所有组件串联起来
           - 注意组件间的维度匹配
           - 【关键】在融合多个骨架输出时，必须使用维度安全指南中的对齐方法

        3. 【必须直接使用提供的参数】
           - seq_len={seq_len}
           - pred_len={pred_len}
           - batch_size={batch_size}
           - epochs={epochs}
           - learning_rate={learning_rate}
           - 目标变量: {target_column}
           - 特征数量: 从数据中动态获取
           - 【关键】预测文件路径: {predictions_path}

        4. 【必须包含的训练流程】：
           1) load_processed_data()
           2) 数据预处理
           3) 创建序列
           4) 初始化模型后检查可训练参数
           5) 训练 epochs={epochs}（只在训练集上训练）
           6) 验证（验证集不参与训练）
           7) 【关键】在验证集上预测，(预测后要注意是否预处理有标准化,归一化,需要反标准,反归一化后,再保存预测)保存预测结果到 predictions.npy
           8) 保存预测结果

        5. 【特别注意】：
           - 不要读取任何配置文件
           - 只能读取三个 .npy 文件，不能读取CSV
           - 预测文件必须保存在代码目录下，文件名固定为 "{predictions_path}"
           - 找到最优模型后，只需将代码中的 _val.npy 改为 _test.npy，重新运行即可
           - main 结尾必须是：
             if __name__ == "__main__":
                 main()

        {critical_notes}

        【请输出：完整的 pipeline.py 文件内容（可直接运行）】
        重要】请只返回代码，代码应该以 "import torch" 开头，以 "if __name__ == "__main__": main()" 结束,结束后不要包含任何解释性文字、修复说明、注释说明等内容。。
        """.rstrip()

        prompt = warning_banner + "\n" + prompt

        # ========== 打印配置信息 ==========
        print(f"\n{'=' * 60}")
        print(f"正在为数据集 '{dataset_name}' 生成代码...")
        print("【直接使用提供的参数】")
        print(f"  当前循环: 第{cycle_number}次迭代")
        print(f"  seq_len: {seq_len}")
        print(f"  pred_len: {pred_len}")
        print(f"  batch_size: {batch_size}")
        print(f"  epochs: {epochs}")
        print(f"  learning_rate: {learning_rate}")
        print(f"  target_column: {target_column}")
        print(f"组件组合 ({len(components)}个): {', '.join(components)}")
        print(f"预测保存路径（同一目录）: {predictions_path}")
        print(f"【流程】训练集训练 → 验证集预测 → 保存 predictions.npy")
        print(f"【最终评估】找到最优模型后，将代码中 _val.npy 改为 _test.npy 重新运行")
        print(f"{'=' * 60}\n")

        # 调用流式API
        print("正在调用API生成代码（直接使用参数）...")
        response = self.call_deepseek_api_stream(prompt)

        print(f"代码生成完成，长度: {len(response)} 字符")
        return response



    def fix_code_with_interface(
            self,
            error_info: str,
            current_components: List[str],
            max_fix_attempts: int = 5,
    ) -> Dict[str, Any]:
        """
        通过接口修复代码错误 - 基于代码保存目录
        修复重点：确保生成的代码使用验证集进行预测
        """
        import os

        print(f"开始修复代码错误，最多尝试 {max_fix_attempts} 次...")

        # 读取当前代码
        current_code = self._read_generated_code()
        if not current_code:
            print("当前代码为空，无法修复")
            return {"success": False, "error": "代码为空"}

        # 获取配置参数（直接使用 dataset_config）
        config = self.dataset_config
        seq_len = config.seq_len
        pred_len = config.pred_len
        target_column = config.target_column
        dataset_name = config.name
        batch_size = config.default_batch_size
        epochs = config.default_epochs
        learning_rate = config.default_learning_rate
        cycle_number = self.current_optimization_cycle

        # 路径：与 generate_pipeline_code 对齐
        code_dir = os.path.dirname(self.generated_code_file)
        correct_predictions_path = "predictions.npy"
        self.current_predictions_file = correct_predictions_path

        data_relative_path = "../../../processed_data"
        n_features = config.n_features if config.n_features else "动态获取"

        print(f"当前代码目录: {code_dir}")
        print(f"数据相对路径: {data_relative_path}/{dataset_name}/")
        print(f"预测文件路径: {correct_predictions_path}")

        # 验证数据路径是否存在
        test_train_path = os.path.join(code_dir, data_relative_path, dataset_name, f"{dataset_name}_train.npy")
        if os.path.exists(test_train_path):
            print(f"数据路径验证成功: {os.path.abspath(test_train_path)}")
        else:
            print("警告: 测试路径不存在")
            possible_paths = ["../../processed_data", "../../../processed_data", "../../../../processed_data"]
            for path in possible_paths:
                test_path = os.path.join(code_dir, path, dataset_name, f"{dataset_name}_train.npy")
                if os.path.exists(test_path):
                    data_relative_path = path
                    print(f"找到数据文件，使用路径: {data_relative_path}")
                    break

        for attempt in range(max_fix_attempts):
            print(f"\n{'=' * 60}")
            print(f"第 {attempt + 1}/{max_fix_attempts} 次修复尝试")
            print(f"{'=' * 60}")

            # 获取组件信息（含完整规格，供修复时对齐维度）
            components_info = []
            for comp_id in current_components:
                component = self.component_dict.get(comp_id, {})
                components_info.append(
                    {
                        "id": comp_id,
                        "name": component.get("name", comp_id),
                        "category": component.get("category", "unknown"),
                        "description": component.get("description", "无描述"),
                        "framework": component.get("framework", ""),
                        "compatibility_rules": component.get("compatibility_rules", {}),
                        "implementation": component.get("implementation", ""),
                        "input_interface": component.get("input_interface", {}),
                        "output_interface": component.get("output_interface", {}),
                    }
                )

            # ========== 关键修改：修复提示词中强调使用验证集 ==========
            path_strict_warning = f"""
            【强制要求】只返回生成的Python代码，不要任何解释,注释
            {'=' * 80}
            【【【 代码修复 - 执行环境 】】】
            {'=' * 80}

            【执行环境】：
            - 代码将在保存目录执行：{code_dir}
            - 工作目录就是代码目录
            - 命令将在代码目录执行：cd {code_dir} && python pipeline.py

            必须使用的数据文件】：
        1. 训练数据: {data_relative_path}/{dataset_name}/{dataset_name}_train.npy
        2. 验证数据: {data_relative_path}/{dataset_name}/{dataset_name}_val.npy  ← 用于最终预测
        3. 测试数据: {data_relative_path}/{dataset_name}/{dataset_name}_test.npy  ← 只在最终评估时使用

        【【【 核心数据划分逻辑不许改】】】

        def load_and_prepare_data():
            '''加载数据并从训练集内部划分验证集'''

            # 1. 加载完整训练数据和外部验证数据
            full_train_data = np.load(train_file)  # 完整训练集
            external_val_data = np.load(val_file)   # 外部验证集（用于最终预测）

            # 2. 从训练集内部划分（最后20%作为内部验证）
            val_ratio = 0.2
            val_size = int(len(full_train_data) * val_ratio)
            train_size = len(full_train_data) - val_size

            internal_train = full_train_data[:train_size]   # 用于训练
            internal_val = full_train_data[train_size:]     # 用于训练过程中的验证

            return internal_train, internal_val, external_val_data

        【数据用途说明】：
        - internal_train: 用于模型训练（更新权重）
        - internal_val: 用于训练过程中的验证（每个epoch后评估，监控过拟合）
        - external_val_data: 用于最终预测（优化选择最优组合）

        【预测保存路径】：
        - 必须保存到: {correct_predictions_path}
        - 必须使用: np.save("{correct_predictions_path}", predictions)

            【重要流程】：
            - 使用训练数据训练模型
            - 训练完成后，在验证集上进行预测
            - 将验证集的预测结果保存到 predictions.npy

            【绝对禁止】：
            禁止: 预测文件保存到其他目录
            禁止: 使用复杂路径如 ../../predictions/predictions.npy
            禁止: 使用 os.path.join 创建复杂预测路径
            禁止: 读取配置文件
            禁止: 读取CSV文件

            【必须使用】以下代码保存预测（变量名必须一致）:
            predictions_path = "{correct_predictions_path}"
            np.save(predictions_path, predictions)
            print(f"预测已保存到: {{predictions_path}}")

            【当前错误信息】:
            {error_info}
            【当前错误代码】:
            {current_code}


            """.strip()

            # 提取当前代码用于提示词分析
            code_lines = current_code.split("\n")

            predictions_path_correct = any(
                ("PREDICTIONS_PATH" in line and correct_predictions_path in line) for line in code_lines
            )
            save_code_correct = any(
                ("np.save" in line and correct_predictions_path in line) for line in code_lines
            )

            if not predictions_path_correct:
                print("预测文件路径定义不正确（未检测到 PREDICTIONS_PATH 指向 predictions.npy）")
            if not save_code_correct:
                print("保存代码不正确（未检测到 np.save 保存到 predictions.npy）")

            # ========== 维度安全指南（修复维度错误的关键）==========
            dimension_safety_warning = f"""
            {'=' * 80}
            【【【 维度安全指南 - 修复时必须遵守 】】】
            {'=' * 80}
            目标：修复 "The size of tensor a (X) must match the size of tensor b (Y)" 类维度错误

            【1. 整体维度规则】：
               - 模型输入: (batch_size, seq_len={seq_len}, n_features)
               - 模型输出: (batch_size, pred_len={pred_len}, n_features)
               - 训练目标 y: (batch_size, pred_len={pred_len}, n_features)
               - 所有中间组件张量保持 (batch, T, C) 结构

            【2. 维度一致性要求】：
               - 组件拼接、相加、矩阵乘时，两个张量的 T 维和 C 维必须严格一致
               - 时间维 T 不一致 → 用填充/截断对齐（align_dimensions）
               - 特征维 C 不一致 → 用 nn.Linear 投影对齐（DimensionProjection）

            【3. 可用对齐工具（必须直接使用）】：
               def align_dimensions(self, tensors, target_len=None):
                   aligned_tensors = []
                   target_len = target_len or max(t.shape[1] for t in tensors)
                   for t in tensors:
                       if t.shape[1] < target_len:
                           pad_size = target_len - t.shape[1]
                           padding = t[:, -1:, :].repeat(1, pad_size, 1)
                           aligned_t = torch.cat([t, padding], dim=1)
                       elif t.shape[1] > target_len:
                           aligned_t = t[:, :target_len, :]
                       else:
                           aligned_t = t
                       aligned_tensors.append(aligned_t)
                   return aligned_tensors

               class DimensionProjection(nn.Module):
                   '''将不同维度的张量投影到统一特征维'''
                   def __init__(self, in_dim, out_dim):
                       super().__init__()
                       self.proj = nn.Linear(in_dim, out_dim)
                   def forward(self, x):
                       return self.proj(x)

            【4. 最终输出必须与标签 y 对齐】：
               - 模型最终输出形状必须为 (batch_size, pred_len={pred_len}, n_features)
               - 与 y (batch_size, pred_len={pred_len}, n_features) 严格一致后再算 loss
               - 若模型输出 T 维不是 pred_len，必须截取/投影到 pred_len

            【5. 修复原则】：
               - 不要删除组件，只修正维度衔接
               - 所有组件输出必须保持 (batch, T, C) 结构
               - 若某层输入输出特征数不一致，使用 DimensionProjection 而非改变组件逻辑

            【6. 标准化/反标准化（norm_stats）形状强约束】：
               - 所有 dp_* 组件的 norm_stats 必须是 (batch, n_vars, 2)
               - 正确构造：
                   mean = x.mean(dim=1, keepdim=True)          # (B,1,C)
                   std  = x.std(dim=1, keepdim=True) + 1e-5    # (B,1,C)
                   norm_stats = torch.stack([mean.squeeze(1), std.squeeze(1)], dim=-1)  # (B,C,2)
               - 禁止 torch.cat([mean, std], dim=-1)
               - 输出头反标准化：
                   mean = norm_stats[..., 0].unsqueeze(1)
                   std  = norm_stats[..., 1].unsqueeze(1)
                   x = x * std + mean
               - affine_weight / affine_bias 形状必须是 (1,1,C)

            【跨框架接口适配器】：
               - rep 不同时插入适配器：SEQ->TOK 用 unfold + 逐通道 Linear(patch_len,d_model)；
                 TOK->SEQ 用逐通道 Linear(d_model,patch_len) + fold 重叠相加；
                 C->D / D->D 用 SafeLinear；norm_stats [B,C,2] 从 dp 透传到 oh
               - 禁止 patch_len*n_vars 展平；禁止 seq_len*d_model -> pred_len*n_vars 巨型线性层
            """
            nan_safety_warning = f"""
            {'=' * 80}
            【【【 NaN 防护指南 - 必须遵守（预测不得为 NaN/Inf） 】】】
            {'=' * 80}
            目标：避免训练/预测出现 NaN 或 Inf（尤其高特征数数据如 n_features={n_features}）

            【1. 标准化防除零】：
               - 所有标准化（RevIN / z-score / LayerNorm 前）必须在标准差上加 eps：std = std + 1e-5
               - 对 n_features 维数据，若某特征为常量（std≈0），必须用 eps 兜底，禁止除零

            【2. 损失与输出检查】：
               - 计算 loss 前检查：if torch.isnan(loss): 打印各张量统计并 return
               - 模型 forward 输出前可对输出 clamp 到合理范围（如 [-1e4, 1e4]）
               - 训练循环中若 loss 为 NaN，停止该 epoch 并降低学习率

            【3. 梯度稳定】：
               - 使用梯度裁剪：torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
               - 学习率不宜过大（默认 1e-3，若 NaN 则降为 5e-4）
               - 损失函数避免直接对含 0 值的目标计算对数等

            【4. 数据检查】：
               - 输入数据若含 NaN/Inf，先填充（ffill / 0），再标准化
               - 反标准化时使用训练集的 mean/std（加 eps），禁止除零
            """
            # 构建修复提示词
            fix_prompt = path_strict_warning + dimension_safety_warning + nan_safety_warning + f"""
    【数据集配置】:
    - 数据集: {dataset_name}
    - 特征数: {n_features}
    - 当前循环: 第{cycle_number}次迭代
    - seq_len: {seq_len}
    - pred_len: {pred_len}
    - batch_size: {batch_size}
    - epochs: {epochs}
    - learning_rate: {learning_rate}
    - 目标变量: {target_column}

    【组件组合 ({len(current_components)}个)】:
    {', '.join(current_components)}

    【组件详情】:
    """.rstrip()

            for i, comp_info in enumerate(components_info, 1):
                impl = comp_info.get('implementation', '')
                if len(impl) > 1500:
                    impl = impl[:1500] + "..."
                fix_prompt += (
                    f"\n{i}. {comp_info['name']} (ID: {comp_info['id']})"
                    f"\n   类别: {comp_info['category']}"
                    f"\n   框架: {comp_info['framework']}"
                    f"\n   描述: {comp_info.get('description', '无描述')}"
                    f"\n   输入接口(张量规格): {json.dumps(comp_info.get('input_interface', {}), ensure_ascii=False)}"
                    f"\n   输出接口(张量规格): {json.dumps(comp_info.get('output_interface', {}), ensure_ascii=False)}"
                    f"\n   兼容性规则: {comp_info.get('compatibility_rules', {})}"
                    f"\n   【组件实现代码】: {impl}"
                )

            fix_prompt += f"""

    ============================================
    【修复要求 - 必须严格遵守】
    ============================================
    修复代码不修改组件,组件维度不齐可以用linear转化只是修复代码不要改

    【成功参考代码（few-shot，模仿其结构与维度处理）】：
    以下是一份已经成功训练并产生有效预测的参考代码。注意特征数/序列长度可能不同，请按当前任务替换，
    但【组件串联结构、维度对齐方式、标准化与反标准化逻辑】请严格模仿：
    ============================================
    {self._get_reference_code()}
    ============================================

    【强制要求】只返回生成的Python代码，不要任何解释,注释

    【请返回完整的修复后 pipeline.py 代码】

    """.strip()

            # 调用API进行修复
            print(fix_prompt)
            fixed_code = self.call_deepseek_api_stream(fix_prompt)
            if not fixed_code:
                print("修复失败：API返回空响应")
                continue

            print(f"获取到修复后的代码，长度: {len(fixed_code)} 字符")

            # 检查是否包含 predictions.npy 保存逻辑
            if correct_predictions_path not in fixed_code:
                print("修复后代码未包含 predictions.npy 保存逻辑，进行二次强制修复...")
                fix_prompt_2 = fix_prompt + f"""

    【二次强制要求（必须完成）】：
    - 你上一版代码没有保存 predictions.npy
    - 现在必须在 main() 中生成 predictions 后，调用：
      save_predictions(predictions, predictions_path="{correct_predictions_path}")
    - 并确保 save_predictions() 内部使用 np.save("{correct_predictions_path}", predictions)
    - 必须在验证集上预测！
    - 返回完整 pipeline.py
    【强制要求】只返回生成的Python代码，不要任何解释,注释
    """
                fixed_code_2 = self.call_deepseek_api_stream(fix_prompt_2)
                if not fixed_code_2:
                    print("二次修复失败：API返回空响应")
                    continue
                fixed_code = fixed_code_2
                print(f"二次修复代码长度: {len(fixed_code)} 字符")

            # 检查是否使用了验证集
            if "_val.npy" not in fixed_code and "val" not in fixed_code.lower():
                print("警告：修复后代码可能未使用验证集，添加验证集使用提示...")
                # 如果代码中没有明确使用验证集，添加注释提醒
                if "def load_processed_data" in fixed_code:
                    # 简单添加注释，不改变代码逻辑
                    fixed_code = fixed_code.replace(
                        "def load_processed_data",
                        "# 注意：训练完成后，请在验证集上预测，保存验证集结果\n"
                        "def load_processed_data"
                    )

            final_code = fixed_code

            print("正在保存修复后的代码...")
            self.save_generated_code(final_code)

            # 检查文件是否保存成功
            if not os.path.exists(self.generated_code_file):
                print("修复后文件保存失败")
                continue

            file_size = os.path.getsize(self.generated_code_file)
            if file_size == 0:
                print("修复后文件为空")
                continue

            print(f"修复后文件大小: {file_size} 字节")

            # 执行修复后的代码
            execution_result = self.execute_pipeline()

            if execution_result.get("success"):
                print(f"第 {attempt + 1} 次修复成功！代码已能够正常执行")
                print(f"预测文件目标路径: {correct_predictions_path}")

                # 验证预测文件是否存在
                pred_in_code_dir = os.path.join(code_dir, correct_predictions_path)
                if os.path.exists(pred_in_code_dir):
                    print(f"验证: 预测文件存在: {pred_in_code_dir}，大小: {os.path.getsize(pred_in_code_dir)} 字节")
                elif os.path.exists(correct_predictions_path):
                    print(
                        f"验证: 预测文件存在: {correct_predictions_path}，大小: {os.path.getsize(correct_predictions_path)} 字节")
                else:
                    print("警告: 预测文件未找到（请确认执行时工作目录是否为代码目录）")

                # 记录修复成功
                self._add_to_conversation_memory(
                    role="system",
                    content=f"第{attempt + 1}次修复成功",
                    summary=f"修复了错误: {error_info}...",
                )
                return execution_result

            print(f"第 {attempt + 1} 次修复后仍然失败")

            # 更新错误信息 - 包含完整输出（stdout + stderr + error）
            new_error_info = ""
            if execution_result.get("stdout"):
                new_error_info += "【标准输出】:\n" + execution_result.get("stdout", "") + "\n\n"
            if execution_result.get("stderr"):
                new_error_info += "【错误输出】:\n" + execution_result.get("stderr", "") + "\n\n"
            if execution_result.get("error"):
                new_error_info += "【执行错误】:\n" + execution_result.get("error", "") + "\n"

            # 如果没有捕获到任何输出，添加默认信息
            if not new_error_info.strip():
                new_error_info = "【执行失败】未捕获到具体输出信息"

            # 更新错误信息用于下一次修复
            if new_error_info.strip():
                error_info = new_error_info
                print(f"更新后的错误信息长度: {len(error_info)} 字符")
                # 可选：打印前200个字符预览
                print(f"错误信息预览:\n{error_info}")

            # 记录修复尝试
            self._add_to_conversation_memory(
                role="system",
                content=f"第{attempt + 1}次修复失败: {error_info}",
                summary="修复失败",
            )

        # 所有尝试都失败
        print(f"\n{'=' * 60}")
        print(f"经过 {max_fix_attempts} 次尝试后仍无法修复代码")
        print(f"{'=' * 60}")

        return {
            "success": False,
            "error": f"经过{max_fix_attempts}次尝试后仍然无法修复代码",
            "stdout": "",
            "stderr": error_info,
        }


    def _check_fixed_code_quality(self, code: str, expected_predictions_path: str) -> bool:
        """
        检查修复后的代码质量
        """
        issues = []

        # 检查是否包含禁止的导入
        banned_imports = ['import yaml', 'import json', 'import configparser', 'from yaml']
        for banned in banned_imports:
            if banned in code:
                issues.append(f"包含禁止的导入: {banned}")

        # 检查是否包含CSV读取
        if 'read_csv' in code or 'pandas.read_csv' in code:
            issues.append("包含CSV读取代码")

        # 检查是否使用正确的预测文件路径
        if expected_predictions_path not in code:
            issues.append(f"预测文件路径不正确，应该包含: {expected_predictions_path}")

        # 检查是否使用正确的配置参数
        config = self.dataset_config
        required_constants = [
            f"SEQ_LEN = {config.seq_len}",
            f"PRED_LEN = {config.pred_len}",
            f"BATCH_SIZE = {config.default_batch_size}",
            f"EPOCHS = {config.default_epochs}",
            f"LEARNING_RATE = {config.default_learning_rate}"
        ]

        for constant in required_constants:
            if constant not in code:
                issues.append(f"缺少配置常量: {constant}")

        # 检查是否实现所有组件
        components = self.current_components if hasattr(self, 'current_components') else []
        for component in components:
            if component not in code:
                issues.append(f"可能未实现组件: {component}")

        if issues:
            print(f"修复后代码检查发现问题:")
            for issue in issues:
                print(f"  - {issue}")
            return False
        else:
            return True

    def _read_generated_code(self) -> str:
        """读取当前生成的代码"""
        try:
            if not os.path.exists(self.generated_code_file):
                return ""

            with open(self.generated_code_file, 'r', encoding='utf-8') as f:
                content = f.read()

            return content
        except Exception as e:
            print(f"读取代码文件时出错: {e}")
            return ""

    # ========== 评估方法 ==========

    # def evaluate_predictions(self, use_test=False) -> Dict[str, float]:
    #     """使用评估器模块评估预测结果
    #     Args:
    #         use_test: 是否使用测试集（True=最终评估，False=优化过程中使用验证集）
    #     """
    #     try:
    #         from enhanced_evaluator import OverlappingWindowEvaluator
    #
    #         # 根据 use_test 决定使用验证集还是测试集
    #         data_type = "test" if use_test else "val"
    #         test_data_path = f"{self.processed_data_path}/{self.dataset_config.name}_{data_type}.npy"
    #
    #         if not os.path.exists(test_data_path):
    #             print(f"错误：{data_type}数据不存在: {test_data_path}")
    #             return {}
    #
    #         # 如果已经有记录的predictions.npy且存在，直接使用
    #         if self.current_predictions_file and os.path.exists(self.current_predictions_file):
    #             predictions_path = self.current_predictions_file
    #             print(f"使用已记录的predictions.npy: {predictions_path}")
    #         else:
    #             # 否则搜索predictions.npy
    #             iteration_dir = self.current_iteration_dir
    #             print(f"搜索predictions.npy: {iteration_dir}")
    #
    #             # 检查code目录
    #             code_dir_predictions = os.path.join(iteration_dir, 'code', 'predictions.npy')
    #             if os.path.exists(code_dir_predictions):
    #                 predictions_path = code_dir_predictions
    #                 print(f"找到predictions.npy (code目录): {predictions_path}")
    #                 self.current_predictions_file = predictions_path
    #             else:
    #                 # 检查根目录
    #                 root_predictions = os.path.join(iteration_dir, 'predictions.npy')
    #                 if os.path.exists(root_predictions):
    #                     predictions_path = root_predictions
    #                     print(f"找到predictions.npy (根目录): {predictions_path}")
    #                     self.current_predictions_file = predictions_path
    #                 else:
    #                     print(f"错误: 未找到predictions.npy文件")
    #                     return {}
    #
    #         # 检查文件大小
    #         file_size = os.path.getsize(predictions_path)
    #         print(f"预测文件大小: {file_size} 字节")
    #
    #         # 加载并检查预测文件
    #         try:
    #             predictions = np.load(predictions_path)
    #             print(f"预测数据形状: {predictions.shape}")
    #             print(f"预测数据类型: {predictions.dtype}")
    #
    #             # 检查预测数据的合理性
    #             if predictions.size == 0:
    #                 print(f"错误: predictions.npy为空")
    #                 return {}
    #
    #         except Exception as e:
    #             print(f"加载predictions.npy失败: {e}")
    #             return {}
    #
    #         print(f"\n正在使用评估器评估预测结果...")
    #
    #         evaluator = OverlappingWindowEvaluator(
    #             test_data_path=test_data_path,
    #             target_column_index=-1,
    #             seq_len=self.dataset_config.seq_len,
    #             pred_len=self.dataset_config.pred_len
    #         )
    #
    #         metrics = evaluator.evaluate(predictions_path)
    #
    #         # 保存评估结果
    #         if self.current_iteration_dir:
    #             eval_dir = os.path.join(self.current_iteration_dir, 'evaluation')
    #             os.makedirs(eval_dir, exist_ok=True)
    #
    #             metrics_file = os.path.join(eval_dir, 'evaluation_metrics.json')
    #             with open(metrics_file, 'w', encoding='utf-8') as f:
    #                 json.dump(metrics, f, indent=4, ensure_ascii=False)
    #             print(f"评估指标已保存到: {metrics_file}")
    #
    #         print("\n评估结果:")
    #         for metric_name, value in metrics.items():
    #             if isinstance(value, float):
    #                 print(f"  {metric_name.upper()}: {value:.6f}")
    #             else:
    #                 print(f"  {metric_name.upper()}: {value}")
    #
    #         return metrics
    #
    #     except ImportError as e:
    #         print(f"导入评估器模块失败: {e}")
    #         return {}
    #     except Exception as e:
    #         print(f"评估预测结果时出错: {e}")
    #         traceback.print_exc()
    #         return {}
    def evaluate_predictions(self, use_test=False) -> Dict[str, float]:
        """使用评估器模块评估预测结果
        Args:
            use_test: 是否使用测试集（True=最终评估，False=优化过程中使用验证集）
        """
        try:
            from enhanced_evaluator import OverlappingWindowEvaluator

            # 根据 use_test 决定使用验证集还是测试集
            data_type = "test" if use_test else "val"
            if data_type == 'test':
                # 修复：原用 "../../.{processed_data_path}" 相对路径在 last_test/code 目录下解析错误，
                # 改用基于项目根的绝对路径
                data_file = (f"{os.path.dirname(os.path.abspath(__file__))}/processed_data/"
                             f"{self.dataset_config.name}/{self.dataset_config.name}_{data_type}.npy")
            else:
                data_file = f"{self.processed_data_path}/{self.dataset_config.name}_{data_type}.npy"
            if not os.path.exists(data_file):
                print(f"错误：{data_type}数据不存在: {data_file}")
                return {}

            print(f"评估数据文件: {data_file} (类型: {data_type})")

            # 查找predictions.npy
            if self.current_predictions_file and os.path.exists(self.current_predictions_file):
                predictions_path = self.current_predictions_file
                print(f"使用已记录的predictions.npy: {predictions_path}")
            else:
                iteration_dir = self.current_iteration_dir
                print(f"搜索predictions.npy: {iteration_dir}")

                code_dir_predictions = os.path.join(iteration_dir, 'code', 'predictions.npy')
                if os.path.exists(code_dir_predictions):
                    predictions_path = code_dir_predictions
                    print(f"找到predictions.npy (code目录): {predictions_path}")
                    self.current_predictions_file = predictions_path
                else:
                    root_predictions = os.path.join(iteration_dir, 'predictions.npy')
                    if os.path.exists(root_predictions):
                        predictions_path = root_predictions
                        print(f"找到predictions.npy (根目录): {predictions_path}")
                        self.current_predictions_file = predictions_path
                    else:
                        print(f"错误: 未找到predictions.npy文件")
                        return {}

            # 检查文件大小
            file_size = os.path.getsize(predictions_path)
            print(f"预测文件大小: {file_size} 字节")

            # 加载并检查预测文件
            try:
                predictions = np.load(predictions_path)
                print(f"预测数据形状: {predictions.shape}")
                print(f"预测数据类型: {predictions.dtype}")

                if predictions.size == 0:
                    print(f"错误: predictions.npy为空")
                    return {}
            except Exception as e:
                print(f"加载predictions.npy失败: {e}")
                return {}

            print(f"\n正在使用评估器评估预测结果...")

            evaluator = OverlappingWindowEvaluator(
                test_data_path=data_file,
                target_column_index=-1,
                seq_len=self.dataset_config.seq_len,
                pred_len=self.dataset_config.pred_len
            )

            # 获取评估指标（此时metrics中可能包含numpy类型）
            metrics = evaluator.evaluate(predictions_path)

            # ========== 关键修复：转换所有numpy类型为Python原生类型 ==========
            if metrics:
                cleaned_metrics = {}
                for key, value in metrics.items():
                    if isinstance(value, (np.float16, np.float32, np.float64)):
                        cleaned_metrics[key] = float(value)  # np.float* → float
                    elif isinstance(value, (np.int16, np.int32, np.int64)):
                        cleaned_metrics[key] = int(value)  # np.int* → int
                    elif isinstance(value, np.bool_):
                        cleaned_metrics[key] = bool(value)  # np.bool_ → bool
                    elif isinstance(value, np.ndarray):
                        cleaned_metrics[key] = value.tolist()  # np.ndarray → list
                    elif isinstance(value, (np.object_, object)) and hasattr(value, 'item'):
                        try:
                            cleaned_metrics[key] = value.item()  # np.object_ → Python类型
                        except:
                            cleaned_metrics[key] = str(value)  # 实在不行转字符串
                    else:
                        cleaned_metrics[key] = value

                # 使用转换后的指标
                metrics = cleaned_metrics

            # 保存评估结果
            if self.current_iteration_dir:
                eval_dir = os.path.join(self.current_iteration_dir, 'evaluation')
                os.makedirs(eval_dir, exist_ok=True)

                metrics_filename = f'evaluation_metrics_{data_type}.json' if use_test else 'evaluation_metrics_val.json'
                metrics_file = os.path.join(eval_dir, metrics_filename)

                # 保存转换后的指标（确保是Python原生类型）
                with open(metrics_file, 'w', encoding='utf-8') as f:
                    json.dump(metrics, f, indent=4, ensure_ascii=False)
                print(f"评估指标已保存到: {metrics_file}")

            print(f"\n评估结果 ({data_type}集):")
            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {metric_name.upper()}: {value:.6f}")
                else:
                    print(f"  {metric_name.upper()}: {value}")

            return metrics

        except ImportError as e:
            print(f"导入评估器模块失败: {e}")
            return {}
        except Exception as e:
            print(f"评估预测结果时出错: {e}")
            traceback.print_exc()
            return {}

    # ========== 最终评估方法（使用测试集） ==========
    #
    def evaluate_best_on_test(self):
        """在优化结束后，用测试集评估最佳模型"""
        if not self.best_result:
            print("没有最佳结果可评估")
            return

        best_components = self.best_result["components"]
        best_cycle = self.best_result["cycle"]
        best_iteration_dir = self.best_result.get("iteration_dir")

        if not best_iteration_dir or not os.path.exists(best_iteration_dir):
            print(f"最佳结果对应的目录不存在: {best_iteration_dir}")
            return

        print(f"\n{'=' * 60}")
        print(f"最终评估：使用测试集评估最佳组合 (来自第{best_cycle}次迭代)")
        print(f"最佳结果目录: {best_iteration_dir}")
        print(f"{'=' * 60}")

        # 创建 last_test 目录
        last_test_dir = os.path.join(self.base_output_dir, "last_test")
        if os.path.exists(last_test_dir):
            shutil.rmtree(last_test_dir)
        os.makedirs(last_test_dir)

        # 【关键修复1】将 last_test_dir 转为绝对路径
        last_test_dir = os.path.abspath(last_test_dir)
        print(f"创建 last_test 目录: {last_test_dir}")

        # 创建标准子目录
        for subdir in ['code', 'predictions', 'evaluation', 'logs']:
            os.makedirs(os.path.join(last_test_dir, subdir), exist_ok=True)

        # 找到最佳结果的代码文件
        best_code_path = os.path.join(best_iteration_dir, 'code', 'pipeline.py')
        if not os.path.exists(best_code_path):
            print(f"最佳代码文件不存在: {best_code_path}")
            return

        # 读取最佳模型的代码
        with open(best_code_path, 'r', encoding='utf-8') as f:
            code_content = f.read()

        # 只修改数据加载路径：将 _val.npy 改为 _test.npy
        modified_code = code_content.replace(
            f"{self.dataset_config.name}_val.npy",
            f"{self.dataset_config.name}_test.npy"
        )
        # 2. 修改epochs（精确匹配三种写法）
        import re
        final_epochs = 30

        # 写法1: EPOCHS = 10
        modified_code = re.sub(
            r'EPOCHS\s*=\s*\d+',
            f'EPOCHS = {final_epochs}',
            modified_code
        )

        # 写法2: epochs = 10
        modified_code = re.sub(
            r'epochs\s*=\s*\d+',
            f'epochs = {final_epochs}',
            modified_code
        )

        # 写法3: 'epochs': 10 (config字典)
        modified_code = re.sub(
            r"'epochs':\s*\d+",
            f"'epochs': {final_epochs}",
            modified_code
        )

        # 保存修改后的代码到 last_test/code 目录
        test_code_path = os.path.join(last_test_dir, 'code', 'pipeline.py')
        with open(test_code_path, 'w', encoding='utf-8') as f:
            f.write(modified_code)

        print(f"已创建测试评估代码: {test_code_path}")
        print("仅修改了数据加载路径：_val.npy → _test.npy")

        # 保存组件信息到 last_test/logs
        info_data = {
            "cycle": "LAST_TEST",
            "components": best_components,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "best_cycle": best_cycle,
            "best_iteration_dir": best_iteration_dir
        }

        info_path = os.path.join(last_test_dir, 'logs', 'components_info.json')
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info_data, f, ensure_ascii=False, indent=2)

        # 【关键修复2】保存原始工作目录
        original_cwd = os.getcwd()
        code_dir = os.path.join(last_test_dir, 'code')

        # 切换到代码目录执行
        os.chdir(code_dir)
        print(f"切换到代码目录: {os.getcwd()}")

        try:
            print("正在执行测试集评估...")
            result = subprocess.run(
                [sys.executable, "-u", "pipeline.py"],
                capture_output=True,
                text=True,
                encoding='utf-8',
                timeout=900
            )

            # 【关键修复3】无论成功还是失败，都使用绝对路径保存日志
            logs_dir = os.path.join(last_test_dir, 'logs')
            execution_log_path = os.path.join(logs_dir, 'execution_output.txt')

            # 确保日志目录存在
            os.makedirs(logs_dir, exist_ok=True)

            # 保存执行输出到日志
            with open(execution_log_path, 'w', encoding='utf-8') as f:
                f.write(f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}")

            if result.returncode == 0 and "Traceback" not in result.stderr:
                print("测试集评估执行成功")

                # 查找预测文件
                predictions_path = os.path.join(code_dir, 'predictions.npy')
                if os.path.exists(predictions_path):
                    # 移动预测文件到 predictions 目录
                    target_pred_path = os.path.join(last_test_dir, 'predictions', 'predictions.npy')
                    shutil.copy2(predictions_path, target_pred_path)

                    # 加载预测文件检查
                    predictions = np.load(predictions_path)
                    print(f"预测数据形状: {predictions.shape}")
                    # 评估测试集预测结果
                    print("正在评估测试集预测结果...")
                    # test_metrics = self.evaluate_predictions(use_test=True)

                    # 评估测试集指标（修复：改用绝对路径，避免 last_test/code 目录下相对路径解析错误）
                    from enhanced_evaluator import OverlappingWindowEvaluator
                    test_data_path = (f"{os.path.dirname(os.path.abspath(__file__))}/processed_data/"
                                      f"{self.dataset_config.name}/{self.dataset_config.name}_test.npy")

                    evaluator = OverlappingWindowEvaluator(
                        test_data_path=test_data_path,
                        target_column_index=-1,
                        seq_len=self.dataset_config.seq_len,
                        pred_len=self.dataset_config.pred_len
                    )

                    test_metrics = evaluator.evaluate(predictions_path)
                    # 获取评估指标（此时metrics中可能包含numpy类型）
                    metrics = evaluator.evaluate(predictions_path)

                    # ========== 关键修复：转换所有numpy类型为Python原生类型 ==========
                    if metrics:
                        cleaned_metrics = {}
                        for key, value in metrics.items():
                            if isinstance(value, (np.float16, np.float32, np.float64)):
                                cleaned_metrics[key] = float(value)  # np.float* → float
                            elif isinstance(value, (np.int16, np.int32, np.int64)):
                                cleaned_metrics[key] = int(value)  # np.int* → int
                            elif isinstance(value, np.bool_):
                                cleaned_metrics[key] = bool(value)  # np.bool_ → bool
                            elif isinstance(value, np.ndarray):
                                cleaned_metrics[key] = value.tolist()  # np.ndarray → list
                            elif isinstance(value, (np.object_, object)) and hasattr(value, 'item'):
                                try:
                                    cleaned_metrics[key] = value.item()  # np.object_ → Python类型
                                except:
                                    cleaned_metrics[key] = str(value)  # 实在不行转字符串
                            else:
                                cleaned_metrics[key] = value

                        # 使用转换后的指标
                        metrics = cleaned_metrics

                    print("\n最终测试集指标：")
                    for k, v in metrics.items():
                        if isinstance(v, float):
                            print(f"  {k}: {v:.6f}")
                        else:
                            print(f"  {k}: {v}")

                    # 保存测试指标到 evaluation 目录
                    metrics_path = os.path.join(last_test_dir, 'evaluation', 'test_metrics.json')
                    with open(metrics_path, 'w', encoding='utf-8') as f:
                        json.dump(metrics, f, indent=4, ensure_ascii=False)
                    print(f"最终测试指标已保存到: {metrics_path}")
                    return {"success": True, "metrics": test_metrics, "dir": last_test_dir}
                else:
                    print("预测文件未生成")
                    return {"success": False, "error": "预测文件未生成"}
            else:
                print("测试集评估执行失败")
                error_msg = result.stderr if result.stderr else "未知错误"
                print(f"错误信息: {error_msg[-500:]}")

                # 错误信息已保存到 execution_log_path
                return {"success": False, "error": error_msg}

        except Exception as e:
            print(f"执行测试集评估时出错: {e}")
            traceback.print_exc()

            # 【关键修复4】异常时也保存错误信息
            logs_dir = os.path.join(last_test_dir, 'logs')
            os.makedirs(logs_dir, exist_ok=True)

            error_log_path = os.path.join(logs_dir, 'error.txt')
            with open(error_log_path, 'w', encoding='utf-8') as f:
                f.write(f"执行异常: {str(e)}\n")
                traceback.print_exc(file=f)

            return {"success": False, "error": str(e)}
        finally:
            # 【关键修复5】无论成功还是失败，都恢复原始工作目录
            os.chdir(original_cwd)
            print(f"恢复工作目录: {os.getcwd()}")

    # ========== 智能增量改进方法 ==========

    def get_incremental_improvement(self, current_components: List[str],
                                    execution_result: Dict[str, Any],
                                    metrics: Dict[str, float]) -> Optional[List[str]]:
        """
        基于当前组合和历史性能，通过接口获取增量改进建议
        """
        print("\n" + "=" * 60)
        print("正在通过接口获取增量改进建议...")
        print("=" * 60)

        # 记录当前性能到历史
        performance_record = {
            "cycle": self.current_optimization_cycle,
            "components": current_components.copy(),
            "metrics": metrics.copy() if metrics else {},
            "execution_success": execution_result.get("success", False),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "iteration_dir": self.current_iteration_dir
        }
        self.performance_history.append(performance_record)

        # 更新组件统计
        self._update_component_statistics(current_components,
                                          execution_result.get("success", False),
                                          metrics)

        # 构建详细的改进请求提示词
        prompt = self._build_improvement_prompt(current_components,
                                                execution_result,
                                                metrics)
        print(prompt)

        # 调用接口获取改进建议
        print("正在请求API进行增量优化推荐...")
        api_response = self.call_deepseek_api_stream(prompt)

        # 解析接口响应
        new_components = self._parse_interface_response_with_validation(api_response)

        if new_components and new_components != current_components:
            print(f"接口推荐新组合 ({len(new_components)}个组件):")
            for i, comp_id in enumerate(new_components, 1):
                component = self.component_dict.get(comp_id, {})
                print(f"  {i}. {comp_id} ({component.get('framework', 'Unknown')})")

            # 提取接口的改进理由
            improvement_reason = self._extract_improvement_reason(api_response)
            if improvement_reason:
                print(f"\n改进理由:\n{improvement_reason}")

            return new_components
        else:
            print("接口未提供有效改进建议，保持当前组合")
            return current_components

    def _extract_improvement_reason(self, response: str) -> str:
        """从接口响应中提取改进理由"""
        lines = response.split('\n')
        reason_lines = []

        # 查找关键部分
        capture_lines = False
        for i, line in enumerate(lines):
            stripped_line = line.strip()

            # 开始捕获
            if '分析结论:' in stripped_line or '优化建议:' in stripped_line or 'improvement reason:' in stripped_line.lower():
                capture_lines = True

            # 停止捕获
            if capture_lines and ('推荐组合:' in stripped_line or 'recommended components:' in stripped_line.lower()):
                break

            # 捕获内容
            if capture_lines and stripped_line:
                # 跳过空行和标题行
                if not (stripped_line.startswith('=' * 10) or
                        stripped_line.startswith('【') or
                        stripped_line.startswith('=' * 20)):
                    reason_lines.append(stripped_line)

        # 如果没找到，尝试其他模式
        if not reason_lines:
            for i, line in enumerate(lines):
                if '分析' in line or '建议' in line or 'reason' in line.lower():
                    # 取接下来的3行
                    for j in range(i, min(i + 4, len(lines))):
                        if lines[j].strip():
                            reason_lines.append(lines[j].strip())
                    break

        return '\n'.join(reason_lines) if reason_lines else "接口未提供详细理由"

    def _get_error_details(self, execution_result: Dict[str, Any]) -> str:
        """提取错误详情"""
        error_details = []

        # 添加stderr中的错误信息
        if execution_result.get('stderr'):
            stderr = execution_result['stderr']
            # 提取最后50行或全部
            lines = stderr.split('\n')
            error_details.extend(lines[-50:] if len(lines) > 50 else lines)

        # 添加stdout中的错误信息
        if execution_result.get('stdout'):
            stdout = execution_result['stdout']
            lines = stdout.split('\n')
            error_lines = [line for line in lines if any(keyword in line.lower()
                                                         for keyword in ['error', 'exception', 'traceback', 'failed'])]
            if error_lines:
                error_details.extend(error_lines[-10:])

        # 添加其他错误信息
        if execution_result.get('error'):
            error_details.append(f"执行错误: {execution_result['error']}")

        return '\n'.join(error_details) if error_details else "无详细错误信息"

    def _analyze_failure_reason(self, error_details: str, components: List[str]) -> str:
        """分析失败原因"""
        analysis = []

        # 检查常见错误模式
        if "embedding" in error_details.lower() and (
                "long" in error_details.lower() or "index" in error_details.lower()):
            analysis.append("Embedding层输入问题：可能需要整数索引而不是浮点数")

        if "dimension" in error_details.lower() or "shape" in error_details.lower():
            analysis.append("维度不匹配：组件间维度可能不兼容")

        if "attribute" in error_details.lower() and "'NoneType'" in error_details.lower():
            analysis.append("空对象访问：某些组件可能未正确初始化")

        if "cuda" in error_details.lower() and (
                "memory" in error_details.lower() or "out of memory" in error_details.lower()):
            analysis.append("GPU内存不足：可能需要减小批次大小或模型尺寸")

        # 检查特定组件的问题
        timesnet_components = [c for c in components if 'tsn' in c.lower()]
        if timesnet_components:
            analysis.append(f"包含TimesNet组件: {', '.join(timesnet_components)}")

        itransformer_components = [c for c in components if 'itr' in c.lower()]
        if itransformer_components:
            analysis.append(f"包含iTransformer组件: {', '.join(itransformer_components)}")

        return " | ".join(analysis) if analysis else "未知错误"

    # ========== 修复失败处理方法 ==========

    def _handle_execution_failure(self, current_components: List[str], error_details: str) -> List[str]:
        """处理执行失败 - 完全通过API接口获取修复建议"""
        print("\n" + "=" * 50)
        print("执行失败，完全通过API接口获取组件替换建议")
        print("=" * 50)

        # 构建请求API的提示词
        prompt = self._build_failure_repair_prompt(
            current_components,
            error_details,
            failure_type="执行失败"
        )

        # 调用API获取修复建议
        print("正在请求API进行故障分析并提供修复建议...")
        api_response = self.call_deepseek_api_stream(prompt)

        # 解析API响应（完全信任API）
        repaired_components = self._parse_api_components_only(api_response)

        if repaired_components:
            print(f"完全信任API推荐的组合 ({len(repaired_components)}个组件):")
            for i, comp_id in enumerate(repaired_components, 1):
                component = self.component_dict.get(comp_id, {})
                print(f"  {i}. {comp_id} ({component.get('framework', 'Unknown')})")

            # 提取修复理由
            repair_reason = self._extract_repair_reason(api_response)
            if repair_reason:
                print(f"\n修复理由:\n{repair_reason}")

            return repaired_components
        else:
            print("API未返回有效组件组合，保持当前组合")
            return current_components

    def _handle_evaluation_failure(self, current_components: List[str], error_info: str) -> List[str]:
        """处理评估失败 - 完全通过API接口获取修复建议"""
        print("\n" + "=" * 50)
        print("评估失败，完全通过API接口获取组件替换建议")
        print("=" * 50)

        # 构建请求API的提示词
        prompt = self._build_failure_repair_prompt(
            current_components,
            error_info,
            failure_type="评估失败"
        )

        # 调用API获取修复建议
        print("正在请求API进行故障分析并提供修复建议...")
        api_response = self.call_deepseek_api_stream(prompt)

        # 解析API响应（完全信任API）
        repaired_components = self._parse_api_components_only(api_response)

        if repaired_components:
            print(f"完全信任API推荐的组合 ({len(repaired_components)}个组件):")
            for i, comp_id in enumerate(repaired_components, 1):
                component = self.component_dict.get(comp_id, {})
                print(f"  {i}. {comp_id} ({component.get('framework', 'Unknown')})")

            # 提取修复理由
            repair_reason = self._extract_repair_reason(api_response)
            if repair_reason:
                print(f"\n修复理由:\n{repair_reason}")

            return repaired_components
        else:
            print("API未返回有效组件组合，保持当前组合")
            return current_components

    def _parse_api_components_only(self, response: str) -> List[str]:
        """
        仅解析API返回的组件ID，完全信任API的选择
        不进行任何本地验证、过滤或调整
        """
        if not response:
            print("API响应为空")
            return []

        print("完全信任API组件推荐，不进行本地验证调整...")

        # 提取所有可能的组件ID
        all_matches = re.findall(r'[a-zA-Z][a-zA-Z0-9_]+', response)

        # 仅保留在组件库中的ID
        valid_components = []
        for match in all_matches:
            if match in self.component_dict and match not in valid_components:
                valid_components.append(match)

        print(f"API返回中识别到{len(valid_components)}个有效组件")

        # 如果API返回了组件，就直接使用
        if valid_components:
            # 记录API的选择
            print(f"完全使用API推荐的组件: {', '.join(valid_components)}")
            return valid_components

        return []

    def _build_failure_repair_prompt(self, current_components: List[str],
                                     error_info: str,
                                     failure_type: str = "执行失败") -> str:
        """
        构建故障修复提示词 - 提供历史成功组合、当前失败组合、错误信息
        完全由API决策新的组件组合
        """
        # 获取当前组件信息
        current_components_info = []
        for comp_id in current_components:
            component = self.component_dict.get(comp_id, {})
            current_components_info.append({
                "id": comp_id,
                "name": component.get('name', comp_id),
                "category": component.get('category', 'unknown'),
                "framework": component.get('framework', 'Unknown')
            })

        # 获取最近的成功记录（最多2个）
        recent_success = []
        for perf in self.performance_history[-3:]:
            if perf.get("execution_success", False) and perf.get("metrics"):
                recent_success.append({
                    "cycle": perf.get("cycle"),
                    "components": perf.get("components", []),
                    "mse": perf.get("metrics", {}).get('mse', 'N/A')
                })

        # 获取数据配置
        config = self.dataset_config
        task_description = config.task_description
        n_features = config.n_features
        dataset_name = config.name
        seq_len = config.seq_len
        pred_len = config.pred_len

        # 构建详细提示词
        prompt = f"""
        ============================================
        任务：基于历史成功经验和当前失败情况，提供组件替换建议以修复故障并优化性能
        ============================================

        【重要提示】：
        1. 你必须从组件库中选择组件
        2. 不能使用组件库以外的任何组件
        3. 每个组件ID必须完全匹配组件库中的ID
        4. 必须考虑性能优化，不仅仅是修复错误

        ============================================
        【数据集核心信息】
        ============================================
        - 数据集: {dataset_name}
        - 任务描述: {task_description}
        - 特征数量: {n_features if n_features else '动态获取'}
        - 序列配置: {seq_len}历史 → {pred_len}预测
        - 故障类型: {failure_type}

        ============================================
        【当前故障信息】
        ============================================
        错误信息: {error_info}

        ============================================
        【当前失败组合分析 ({len(current_components)}个组件)】
        ============================================
        """

        for i, comp_info in enumerate(current_components_info, 1):
            prompt += f"\n{i}. {comp_info['id']} ({comp_info['name']})"
            prompt += f"\n   框架: {comp_info['framework']}"
            prompt += f"\n   类别: {comp_info['category']}"

        prompt += f"""

        ============================================
        【近期成功组合参考（供您参考）】
        ============================================
        """

        if recent_success:
            for i, success in enumerate(recent_success, 1):
                mse_str = f"{success['mse']:.6f}" if isinstance(success['mse'], float) else success['mse']
                prompt += f"\n{i}. 迭代{success['cycle']} (MSE={mse_str}):"
                prompt += f"\n   组件: {', '.join(success['components'][:6])}..."
        else:
            prompt += "\n暂无近期成功记录"

        prompt += f"""

        ============================================
        【基于历史成功经验的替换策略】
        ============================================

        请根据以下信息提供修复建议：

        1. 【故障分析】：
           - 分析上述错误信息，识别可能导致故障的组件
           - 分析组件兼容性问题

        2. 【历史成功参考】：
           - 参考近期成功组合的结构
           - 保持成功组件（如果当前组合中有历史成功的组件）
           - 避免历史失败的组件组合模式

        3. 【性能优化目标】：
           - 不仅要修复故障，还要优化性能
           - 针对"{task_description}"任务选择更适合的组件
           - 针对{n_features if n_features else '动态获取'}个特征选择合适维度的组件
           - 平衡模型复杂度和预测精度

        4. 【替换原则】：
           - 优先替换故障可能性高的组件
           - 保留历史表现良好的组件
           - 考虑框架多样性（避免单一框架）
           - 确保组件间兼容性
           - 保持必要的组件类别（预处理、输入、主干、输出、损失函数等）

        ============================================
        【输出格式要求】
        ============================================

        请严格按照以下格式返回：

        【故障分析结论】: [简短分析故障原因]

        【组件替换方案】:
        1. [保留的组件] - [保留理由]
        2. [替换的组件] - [替换理由：为什么需要替换]
        3. [新增的组件] - [新增理由：补充什么功能]

        【预期改进效果】:
        1. 故障修复: [如何修复当前错误]
        2. 性能优化: [预期性能改进]

        【推荐组合】: [组件ID1], [组件ID2], [组件ID3], [组件ID4], [组件ID5], [组件ID6], [组件ID7], [组件ID8]

            # ... 前面的代码保持不变 ...
    ============================================
    【输出格式要求】
    ============================================

    请严格按照以下格式返回：

    【故障分析结论】: [简短分析故障原因]

    【修复策略】: [说明采用微调/局部替换/骨干融合，并说明理由]

    【组件替换方案】:
    1. [保留的组件] - [保留理由]
    2. [替换的组件] - [替换理由：为什么需要替换]
    3. [新增的组件] - [新增理由：补充什么功能，如果新增骨干必须说明理由]

    【优化后的组件】:
    - data_preprocessing: [组件ID]
    - input_interface: [组件ID]
    - feature_processor: [组件ID]
    - backbone_core: [组件ID]
    - output_head: [组件ID]
    - loss_function: [组件ID]
    - training_strategy: [组件ID]
    - inference: [组件ID]

    【推荐组合】: [组件ID1], [组件ID2], [组件ID3], [组件ID4], [组件ID5], [组件ID6], [组件ID7], [组件ID8]

    【预期改进效果】:
    1. 故障修复: [如何修复当前错误]
    2. 性能优化: [预期性能改进]

    ============================================
    【示例输出】
    ============================================

    【故障分析结论】: 维度不匹配错误，可能是骨干网络输出维度与输出头期望维度不一致

    【修复策略】: 微调策略，替换输出头组件

    【组件替换方案】:
    1. 保留dp_dlinear_01, in_wpmixer_01, fe_wpmixer_01, bb_wpmixer_01 - dp-oh配对保持不变，骨干继续使用WPMixer
    2. 替换oh_tsn_01为oh_dlinear_01 - 使用对应输出头，能适配维度，同时保持dp-oh配对一致性
    3. 无新增组件

    【优化后的组件】:
    - data_preprocessing: dp_dlinear_01
    - input_interface: in_wpmixer_01
    - feature_processor: fe_wpmixer_01
    - backbone_core: bb_wpmixer_01
    - output_head: oh_dlinear_01
    - loss_function: lf_general_01
    - training_strategy: ts_general_01
    - inference: inf_general_01

    【推荐组合】: dp_dlinear_01, in_wpmixer_01, fe_wpmixer_01, bb_wpmixer_01, oh_dlinear_01, lf_general_01, ts_general_01, inf_general_01

    【预期改进效果】:
    1. 故障修复: oh_dlinear_01能接收dp的对应标准化，解决维度不匹配错误
    2. 性能优化: 保留WPMixer骨干的优势，同时修复维度问题
    """

        return prompt

    def _extract_repair_reason(self, response: str) -> str:
        """从API响应中提取修复理由"""
        lines = response.split('\n')
        reason_sections = []
        current_section = []

        section_keywords = ['故障分析结论', '组件替换方案', '预期改进效果']

        for line in lines:
            stripped = line.strip()

            # 检查是否是章节标题
            if any(keyword in stripped for keyword in section_keywords):
                if current_section:
                    reason_sections.append('\n'.join(current_section))
                    current_section = []
                current_section.append(stripped)
            elif current_section and stripped and not stripped.startswith('='):
                current_section.append(stripped)

        if current_section:
            reason_sections.append('\n'.join(current_section))

        # 提取最相关的部分
        if reason_sections:
            return '\n\n'.join(reason_sections[:2])

        # 如果没找到，尝试提取包含"分析"、"替换"、"改进"的行
        relevant_lines = []
        for line in lines:
            if any(keyword in line for keyword in ['分析', '替换', '改进', '理由', '原因']):
                relevant_lines.append(line.strip())

        if relevant_lines:
            return '\n'.join(relevant_lines[:5])

        return "API未提供详细修复理由"

    # # ========== 主运行方法 ==========
    #
    # def run_optimization_cycle(self, max_cycles: int = 10) -> List[Dict[str, Any]]:
    #     """运行优化循环"""
    #     print("\n" + "=" * 70)
    #     print(f"开始优化循环 (最多{max_cycles}次迭代)")
    #     print("=" * 70)
    #
    #     all_results = []
    #
    #     # 获取初始组件
    #     print("\n获取初始组件组合...")
    #     current_components = self.get_initial_components_from_interface()
    #
    #     for cycle in range(max_cycles):
    #         self.current_optimization_cycle = cycle + 1
    #         print(f"\n{'=' * 60}")
    #         print(f"第 {cycle + 1}/{max_cycles} 次优化循环")
    #         print(f"{'=' * 60}")
    #
    #         # 为当前迭代设置目录环境
    #         self._setup_iteration_environment(cycle + 1, current_components)
    #
    #         # 生成并执行代码
    #         print("\n生成并执行代码...")
    #         execution_result = self.ensure_successful_execution(current_components, max_fix_attempts=5)
    #
    #         # 评估预测结果（优化过程中使用验证集）
    #         metrics = {}
    #         if execution_result.get("success", False):
    #             print("\n代码执行成功，开始评估预测结果...")
    #             metrics = self.evaluate_predictions(use_test=False)
    #
    #             if metrics:  # 执行成功且有评估结果
    #                 print(f"\n评估指标:")
    #                 for metric_name, value in metrics.items():
    #                     if isinstance(value, float):
    #                         print(f"  {metric_name.upper()}: {value:.6f}")
    #                     else:
    #                         print(f"  {metric_name.upper()}: {value}")
    #
    #                 # 更新最佳结果（基于验证集指标）
    #                 if 'mse' in metrics:
    #                     current_mse = metrics['mse']
    #                     if self.best_result is None or current_mse < self.best_result.get('metrics', {}).get('mse',
    #                                                                                                          float(
    #                                                                                                              'inf')):
    #                         self.best_result = {
    #                             "cycle": cycle + 1,
    #                             "components": current_components.copy(),
    #                             "metrics": metrics,
    #                             "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    #                             "iteration_dir": self.current_iteration_dir
    #                         }
    #                         print(f"新的最佳结果！MSE: {current_mse:.6f}")
    #
    #                 # 【情况1】执行成功且有评估结果，才进行下一轮优化推荐
    #                 if cycle < max_cycles - 1:  # 不是最后一次迭代
    #                     print("\n" + "=" * 50)
    #                     print("执行成功且有评估结果，通过接口获取下一个优化组合...")
    #                     print("=" * 50)
    #
    #                     # 记录性能历史
    #                     performance_record = {
    #                         "cycle": cycle + 1,
    #                         "components": current_components.copy(),
    #                         "metrics": metrics.copy(),
    #                         "execution_success": True,
    #                         "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    #                         "iteration_dir": self.current_iteration_dir
    #                     }
    #                     self.performance_history.append(performance_record)
    #
    #                     # 更新组件统计
    #                     self._update_component_statistics(current_components, True, metrics)
    #
    #                     # 获取新的优化组合
    #                     new_components = self.get_incremental_improvement(
    #                         current_components,
    #                         execution_result,
    #                         metrics
    #                     )
    #
    #                     if new_components and new_components != current_components:
    #                         current_components = new_components
    #                         print(f"\n采用接口推荐的新组合: {', '.join(current_components)}")
    #                     else:
    #                         print("\n接口未提供改进建议，继续使用当前组合")
    #                 else:
    #                     print("\n最后一次迭代完成")
    #             else:
    #                 # 【情况3】执行成功但评估失败（无评估结果）
    #                 print("执行成功但评估失败，没有获取到评估指标")
    #                 print("进入修复流程...")
    #
    #                 # 记录失败
    #                 self._update_component_statistics(current_components, False, {})
    #
    #                 # 尝试修复（可能是路径问题、评估器问题等）
    #                 if cycle < max_cycles - 1:  # 不是最后一次迭代
    #                     # 构建错误信息
    #                     error_info = "执行成功但无法评估预测结果，可能是：\n"
    #                     error_info += "1. 预测文件未生成或路径错误\n"
    #                     error_info += "2. 预测文件格式不正确\n"
    #                     error_info += "3. 评估器无法处理预测数据\n"
    #
    #                     # 使用API接口进行修复
    #                     repaired_components = self._handle_evaluation_failure(current_components, error_info)
    #                     if repaired_components and repaired_components != current_components:
    #                         current_components = repaired_components
    #                         print(f"修复后采用新组合: {', '.join(current_components)}")
    #                     else:
    #                         print("修复失败，保持当前组合")
    #         else:
    #             # 【情况2】执行失败
    #             error_msg = ""
    #             if execution_result.get("stderr"):
    #                 error_lines = execution_result['stderr'].split('\n')
    #                 for line in error_lines:
    #                     if "Error" in line or "Exception" in line:
    #                         error_msg = line[:500]
    #                         break
    #             print(f"执行失败: {error_msg or execution_result.get('error', '未知错误')}")
    #             print("进入修复流程...")
    #
    #             # 记录失败
    #             self._update_component_statistics(current_components, False, {})
    #
    #             # 使用API接口进行修复
    #             if cycle < max_cycles - 1:  # 不是最后一次迭代
    #                 error_details = self._get_error_details(execution_result)
    #                 repaired_components = self._handle_execution_failure(current_components, error_details)
    #                 if repaired_components and repaired_components != current_components:
    #                     current_components = repaired_components
    #                     print(f"修复后采用新组合: {', '.join(current_components)}")
    #                 else:
    #                     print("修复失败，保持当前组合")
    #
    #         # 保存结果
    #         result = {
    #             "cycle": cycle + 1,
    #             "components": current_components.copy(),
    #             "execution_result": execution_result,
    #             "metrics": metrics,
    #             "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    #             "status": "success" if execution_result.get("success", False) else "failed",
    #             "iteration_dir": self.current_iteration_dir,
    #             "predictions_file": self.current_predictions_file
    #         }
    #         all_results.append(result)
    #
    #     return all_results

    import re

    def modify_epochs(code_content, new_epochs=50):
        """精确匹配三种epochs写法"""

        modified = code_content

        # 1. 匹配 "EPOCHS = 10" (全大写)
        modified = re.sub(
            r'EPOCHS\s*=\s*\d+',
            f'EPOCHS = {new_epochs}',
            modified
        )

        # 2. 匹配 "epochs = 10" (全小写变量)
        modified = re.sub(
            r'epochs\s*=\s*\d+',
            f'epochs = {new_epochs}',
            modified
        )

        # 3. 匹配 config 字典中的 "'epochs': 10"
        modified = re.sub(
            r"'epochs':\s*\d+",
            f"'epochs': {new_epochs}",
            modified
        )

        return modified

    # def run(self):
    #     """运行完整的自动化流程"""
    #     print("=" * 70)
    #     print("完整版AutoML管道（独立目录版本）")
    #     print("=" * 70)
    #     print(f"数据集: {self.dataset_config.name}")
    #     print(f"组件库: {self.components_path}")
    #     print(f"已处理数据路径: {self.processed_data_path}")
    #     print(f"输出主目录: {self.base_output_dir}")
    #     print(f"每次迭代将创建独立目录")
    #     print("=" * 70)
    #
    #     # 验证已处理数据是否存在
    #     test_data_path = f"{self.processed_data_path}/{self.dataset_config.name}_test.npy"
    #     if not os.path.exists(test_data_path):
    #         print(f"错误：已处理的测试数据不存在: {test_data_path}")
    #         print("请先运行以下步骤：")
    #         print(f"1. 确保原始数据文件存在: {test_data_path}")
    #         print("2. 运行 data_splitter.py 处理数据")
    #         return
    #
    #     # 验证API连接
    #     if not self.validate_api_connection():
    #         print("API连接失败，使用模拟模式")
    #
    #     # 运行优化
    #     results = self.run_optimization_cycle(max_cycles=6)
    #
    #     # 输出总结
    #     print("\n" + "=" * 70)
    #     print("优化完成!")
    #     print("=" * 70)
    #
    #     success_count = sum(1 for r in results if r["status"] == "success")
    #     print(f"成功次数: {success_count}/{len(results)}")
    #
    #     if self.best_result:
    #         print(f"\n最佳结果 (第{self.best_result['cycle']}次迭代，基于验证集):")
    #         metrics = self.best_result.get('metrics', {})
    #         for metric_name, value in metrics.items():
    #             if isinstance(value, float):
    #                 print(f"  {metric_name.upper()}: {value:.6f}")
    #             else:
    #                 print(f"  {metric_name.upper()}: {value}")
    #         print(f"组件: {', '.join(self.best_result['components'])}")
    #         print(f"结果目录: {self.best_result.get('iteration_dir', 'N/A')}")
    #
    #     # 输出性能历史
    #     if self.performance_history:
    #         print(f"\n性能历史记录:")
    #         for perf in self.performance_history[-5:]:
    #             cycle = perf.get("cycle", "N/A")
    #             mse = perf.get("metrics", {}).get("mse", "N/A")
    #             iteration_dir = perf.get("iteration_dir", "N/A")
    #             dir_name = os.path.basename(iteration_dir) if iteration_dir != "N/A" else "N/A"
    #             mse_str = f"{mse:.6f}" if isinstance(mse, float) else str(mse)
    #             print(f"  迭代{cycle}: MSE={mse_str} [目录: {dir_name}]")
    #
    #     # 新增：最终用测试集评估最佳模型
    #     self.evaluate_best_on_test()
    #
    #     print(f"\n所有结果保存在: {self.base_output_dir}")
    #     print(f"组件历史保存在: {self.generated_code_dir}")
    #     print("=" * 70)
    #
    #     # 关闭日志系统
    #     self.logger.close()

    # def run_optimization_cycle(self, max_cycles: int = 10) -> List[Dict[str, Any]]:
    #     """运行优化循环 - 完全基于R²选择最优组合（R²越接近1越好）"""
    #     print("\n" + "=" * 70)
    #     print(f"开始优化循环 (最多{max_cycles}次迭代)")
    #     print("=" * 70)
    #
    #     all_results = []
    #
    #     # 获取初始组件
    #     print("\n获取初始组件组合...")
    #     current_components = self.get_initial_components_from_interface()
    #     # current_components = ['dp_dlinear_01', 'in_wpmixer_01', 'fe_wpmixer_01', 'bb_wpmixer_01', 'oh_dlinear_01', 'lf_fedformer_01', 'ts_fedformer_01', 'inf_fedformer_01']
    #     # current_components = [
    #     #     "dp_patchtst_01",
    #     #     "in_patchtst_01",
    #     #     "fe_patchtst_01",
    #     #     "bb_patchtst_01",
    #     #     "oh_patchtst_01",
    #     #     "lf_fedformer_01",
    #     #     "ts_fedformer_01",
    #     #     "inf_fedformer_01"
    #     # ]
    #     # current_components = [
    #     #     "dp_dlinear_01",
    #     #     "in_mc_01",
    #     #     "fe_patchtst_01",
    #     #     "bb_patchtst_01",
    #     #     "oh_dlinear_01",
    #     #     "lf_mc_01",
    #     #     "ts_general_01",
    #     #     "inf_general_01"
    #     # ]
    #     #测试过:patchtst,tsn,itr,tsrm,nhits,tmixer,mc!,fretts,scinet!,dlinear,lightts,fedformer,koopa,timefilter,wpmixer
    #     def replace_components(current_components, target_framework):
    #         """
    #         根据目标框架替换组件组合中的所有组件
    #
    #         Args:
    #             current_components: 当前组件列表，如 ['dp_tsrm_01', 'in_tsrm_01', ...]
    #             target_framework: 目标框架名称，如 'itr', 'patchtst', 'timxier'等
    #
    #         Returns:
    #             新的组件列表
    #         """
    #         new_components = []
    #
    #         for comp in current_components:
    #             # 分解组件ID，格式如: prefix_framework_number
    #             parts = comp.split('_')
    #             if len(parts) >= 3:
    #                 # 保留前缀和编号，替换中间部分
    #                 prefix = parts[0]  # dp, in, fe, bb, oh, lf, ts, inf
    #                 number = parts[-1]  # 01, 02等
    #                 new_comp = f"{prefix}_{target_framework}_{number}"
    #                 new_components.append(new_comp)
    #             else:
    #                 # 如果格式不符，保留原组件
    #                 new_components.append(comp)
    #
    #         return new_components
    #     # 替换为 iTransformer
    #     # current_components = replace_components(current_components, 'wpmixer')
    #
    #     # 初始化最佳R²（使用-∞确保任何有效R²都能成为新的最优）
    #     best_r2 = float('-inf')
    #
    #     for cycle in range(max_cycles):
    #         self.current_optimization_cycle = cycle + 1
    #         print(f"\n{'=' * 60}")
    #         print(f"第 {cycle + 1}/{max_cycles} 次优化循环")
    #         print(f"{'=' * 60}")
    #
    #         # 为当前迭代设置目录环境
    #         self._setup_iteration_environment(cycle + 1, current_components)
    #
    #         # 生成并执行代码
    #         print("\n生成并执行代码...")
    #         execution_result = self.ensure_successful_execution(current_components, max_fix_attempts=5)
    #
    #         # 评估预测结果（优化过程中使用验证集）
    #         metrics = {}
    #         if execution_result.get("success", False):
    #             print("\n代码执行成功，开始评估预测结果...")
    #             metrics = self.evaluate_predictions(use_test=False)
    #
    #             if metrics:  # 执行成功且有评估结果
    #                 print(f"\n评估指标:")
    #                 for metric_name, value in metrics.items():
    #                     if isinstance(value, float):
    #                         print(f"  {metric_name.upper()}: {value:.6f}")
    #                     else:
    #                         print(f"  {metric_name.upper()}: {value}")
    #
    #                 # ========== 关键修改：完全基于R²更新最佳结果（R²越接近1越好） ==========
    #                 if 'r2' in metrics:
    #                     current_r2 = metrics['r2']
    #
    #                     # R²越接近1越好，所以只有当当前R²大于历史最佳R²时才更新
    #                     if current_r2 > best_r2:
    #                         old_best = best_r2
    #                         best_r2 = current_r2
    #                         self.best_result = {
    #                             "cycle": cycle + 1,
    #                             "components": current_components.copy(),
    #                             "metrics": metrics,
    #                             "r2": current_r2,  # 明确存储R²
    #                             "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    #                             "iteration_dir": self.current_iteration_dir
    #                         }
    #
    #                         if old_best == float('-inf'):
    #                             print(f"\n🏆 首次获得有效R²: {current_r2:.6f}")
    #                         else:
    #                             improvement = current_r2 - old_best
    #                             print(f"\n🏆 新的最佳结果！R²: {current_r2:.6f} (提升了 {improvement:+.6f})")
    #                     else:
    #                         gap = best_r2 - current_r2
    #                         print(f"\n当前R²: {current_r2:.6f} (距离最佳R² {best_r2:.6f} 还差 {gap:.6f})")
    #                 else:
    #                     print("\n警告：评估结果中不包含R²指标")
    #
    #                 # 执行成功且有评估结果，才进行下一轮优化推荐
    #                 if cycle < max_cycles - 1:  # 不是最后一次迭代
    #                     print("\n" + "=" * 50)
    #                     print("执行成功且有评估结果，通过接口获取下一个优化组合...")
    #                     print("=" * 50)
    #
    #                     # 记录性能历史
    #                     performance_record = {
    #                         "cycle": cycle + 1,
    #                         "components": current_components.copy(),
    #                         "metrics": metrics.copy(),
    #                         "execution_success": True,
    #                         "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    #                         "iteration_dir": self.current_iteration_dir
    #                     }
    #                     self.performance_history.append(performance_record)
    #
    #                     # 更新组件统计
    #                     self._update_component_statistics(current_components, True, metrics)
    #
    #                     # 获取新的优化组合
    #                     new_components = self.get_incremental_improvement(
    #                         current_components,
    #                         execution_result,
    #                         metrics
    #                     )
    #
    #                     if new_components and new_components != current_components:
    #                         current_components = new_components
    #                         print(f"\n采用接口推荐的新组合: {', '.join(current_components)}")
    #                     else:
    #                         print("\n接口未提供改进建议，继续使用当前组合")
    #                 else:
    #                     print("\n最后一次迭代完成")
    #             else:
    #                 # 执行成功但评估失败（无评估结果）
    #                 print("执行成功但评估失败，没有获取到评估指标")
    #                 print("进入修复流程...")
    #
    #                 # 记录失败
    #                 self._update_component_statistics(current_components, False, {})
    #
    #                 # 尝试修复（可能是路径问题、评估器问题等）
    #                 if cycle < max_cycles - 1:  # 不是最后一次迭代
    #                     # 构建错误信息
    #                     error_info = "执行成功但无法评估预测结果，可能是：\n"
    #                     error_info += "1. 预测文件未生成或路径错误\n"
    #                     error_info += "2. 预测文件格式不正确\n"
    #                     error_info += "3. 评估器无法处理预测数据\n"
    #
    #                     # 使用API接口进行修复
    #                     repaired_components = self._handle_evaluation_failure(current_components, error_info)
    #                     if repaired_components and repaired_components != current_components:
    #                         current_components = repaired_components
    #                         print(f"修复后采用新组合: {', '.join(current_components)}")
    #                     else:
    #                         print("修复失败，保持当前组合")
    #         else:
    #             # 执行失败
    #             error_msg = ""
    #             if execution_result.get("stderr"):
    #                 error_lines = execution_result['stderr'].split('\n')
    #                 for line in error_lines:
    #                     if "Error" in line or "Exception" in line:
    #                         error_msg = line[:500]
    #                         break
    #             print(f"执行失败: {error_msg or execution_result.get('error', '未知错误')}")
    #             print("进入修复流程...")
    #
    #             # 记录失败
    #             self._update_component_statistics(current_components, False, {})
    #
    #             # 使用API接口进行修复
    #             if cycle < max_cycles - 1:  # 不是最后一次迭代
    #                 error_details = self._get_error_details(execution_result)
    #                 repaired_components = self._handle_execution_failure(current_components, error_details)
    #                 if repaired_components and repaired_components != current_components:
    #                     current_components = repaired_components
    #                     print(f"修复后采用新组合: {', '.join(current_components)}")
    #                 else:
    #                     print("修复失败，保持当前组合")
    #
    #         # 保存结果
    #         result = {
    #             "cycle": cycle + 1,
    #             "components": current_components.copy(),
    #             "execution_result": execution_result,
    #             "metrics": metrics,
    #             "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    #             "status": "success" if execution_result.get("success", False) else "failed",
    #             "iteration_dir": self.current_iteration_dir,
    #             "predictions_file": self.current_predictions_file
    #         }
    #         all_results.append(result)
    #
    #     return all_results
    def run_optimization_cycle(self, max_cycles: int = 10) -> List[Dict[str, Any]]:
        """运行优化循环 - 完全基于R²选择最优组合（R²越接近1越好）"""
        print("\n" + "=" * 70)
        print(f"开始优化循环 (最多{max_cycles}次迭代)")
        print("=" * 70)

        all_results = []

        # 获取初始组件
        print("\n获取初始组件组合...")
        current_components = self.get_initial_components_from_interface()

        # 初始化最佳R²（使用-∞确保任何有效R²都能成为新的最优）
        best_r2 = float('-inf')

        for cycle in range(max_cycles):
            self.current_optimization_cycle = cycle + 1
            print(f"\n{'=' * 60}")
            print(f"第 {cycle + 1}/{max_cycles} 次优化循环")
            print(f"{'=' * 60}")

            # 为当前迭代设置目录环境
            self._setup_iteration_environment(cycle + 1, current_components)

            # 生成并执行代码
            print("\n生成并执行代码...")
            execution_result = self.ensure_successful_execution(current_components, max_fix_attempts=5)

            # 评估预测结果（优化过程中使用验证集）
            metrics = {}
            if execution_result.get("success", False):
                print("\n代码执行成功，开始评估预测结果...")
                metrics = self.evaluate_predictions(use_test=False)

                if metrics:  # 执行成功且有评估结果
                    print(f"\n评估指标:")
                    for metric_name, value in metrics.items():
                        if isinstance(value, float):
                            print(f"  {metric_name.upper()}: {value:.6f}")
                        else:
                            print(f"  {metric_name.upper()}: {value}")

                    # ========== 关键修改：完全基于R²更新最佳结果（R²越接近1越好） ==========
                    if 'r2' in metrics:
                        current_r2 = metrics['r2']

                        # R²越接近1越好，所以只有当当前R²大于历史最佳R²时才更新
                        if current_r2 > best_r2:
                            old_best = best_r2
                            best_r2 = current_r2
                            self.best_result = {
                                "cycle": cycle + 1,
                                "components": current_components.copy(),
                                "metrics": metrics,
                                "r2": current_r2,
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "iteration_dir": self.current_iteration_dir
                            }

                            if old_best == float('-inf'):
                                print(f"\n🏆 首次获得有效R²: {current_r2:.6f}")
                            else:
                                improvement = current_r2 - old_best
                                print(f"\n🏆 新的最佳结果！R²: {current_r2:.6f} (提升了 {improvement:+.6f})")
                        else:
                            gap = best_r2 - current_r2
                            print(f"\n当前R²: {current_r2:.6f} (距离最佳R² {best_r2:.6f} 还差 {gap:.6f})")

                        # ========== 新增：记录性能与token消耗的关联 ==========
                        self.performance_token_records.append({
                            "cycle": cycle + 1,
                            "r2": current_r2,
                            "mse": metrics.get('mse'),
                            "rmse": metrics.get('rmse'),
                            "mae": metrics.get('mae'),
                            "cumulative_tokens": self.total_tokens,
                            "api_calls_so_far": self.api_call_count,
                            "components": current_components.copy(),
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        })

                        # 保存到日志文件
                        try:
                            log_dir = "automl_logs"
                            perf_token_file = os.path.join(log_dir, "performance_token_records.json")
                            existing = []
                            if os.path.exists(perf_token_file):
                                with open(perf_token_file, 'r', encoding='utf-8') as f:
                                    existing = json.load(f)
                            existing.append(self.performance_token_records[-1])
                            with open(perf_token_file, 'w', encoding='utf-8') as f:
                                json.dump(existing, f, ensure_ascii=False, indent=2)
                        except Exception as e:
                            print(f"保存性能-token记录失败: {e}")
                    else:
                        print("\n警告：评估结果中不包含R²指标")

                    # 执行成功且有评估结果，才进行下一轮优化推荐
                    if cycle < max_cycles - 1:  # 不是最后一次迭代
                        print("\n" + "=" * 50)
                        print("执行成功且有评估结果，通过接口获取下一个优化组合...")
                        print("=" * 50)

                        # 记录性能历史
                        performance_record = {
                            "cycle": cycle + 1,
                            "components": current_components.copy(),
                            "metrics": metrics.copy(),
                            "execution_success": True,
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "iteration_dir": self.current_iteration_dir
                        }
                        # 添加去重检查
                        if not any(p.get("cycle") == cycle + 1 for p in self.performance_history):
                            self.performance_history.append(performance_record)
                        self.performance_history.append(performance_record)

                        # 更新组件统计
                        self._update_component_statistics(current_components, True, metrics)

                        # 获取新的优化组合
                        if os.environ.get("AUTOML_FIXED_COMPOSITION", "0") == "1":
                            print("\n固定组合模式：跳过增量优化")
                            new_components = None
                        else:
                            new_components = self.get_incremental_improvement(
                                current_components,
                                execution_result,
                                metrics
                            )

                        if new_components and new_components != current_components:
                            current_components = new_components
                            print(f"\n采用接口推荐的新组合: {', '.join(current_components)}")
                        else:
                            print("\n接口未提供改进建议，继续使用当前组合")
                    else:
                        print("\n最后一次迭代完成")
                else:
                    # 执行成功但评估失败（无评估结果）
                    print("执行成功但评估失败，没有获取到评估指标")
                    print("进入修复流程...")

                    # 记录失败
                    self._update_component_statistics(current_components, False, {})

                    # 尝试修复（可能是路径问题、评估器问题等）
                    if cycle < max_cycles - 1:  # 不是最后一次迭代
                        # 构建错误信息
                        error_info = "执行成功但无法评估预测结果，可能是：\n"
                        error_info += "1. 预测文件未生成或路径错误\n"
                        error_info += "2. 预测文件格式不正确\n"
                        error_info += "3. 评估器无法处理预测数据\n"

                        # 使用API接口进行修复
                        repaired_components = self._handle_evaluation_failure(current_components, error_info)
                        if repaired_components and repaired_components != current_components:
                            current_components = repaired_components
                            print(f"修复后采用新组合: {', '.join(current_components)}")
                        else:
                            print("修复失败，保持当前组合")
            else:
                # 执行失败
                error_msg = ""
                if execution_result.get("stderr"):
                    error_lines = execution_result['stderr'].split('\n')
                    for line in error_lines:
                        if "Error" in line or "Exception" in line:
                            error_msg = line[:500]
                            break
                print(f"执行失败: {error_msg or execution_result.get('error', '未知错误')}")
                print("进入修复流程...")

                # 记录失败
                self._update_component_statistics(current_components, False, {})

                # 使用API接口进行修复
                if cycle < max_cycles - 1:  # 不是最后一次迭代
                    error_details = self._get_error_details(execution_result)
                    repaired_components = self._handle_execution_failure(current_components, error_details)
                    if repaired_components and repaired_components != current_components:
                        current_components = repaired_components
                        print(f"修复后采用新组合: {', '.join(current_components)}")
                    else:
                        print("修复失败，保持当前组合")

            # 保存结果
            result = {
                "cycle": cycle + 1,
                "components": current_components.copy(),
                "execution_result": execution_result,
                "metrics": metrics,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": "success" if execution_result.get("success", False) else "failed",
                "iteration_dir": self.current_iteration_dir,
                "predictions_file": self.current_predictions_file
            }
            all_results.append(result)

        return all_results

    # def run(self):
    #     """运行完整的自动化流程 - 完全基于R²（R²越接近1越好）"""
    #     print("=" * 70)
    #     print("完整版AutoML管道（独立目录版本）")
    #     print("=" * 70)
    #     print(f"数据集: {self.dataset_config.name}")
    #     print(f"组件库: {self.components_path}")
    #     print(f"已处理数据路径: {self.processed_data_path}")
    #     print(f"输出主目录: {self.base_output_dir}")
    #     print(f"每次迭代将创建独立目录")
    #     print("=" * 70)
    #
    #     # 验证已处理数据是否存在
    #     test_data_path = f"{self.processed_data_path}/{self.dataset_config.name}_test.npy"
    #     if not os.path.exists(test_data_path):
    #         print(f"错误：已处理的测试数据不存在: {test_data_path}")
    #         print("请先运行以下步骤：")
    #         print(f"1. 确保原始数据文件存在: {test_data_path}")
    #         print("2. 运行 data_splitter.py 处理数据")
    #         return
    #
    #     # 验证API连接
    #     if not self.validate_api_connection():
    #         print("API连接失败，使用模拟模式")
    #
    #     # 运行优化
    #     results = self.run_optimization_cycle(max_cycles=6)
    #
    #     # 输出总结
    #     print("\n" + "=" * 70)
    #     print("优化完成!")
    #     print("=" * 70)
    #
    #     success_count = sum(1 for r in results if r["status"] == "success")
    #     print(f"成功次数: {success_count}/{len(results)}")
    #
    #     # ========== 基于R²显示最佳结果（R²越接近1越好） ==========
    #     if self.best_result:
    #         best_r2 = self.best_result.get('r2', self.best_result.get('metrics', {}).get('r2', 'N/A'))
    #         print(f"\n🏆 最佳结果 (第{self.best_result['cycle']}次迭代，基于R²选择):")
    #
    #         # 显示所有指标
    #         metrics = self.best_result.get('metrics', {})
    #         for metric_name, value in metrics.items():
    #             if isinstance(value, float):
    #                 if metric_name == 'r2':
    #                     print(f"  📈 R²: {value:.6f} (决定系数，越接近1越好)")
    #                 else:
    #                     print(f"  {metric_name.upper()}: {value:.6f}")
    #             else:
    #                 print(f"  {metric_name.upper()}: {value}")
    #
    #         print(f"\n最优组件组合:")
    #         for i, comp_id in enumerate(self.best_result['components'], 1):
    #             component = self.component_dict.get(comp_id, {})
    #             framework = component.get('framework', 'Unknown')
    #             print(f"  {i}. {comp_id} ({framework})")
    #
    #         print(f"\n结果目录: {self.best_result.get('iteration_dir', 'N/A')}")
    #
    #     # 输出性能历史（按R²降序排序，越大的越好）
    #     if self.performance_history:
    #         print(f"\n性能历史记录 (按R²从高到低排序):")
    #
    #         # 过滤出有R²指标的成功记录
    #         valid_performances = []
    #         for perf in self.performance_history:
    #             if perf.get("execution_success", False):
    #                 r2 = perf.get("metrics", {}).get('r2', None)
    #                 if r2 is not None:
    #                     valid_performances.append((r2, perf))
    #
    #         # 按R²降序排序（越大的越好）
    #         valid_performances.sort(reverse=True, key=lambda x: x[0])
    #
    #         for i, (r2, perf) in enumerate(valid_performances[:5], 1):  # 显示前5个
    #             cycle = perf.get("cycle", "N/A")
    #             iteration_dir = perf.get("iteration_dir", "N/A")
    #             dir_name = os.path.basename(iteration_dir) if iteration_dir != "N/A" else "N/A"
    #             medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
    #             print(f"  {medal} 迭代{cycle}: R²={r2:.6f} [目录: {dir_name}]")
    #
    #     # 最终用测试集评估最佳模型
    #     self.evaluate_best_on_test()
    #
    #     print(f"\n所有结果保存在: {self.base_output_dir}")
    #     print(f"组件历史保存在: {self.generated_code_dir}")
    #     print("=" * 70)
    #
    #     # 关闭日志系统
    #     self.logger.close()
    def run(self):
        """运行完整的自动化流程 - 完全基于R²（R²越接近1越好）"""
        seed = int(os.environ.get("AUTOML_SEED", "42"))
        random.seed(seed)
        np.random.seed(seed)
        print("=" * 70)
        print(f"随机种子: {seed}")
        print("完整版AutoML管道（独立目录版本）")
        print("=" * 70)
        print(f"数据集: {self.dataset_config.name}")
        print(f"组件库: {self.components_path}")
        print(f"已处理数据路径: {self.processed_data_path}")
        print(f"输出主目录: {self.base_output_dir}")
        print(f"每次迭代将创建独立目录")
        print("=" * 70)

        # 归档上一轮结果（history/<时间>_<数据集>/），并写入本轮 run_meta.json
        self._archive_previous_run()

        # 验证已处理数据是否存在
        test_data_path = f"{self.processed_data_path}/{self.dataset_config.name}_test.npy"
        if not os.path.exists(test_data_path):
            print(f"错误：已处理的测试数据不存在: {test_data_path}")
            print("请先运行以下步骤：")
            print(f"1. 确保原始数据文件存在: {test_data_path}")
            print("2. 运行 data_splitter.py 处理数据")
            return

        # 验证API连接
        if not self.validate_api_connection():
            print("API连接失败，使用模拟模式")

        # 运行优化
        max_cycles_env = int(os.environ.get("AUTOML_MAX_CYCLES", "6"))
        print(f"本次最大迭代次数: {max_cycles_env}")
        results = self.run_optimization_cycle(max_cycles=max_cycles_env)

        # 输出总结
        print("\n" + "=" * 70)
        print("优化完成!")
        print("=" * 70)

        success_count = sum(1 for r in results if r["status"] == "success")
        print(f"成功次数: {success_count}/{len(results)}")

        # ========== 基于R²显示最佳结果（R²越接近1越好） ==========
        if self.best_result:
            best_r2 = self.best_result.get('r2', self.best_result.get('metrics', {}).get('r2', 'N/A'))
            print(f"\n🏆 最佳结果 (第{self.best_result['cycle']}次迭代，基于R²选择):")

            # 显示所有指标
            metrics = self.best_result.get('metrics', {})
            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    if metric_name == 'r2':
                        print(f"  📈 R²: {value:.6f} (决定系数，越接近1越好)")
                    else:
                        print(f"  {metric_name.upper()}: {value:.6f}")
                else:
                    print(f"  {metric_name.upper()}: {value}")

            print(f"\n最优组件组合:")
            for i, comp_id in enumerate(self.best_result['components'], 1):
                component = self.component_dict.get(comp_id, {})
                framework = component.get('framework', 'Unknown')
                print(f"  {i}. {comp_id} ({framework})")

            print(f"\n结果目录: {self.best_result.get('iteration_dir', 'N/A')}")

        # 输出性能历史（按R²降序排序，越大的越好）
        if self.performance_history:
            print(f"\n性能历史记录 (按R²从高到低排序):")

            # 过滤出有R²指标的成功记录
            valid_performances = []
            for perf in self.performance_history:
                if perf.get("execution_success", False):
                    r2 = perf.get("metrics", {}).get('r2', None)
                    if r2 is not None:
                        valid_performances.append((r2, perf))

            # ========== 在这里添加去重 ==========
            # 按 cycle 去重（保留每个迭代的最佳 R² 记录）
            unique = {}
            for r2, perf in valid_performances:
                cycle = perf.get("cycle")
                if cycle not in unique or r2 > unique[cycle][0]:  # 保留 R² 更高的
                    unique[cycle] = (r2, perf)
            # 将去重后的值重新放入列表
            valid_performances = list(unique.values())

            # 按R²降序排序（越大的越好）
            valid_performances.sort(reverse=True, key=lambda x: x[0])

            for i, (r2, perf) in enumerate(valid_performances[:5], 1):
                cycle = perf.get("cycle", "N/A")
                iteration_dir = perf.get("iteration_dir", "N/A")
                dir_name = os.path.basename(iteration_dir) if iteration_dir != "N/A" else "N/A"
                medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
                print(f"  {medal} 迭代{cycle}: R²={r2:.6f} [目录: {dir_name}]")

        # 最终用测试集评估最佳模型
        self.evaluate_best_on_test()

        # ========== 新增：打印token汇总 ==========
        try:
            self.print_token_summary()
        except Exception as e:
            print(f"打印token汇总时出错: {e}")

        print(f"\n所有结果保存在: {self.base_output_dir}")
        print(f"组件历史保存在: {self.generated_code_dir}")
        print("=" * 70)

        # 关闭日志系统
        self.logger.close()


# 使用示例
if __name__ == "__main__":
    split = data_splitter.process_common_datasets()
    # 运行管道
    pipeline = CompleteAutoMLPipeline(
        components_path="package_pro2_v3_1.json",
        dataset_name=os.environ.get("AUTOML_DATASET", "etth1"),
        data_config_path="data_config.yaml"

    )
    #     # pipeline.default_epochs = 10
    pipeline.run()
#
#
#
#     # 测试 get_incremental_improvement
#     print("\n" + "=" * 60)
#     print("测试 get_incremental_improvement 方法")
#     print("=" * 60)
#
#     # 准备测试数据
#     test_components = [
#         "dp_dlinear_01",
#         "in_wpmixer_01",
#         "fe_wpmixer_01",
#         "bb_wpmixer_01",
#         "oh_dlinear_01",
#         "lf_fedformer_01",
#         "ts_fedformer_01",
#         "inf_fedformer_01"
#     ]
#
#     test_metrics = {
#         'r2': 0.884091,
#         'mse': 1.011558,
#         'rmse': 1.005762,
#         'mae': 0.701197,
#         'mape': 22.151985,
#         'smape': 25.248434,
#         'bias': 0.008369
#     }
#
#     test_execution_result = {
#         'success': True,
#         'output': '执行成功',
#         'predictions_path': 'predictions.npy'
#     }
#
#     # 直接调用方法
#     try:
#         new_components = pipeline.get_incremental_improvement(
#             current_components=test_components,
#             execution_result=test_execution_result,
#             metrics=test_metrics
#         )
#
#         if new_components:
#             print(f"\n✅ 成功获取优化建议:")
#             print(f"新组件组合: {new_components}")
#         else:
#             print("\n❌ 未获取到优化建议")
#
#     except Exception as e:
#         print(f"\n❌ 调用失败: {e}")
#         import traceback
#
#         traceback.print_exc()

