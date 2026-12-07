# data_splitter.py
import pandas as pd
import numpy as np
import os
from typing import Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class TimeSeriesDataSplitter:
    """时序数据通用划分器 - 7:2:1比例划分"""

    def __init__(self, data_path: str, output_dir: str = "./processed_data"):
        self.data_path = data_path
        self.output_dir = output_dir
        self.data = None

    def load_data(self) -> pd.DataFrame:
        """加载数据并识别时间戳列"""
        print(f"加载数据: {self.data_path}")
        df = pd.read_csv(self.data_path)

        # 识别时间戳列
        timestamp_cols = [col for col in df.columns
                          if any(keyword in col.lower()
                                 for keyword in ['date', 'time', 'timestamp'])]

        if timestamp_cols:
            # 将时间戳列转换为datetime并设为索引
            df[timestamp_cols[0]] = pd.to_datetime(df[timestamp_cols[0]])
            df = df.set_index(timestamp_cols[0])
            print(f"使用时间戳列: {timestamp_cols[0]}")
        else:
            # 如果没有时间戳列，创建默认时间索引
            df.index = pd.date_range(start='2020-01-01', periods=len(df), freq='H')
            print("未找到时间戳列，创建默认时间索引")

        self.data = df
        print(f"数据形状: {df.shape}")
        return df

    def identify_target_column(self, target_hint: str = "OT") -> str:
        """识别目标列"""
        if target_hint in self.data.columns:
            return target_hint
        elif len(self.data.columns) > 0:
            # 如果没有指定目标列，返回第一列
            return self.data.columns[0]
        else:
            raise ValueError("数据中没有找到目标列")

    def split_data(self, train_ratio: float = 0.7, val_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """按比例划分数据 - 7:2:1比例"""
        if self.data is None:
            self.load_data()

        total_len = len(self.data)
        train_end = int(total_len * train_ratio)
        val_end = int(total_len * (train_ratio + val_ratio))

        train_data = self.data.iloc[:train_end].values
        val_data = self.data.iloc[train_end:val_end].values
        test_data = self.data.iloc[val_end:].values

        print(f"数据划分结果:")
        print(f"  训练集: {train_data.shape} ({train_ratio:.1%})")
        print(f"  验证集: {val_data.shape} ({val_ratio:.1%})")
        print(f"  测试集: {test_data.shape} ({(1 - train_ratio - val_ratio):.1%})")

        return train_data, val_data, test_data

    def save_split_data(self, dataset_name: str, train_data: np.ndarray,
                        val_data: np.ndarray, test_data: np.ndarray,
                        target_column: str = "OT") -> dict:
        """保存划分后的数据"""
        # 创建数据集目录
        dataset_dir = os.path.join(self.output_dir, dataset_name)
        os.makedirs(dataset_dir, exist_ok=True)

        # 保存数据
        train_file = os.path.join(dataset_dir, f"{dataset_name}_train.npy")
        val_file = os.path.join(dataset_dir, f"{dataset_name}_val.npy")
        test_file = os.path.join(dataset_dir, f"{dataset_name}_test.npy")

        np.save(train_file, train_data)
        np.save(val_file, val_data)
        np.save(test_file, test_data)

        # 创建元数据文件
        metadata = {
            "dataset_name": dataset_name,
            "target_column": target_column,
            "train_shape": train_data.shape,
            "val_shape": val_data.shape,
            "test_shape": test_data.shape,
            "train_ratio": 0.7,
            "val_ratio": 0.2,
            "test_ratio": 0.1,
            "total_samples": len(train_data) + len(val_data) + len(test_data),
            "features": train_data.shape[1] if len(train_data.shape) > 1 else 1,
            "data_path": self.data_path
        }

        metadata_file = os.path.join(dataset_dir, f"{dataset_name}_metadata.json")
        import json
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"数据已保存到: {dataset_dir}")
        print(f"元数据已保存: {metadata_file}")

        return metadata

    def process_dataset(self, dataset_name: str, target_column: str = "OT") -> dict:
        """完整处理流程：加载->划分->保存"""
        print(f"\n开始处理数据集: {dataset_name}")

        # 加载数据
        self.load_data()

        # 识别目标列
        actual_target = self.identify_target_column(target_column)
        print(f"目标列: {actual_target}")

        # 划分数据
        train_data, val_data, test_data = self.split_data()

        # 保存数据
        metadata = self.save_split_data(dataset_name, train_data, val_data, test_data, actual_target)

        return metadata


def process_common_datasets():
    """处理常见的时序数据集"""
    datasets_config = {
        "electricity": {
            "path": "./data/electricity.csv",
            "target_column": "OT",
            "seq_len": 96,
            "pred_len": 24
        },
        "ETTh1": {
            "path": "./data/ETTh1.csv",
            "target_column": "OT",
            "seq_len": 96,
            "pred_len": 24
        },
        "exchange_rate": {
            "path": "./data/exchange_rate.csv",
            "target_column": "OT",
            "seq_len": 96,
            "pred_len": 24
        },
        "ETTh2": {
            "path": "./data/ETTh2.csv",
            "target_column": "OT",
            "seq_len": 96,
            "pred_len": 24
        },
        "ETTm1": {
            "path": "./data/ETTm1.csv",
            "target_column": "OT",
            "seq_len": 96,
            "pred_len": 24
        },
        "ETTm2": {
            "path": "./data/ETTm2.csv",
            "target_column": "OT",
            "seq_len": 96,
            "pred_len": 24
        },
        "traffic": {
            "path": "./data/traffic.csv",
            "target_column": "OT",
            "seq_len": 96,
            "pred_len": 24
        },
        "weather": {
            "path": "./data/weather.csv",
            "target_column": "OT",
            "seq_len": 96,
            "pred_len": 24
        },
        "national_illness": {
            "path": "./data/national_illness.csv",
            "target_column": "OT",
            "seq_len": 48,
            "pred_len": 12
        }
    }

    results = {}

    for dataset_name, config in datasets_config.items():
        if os.path.exists(config["path"]):
            print(f"\n处理数据集: {dataset_name}")
            try:
                splitter = TimeSeriesDataSplitter(config["path"])
                metadata = splitter.process_dataset(
                    dataset_name=dataset_name,
                    target_column=config["target_column"]
                )
                results[dataset_name] = metadata
            except Exception as e:
                print(f"处理数据集 {dataset_name} 时出错: {e}")
        else:
            print(f"数据文件不存在: {config['path']}")

    return results


if __name__ == "__main__":
    # 处理常见数据集
    results = process_common_datasets()

    print("\n" + "=" * 60)
    print("数据划分完成总结")
    print("=" * 60)
    for dataset, metadata in results.items():
        print(f"数据集: {dataset}")
        print(f"  训练集: {metadata['train_shape']}")
        print(f"  验证集: {metadata['val_shape']}")
        print(f"  测试集: {metadata['test_shape']}")
        print(f"  特征数: {metadata['features']}")
        print("-" * 30)

# import pandas as pd
# import numpy as np
# import os
# from typing import Tuple, Optional
# import warnings
# import json
#
# warnings.filterwarnings('ignore')
#
#
# class TimeSeriesDataSplitter:
#     """时序数据通用划分器 - 7:2:1比例划分，确保保存为普通float32格式"""
#
#     def __init__(self, data_path: str, output_dir: str = "./processed_data"):
#         self.data_path = data_path
#         self.output_dir = output_dir
#         self.data = None
#
#     def load_data(self) -> pd.DataFrame:
#         """加载数据并识别时间戳列"""
#         print(f"加载数据: {self.data_path}")
#         df = pd.read_csv(self.data_path)
#
#         # 识别时间戳列
#         timestamp_cols = [col for col in df.columns
#                           if any(keyword in col.lower()
#                                  for keyword in ['date', 'time', 'timestamp'])]
#
#         if timestamp_cols:
#             # 将时间戳列转换为datetime并设为索引
#             df[timestamp_cols[0]] = pd.to_datetime(df[timestamp_cols[0]])
#             df = df.set_index(timestamp_cols[0])
#             print(f"使用时间戳列: {timestamp_cols[0]}")
#         else:
#             # 如果没有时间戳列，创建默认时间索引
#             df.index = pd.date_range(start='2020-01-01', periods=len(df), freq='H')
#             print("未找到时间戳列，创建默认时间索引")
#
#         self.data = df
#         print(f"数据形状: {df.shape}")
#         print(f"数据列: {df.columns.tolist()}")
#         return df
#
#     def identify_target_column(self, target_hint: str = "OT") -> str:
#         """识别目标列"""
#         if target_hint in self.data.columns:
#             return target_hint
#         elif len(self.data.columns) > 0:
#             # 如果没有指定目标列，返回第一列
#             return self.data.columns[0]
#         else:
#             raise ValueError("数据中没有找到目标列")
#
#     def split_data(self, train_ratio: float = 0.7, val_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
#         """按比例划分数据 - 7:2:1比例"""
#         if self.data is None:
#             self.load_data()
#
#         total_len = len(self.data)
#         train_end = int(total_len * train_ratio)
#         val_end = int(total_len * (train_ratio + val_ratio))
#
#         train_data = self.data.iloc[:train_end].values
#         val_data = self.data.iloc[train_end:val_end].values
#         test_data = self.data.iloc[val_end:].values
#
#         print(f"数据划分结果:")
#         print(f"  训练集: {train_data.shape} ({train_ratio:.1%})")
#         print(f"  验证集: {val_data.shape} ({val_ratio:.1%})")
#         print(f"  测试集: {test_data.shape} ({(1 - train_ratio - val_ratio):.1%})")
#
#         return train_data, val_data, test_data
#
#     def ensure_float32(self, data: np.ndarray) -> np.ndarray:
#         """
#         确保数据是普通的float32格式
#         这是关键修复：处理所有可能的非数值类型
#         """
#         # 检查数据类型
#         print(f"  原始数据类型: {data.dtype}")
#
#         # 如果是object类型，需要转换
#         if data.dtype == np.object_:
#             print(f"  检测到object数组，转换为float32...")
#
#             # 检查第一个元素类型，判断是否需要特殊处理
#             flat_data = data.flatten()
#             if len(flat_data) > 0:
#                 first_elem = flat_data[0]
#                 print(f"  第一个元素类型: {type(first_elem)}")
#
#                 # 如果是字符串类型（如traffic数据集）
#                 if isinstance(first_elem, str):
#                     print(f"  检测到字符串格式，解析中...")
#
#                     def parse_value(x):
#                         if isinstance(x, str):
#                             # 处理 '0.031300$0.056000' 格式
#                             if '$' in x:
#                                 return float(x.split('$')[0])
#                             try:
#                                 return float(x)
#                             except:
#                                 return 0.0
#                         elif isinstance(x, (int, float)):
#                             return float(x)
#                         elif x is None:
#                             return 0.0
#                         else:
#                             try:
#                                 return float(x)
#                             except:
#                                 return 0.0
#
#                     # 向量化解析
#                     v_parse = np.vectorize(parse_value)
#                     float_data = v_parse(data).astype(np.float32)
#                     print(f"  字符串解析完成")
#                     return float_data
#
#                 # 如果是其他object类型，尝试直接astype
#                 try:
#                     float_data = data.astype(np.float32)
#                     print(f"  直接转换成功")
#                     return float_data
#                 except:
#                     # 如果astype失败，逐元素转换
#                     print(f"  逐元素转换...")
#                     result = np.zeros_like(data, dtype=np.float32)
#                     for i in range(data.shape[0]):
#                         for j in range(data.shape[1] if data.ndim > 1 else 1):
#                             val = data[i, j] if data.ndim > 1 else data[i]
#                             try:
#                                 result[i, j] = float(val)
#                             except:
#                                 result[i, j] = 0.0
#                     print(f"  逐元素转换完成")
#                     return result
#
#         # 如果是其他数值类型，确保是float32
#         elif data.dtype != np.float32:
#             print(f"  转换 {data.dtype} 为 float32")
#             return data.astype(np.float32)
#
#         # 已经是float32，直接返回
#         return data
#
#     def save_split_data(self, dataset_name: str, train_data: np.ndarray,
#                         val_data: np.ndarray, test_data: np.ndarray,
#                         target_column: str = "OT") -> dict:
#         """保存划分后的数据 - 确保保存为普通float32格式"""
#
#         print(f"\n处理数据集 {dataset_name} 的数据格式...")
#
#         # 确保所有数据都是float32格式
#         train_data = self.ensure_float32(train_data)
#         val_data = self.ensure_float32(val_data)
#         test_data = self.ensure_float32(test_data)
#
#         # 创建数据集目录
#         dataset_dir = os.path.join(self.output_dir, dataset_name)
#         os.makedirs(dataset_dir, exist_ok=True)
#
#         # 保存数据（使用默认参数，不需要allow_pickle）
#         train_file = os.path.join(dataset_dir, f"{dataset_name}_train.npy")
#         val_file = os.path.join(dataset_dir, f"{dataset_name}_val.npy")
#         test_file = os.path.join(dataset_dir, f"{dataset_name}_test.npy")
#
#         np.save(train_file, train_data)
#         np.save(val_file, val_data)
#         np.save(test_file, test_data)
#
#         print(f"数据保存完成:")
#         print(f"  训练集: {train_file} -> 形状 {train_data.shape}, 类型 {train_data.dtype}")
#         print(f"  验证集: {val_file} -> 形状 {val_data.shape}, 类型 {val_data.dtype}")
#         print(f"  测试集: {test_file} -> 形状 {test_data.shape}, 类型 {test_data.dtype}")
#
#         # 创建元数据文件
#         metadata = {
#             "dataset_name": dataset_name,
#             "target_column": target_column,
#             "train_shape": list(train_data.shape),
#             "val_shape": list(val_data.shape),
#             "test_shape": list(test_data.shape),
#             "train_ratio": 0.7,
#             "val_ratio": 0.2,
#             "test_ratio": 0.1,
#             "total_samples": len(train_data) + len(val_data) + len(test_data),
#             "features": train_data.shape[1] if len(train_data.shape) > 1 else 1,
#             "data_path": self.data_path,
#             "data_type": str(train_data.dtype),
#             "is_numeric": True
#         }
#
#         metadata_file = os.path.join(dataset_dir, f"{dataset_name}_metadata.json")
#         with open(metadata_file, 'w', encoding='utf-8') as f:
#             json.dump(metadata, f, indent=2, ensure_ascii=False)
#
#         print(f"元数据已保存: {metadata_file}")
#
#         # 验证保存的文件
#         self.verify_saved_files(dataset_dir, dataset_name)
#
#         return metadata
#
#     def verify_saved_files(self, dataset_dir: str, dataset_name: str):
#         """验证保存的文件是否可以正常加载"""
#         print(f"\n验证保存的文件...")
#
#         files = [
#             f"{dataset_name}_train.npy",
#             f"{dataset_name}_val.npy",
#             f"{dataset_name}_test.npy"
#         ]
#
#         for file_name in files:
#             file_path = os.path.join(dataset_dir, file_name)
#             try:
#                 # 尝试加载（不使用allow_pickle）
#                 data = np.load(file_path)
#                 print(f"  ✅ {file_name}: 形状 {data.shape}, 类型 {data.dtype}")
#
#                 # 验证数据范围
#                 if data.size > 0:
#                     print(f"     数据范围: [{np.min(data):.4f}, {np.max(data):.4f}]")
#
#             except Exception as e:
#                 print(f"  ❌ {file_name} 验证失败: {e}")
#
#     def process_dataset(self, dataset_name: str, target_column: str = "OT") -> dict:
#         """完整处理流程：加载->划分->转换->保存"""
#         print(f"\n{'=' * 60}")
#         print(f"开始处理数据集: {dataset_name}")
#         print(f"{'=' * 60}")
#
#         # 加载数据
#         self.load_data()
#
#         # 识别目标列
#         actual_target = self.identify_target_column(target_column)
#         print(f"目标列: {actual_target}")
#
#         # 划分数据
#         train_data, val_data, test_data = self.split_data()
#
#         # 保存数据（自动进行格式转换）
#         metadata = self.save_split_data(dataset_name, train_data, val_data, test_data, actual_target)
#
#         return metadata
#
#
# def process_common_datasets():
#     """处理常见的时序数据集"""
#     datasets_config = {
#         "electricity": {
#             "path": "./data/electricity.csv",
#             "target_column": "OT",
#             "seq_len": 96,
#             "pred_len": 24
#         },
#         "ETTh1": {
#             "path": "./data/ETTh1.csv",
#             "target_column": "OT",
#             "seq_len": 96,
#             "pred_len": 24
#         },
#         "exchange_rate": {
#             "path": "./data/exchange_rate.csv",
#             "target_column": "OT",
#             "seq_len": 96,
#             "pred_len": 24
#         },
#         "traffic": {
#             "path": "./data/traffic.csv",
#             "target_column": "OT",
#             "seq_len": 96,
#             "pred_len": 24
#         },
#         "weather": {
#             "path": "./data/weather.csv",
#             "target_column": "OT",
#             "seq_len": 96,
#             "pred_len": 24
#         }
#     }
#
#     results = {}
#
#     for dataset_name, config in datasets_config.items():
#         if os.path.exists(config["path"]):
#             print(f"\n处理数据集: {dataset_name}")
#             try:
#                 splitter = TimeSeriesDataSplitter(config["path"])
#                 metadata = splitter.process_dataset(
#                     dataset_name=dataset_name,
#                     target_column=config["target_column"]
#                 )
#                 results[dataset_name] = metadata
#             except Exception as e:
#                 print(f"处理数据集 {dataset_name} 时出错: {e}")
#                 import traceback
#                 traceback.print_exc()
#         else:
#             print(f"数据文件不存在: {config['path']}")
#
#     return results
#
#
# def fix_existing_npy_files(data_dir: str, dataset_names: list = None):
#     """
#     修复已存在的.npy文件，将其转换为普通float32格式
#
#     Args:
#         data_dir: 数据目录，如 './processed_data'
#         dataset_names: 要修复的数据集列表，None表示全部
#     """
#     print(f"\n{'=' * 60}")
#     print("修复已存在的.npy文件")
#     print(f"{'=' * 60}")
#
#     if dataset_names is None:
#         # 获取所有子目录
#         dataset_names = [d for d in os.listdir(data_dir)
#                          if os.path.isdir(os.path.join(data_dir, d))]
#
#     for dataset_name in dataset_names:
#         dataset_dir = os.path.join(data_dir, dataset_name)
#         if not os.path.exists(dataset_dir):
#             continue
#
#         print(f"\n修复数据集: {dataset_name}")
#
#         files = [
#             f"{dataset_name}_train.npy",
#             f"{dataset_name}_val.npy",
#             f"{dataset_name}_test.npy"
#         ]
#
#         for file_name in files:
#             file_path = os.path.join(dataset_dir, file_name)
#             if not os.path.exists(file_path):
#                 continue
#
#             try:
#                 # 尝试加载（可能需要allow_pickle）
#                 try:
#                     data = np.load(file_path, allow_pickle=True)
#                 except:
#                     data = np.load(file_path)
#
#                 print(f"  处理: {file_name}")
#                 print(f"    原始类型: {data.dtype}, 形状: {data.shape}")
#
#                 # 转换为float32
#                 if data.dtype == np.object_:
#                     print(f"    检测到object数组，转换中...")
#
#                     # 检查第一个元素
#                     flat_data = data.flatten()
#                     if len(flat_data) > 0 and isinstance(flat_data[0], str):
#                         # 处理字符串格式
#                         def parse_val(x):
#                             if isinstance(x, str) and '$' in x:
#                                 return float(x.split('$')[0])
#                             try:
#                                 return float(x)
#                             except:
#                                 return 0.0
#
#                         v_parse = np.vectorize(parse_val)
#                         new_data = v_parse(data).astype(np.float32)
#                     else:
#                         # 直接转换
#                         new_data = data.astype(np.float32)
#                 else:
#                     new_data = data.astype(np.float32)
#
#                 # 保存回原文件（覆盖）
#                 np.save(file_path, new_data)
#                 print(f"    已转换为: {new_data.dtype}")
#
#                 # 验证
#                 verify = np.load(file_path)
#                 print(f"    验证成功: {verify.dtype}")
#
#             except Exception as e:
#                 print(f"  处理失败 {file_name}: {e}")
#
#
# if __name__ == "__main__":
#     # 1. 处理新数据集
#     results = process_common_datasets()
#
#     # 2. 修复已存在的npy文件（如果需要）
#     # fix_existing_npy_files("./processed_data")
#
#     print("\n" + "=" * 60)
#     print("数据划分完成总结")
#     print("=" * 60)
#     for dataset, metadata in results.items():
#         print(f"数据集: {dataset}")
#         print(f"  训练集: {metadata['train_shape']}")
#         print(f"  验证集: {metadata['val_shape']}")
#         print(f"  测试集: {metadata['test_shape']}")
#         print(f"  特征数: {metadata['features']}")
#         print(f"  数据类型: {metadata['data_type']}")
#         print("-" * 30)