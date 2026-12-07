# enhanced_evaluator.py
import numpy as np
import pandas as pd
import json
import os
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error


class OverlappingWindowEvaluator:
    """重叠窗口评估器 - 用于时序预测的滑动窗口评估"""

    def __init__(self,
                 test_data_path: str,
                 target_column_index: int = -1,  # 目标列在预处理数据中的索引
                 seq_len: int = 96,
                 pred_len: int = 24,
                 scaler_path: Optional[str] = None):
        """
        初始化重叠窗口评估器

        Args:
            test_data_path: 预处理后的测试数据路径 (.npy文件)
            target_column_index: 目标列在预处理数据中的索引，默认-1（最后一列）
            seq_len: 历史序列长度
            pred_len: 预测长度
            scaler_path: 标准化器路径（用于反标准化）
        """
        self.test_data_path = test_data_path
        self.target_column_index = target_column_index
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.scaler_path = scaler_path

        # 加载预处理后的测试数据
        self.test_data = self.load_test_data()

        # 创建重叠窗口的真实值
        self.overlapping_targets = self.create_overlapping_targets()

        # 预测结果
        self.predictions = None
        self.metrics = {}
        self.evaluation_history = []

        # 加载标准化器（如果存在）
        self.scaler = self.load_scaler()

        # # 创建输出目录
        # self.output_dir = "evaluation_results"
        # if not os.path.exists(self.output_dir):
        #     os.makedirs(self.output_dir)

    def load_test_data(self) -> np.ndarray:
        """加载预处理后的测试数据"""
        print(f"加载预处理后的测试数据: {self.test_data_path}")
        if not os.path.exists(self.test_data_path):
            raise FileNotFoundError(f"测试数据文件不存在: {self.test_data_path}")

        test_data = np.load(self.test_data_path)
        print(f"测试数据形状: {test_data.shape}")
        return test_data

    def load_scaler(self):
        """加载标准化器"""
        if self.scaler_path and os.path.exists(self.scaler_path):
            import pickle
            with open(self.scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            print(f"已加载标准化器: {self.scaler_path}")
            return scaler
        else:
            print("未找到标准化器，将使用原始尺度评估")
            return None

    def create_overlapping_targets(self) -> np.ndarray:
        """
        创建重叠窗口的真实值
        按照滑动窗口方式提取目标序列
        """
        print(f"创建重叠窗口的真实值...")
        print(f"  历史长度: {self.seq_len}, 预测长度: {self.pred_len}")

        # 提取目标序列
        if len(self.test_data.shape) == 2:
            target_sequence = self.test_data[:, self.target_column_index]
        elif len(self.test_data.shape) == 1:
            target_sequence = self.test_data
        else:
            raise ValueError(f"不支持的数据形状: {self.test_data.shape}")

        print(f"  目标序列长度: {len(target_sequence)}")

        # 创建重叠窗口
        overlapping_targets = []
        for i in range(len(target_sequence) - self.seq_len - self.pred_len + 1):
            # 提取预测目标窗口
            target_window = target_sequence[i + self.seq_len:i + self.seq_len + self.pred_len]
            overlapping_targets.append(target_window)

        overlapping_targets = np.array(overlapping_targets)
        print(f"  重叠窗口目标形状: {overlapping_targets.shape}")

        return overlapping_targets

    def load_predictions(self, prediction_file: str = "predictions.npy") -> bool:
        """加载预测结果"""
        if not os.path.exists(prediction_file):
            print(f"错误: 预测文件 '{prediction_file}' 不存在")
            return False

        try:
            self.predictions = np.load(prediction_file)
            print(f"成功加载预测结果，形状: {self.predictions.shape}")

            # 检查预测结果的形状
            if len(self.predictions.shape) > 1:
                print(f"预测结果维度: {self.predictions.shape}")
                # 如果是多步预测，可能需要处理
                if self.predictions.shape[1] == self.pred_len:
                    print("预测结果与预测长度匹配")
                else:
                    print(f"警告: 预测步长({self.predictions.shape[1]})与配置的预测长度({self.pred_len})不匹配")

            return True

        except Exception as e:
            print(f"加载预测结果时出错: {e}")
            return False

    def align_predictions_with_overlapping_targets(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        按重叠窗口对齐预测值和真实值
        将多步预测与对应的重叠窗口目标对齐
        """
        if self.predictions is None:
            raise ValueError("预测结果未加载")

        # 确保预测结果是3D格式 [windows, pred_len, features] 或 [windows, pred_len]
        if len(self.predictions.shape) == 1:
            # 如果是一维预测，将其重塑为 [windows, pred_len]
            num_windows = len(self.overlapping_targets)
            if len(self.predictions) % self.pred_len == 0:
                num_windows_calc = len(self.predictions) // self.pred_len
                if num_windows_calc <= num_windows:
                    # 重塑为多步预测
                    reshaped_predictions = self.predictions.reshape(num_windows_calc, self.pred_len)
                    # 截取与真实值相同数量的窗口
                    aligned_predictions = reshaped_predictions[:num_windows]
                else:
                    # 预测窗口数超过真实值，截取匹配数量
                    truncated_preds = self.predictions[:num_windows * self.pred_len]
                    aligned_predictions = truncated_preds.reshape(num_windows, self.pred_len)
            else:
                raise ValueError(f"一维预测长度 {len(self.predictions)} 无法整除预测步长 {self.pred_len}")
        elif len(self.predictions.shape) == 2:
            # 二维预测 [samples, pred_len] 或 [samples, features]
            if self.predictions.shape[1] == self.pred_len:
                # 是多步预测
                aligned_predictions = self.predictions[:len(self.overlapping_targets)]
            elif self.predictions.shape[1] == 1:
                # 是单步预测，需要扩展为多步
                single_step_preds = self.predictions.flatten()
                # 假设每个预测对应一个窗口的最后一步
                aligned_predictions = np.zeros((len(single_step_preds), self.pred_len))
                aligned_predictions[:, -1] = single_step_preds  # 将单步预测放在最后一步
            else:
                raise ValueError(f"预测结果第二维大小 {self.predictions.shape[1]} 与预测长度 {self.pred_len} 不匹配")
        elif len(self.predictions.shape) == 3:
            # 三维预测 [samples, pred_len, features]
            aligned_predictions = self.predictions[:len(self.overlapping_targets), :, self.target_column_index]
        else:
            raise ValueError(f"不支持的预测结果形状: {self.predictions.shape}")

        # 确保真实值和预测值数量一致
        min_windows = min(len(aligned_predictions), len(self.overlapping_targets))
        aligned_predictions = aligned_predictions[:min_windows]
        aligned_true_values = self.overlapping_targets[:min_windows]

        print(f"重叠窗口评估:")
        print(f"  对齐后的预测值形状: {aligned_predictions.shape}")
        print(f"  对齐后的真实值形状: {aligned_true_values.shape}")

        return aligned_predictions, aligned_true_values

    def calculate_metrics(self, predictions: np.ndarray, true_values: np.ndarray) -> Dict[str, float]:
        """
        计算评估指标（按重叠窗口方式）
        将多维预测展平后计算指标
        """
        metrics = {}

        try:
            # 展平多维数组为一维进行指标计算
            if len(predictions.shape) > 1:
                predictions_flat = predictions.flatten()
            else:
                predictions_flat = predictions

            if len(true_values.shape) > 1:
                true_values_flat = true_values.flatten()
            else:
                true_values_flat = true_values

            # 确保展平后的数组长度一致
            min_len = min(len(predictions_flat), len(true_values_flat))
            predictions_flat = predictions_flat[:min_len]
            true_values_flat = true_values_flat[:min_len]

            # 添加数据质量检查
            print(f"评估数据统计:")
            print(f"  预测值范围: [{predictions_flat.min():.4f}, {predictions_flat.max():.4f}]")
            print(f"  真实值范围: [{true_values_flat.min():.4f}, {true_values_flat.max():.4f}]")
            print(f"  预测值均值: {predictions_flat.mean():.4f}")
            print(f"  真实值均值: {true_values_flat.mean():.4f}")
            print(f"  数据点数量: {len(predictions_flat)}")

            # MSE (均方误差)
            metrics['mse'] = mean_squared_error(true_values_flat, predictions_flat)

            # RMSE (均方根误差)
            metrics['rmse'] = np.sqrt(metrics['mse'])

            # MAE (平均绝对误差)
            metrics['mae'] = mean_absolute_error(true_values_flat, predictions_flat)

            # MAPE (平均绝对百分比误差)
            # 避免除零错误
            mask = true_values_flat != 0
            if np.sum(mask) > 0:
                metrics['mape'] = mean_absolute_percentage_error(
                    true_values_flat[mask], predictions_flat[mask]
                ) * 100
            else:
                metrics['mape'] = float('inf')

            # R² (决定系数)
            metrics['r2'] = r2_score(true_values_flat, predictions_flat)

            # 检查R²值是否异常
            if metrics['r2'] < -10:  # 非常差的预测
                print("警告: R²值极低，预测效果很差")

            # SMAPE (对称平均绝对百分比误差)
            denominator = np.abs(true_values_flat) + np.abs(predictions_flat)
            mask = denominator != 0
            if np.sum(mask) > 0:
                smape = 2.0 * np.mean(
                    np.abs(predictions_flat[mask] - true_values_flat[mask]) / denominator[mask]
                )
                metrics['smape'] = smape * 100
            else:
                metrics['smape'] = float('inf')

            # 计算相对误差
            abs_errors = np.abs(predictions_flat - true_values_flat)
            relative_errors = abs_errors / (np.abs(true_values_flat) + 1e-10)  # 避免除零
            metrics['mean_relative_error'] = np.mean(relative_errors) * 100

            # 分位数误差
            metrics['median_absolute_error'] = np.median(abs_errors)
            metrics['max_absolute_error'] = np.max(abs_errors)
            metrics['min_absolute_error'] = np.min(abs_errors)

            # 计算预测偏差
            bias = np.mean(predictions_flat - true_values_flat)
            metrics['bias'] = bias
            metrics['relative_bias'] = bias / (np.mean(true_values_flat) + 1e-10) * 100

        except Exception as e:
            print(f"计算指标时出错: {e}")
            import traceback
            traceback.print_exc()

        return metrics

    def evaluate(self, prediction_file: str = "predictions.npy") -> Dict[str, float]:
        """执行完整评估"""
        print("\n" + "=" * 60)
        print("开始重叠窗口评估预测结果")
        print("=" * 60)

        # 加载预测结果
        if not self.load_predictions(prediction_file):
            return {}

        # 按重叠窗口对齐预测值和真实值
        predictions, true_values = self.align_predictions_with_overlapping_targets()

        # 计算指标
        self.metrics = self.calculate_metrics(predictions, true_values)

        # 保存评估结果
        self.save_evaluation_results(predictions, true_values)

        # 记录评估历史
        evaluation_record = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'prediction_file': prediction_file,
            'metrics': self.metrics.copy(),
            'num_predictions': predictions.size if len(predictions.shape) > 0 else 1,
            'num_true_values': true_values.size if len(true_values.shape) > 0 else 1,
            'evaluation_type': 'overlapping_window'
        }
        self.evaluation_history.append(evaluation_record)

        # 输出评估结果
        self.print_evaluation_results()

        return self.metrics

    def print_evaluation_results(self):
        """打印评估结果"""
        print("\n" + "=" * 60)
        print("重叠窗口评估结果")
        print("=" * 60)

        if not self.metrics:
            print("无评估结果")
            return

        print(f"{'指标':<25} {'值':<15} {'说明':<30}")
        print("-" * 70)

        metric_descriptions = {
            'mse': '均方误差 (越小越好)',
            'rmse': '均方根误差 (越小越好)',
            'mae': '平均绝对误差 (越小越好)',
            'mape': '平均绝对百分比误差 % (越小越好)',
            'smape': '对称平均绝对百分比误差 % (越小越好)',
            'r2': '决定系数 (越接近1越好)',
            'mean_relative_error': '平均相对误差 % (越小越好)',
            'median_absolute_error': '中位数绝对误差 (越小越好)',
            'max_absolute_error': '最大绝对误差 (越小越好)',
            'bias': '预测偏差 (越接近0越好)',
            'relative_bias': '相对偏差 % (越接近0越好)'
        }

        for metric_name, description in metric_descriptions.items():
            if metric_name in self.metrics:
                value = self.metrics[metric_name]
                if np.isfinite(value):
                    if 'error' in metric_name or metric_name in ['mse', 'rmse', 'mae']:
                        print(f"{metric_name.upper():<25} {value:<15.6f} {description:<30}")
                    elif metric_name == 'r2':
                        print(f"{metric_name.upper():<25} {value:<15.6f} {description:<30}")
                    elif '%' in description:
                        print(f"{metric_name.upper():<25} {value:<15.2f}% {description:<30}")
                    else:
                        print(f"{metric_name.upper():<25} {value:<15.6f} {description:<30}")
                else:
                    print(f"{metric_name.upper():<25} {'INF':<15} {description:<30}")

    # def save_evaluation_results(self, predictions: np.ndarray, true_values: np.ndarray):
    #     """保存评估结果"""
    #     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    #
    #     # 1. 保存指标为JSON
    #     metrics_file = os.path.join(self.output_dir, f"metrics_{timestamp}.json")
    #     with open(metrics_file, 'w', encoding='utf-8') as f:
    #         json.dump(self.metrics, f, indent=4, ensure_ascii=False)
    #     print(f"指标已保存到: {metrics_file}")
    #
    #     # 2. 保存预测值和真实值为CSV（展平后保存）
    #     predictions_flat = predictions.flatten() if len(predictions.shape) > 1 else predictions
    #     true_values_flat = true_values.flatten() if len(true_values.shape) > 1 else true_values
    #
    #     # 确保长度一致
    #     min_len = min(len(predictions_flat), len(true_values_flat))
    #     predictions_flat = predictions_flat[:min_len]
    #     true_values_flat = true_values_flat[:min_len]
    #
    #     results_df = pd.DataFrame({
    #         'true_value': true_values_flat,
    #         'prediction': predictions_flat,
    #         'absolute_error': np.abs(predictions_flat - true_values_flat),
    #         'relative_error': np.abs(predictions_flat - true_values_flat) / (np.abs(true_values_flat) + 1e-10) * 100
    #     })
    #
    #     results_file = os.path.join(self.output_dir, f"predictions_vs_true_{timestamp}.csv")
    #     results_df.to_csv(results_file, index=False)
    #     print(f"预测结果已保存到: {results_file}")
    #
    #     # 3. 保存评估历史
    #     history_file = os.path.join(self.output_dir, "evaluation_history.json")
    #     with open(history_file, 'w', encoding='utf-8') as f:
    #         json.dump(self.evaluation_history, f, indent=4, ensure_ascii=False, default=str)
    #
    #     # 4. 生成可视化图表（使用展平后的数据）
    #     # self.create_visualizations(predictions_flat, true_values_flat, timestamp)
    def save_evaluation_results(self, predictions: np.ndarray, true_values: np.ndarray):
        """保存评估结果 - 添加类型转换"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 关键修复：转换所有numpy类型为Python原生类型
        cleaned_metrics = {}
        for key, value in self.metrics.items():
            if isinstance(value, (np.float16, np.float32, np.float64)):
                cleaned_metrics[key] = float(value)  # np.float* → float
            elif isinstance(value, (np.int16, np.int32, np.int64)):
                cleaned_metrics[key] = int(value)  # np.int* → int
            elif isinstance(value, np.bool_):
                cleaned_metrics[key] = bool(value)  # np.bool_ → bool
            elif isinstance(value, np.ndarray):
                cleaned_metrics[key] = value.tolist()  # np.ndarray → list
            elif isinstance(value, (np.object_, object)) and hasattr(value, 'item'):
                cleaned_metrics[key] = value.item()  # np.object_ → Python类型
            else:
                cleaned_metrics[key] = value
        #
        # # 保存转换后的指标
        # metrics_file = os.path.join(self.output_dir, f"metrics_{timestamp}.json")
        # with open(metrics_file, 'w', encoding='utf-8') as f:
        #     json.dump(cleaned_metrics, f, indent=4, ensure_ascii=False)

    def create_visualizations(self, predictions: np.ndarray, true_values: np.ndarray, timestamp: str):
        """创建可视化图表"""
        try:
            # 设置matplotlib使用Agg后端，避免GUI问题
            import matplotlib
            matplotlib.use('Agg')  # 使用非GUI后端
            import matplotlib.pyplot as plt

            plt.style.use('seaborn-v0_8-darkgrid')
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('重叠窗口预测结果评估可视化', fontsize=16, fontweight='bold')

            # 确保数据长度一致
            min_len = min(len(predictions), len(true_values))
            predictions = predictions[:min_len]
            true_values = true_values[:min_len]

            # 1. 预测值与真实值对比图
            ax1 = axes[0, 0]
            indices = np.arange(len(true_values))
            ax1.plot(indices, true_values, 'b-', linewidth=1, label='真实值', alpha=0.7)
            ax1.plot(indices, predictions, 'r--', linewidth=1, label='预测值', alpha=0.7)
            ax1.fill_between(indices, true_values, predictions, alpha=0.2, color='gray')
            ax1.set_xlabel('样本索引')
            ax1.set_ylabel('值')
            ax1.set_title('预测值与真实值对比（重叠窗口）')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # 2. 误差分布直方图
            ax2 = axes[0, 1]
            errors = predictions - true_values
            ax2.hist(errors, bins=50, edgecolor='black', alpha=0.7)
            ax2.axvline(x=0, color='r', linestyle='--', linewidth=2)
            ax2.set_xlabel('预测误差')
            ax2.set_ylabel('频数')
            ax2.set_title('误差分布直方图')
            ax2.grid(True, alpha=0.3)

            # 3. 散点图（预测值 vs 真实值）
            ax3 = axes[1, 0]
            ax3.scatter(true_values, predictions, alpha=0.3, s=10)

            # 添加对角线（完美预测线）
            min_val = min(true_values.min(), predictions.min())
            max_val = max(true_values.max(), predictions.max())
            ax3.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')

            ax3.set_xlabel('真实值')
            ax3.set_ylabel('预测值')
            ax3.set_title('预测值 vs 真实值散点图')
            ax3.legend()
            ax3.grid(True, alpha=0.3)

            # 4. 累积误差图
            ax4 = axes[1, 1]
            cumulative_error = np.cumsum(np.abs(predictions - true_values))
            ax4.plot(indices, cumulative_error, 'g-', linewidth=1)
            ax4.set_xlabel('样本索引')
            ax4.set_ylabel('累积绝对误差')
            ax4.set_title('累积误差趋势（重叠窗口）')
            ax4.grid(True, alpha=0.3)

            plt.tight_layout()

            # 保存图表
            plot_file = os.path.join(self.output_dir, f"visualization_{timestamp}.png")
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()  # 关闭图形以释放内存
            print(f"可视化图表已保存到: {plot_file}")

        except Exception as e:
            print(f"创建可视化图表时出错: {e}")
            import traceback
            traceback.print_exc()

    def get_summary_report(self) -> str:
        """获取评估摘要报告"""
        if not self.metrics:
            return "暂无评估结果"

        report = []
        report.append("=" * 60)
        report.append("重叠窗口预测结果评估摘要报告")
        report.append("=" * 60)
        report.append(f"测试数据: {os.path.basename(self.test_data_path)}")
        report.append(f"目标列索引: {self.target_column_index}")
        report.append(f"评估类型: 重叠窗口")
        report.append(f"历史长度: {self.seq_len}, 预测长度: {self.pred_len}")
        report.append(f"重叠窗口数: {len(self.overlapping_targets)}")
        report.append("")
        report.append("关键指标:")
        report.append("-" * 40)

        # 关键指标
        key_metrics = ['mse', 'rmse', 'mae', 'mape', 'r2']
        for metric in key_metrics:
            if metric in self.metrics and np.isfinite(self.metrics[metric]):
                if metric == 'mape':
                    report.append(f"{metric.upper():<10}: {self.metrics[metric]:.2f}%")
                else:
                    report.append(f"{metric.upper():<10}: {self.metrics[metric]:.6f}")

        report.append("")
        report.append("评估时间: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        report.append("=" * 60)

        return "\n".join(report)


def evaluate_from_overlapping_windows(test_data_path: str, prediction_path: str,
                                      target_column_index: int = -1, seq_len: int = 96, pred_len: int = 24):
    """
    使用重叠窗口评估预测结果的便捷函数

    Args:
        test_data_path: 预处理后的测试数据路径
        prediction_path: 预测结果路径
        target_column_index: 目标列索引
        seq_len: 历史序列长度
        pred_len: 预测长度
    """
    evaluator = OverlappingWindowEvaluator(
        test_data_path=test_data_path,
        target_column_index=target_column_index,
        seq_len=seq_len,
        pred_len=pred_len
    )

    metrics = evaluator.evaluate(prediction_path)
    return metrics, evaluator


if __name__ == "__main__":
    # 使用示例
    test_data_path = "./processed_data/ETTh1/ETTh1_val.npy"
    # test_data_path = "./processed_data/weather/weather_val.npy"
    # prediction_path = "./predictions_ot.npy"
    prediction_path = r"/home/sx636/yyc/automl_last/automl_results_copy_copy/cycle_001/code/predictions.npy"
    if os.path.exists(test_data_path) and os.path.exists(prediction_path):
        metrics, evaluator = evaluate_from_overlapping_windows(
            test_data_path=test_data_path,
            prediction_path=prediction_path,
            target_column_index=-1,  # 最后一列为目标
            seq_len=96,
            pred_len=24
        )

        print("\n重叠窗口评估完成!")
        print(evaluator.get_summary_report())
    else:
        print("测试数据或预测文件不存在")
