import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import models
import os
from datetime import datetime
import joblib
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
from matplotlib.ticker import MaxNLocator
import xlrd


# 设置中文字体为微软雅黑
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置数字和公式字体为Times New Roman
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['mathtext.default'] = 'regular'

print("字体设置成功: 中文使用微软雅黑，数字和公式使用Times New Roman")


class SafeModelLoader:
    """安全模型加载器"""

    @staticmethod
    def load_model_safe(model_path):
        """安全加载模型的多种方法"""
        print(f"尝试加载模型: {model_path}")

        if not os.path.exists(model_path):
            print(f"模型文件不存在: {model_path}")
            return None

        # 方法1: 尝试标准加载
        try:
            model = keras.models.load_model(model_path)
            print("方法1: 标准加载成功")
            return model
        except Exception as e:
            print(f"方法1失败: {e}")

        # 方法2: 使用自定义对象加载
        try:
            custom_objects = {
                'MeanSquaredError': keras.losses.MeanSquaredError,
                'MeanAbsoluteError': keras.losses.MeanAbsoluteError,
            }
            model = keras.models.load_model(model_path, custom_objects=custom_objects)
            print("方法2: 使用自定义对象加载成功")
            return model
        except Exception as e:
            print(f"方法2失败: {e}")

        # 方法3: 使用compile=False加载
        try:
            model = keras.models.load_model(model_path, compile=False)
            print("方法3: 使用compile=False加载成功")
            # 手动编译模型
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.0001),
                loss=keras.losses.MeanSquaredError(),
                metrics=[keras.metrics.MeanAbsoluteError()]
            )
            return model
        except Exception as e:
            print(f"方法3失败: {e}")

        print("所有加载方法都失败")
        return None


class MultiHeightThresholdManager:
    """多高度截断阈值管理器"""

    def __init__(self):
        # 电子密度截断阈值
        self.density_thresholds = {
            10: 5500004864.0, 15: 5500000000.4, 20: 5500000000.4, 25: 5500003328.0,
            30: 5500003328.0, 35: 5500002816.0, 40: 5500002304.0,
            45: 5500001280.0, 50: 5500000768.0, 55: 5500001792.0,
            60: 5500002816.0, 65: 5500003328.0, 70: 5500003328.0,
            75: 5500003328.0, 80: 5500003328.0, 85: 5500003328.0,
            90: 5500002816.0
        }

        # 碰撞频率截断阈值
        self.frequency_thresholds = {
            10: 43430576128.0, 15: 19623964672.0, 20: 9008966656.0,
            25: 4108717312.0, 30: 1908744320.0, 35: 897292992.0,
            40: 436272352.0, 45: 220752352.0, 50: 116748552.0,
            55: 63353144.0, 60: 33579012.0, 65: 17181402.0,
            70: 8497905.0, 75: 3964945.5, 80: 1788549.1,
            85: 776137.5, 90: 320778.0
        }

        self.available_heights = sorted(self.density_thresholds.keys())

    def get_thresholds_for_height(self, height):
        """获取指定高度的截断阈值"""
        if height in self.available_heights:
            return self.density_thresholds[height], self.frequency_thresholds[height]
        else:
            lower_heights = [h for h in self.available_heights if h <= height]
            if lower_heights:
                closest_height = max(lower_heights)
                return self.density_thresholds[closest_height], self.frequency_thresholds[closest_height]
            else:
                min_height = min(self.available_heights)
                return self.density_thresholds[min_height], self.frequency_thresholds[min_height]

    def get_thresholds_for_heights(self, heights):
        """批量获取多个高度的截断阈值"""
        density_thresholds = []
        frequency_thresholds = []

        for height in heights:
            d_thresh, f_thresh = self.get_thresholds_for_height(height)
            density_thresholds.append(d_thresh)
            frequency_thresholds.append(f_thresh)

        return np.array(density_thresholds), np.array(frequency_thresholds)

    def filter_truncated_data(self, df):
        """过滤截断数据，只保留非截断数据"""
        print("使用阈值过滤截断数据...")

        heights = df['H(km)'].values
        density_values = df['electron_density'].values
        frequency_values = df['collision_frequency'].values

        # 获取每个高度对应的阈值
        density_thresholds, frequency_thresholds = self.get_thresholds_for_heights(heights)

        # 判断是否截断
        density_truncated = density_values <= density_thresholds * 1.01
        frequency_truncated = frequency_values <= frequency_thresholds * 1.01
        both_truncated = density_truncated & frequency_truncated

        # 非截断数据
        non_truncated_mask = ~both_truncated

        # 计算截断比例
        total_samples = len(df)
        truncated_samples = np.sum(both_truncated)
        non_truncated_samples = np.sum(non_truncated_mask)

        print(f"总样本数: {total_samples}")
        print(f"截断样本数: {truncated_samples} ({truncated_samples / total_samples * 100:.2f}%)")
        print(f"非截断样本数: {non_truncated_samples} ({non_truncated_samples / total_samples * 100:.2f}%)")

        # 分析非截断数据范围
        if non_truncated_samples > 0:
            df_non_truncated = df[non_truncated_mask].copy()
            print(f"\n非截断数据范围:")
            print(
                f"电子密度: [{df['H(km)'].values[df_non_truncated['electron_density'].argmin()], df_non_truncated['electron_density'].min()}, {df_non_truncated['electron_density'].max():.2e}]")
            print(
                f"碰撞频率: [{df_non_truncated['collision_frequency'].min():.2e}, {df_non_truncated['collision_frequency'].max():.2e}]")
        else:
            df_non_truncated = pd.DataFrame()

        return df_non_truncated, {
            'density_truncated': density_truncated,
            'frequency_truncated': frequency_truncated,
            'both_truncated': both_truncated,
            'non_truncated_mask': non_truncated_mask
        }


# 2. 数据处理器
class PlasmaDataProcessor:
    """等离子体数据处理器"""

    def __init__(self, threshold_manager=None):
        self.threshold_manager = threshold_manager or MultiHeightThresholdManager()
        self.scaler_features = StandardScaler()
        self.scaler_targets = StandardScaler()
        self.feature_columns = None
        self.target_columns = ['electron_density', 'collision_frequency']
        self.epsilon = 1e-10

    def create_features(self, df):
        """创建特征"""
        df_processed = df.copy()

        # 基础特征
        base_features = ['H(km)', 'v(m/s)', 'rho(kg/m3)', 'Temperature(K)', 'p(Pa)', 'x', 'y']

        # 对数变换特征
        df_processed['log_rho'] = np.log10(df_processed['rho(kg/m3)'] + self.epsilon)
        df_processed['log_p'] = np.log10(df_processed['p(Pa)'] + self.epsilon)
        df_processed['log_v'] = np.log10(df_processed['v(m/s)'] + self.epsilon)
        df_processed['log_H'] = np.log10(df_processed['H(km)'] + self.epsilon)

        # 比值特征
        df_processed['T_rho_ratio'] = df_processed['Temperature(K)'] / (df_processed['rho(kg/m3)'] + self.epsilon)
        df_processed['v_T_ratio'] = df_processed['v(m/s)'] / (df_processed['Temperature(K)'] + self.epsilon)
        df_processed['p_rho_ratio'] = df_processed['p(Pa)'] / (df_processed['rho(kg/m3)'] + self.epsilon)

        # 交互特征
        df_processed['H_v'] = df_processed['H(km)'] * df_processed['v(m/s)']
        df_processed['rho_T'] = df_processed['rho(kg/m3)'] * df_processed['Temperature(K)']
        df_processed['x_y'] = df_processed['x'] * df_processed['y']

        self.feature_columns = base_features + [
            'log_rho', 'log_p', 'log_v', 'log_H',
            'T_rho_ratio', 'v_T_ratio', 'p_rho_ratio',
            'H_v', 'rho_T', 'x_y'
        ]

        return df_processed

    def inverse_transform_targets(self, y_scaled):
        """将标准化后的目标变量转换回原始尺度"""
        y_log = self.scaler_targets.inverse_transform(y_scaled)
        y_original = 10 ** y_log - self.epsilon
        return y_original


def predict_with_model(model, processor, threshold_manager, input_features):
    """使用训练好的模型进行单个样本预测"""
    # 准备输入特征
    input_df = pd.DataFrame([input_features])

    # 进行特征工程
    input_processed = processor.create_features(input_df)

    # 确保所有特征都存在
    for col in processor.feature_columns:
        if col not in input_processed.columns:
            input_processed[col] = 0.0

    # 提取特征
    x_input = input_processed[processor.feature_columns].values

    # 标准化特征
    x_input_scaled = processor.scaler_features.transform(x_input)

    # 预测
    y_pred_scaled = model.predict(x_input_scaled, verbose=0)

    # 反标准化
    y_pred_original = processor.inverse_transform_targets(y_pred_scaled)

    # 获取该高度的截断阈值
    height = input_features['H(km)']
    density_thresh, freq_thresh = threshold_manager.get_thresholds_for_height(height)

    # 判断预测结果是否超过截断阈值
    density_pred = y_pred_original[0, 0]
    freq_pred = y_pred_original[0, 1]

    is_density_truncated = density_pred <= density_thresh * 1.01
    is_frequency_truncated = freq_pred <= freq_thresh * 1.01

    return {
        'electron_density': density_pred,
        'collision_frequency': freq_pred,
        'density_threshold': density_thresh,
        'frequency_threshold': freq_thresh,
        'is_density_truncated': is_density_truncated,
        'is_frequency_truncated': is_frequency_truncated
    }


def batch_predict_with_model(model, processor, threshold_manager, input_features_list):
    """使用训练好的模型进行批量预测

    Args:
        model_path: 模型文件路径
        processor_path: 数据处理器文件路径
        threshold_manager_path: 阈值管理器文件路径
        input_features_list: 输入特征列表，每个元素是一个字典

    Returns:
        list: 预测结果列表，每个元素是一个字典
    """
    # 准备输入特征
    input_df = pd.DataFrame(input_features_list)

    # 进行特征工程
    input_processed = processor.create_features(input_df)

    # 确保所有特征都存在
    for col in processor.feature_columns:
        if col not in input_processed.columns:
            input_processed[col] = 0.0

    # 提取特征
    x_input = input_processed[processor.feature_columns].values

    # 标准化特征
    x_input_scaled = processor.scaler_features.transform(x_input)

    # 批量预测
    y_pred_scaled = model.predict(x_input_scaled, verbose=0)

    # 反标准化
    y_pred_original = processor.inverse_transform_targets(y_pred_scaled)

    # 获取每个样本的高度
    heights = input_df['H(km)'].values

    # 批量获取每个高度对应的截断阈值
    density_thresholds, frequency_thresholds = threshold_manager.get_thresholds_for_heights(heights)

    # 构建结果列表
    results = []
    density_flat = y_pred_original[:, 0]
    frequency_flat = y_pred_original[:, 1]
    for i in range(len(input_features_list)):
        density_pred = y_pred_original[i, 0]
        freq_pred = y_pred_original[i, 1]
        density_thresh = density_thresholds[i]
        freq_thresh = frequency_thresholds[i]

        is_density_truncated = density_pred <= density_thresh * 1.01
        is_frequency_truncated = freq_pred <= freq_thresh * 1.01

        results.append({
            'electron_density': density_pred,
            'collision_frequency': freq_pred,
            'density_threshold': density_thresh,
            'frequency_threshold': freq_thresh,
            'is_density_truncated': is_density_truncated,
            'is_frequency_truncated': is_frequency_truncated
        })

    return results, density_flat, frequency_flat


# 批量预测函数
def batch_predict_grid(model, processor, threshold_manager, fixed_params, x_vals, y_vals):
    """对网格点进行批量预测"""
    # 创建网格
    X_grid, Y_grid = np.meshgrid(x_vals, y_vals)

    # 扁平化网格以便批量处理
    x_flat = X_grid.flatten()
    y_flat = Y_grid.flatten()
    n_points = len(x_flat)

    # 准备批量输入数据
    batch_inputs = []

    for i in range(n_points):
        input_features = {
            'H(km)': float(fixed_params['H(km)']),
            'v(m/s)': float(fixed_params['v(m/s)']),
            'rho(kg/m3)': float(fixed_params['rho(kg/m3)']),
            'Temperature(K)': float(fixed_params['Temperature(K)']),
            'p(Pa)': float(fixed_params['p(Pa)']),
            'x': float(x_flat[i]),
            'y': float(y_flat[i])
        }

        # 转换为DataFrame
        input_df = pd.DataFrame([input_features])

        # 进行特征工程
        input_processed = processor.create_features(input_df)

        # 确保所有特征都存在
        for col in processor.feature_columns:
            if col not in input_processed.columns:
                input_processed[col] = 0.0

        # 提取特征
        X_input = input_processed[processor.feature_columns].values

        # 确保所有值都是浮点数
        X_input = X_input.astype(float)
        batch_inputs.append(X_input[0])  # 取第一行

    # 转换为数组
    batch_array = np.array(batch_inputs, dtype=float)

    # 标准化特征
    batch_scaled = processor.scaler_features.transform(batch_array)

    # 批量预测
    print(f"批量预测 {n_points} 个点...")
    y_pred_scaled = model.predict(batch_scaled, verbose=0, batch_size=1000)

    # 反标准化
    y_pred_original = processor.inverse_transform_targets(y_pred_scaled)

    # 分离电子密度和碰撞频率
    density_flat = y_pred_original[:, 0]
    frequency_flat = y_pred_original[:, 1]


    return X_grid, Y_grid


def predict_from_csv(model, processor, threshold, csv_file_path, output_file=None):
    """从CSV文件读取数据进行批量预测

    Args:
        model_path: 模型文件路径
        processor_path: 数据处理器文件路径
        threshold_manager_path: 阈值管理器文件路径
        csv_file_path: CSV文件路径
        output_file: 输出文件路径（可选）

    Returns:
        pd.DataFrame: 包含预测结果的DataFrame
    """
    # 读取CSV文件
    try:
        df_input = pd.read_csv(csv_file_path)
        print(f"成功读取CSV文件，共{len(df_input)}条记录")
    except Exception as e:
        print(f"读取CSV文件失败: {e}")
        return None

    # 检查必要的列是否存在
    required_columns = ['H(km)', 'v(m/s)', 'rho(kg/m3)', 'Temperature(K)', 'p(Pa)', 'x', 'y']
    missing_columns = [col for col in required_columns if col not in df_input.columns]
    if missing_columns:
        print(f"CSV文件中缺少必要的列: {missing_columns}")
        return None

    # 转换为输入特征列表
    input_features_list = df_input[required_columns].to_dict('records')

    # 批量预测
    results, density_flat, frequency_flat = batch_predict_with_model(model, processor, threshold, input_features_list)

    if results is None:
        print("批量预测失败")
        return None

    # 将结果合并到原始DataFrame
    df_results = df_input.copy()
    for i, result in enumerate(results):
        for key, value in result.items():
            df_results.loc[i, f'predicted_{key}'] = value

    # 保存结果到文件（如果指定了输出文件）
    if output_file:
        try:
            df_results.to_csv(output_file, index=False)
            print(f"预测结果已保存到: {output_file}")
        except Exception as e:
            print(f"保存结果文件失败: {e}")

    return df_results


# 飞行器网格加载函数
def load_vehicle_mask_from_npz(npz_path, target_shape):
    """从npz文件加载飞行器网格并调整到目标形状"""
    if not os.path.exists(npz_path):
        print(f"警告: 飞行器网格文件不存在: {npz_path}")
        return None

    try:
        # 加载npz文件
        grid_data = np.load(npz_path)
        print(f"加载npz文件成功，包含的数组: {list(grid_data.keys())}")

        # 检查是否包含blank_mask数组
        if 'blank_mask' in grid_data:
            vehicle_mask = grid_data['blank_mask']
            print(f"成功加载blank_mask数组，形状: {vehicle_mask.shape}")
        elif 'vehicle_mask' in grid_data:
            vehicle_mask = grid_data['vehicle_mask']
            print(f"成功加载vehicle_mask数组，形状: {vehicle_mask.shape}")
        else:
            # 尝试查找其他可能的键
            for key in grid_data.keys():
                if 'mask' in key.lower() or 'blank' in key.lower():
                    vehicle_mask = grid_data[key]
                    print(f"使用数组 '{key}' 作为飞行器网格，形状: {vehicle_mask.shape}")
                    break
            else:
                print("错误: 在npz文件中未找到空白区域掩模数组")
                print(f"可用的数组键: {list(grid_data.keys())}")
                return None

        # 确保vehicle_mask是布尔类型
        if vehicle_mask.dtype != bool:
            print(f"将数组从 {vehicle_mask.dtype} 转换为布尔类型")
            vehicle_mask = vehicle_mask.astype(bool)

        # 如果形状不匹配, 调整大小
        if vehicle_mask.shape != target_shape:
            print(f"调整飞行器网格形状: {vehicle_mask.shape} -> {target_shape}")
            zoom_factors = [target_shape[0] / vehicle_mask.shape[0],
                           target_shape[1] / vehicle_mask.shape[1]]
            vehicle_mask = zoom(vehicle_mask, zoom_factors, order=0)  # 最近邻插值
            vehicle_mask = vehicle_mask > 0.5  # 二值化

        print(f"最终飞行器网格形状: {vehicle_mask.shape}")
        return vehicle_mask.astype(bool)
    except Exception as e:
        print(f"加载飞行器网格失败: {e}")
        return None


# 可视化函数
def plot_results_with_vehicle_mask(X_grid, Y_grid, density_grid, frequency_grid,
                                 density_thresh, freq_thresh, fixed_params, vehicle_mask=None):
    """绘制带有飞行器网格的结果图"""
    # 应用阈值截断
    density_truncated = np.where(density_grid <= density_thresh, density_thresh, density_grid)
    frequency_truncated = np.where(frequency_grid <= freq_thresh, freq_thresh, frequency_grid)

    # 应用飞行器网格掩模
    if vehicle_mask is not None:
        # 将飞行器位置的数值设为NaN，这样在绘图时会显示为白色
        density_truncated_masked = np.where(vehicle_mask, np.nan, density_truncated)
        frequency_truncated_masked = np.where(vehicle_mask, np.nan, frequency_truncated)
        print("已应用飞行器网格掩模")
    else:
        density_truncated_masked = density_truncated
        frequency_truncated_masked = frequency_truncated

    # 计算对数尺度
    log_density = np.log10(np.maximum(density_truncated_masked, 1e-10))
    log_frequency = np.log10(np.maximum(frequency_truncated_masked, 1e-5))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ax1 = axes[0]
    contour1 = ax1.contourf(X_grid, Y_grid, log_density, levels=50, cmap='rainbow')
    ax1.contour(X_grid, Y_grid, log_density, levels=10, colors='white', linewidths=0.2, alpha=0.5)
    plt.xticks(fontsize=12)  # x轴刻度字体大小
    plt.yticks(fontsize=12)  # y轴刻度字体大小
    ax1.set_xlabel('x坐标', fontsize=14, fontweight='bold')
    ax1.set_ylabel('y坐标', fontsize=14, fontweight='bold')
    ax1.set_title('电子密度分布预测 ', fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    cbar1 = plt.colorbar(contour1, ax=ax1, ticks=[10, 12, 14, 16, 18, 20], pad=0.02, shrink=0.8)
    cbar1.ax.tick_params(labelsize=12)
    cbar1.set_label(r'电子密度 [m$^{-3}$]', fontsize=14, fontweight='bold')
    # 标记截断区域
    if np.any(density_grid <= density_thresh):
        density_cutoff = np.where(density_grid <= density_thresh*1.1, 1, np.nan)
        # ax1.contourf(X_grid, Y_grid, density_cutoff, colors='none',
        #             hatches=['//'], alpha=0.3)
        ax1.text(0.02, 0.98, f'阈值: {density_thresh:.2e}',
                transform=ax1.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # 2. 碰撞频率分布
    ax2 = axes[1]
    contour2 = ax2.contourf(X_grid, Y_grid, log_frequency, levels=50, cmap='plasma')
    ax2.contour(X_grid, Y_grid, log_frequency, levels=10, colors='white', linewidths=0.2, alpha=0.5)
    ax2.set_xlabel('x坐标', fontsize=14, fontweight='bold')
    ax2.set_ylabel('y坐标', fontsize=14, fontweight='bold')
    ax2.set_title('碰撞频率分布预测', fontsize=16, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    cbar2 = plt.colorbar(contour2, ax=ax2, pad=0.02, shrink=0.8)
    cbar2.locator = MaxNLocator(nbins=5)  # 设置最多5个主刻度
    cbar2.update_ticks()
    cbar2.set_label(r'碰撞频率 [s$^{-1}$]', fontsize=14, fontweight='bold')
    cbar2.ax.tick_params(labelsize=12)

    # 标记截断区域
    if np.any(frequency_grid <= freq_thresh):
        frequency_cutoff = np.where(frequency_grid <= freq_thresh*1.1, 1, np.nan)
        # ax2.contourf(X_grid, Y_grid, frequency_cutoff, colors='none',
        #             hatches=['\\\\'], alpha=0.3)
        ax2.text(0.02, 0.98, f'阈值: {freq_thresh:.2e}',
                transform=ax2.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    title_text = (
        f"固定参数: H={fixed_params[0]['H(km)']}km, "
        f"v={fixed_params[0]['v(m/s)']:.0f}m/s, "
        f"ρ={fixed_params[0]['rho(kg/m3)']:.4f}kg/$m³$, "
        f"T={fixed_params[0]['Temperature(K)']:.0f}K, "
        f"p={fixed_params[0]['p(Pa)']:.0f}Pa"
    )
    plt.show()
    plt.savefig('plasma_distribution_with_vehicle_mask_fixed_test3.png', dpi=300, bbox_inches='tight')
    return density_truncated_masked, frequency_truncated_masked


# 统计信息函数（考虑飞行器区域）
def print_statistics_with_vehicle(density_grid, frequency_grid, density_truncated,
                                frequency_truncated, density_thresh, freq_thresh, vehicle_mask=None):
    """打印考虑飞行器区域的统计信息"""
    print("\n" + "=" * 60)
    print("预测结果统计信息 (考虑飞行器区域)")
    print("=" * 60)

    # 计算有效数据点（非飞行器区域）
    if vehicle_mask is not None:
        valid_mask = ~vehicle_mask
        valid_count = np.sum(valid_mask)
        total_count = density_grid.size
        vehicle_ratio = np.sum(vehicle_mask) / total_count * 100
        print(f"飞行器区域占比: {vehicle_ratio:.2f}%")
        print(f"有效数据点数量: {valid_count}/{total_count} ({valid_count/total_count*100:.2f}%)")
    else:
        valid_mask = np.ones_like(density_grid, dtype=bool)
        valid_count = density_grid.size
        print("未应用飞行器网格，使用全部数据点")

    # 原始预测统计（仅有效区域）
    print(f"\n有效区域预测结果:")
    print(f"电子密度:")
    valid_density = density_grid[valid_mask]
    if len(valid_density) > 0:
        print(f"  最小值: {np.nanmin(valid_density):.2e} m⁻³")
        print(f"  最大值: {np.nanmax(valid_density):.2e} m⁻³")
        print(f"  平均值: {np.nanmean(valid_density):.2e} m⁻³")
        print(f"  中位数: {np.nanmedian(valid_density):.2e} m⁻³")
    else:
        print("  无有效数据")

    print(f"\n碰撞频率:")
    valid_frequency = frequency_grid[valid_mask]
    if len(valid_frequency) > 0:
        print(f"  最小值: {np.nanmin(valid_frequency):.2e} s⁻¹")
        print(f"  最大值: {np.nanmax(valid_frequency):.2e} s⁻¹")
        print(f"  平均值: {np.nanmean(valid_frequency):.2e} s⁻¹")
        print(f"  中位数: {np.nanmedian(valid_frequency):.2e} s⁻¹")
    else:
        print("  无有效数据")

    # 截断后统计（仅有效区域）
    print(f"\n应用阈值截断后结果 (仅有效区域):")
    print(f"电子密度:")
    valid_density_trunc = density_truncated[valid_mask]
    if len(valid_density_trunc) > 0:
        print(f"  最小值: {np.nanmin(valid_density_trunc):.2e} $m⁻³$")
        print(f"  最大值: {np.nanmax(valid_density_trunc):.2e} $m⁻³$")
        print(f"  平均值: {np.nanmean(valid_density_trunc):.2e} $m⁻³$")
        print(f"  中位数: {np.nanmedian(valid_density_trunc):.2e} $m⁻³$")
    else:
        print("  无有效数据")

    print(f"\n碰撞频率:")
    valid_frequency_trunc = frequency_truncated[valid_mask]
    if len(valid_frequency_trunc) > 0:
        print(f"  最小值: {np.nanmin(valid_frequency_trunc):.2e} s⁻¹")
        print(f"  最大值: {np.nanmax(valid_frequency_trunc):.2e} s⁻¹")
        print(f"  平均值: {np.nanmean(valid_frequency_trunc):.2e} s⁻¹")
        print(f"  中位数: {np.nanmedian(valid_frequency_trunc):.2e} s⁻¹")
    else:
        print("  无有效数据")

    # 截断比例（仅有效区域）
    if len(valid_density) > 0:
        density_truncated_ratio = np.sum(valid_density <= density_thresh) / len(valid_density) * 100
        frequency_truncated_ratio = np.sum(valid_frequency <= freq_thresh) / len(valid_frequency) * 100

        print(f"\n截断比例分析 (仅有效区域):")
        print(f"  电子密度截断比例: {density_truncated_ratio:.2f}%")
        print(f"  碰撞频率截断比例: {frequency_truncated_ratio:.2f}%")


# 主测试函数（集成飞行器网格）
def test_model_with_vehicle_mask_fixed(X_grid, Y_grid, density_flat, frequency_flat, threshold_manager, grid_input, result_grid, npz_path='grid_data_final.npz'):
    """使用固定参数测试模型，从npz文件加载飞行器网格"""
    print("=" * 60)
    print("飞行器鞘套电子密度预测模型测试 (集成飞行器网格)")
    print("=" * 60)

    # 获取阈值
    height = grid_input[0]['H(km)']
    density_thresh, freq_thresh = threshold_manager.get_thresholds_for_height(height)

    print(f"\n高度 {height}km 的截断阈值:")
    print(f"  电子密度阈值: {density_thresh:.2e} $m⁻³$")
    print(f"  碰撞频率阈值: {freq_thresh:.2e} $s⁻¹$")

    # 加载飞行器网格
    vehicle_mask = None
    if npz_path and os.path.exists(npz_path):
        vehicle_mask = load_vehicle_mask_from_npz(npz_path, X_grid.shape)
    else:
        print(f"警告: npz文件不存在: {npz_path}")
        print("将不应用飞行器网格掩模")
    # 重新形状为网格
    density_grid = density_flat.reshape(X_grid.shape)
    frequency_grid = frequency_flat.reshape(X_grid.shape)
    # 应用阈值并可视化（集成飞行器网格）
    density_truncated, frequency_truncated = plot_results_with_vehicle_mask(
        X_grid, Y_grid, density_grid, frequency_grid,
        density_thresh, freq_thresh, grid_input, vehicle_mask
    )

    # 打印统计信息（考虑飞行器区域）
    print_statistics_with_vehicle(density_grid, frequency_grid, density_truncated,
                                frequency_truncated, density_thresh, freq_thresh, vehicle_mask)

    return density_truncated, frequency_truncated, vehicle_mask


if __name__ == "__main__":
    print("飞行器鞘套电子密度预测系统")
    print("=" * 50)
    model_paths = 'plasma_final_model.h5'
    processor_paths = 'final_processor.pkl'
    threshold_manager_paths = 'threshold_manager.pkl'

    # 加载训练模型
    loader = SafeModelLoader()
    models = loader.load_model_safe(model_paths)
    processors = joblib.load(processor_paths)
    threshold_managers = joblib.load(threshold_manager_paths)

    try:
        if model_paths is not None:
            # 测试单一预测功能
            print("\n测试单一预测功能:")
            test_input = {
                'H(km)': 25.0,
                'v(m/s)': 4523.02631578947,
                'rho(kg/m3)': 0.040084,
                'Temperature(K)': 221.552,
                'p(Pa)': 2510.934825,
                'x': 0.2789,
                'y': -0.6797
            }
            result = predict_with_model(
                models,
                processors,
                threshold_managers,
                test_input
            )
            if result is not None:
                print(f"输入高度: {test_input['H(km)']} km")
                print(f"预测电子密度: {result['electron_density']:.2e} m⁻³")
                print(f"该高度截断阈值: {result['density_threshold']:.2e} m⁻³")
                print(f"是否截断: {'是' if result['is_density_truncated'] else '否'}")
                print(f"预测碰撞频率: {result['collision_frequency']:.2e} s⁻¹")
                print(f"该高度截断阈值: {result['frequency_threshold']:.2e} s⁻¹")
                print(f"是否截断: {'是' if result['is_frequency_truncated'] else '否'}")

            # 测试批量预测功能
            print("\n测试批量预测功能:")
            test_inputs = [
                {
                    'H(km)': 25.0,
                    'v(m/s)': 4523.02631578947,
                    'rho(kg/m3)': 0.040084,
                    'Temperature(K)': 221.552,
                    'p(Pa)': 2510.934825,
                    'x': 0.2789,
                    'y': -0.6797
                },
                {
                    'H(km)': 30.0,
                    'v(m/s)': 4523.02631578947,
                    'rho(kg/m3)': 0.040084,
                    'Temperature(K)': 221.552,
                    'p(Pa)': 2510.934825,
                    'x': 0.2789,
                    'y': -0.6797
                },
                {
                    'H(km)': 35.0,
                    'v(m/s)': 4523.02631578947,
                    'rho(kg/m3)': 0.040084,
                    'Temperature(K)': 221.552,
                    'p(Pa)': 2510.934825,
                    'x': 0.2789,
                    'y': -0.6797
                }
            ]
            results, density_flat, frequency_flat = batch_predict_with_model(
                models,
                processors,
                threshold_managers,
                test_inputs
            )
            if results is not None:
                for i, res in enumerate(results):
                    print(f"\n第{i + 1}个样本:")
                    print(f"输入高度: {test_inputs[i]['H(km)']} km")
                    print(f"预测电子密度: {res['electron_density']:.2e} m⁻³")
                    print(f"该高度截断阈值: {res['density_threshold']:.2e} m⁻³")
                    print(f"是否截断: {'是' if res['is_density_truncated'] else '否'}")
                    print(f"预测碰撞频率: {res['collision_frequency']:.2e} s⁻¹")
                    print(f"该高度截断阈值: {res['frequency_threshold']:.2e} s⁻¹")
                    print(f"是否截断: {'是' if res['is_frequency_truncated'] else '否'}")

            # 测试CSV文件预测功能（需要实际CSV文件）
            print("\n测试CSV文件预测功能:")
            start_time = time.time()
            df_results = predict_from_csv(
                models,
                processors,
                threshold_managers,
                r'E:\SciResearch\USim模型神经网络代理\data_base\combined_array_25km.csv',
                'prediction_results.csv'
            )
            end_time = time.time()
            print(f'测试一次数据需要{(end_time - start_time)/len(df_results)}s')
            if df_results is not None:
                print(f"CSV文件预测完成，共处理{len(df_results)}条记录")

    except Exception as e:
        print(f"预测过程中发生错误: {e}")
        import traceback

        traceback.print_exc()

# 用户提供的固定参数（示例值）
#     base_path = r'E:\SciResearch\USim模型神经网络代理\data_base'
#     h_v_filename = '工况.xls'  # 包含飞行工况参数：H(km), v(m/s), rho(kg), T(K), P(Pa)
#     file = xlrd.open_workbook(os.path.join(base_path, h_v_filename))
#     h_v_df = file.sheet_by_index(0)
#     d = int(abs((60 - 100) / 5))

    # 画图流程
    input_fixed_params = {
        'H(km)': 35.0,
        'v(m/s)': 4523.02631578947,
        'rho(kg/m3)': 0.040084,
        'Temperature(K)': 221.552,
        'p(Pa)': 2510.934825
    }

    print(f"固定参数: {input_fixed_params}")

    # 网格分辨率
    grid_resolution = 400

    # 飞行器网格npz文件路径
    npz_path = 'grid_data_final.npz'  # 这是之前代码生成的npz文件

    # 定义x和y的范围
    x_min, x_max = 0.0, 1.1
    y_min, y_max = -2.0, 0.36

    # 生成线性网格
    x_vals = np.linspace(x_min, x_max, grid_resolution)
    y_vals = np.linspace(y_min, y_max, grid_resolution)

    print(f"\n生成网格: {grid_resolution}x{grid_resolution} = {grid_resolution * grid_resolution}个点")
    print(f"x范围: [{x_min}, {x_max}]")
    print(f"y范围: [{y_min}, {y_max}]")

    # 创建网格
    X_grid, Y_grid = np.meshgrid(x_vals, y_vals)

    # 扁平化网格以便批量处理
    x_flat = X_grid.flatten()
    y_flat = Y_grid.flatten()
    n_points = len(x_flat)

    # 整合输入参数
    grid_input = []
    for point in range(n_points):
        grid_input.append({
            'H(km)': input_fixed_params['H(km)'],
            'v(m/s)': input_fixed_params['v(m/s)'],
            'rho(kg/m3)': input_fixed_params['rho(kg/m3)'],
            'Temperature(K)': input_fixed_params['Temperature(K)'],
            'p(Pa)': input_fixed_params['p(Pa)'],
            'x': float(x_flat[point]),
            'y': float(y_flat[point])
        })

    result_grid, density_flat, frequency_flat = batch_predict_with_model(
        models,
        processors,
        threshold_managers,
        grid_input
    )
    if result_grid is not None:
        for i, res in enumerate(result_grid):
            if i % 10000 == 0:  # 每100次输出一次结果
                print(f"\n第{i + 1}个样本:")
                print(f"输入高度: {grid_input[i]['H(km)']} km")
                print(f"预测电子密度: {res['electron_density']:.2e} m⁻³")
                print(f"该高度截断阈值: {res['density_threshold']:.2e} m⁻³")
                print(f"是否截断: {'是' if res['is_density_truncated'] else '否'}")
                print(f"预测碰撞频率: {res['collision_frequency']:.2e} s⁻¹")
                print(f"该高度截断阈值: {res['frequency_threshold']:.2e} s⁻¹")
                print(f"是否截断: {'是' if res['is_frequency_truncated'] else '否'}")
    # 画图函数
    test_model_with_vehicle_mask_fixed(
        X_grid,
        Y_grid,
        density_flat,
        frequency_flat,
        threshold_managers,
        grid_input,
        result_grid,
        npz_path
    )



