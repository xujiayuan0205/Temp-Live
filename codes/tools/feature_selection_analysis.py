#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
时序特征相关性分析与特征选择脚本
针对「K维时序特征预测T+1时刻GMV增量」场景

数据来源：data_preprocess.py 处理后的数据
目标：delta_gmv_{t+1} / delta_gmv_{t}（经过窗口平滑）
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# 可视化
try:
    import matplotlib.pyplot as plt
    import matplotlib
    import seaborn as sns
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    matplotlib.rcParams['axes.unicode_minus'] = False
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print("⚠️  警告：matplotlib/seaborn未安装，无法绘制图表")

# 统计分析
try:
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.stattools import acf, pacf
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("⚠️  警告：statsmodels未安装，无法进行平稳性检验和ACF/PACF分析")

# 机器学习
try:
    from sklearn.feature_selection import mutual_info_regression, RFECV
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️  警告：scikit-learn未安装，无法进行特征选择")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  警告：xgboost未安装，无法使用XGBoost进行特征选择")

# codes/ 与 tools/ 同层，仓库根见 config.PROJECT_ROOT
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODES_DIR not in sys.path:
    sys.path.insert(0, _CODES_DIR)
sys.path.insert(0, os.path.join(_CODES_DIR, 'tools'))
from config import PROJECT_ROOT, DEFAULT_PROCESSED_PKL

# 导入特征映射工具
try:
    from feature_name_mapping import map_feature_to_business_name, create_feature_mapping_table, get_feature_mapping
    FEATURE_MAPPING_AVAILABLE = True
except ImportError:
    FEATURE_MAPPING_AVAILABLE = False
    # 如果导入失败，定义占位函数
    def map_feature_to_business_name(feat):
        return feat
    def create_feature_mapping_table(feature_list, output_path=None):
        return None
    def get_feature_mapping():
        return {}


# ==================== 配置区域 ====================
DATA_PATH = DEFAULT_PROCESSED_PKL
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'docs&figs')
TRAIN_RATIO = 0.8  # 训练集比例（用于防泄露）
TEST_RATIO = 0.2   # 测试集比例

# 特征选择参数
PEARSON_THRESHOLD = 0.03  # 皮尔逊相关系数阈值（从0.05降低到0.03，保留更多特征）
MI_TOP_PERCENT = 0.8      # 互信息保留前80%（从60%提高到80%，保留更多特征）
LASSO_ALPHA = 0.01        # Lasso回归alpha
XGBOOST_TOP_N = 50        # XGBoost保留前N个特征（调整为50，保留更多特征）
RFECV_CV_FOLDS = 5        # RFECV交叉验证折数
RFECV_MIN_FEATURES = 50   # RFECV最少保留特征数（调整为50）
ACF_LAGS = 30             # ACF/PACF滞后阶数


# ==================== 数据加载与预处理 ====================

def load_data(data_path):
    """
    加载预处理后的数据
    
    Args:
        data_path: PKL数据文件路径
    
    Returns:
        samples: 样本列表
    """
    print("=" * 80)
    print("📖 步骤1: 加载数据")
    print("=" * 80)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    
    with open(data_path, 'rb') as f:
        samples = pickle.load(f)
    
    print(f"✅ 成功加载 {len(samples):,} 个样本")
    return samples


def extract_features_from_samples(samples, batch_size=5000):
    """
    从样本中提取特征并转换为DataFrame格式（分批处理以节省内存）
    使用与CSV保存时相同的特征命名方式（直接展平，不使用统计量）
    
    每个样本包含：
    - 时序特征（5类）：user_profile [21, seq_len], product_selection [20, seq_len], 
                       livestream_data [25, seq_len], event_data [12, seq_len], 
                       spoken_text [5, seq_len]
    - 静态特征：product_features [20], global_features [20]
    - 目标：target (delta_gmv_{t+1} / delta_gmv_{t})
    
    Args:
        samples: 样本列表
        batch_size: 每批处理的样本数，默认5000（可根据内存调整）
    
    Returns:
        df: DataFrame，包含所有特征和目标列
        feature_names: 特征名称列表
    """
    print("\n" + "=" * 80)
    print("📊 步骤2: 提取特征（使用原始数据集特征名，分批处理）")
    print("=" * 80)
    
    # 定义时序特征组
    temporal_feature_groups = {
        'user_profile': 21,
        'product_selection': 20,
        'livestream_data': 25,
        'event_data': 12,
        'spoken_text': 5
    }
    
    # 先扫描所有样本，找到最大seq_len，确保特征维度一致
    print("  扫描样本确定最大序列长度...")
    max_seq_len = 0
    first_valid_sample = None
    
    for sample in samples:
        if 'target' in sample and np.isfinite(sample['target']):
            if first_valid_sample is None:
                first_valid_sample = sample
            # 找到每个时序特征组的最大seq_len
            for feat_name in temporal_feature_groups.keys():
                if feat_name in sample:
                    feat_array = np.array(sample[feat_name])
                    if feat_array.ndim == 2:
                        seq_len = feat_array.shape[1]
                        max_seq_len = max(max_seq_len, seq_len)
    
    if first_valid_sample is None:
        raise ValueError("没有找到有效的样本")
    
    print(f"  最大序列长度: {max_seq_len}")
    
    # 根据最大seq_len确定特征名称和维度
    feature_dict_template = {}
    for feat_name, feat_dim in temporal_feature_groups.items():
        # 使用最大seq_len确定特征数量
        n_temporal_features = feat_dim * max_seq_len
        for i in range(n_temporal_features):
            feature_dict_template[f'{feat_name}_feat_{i}'] = None
    
    # 静态特征维度固定
    if 'product_features' in first_valid_sample:
        product_feat = np.array(first_valid_sample['product_features']).flatten()
        for i in range(len(product_feat)):
            feature_dict_template[f'product_feat_{i}'] = None
    
    if 'global_features' in first_valid_sample:
        global_feat = np.array(first_valid_sample['global_features']).flatten()
        for i in range(len(global_feat)):
            feature_dict_template[f'global_feat_{i}'] = None
    
    feature_names = list(feature_dict_template.keys())
    n_features = len(feature_names)
    print(f"  特征维度: {n_features} 个特征（基于最大seq_len={max_seq_len}）")
    
    # 分批处理，使用列表存储每批的DataFrame
    df_batches = []
    n_total = len(samples)
    n_batches = (n_total + batch_size - 1) // batch_size
    
    for batch_idx in range(n_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, n_total)
        batch_samples = samples[start_idx:end_idx]
        
        print(f"  处理批次 {batch_idx + 1}/{n_batches}: 样本 {start_idx:,} - {end_idx:,}")
        
        # 使用numpy数组而不是字典列表，更节省内存
        batch_features = []
        batch_targets = []
        
        for sample in batch_samples:
            if 'target' not in sample:
                continue
            
            target = sample['target']
            if not np.isfinite(target):
                continue
            
            # 提取特征到固定顺序的数组
            feature_array = np.zeros(n_features, dtype=np.float32)
            feat_idx = 0
            
            # 1. 时序特征（需要padding或truncation到统一长度）
            for feat_name, feat_dim in temporal_feature_groups.items():
                if feat_name in sample:
                    feat_array = np.array(sample[feat_name], dtype=np.float32)  # [feat_dim, seq_len]
                    
                    # 确保是2维数组
                    if feat_array.ndim == 1:
                        feat_array = feat_array.reshape(-1, 1)
                    
                    current_seq_len = feat_array.shape[1]
                    
                    # Padding或truncation到max_seq_len
                    if current_seq_len < max_seq_len:
                        # Padding: 在末尾补0
                        padding = np.zeros((feat_dim, max_seq_len - current_seq_len), dtype=np.float32)
                        feat_array = np.concatenate([feat_array, padding], axis=1)
                    elif current_seq_len > max_seq_len:
                        # Truncation: 截取前max_seq_len个时间步
                        feat_array = feat_array[:, :max_seq_len]
                    
                    # 展平
                    feat_flat = feat_array.flatten()
                    n_feat = len(feat_flat)  # 应该是 feat_dim * max_seq_len
                    feature_array[feat_idx:feat_idx + n_feat] = feat_flat
                    feat_idx += n_feat
            
            # 2. 静态特征
            if 'product_features' in sample:
                product_feat = np.array(sample['product_features'], dtype=np.float32).flatten()
                n_feat = len(product_feat)
                feature_array[feat_idx:feat_idx + n_feat] = product_feat
                feat_idx += n_feat
            
            if 'global_features' in sample:
                global_feat = np.array(sample['global_features'], dtype=np.float32).flatten()
                n_feat = len(global_feat)
                feature_array[feat_idx:feat_idx + n_feat] = global_feat
                feat_idx += n_feat
            
            batch_features.append(feature_array)
            batch_targets.append(float(target))
        
        # 转换为DataFrame（每批）
        if len(batch_features) > 0:
            batch_df = pd.DataFrame(
                np.array(batch_features, dtype=np.float32),
                columns=feature_names
            )
            batch_df['target'] = batch_targets
            df_batches.append(batch_df)
            
            # 释放内存
            del batch_features, batch_targets
    
    # 合并所有批次
    print("  合并批次...")
    if len(df_batches) > 0:
        df = pd.concat(df_batches, ignore_index=True)
        del df_batches  # 释放批次数据
    else:
        raise ValueError("没有提取到有效样本")
    
    print(f"✅ 特征提取完成")
    print(f"   特征维度: {df.shape[1] - 1} 个特征 + 1 个目标")
    print(f"   样本数量: {df.shape[0]:,}")
    print(f"   特征列数: {df.shape[1]:,}")
    
    return df, feature_names


def preprocess_data(df, feature_names, train_ratio=TRAIN_RATIO):
    """
    数据预处理（时序规则：仅在训练集上拟合，应用到测试集）
    
    Args:
        df: 原始DataFrame
        feature_names: 特征名称列表
        train_ratio: 训练集比例
    
    Returns:
        df_train: 训练集DataFrame
        df_test: 测试集DataFrame
        scaler: 标准化器（在训练集上拟合）
        processed_feature_names: 处理后的特征名称列表
    """
    print("\n" + "=" * 80)
    print("🔧 步骤3: 数据预处理（时序规则：防泄露）")
    print("=" * 80)
    
    # 时序划分（前80%训练，后20%测试）
    n_total = len(df)
    n_train = int(n_total * train_ratio)
    
    df_train = df.iloc[:n_train].copy()
    df_test = df.iloc[n_train:].copy()
    
    print(f"   训练集: {len(df_train):,} 个样本")
    print(f"   测试集: {len(df_test):,} 个样本")
    
    # 分离特征和目标
    X_train = df_train[feature_names].copy()
    y_train = df_train['target'].copy()
    X_test = df_test[feature_names].copy()
    y_test = df_test['target'].copy()
    
    # 1. 处理缺失值（线性插值）
    print("\n   处理缺失值...")
    X_train = X_train.interpolate(method='linear', limit_direction='both')
    X_test = X_test.interpolate(method='linear', limit_direction='both')
    
    # 填充剩余缺失值（用前向填充）
    X_train = X_train.fillna(method='ffill').fillna(method='bfill').fillna(0)
    X_test = X_test.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    # 2. 异常值处理（3σ截断，上下1%）
    print("   处理异常值（3σ截断，上下1%）...")
    for col in feature_names:
        if col in X_train.columns:
            # 在训练集上计算统计量
            mean_val = X_train[col].mean()
            std_val = X_train[col].std()
            
            if std_val > 1e-6:
                # 3σ截断
                upper_bound = mean_val + 3 * std_val
                lower_bound = mean_val - 3 * std_val
                
                # 上下1%截断
                upper_percentile = X_train[col].quantile(0.99)
                lower_percentile = X_train[col].quantile(0.01)
                
                upper_limit = min(upper_bound, upper_percentile)
                lower_limit = max(lower_bound, lower_percentile)
                
                # 应用到训练集和测试集
                X_train[col] = X_train[col].clip(lower=lower_limit, upper=upper_limit)
                X_test[col] = X_test[col].clip(lower=lower_limit, upper=upper_limit)
    
    # 3. 标准化（仅在训练集上拟合）
    print("   标准化特征（仅在训练集上拟合）...")
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_names,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_names,
        index=X_test.index
    )
    
    # 合并回DataFrame
    df_train_processed = X_train_scaled.copy()
    df_train_processed['target'] = y_train.values
    df_test_processed = X_test_scaled.copy()
    df_test_processed['target'] = y_test.values
    
    print(f"✅ 预处理完成")
    print(f"   训练集形状: {df_train_processed.shape}")
    print(f"   测试集形状: {df_test_processed.shape}")
    
    return df_train_processed, df_test_processed, scaler, feature_names


# ==================== 平稳性检验 ====================

def test_stationarity(series, feature_name, alpha=0.05):
    """
    ADF平稳性检验
    
    Args:
        series: 时间序列数据
        feature_name: 特征名称
        alpha: 显著性水平
    
    Returns:
        is_stationary: 是否平稳
        p_value: p值
        diff_series: 差分后的序列（如果不平稳）
    """
    if not STATSMODELS_AVAILABLE:
        return True, 1.0, series
    
    try:
        # ADF检验
        result = adfuller(series.dropna())
        p_value = result[1]
        is_stationary = p_value <= alpha
        
        if not is_stationary:
            # 一阶差分
            diff_series = series.diff().dropna()
            # 再次检验
            if len(diff_series) > 10:
                diff_result = adfuller(diff_series)
                if diff_result[1] <= alpha:
                    return False, p_value, diff_series
        
        return is_stationary, p_value, series
    except Exception as e:
        print(f"   ⚠️  特征 {feature_name} 平稳性检验失败: {e}")
        return True, 1.0, series


def apply_stationarity_test(df_train, feature_names, max_features=100):
    """
    对所有特征进行平稳性检验（限制数量以避免计算时间过长）
    
    Args:
        df_train: 训练集DataFrame
        feature_names: 特征名称列表
        max_features: 最多检验的特征数量
    
    Returns:
        stationary_features: 平稳特征列表
        non_stationary_features: 非平稳特征列表（已差分）
        feature_data: 处理后的特征数据字典
    """
    print("\n" + "=" * 80)
    print("📈 步骤4: 平稳性检验（ADF检验）")
    print("=" * 80)
    
    # 限制特征数量（选择前max_features个特征进行检验，避免计算时间过长）
    if len(feature_names) > max_features:
        print(f"   ⚠️  特征数量过多({len(feature_names)})，仅检验前{max_features}个特征")
        test_features = feature_names[:max_features]
    else:
        test_features = feature_names
    
    stationary_features = []
    non_stationary_features = []
    feature_data = {}
    
    for i, feat_name in enumerate(test_features):
        if i % 50 == 0:
            print(f"   检验进度: {i}/{len(test_features)}")
        
        series = df_train[feat_name]
        is_stationary, p_value, processed_series = test_stationarity(series, feat_name)
        
        if is_stationary:
            stationary_features.append(feat_name)
            feature_data[feat_name] = processed_series
        else:
            # 使用差分后的特征
            diff_feat_name = f'{feat_name}_diff'
            non_stationary_features.append((feat_name, diff_feat_name))
            feature_data[diff_feat_name] = processed_series
    
    print(f"\n✅ 平稳性检验完成")
    print(f"   平稳特征: {len(stationary_features)}")
    print(f"   非平稳特征（已差分）: {len(non_stationary_features)}")
    
    return stationary_features, non_stationary_features, feature_data


# ==================== 相关性分析 ====================

def calculate_correlations(df_train, feature_names):
    """
    计算多维度相关性（皮尔逊、偏相关、互信息）
    优化内存使用：逐个特征计算，避免一次性加载所有特征
    
    Args:
        df_train: 训练集DataFrame
        feature_names: 特征名称列表
    
    Returns:
        correlation_results: 相关性结果字典
    """
    print("\n" + "=" * 80)
    print("🔍 步骤5: 相关性分析")
    print("=" * 80)
    
    y = df_train['target'].values.astype(np.float32)  # 使用float32节省内存
    
    results = {
        'pearson': {},
        'partial': {},
        'mutual_info': {}
    }
    
    # 1. 皮尔逊相关系数（逐个特征计算，避免一次性加载所有特征）
    print("\n   计算皮尔逊相关系数...")
    for i, feat_name in enumerate(feature_names):
        if i % 100 == 0:
            print(f"     进度: {i}/{len(feature_names)}")
        
        # 逐个特征提取，而不是一次性加载所有特征
        x = df_train[feat_name].values.astype(np.float32)
        if np.std(x) > 1e-6:
            corr = np.corrcoef(x, y)[0, 1]
            if np.isfinite(corr):
                results['pearson'][feat_name] = corr
    
    # 2. 互信息（非线性关联）
    print("\n   计算互信息（非线性关联）...")
    if SKLEARN_AVAILABLE:
        try:
            # 限制特征数量（互信息计算较慢且占用内存）
            max_mi_features = min(500, len(feature_names))
            if len(feature_names) > max_mi_features:
                # 选择皮尔逊相关系数绝对值较大的特征
                pearson_sorted = sorted(results['pearson'].items(), 
                                       key=lambda x: abs(x[1]), reverse=True)
                selected_features = [f[0] for f in pearson_sorted[:max_mi_features]]
                feature_names_mi = selected_features
            else:
                feature_names_mi = feature_names
            
            # 只提取需要的特征，避免加载所有特征
            X_mi = df_train[feature_names_mi].values.astype(np.float32)
            
            mi_scores = mutual_info_regression(X_mi, y, random_state=42, n_neighbors=3)
            for feat_name, mi_score in zip(feature_names_mi, mi_scores):
                results['mutual_info'][feat_name] = mi_score
            
            # 释放内存
            del X_mi
        except Exception as e:
            print(f"   ⚠️  互信息计算失败: {e}")
    
    # 3. 偏相关系数（计算部分特征，避免计算量过大）
    print("\n   计算偏相关系数（部分特征）...")
    if SKLEARN_AVAILABLE:
        try:
            # 选择皮尔逊相关系数绝对值最大的前100个特征
            pearson_sorted = sorted(results['pearson'].items(), 
                                   key=lambda x: abs(x[1]), reverse=True)
            top_features = [f[0] for f in pearson_sorted[:100]]
            
            from scipy.stats import pearsonr
            from scipy import linalg
            
            # 使用float32节省内存
            X_top = df_train[top_features].values.astype(np.float32)
            n_features = X_top.shape[1]
            
            # 计算偏相关系数（控制其他特征）
            for i, feat_name in enumerate(top_features):
                if i % 20 == 0:
                    print(f"     进度: {i}/{len(top_features)}")
                
                x_i = X_top[:, i]
                # 控制其他特征
                X_others = np.delete(X_top, i, axis=1)
                
                # 计算残差
                try:
                    # 使用最小二乘法
                    coef_i = linalg.lstsq(X_others, x_i)[0]
                    residual_i = x_i - X_others @ coef_i
                    
                    coef_y = linalg.lstsq(X_others, y)[0]
                    residual_y = y - X_others @ coef_y
                    
                    # 残差的相关系数即为偏相关系数
                    if np.std(residual_i) > 1e-6 and np.std(residual_y) > 1e-6:
                        partial_corr = np.corrcoef(residual_i, residual_y)[0, 1]
                        if np.isfinite(partial_corr):
                            results['partial'][feat_name] = partial_corr
                except:
                    pass
            
            # 释放内存
            del X_top
        except Exception as e:
            print(f"   ⚠️  偏相关系数计算失败: {e}")
    
    print(f"\n✅ 相关性分析完成")
    print(f"   皮尔逊相关系数: {len(results['pearson'])}")
    print(f"   互信息: {len(results['mutual_info'])}")
    print(f"   偏相关系数: {len(results['partial'])}")
    
    return results


def plot_correlation_heatmap(correlation_results, output_dir):
    """
    绘制相关性热力图
    
    Args:
        correlation_results: 相关性结果字典
        output_dir: 输出目录
    """
    if not VISUALIZATION_AVAILABLE:
        return
    
    print("\n   绘制相关性热力图...")
    
    # 合并所有相关性结果
    all_results = {}
    for method, results in correlation_results.items():
        for feat_name, value in results.items():
            if feat_name not in all_results:
                all_results[feat_name] = {}
            all_results[feat_name][method] = value
    
    # 转换为DataFrame
    df_corr = pd.DataFrame(all_results).T
    df_corr = df_corr.fillna(0)
    
    # 选择有数据的特征（至少有一种相关性）
    df_corr = df_corr[df_corr.abs().sum(axis=1) > 0]
    
    # 按皮尔逊相关系数绝对值排序
    if 'pearson' in df_corr.columns:
        df_corr = df_corr.sort_values('pearson', key=abs, ascending=False)
    
    # 只显示前50个特征（避免图表过大）
    df_corr_top = df_corr.head(50)
    
    # 绘制热力图
    plt.figure(figsize=(12, max(10, len(df_corr_top) * 0.3)))
    sns.heatmap(df_corr_top, annot=False, cmap='coolwarm', center=0, 
                vmin=-1, vmax=1, cbar_kws={'label': 'Correlation'})
    plt.title('Feature Correlation Analysis (Top 50 Features)', fontsize=14, fontweight='bold')
    plt.xlabel('Correlation Method', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'correlation_heatmap.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 热力图已保存: {output_path}")


def plot_top_correlations(correlation_results, output_dir, top_n=20):
    """
    绘制TOP相关性特征柱状图
    
    Args:
        correlation_results: 相关性结果字典
        output_dir: 输出目录
        top_n: 显示前N个特征
    """
    if not VISUALIZATION_AVAILABLE:
        return
    
    print(f"\n   绘制TOP{top_n}相关性特征图...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f'Top {top_n} Correlated Features', fontsize=16, fontweight='bold')
    
    methods = ['pearson', 'mutual_info', 'partial']
    method_labels = ['Pearson Correlation', 'Mutual Information', 'Partial Correlation']
    
    for ax, method, label in zip(axes, methods, method_labels):
        if method in correlation_results and len(correlation_results[method]) > 0:
            results = correlation_results[method]
            
            # 排序
            if method == 'mutual_info':
                sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
            else:
                sorted_results = sorted(results.items(), key=lambda x: abs(x[1]), reverse=True)
            
            # 取前top_n
            top_results = sorted_results[:top_n]
            features = [f[0][:30] for f in top_results]  # 截断特征名
            values = [f[1] for f in top_results]
            
            # 绘制柱状图
            colors = ['red' if v < 0 else 'blue' for v in values] if method != 'mutual_info' else ['blue'] * len(values)
            ax.barh(range(len(features)), values, color=colors, alpha=0.7)
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features, fontsize=8)
            ax.set_xlabel(label, fontsize=11)
            ax.set_title(f'Top {top_n} {label}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'top_correlations.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ TOP相关性图已保存: {output_path}")


# ==================== ACF/PACF分析 ====================

def plot_acf_pacf(df_train, feature_names, output_dir, top_n=10):
    """
    对TOP特征绘制ACF/PACF图
    
    Args:
        df_train: 训练集DataFrame
        feature_names: 特征名称列表
        output_dir: 输出目录
        top_n: 分析前N个特征
    """
    if not STATSMODELS_AVAILABLE or not VISUALIZATION_AVAILABLE:
        return
    
    print(f"\n" + "=" * 80)
    print(f"📊 步骤6: ACF/PACF分析（前{top_n}个特征）")
    print("=" * 80)
    
    # 选择皮尔逊相关系数绝对值最大的特征
    # 这里需要先计算相关性（简化处理，直接使用前top_n个特征）
    selected_features = feature_names[:top_n]
    
    n_cols = 2
    n_rows = (top_n + 1) // 2
    
    fig, axes = plt.subplots(n_rows, n_cols * 2, figsize=(16, 4 * n_rows))
    fig.suptitle('ACF/PACF Analysis (Top Features)', fontsize=16, fontweight='bold')
    
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, feat_name in enumerate(selected_features):
        row = idx // 2
        col = idx % 2
        
        try:
            series = df_train[feat_name].dropna()
            if len(series) < ACF_LAGS + 10:
                continue
            
            # ACF图
            ax_acf = axes[row, col * 2]
            plot_acf(series, lags=ACF_LAGS, ax=ax_acf, title=f'ACF: {feat_name[:25]}')
            
            # PACF图
            ax_pacf = axes[row, col * 2 + 1]
            plot_pacf(series, lags=ACF_LAGS, ax=ax_pacf, title=f'PACF: {feat_name[:25]}')
            
        except Exception as e:
            print(f"   ⚠️  特征 {feat_name} ACF/PACF分析失败: {e}")
    
    # 隐藏多余的子图
    for idx in range(len(selected_features), n_rows * 2):
        row = idx // 2
        col = idx % 2
        axes[row, col * 2].axis('off')
        axes[row, col * 2 + 1].axis('off')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'acf_pacf_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ ACF/PACF图已保存: {output_path}")


# ==================== 特征选择 ====================

def level1_filter_selection(df_train, feature_names, correlation_results, 
                           business_core_features=None):
    """
    一级筛选（过滤法）
    
    Args:
        df_train: 训练集DataFrame
        feature_names: 特征名称列表
        correlation_results: 相关性结果字典
        business_core_features: 业务核心特征列表（强制保留）
    
    Returns:
        selected_features: 筛选后的特征列表
    """
    print("\n" + "=" * 80)
    print("🎯 步骤7: 一级特征筛选（过滤法）")
    print("=" * 80)
    
    selected_features = set()
    
    # 1. 皮尔逊相关系数筛选
    if 'pearson' in correlation_results:
        pearson_results = correlation_results['pearson']
        for feat_name, corr in pearson_results.items():
            if abs(corr) > PEARSON_THRESHOLD:
                selected_features.add(feat_name)
    
    print(f"   皮尔逊|r|>{PEARSON_THRESHOLD}: {len(selected_features)} 个特征")
    
    # 2. 互信息筛选（前MI_TOP_PERCENT%）
    # 修改策略：取并集而不是交集，保留更多特征
    mi_selected = set()
    if 'mutual_info' in correlation_results:
        mi_results = correlation_results['mutual_info']
        if len(mi_results) > 0:
            mi_sorted = sorted(mi_results.items(), key=lambda x: x[1], reverse=True)
            n_top = int(len(mi_sorted) * MI_TOP_PERCENT)
            top_mi_features = {f[0] for f in mi_sorted[:n_top]}
            mi_selected = top_mi_features
    
    # 取并集：满足皮尔逊条件 OR 满足互信息条件（保留更多特征）
    selected_features = selected_features.union(mi_selected)
    
    print(f"   互信息前{MI_TOP_PERCENT*100}%: {len(mi_selected)} 个特征")
    print(f"   合并后（并集）: {len(selected_features)} 个特征")
    
    # 3. 强制保留业务核心特征
    if business_core_features:
        for feat in business_core_features:
            if feat in feature_names:
                selected_features.add(feat)
        print(f"   业务核心特征: {len(business_core_features)} 个（强制保留）")
    
    selected_features = list(selected_features)
    print(f"\n✅ 一级筛选完成: {len(selected_features)} 个特征")
    
    return selected_features


def level2_embedded_selection(df_train, selected_features):
    """
    二级筛选（嵌入法：Lasso + XGBoost）
    
    Args:
        df_train: 训练集DataFrame
        selected_features: 一级筛选后的特征列表
    
    Returns:
        lasso_features: Lasso筛选的特征
        xgb_features: XGBoost筛选的特征
        final_features: 最终特征（交集或并集）
    """
    print("\n" + "=" * 80)
    print("🎯 步骤8: 二级特征筛选（嵌入法）")
    print("=" * 80)
    
    X = df_train[selected_features].values
    y = df_train['target'].values
    
    lasso_features = []
    xgb_features = []
    
    # 1. Lasso回归
    if SKLEARN_AVAILABLE:
        print("   使用Lasso回归筛选...")
        try:
            lasso = LassoCV(alphas=[LASSO_ALPHA], cv=5, random_state=42, max_iter=1000)
            lasso.fit(X, y)
            
            # 保留非零系数特征
            lasso_features = [selected_features[i] for i in range(len(selected_features)) 
                            if abs(lasso.coef_[i]) > 1e-6]
            print(f"   Lasso筛选: {len(lasso_features)} 个特征")
        except Exception as e:
            print(f"   ⚠️  Lasso筛选失败: {e}")
            lasso_features = selected_features
    
    # 2. XGBoost特征重要性
    if XGBOOST_AVAILABLE:
        print("   使用XGBoost特征重要性筛选...")
        try:
            model = xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X, y)
            
            # 获取特征重要性
            importance_scores = model.feature_importances_
            feature_importance = list(zip(selected_features, importance_scores))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            # 保留前XGBOOST_TOP_N个特征
            xgb_features = [f[0] for f in feature_importance[:XGBOOST_TOP_N]]
            print(f"   XGBoost筛选: {len(xgb_features)} 个特征")
        except Exception as e:
            print(f"   ⚠️  XGBoost筛选失败: {e}")
            xgb_features = selected_features[:XGBOOST_TOP_N]
    
    # 合并Lasso和XGBoost的结果（取并集）
    final_features = list(set(lasso_features + xgb_features))
    
    print(f"\n✅ 二级筛选完成: {len(final_features)} 个特征")
    
    return lasso_features, xgb_features, final_features


def level3_wrapper_selection(df_train, selected_features):
    """
    三级筛选（包裹法：RFECV）
    
    Args:
        df_train: 训练集DataFrame
        selected_features: 二级筛选后的特征列表
    
    Returns:
        final_features: 最终特征列表
        rfecv_results: RFECV结果
    """
    print("\n" + "=" * 80)
    print("🎯 步骤9: 三级特征筛选（包裹法：RFECV）")
    print("=" * 80)
    
    if not SKLEARN_AVAILABLE or not XGBOOST_AVAILABLE:
        print("   ⚠️  缺少必要库，跳过RFECV筛选")
        return selected_features, None
    
    X = df_train[selected_features].values
    y = df_train['target'].values
    
    # 限制特征数量（RFECV计算较慢，但需要保留足够特征）
    max_rfecv_features = min(100, len(selected_features))  # 增加到100，确保有足够特征供RFECV选择
    if len(selected_features) > max_rfecv_features:
        # 使用XGBoost选择最重要的特征
        model_temp = xgb.XGBRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        model_temp.fit(X, y)
        importance_scores = model_temp.feature_importances_
        feature_importance = list(zip(selected_features, importance_scores))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        selected_features = [f[0] for f in feature_importance[:max_rfecv_features]]
        X = df_train[selected_features].values
        print(f"   限制到前{max_rfecv_features}个特征进行RFECV")
    
    try:
        # 时序交叉验证
        tscv = TimeSeriesSplit(n_splits=RFECV_CV_FOLDS)
        
        # 基模型
        base_model = xgb.XGBRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        
        # RFECV
        print("   运行RFECV（可能需要较长时间）...")
        rfecv = RFECV(
            estimator=base_model,
            step=1,
            cv=tscv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            min_features_to_select=RFECV_MIN_FEATURES  # 使用配置参数，保留50个特征
        )
        
        rfecv.fit(X, y)
        
        # 获取最优特征
        final_features = [selected_features[i] for i in range(len(selected_features)) 
                         if rfecv.support_[i]]
        
        print(f"\n✅ 三级筛选完成: {len(final_features)} 个特征")
        print(f"   最优特征数: {rfecv.n_features_}")
        
        return final_features, rfecv
        
    except Exception as e:
        print(f"   ⚠️  RFECV筛选失败: {e}")
        return selected_features, None


def plot_feature_importance(xgb_features, feature_importance_scores, output_dir):
    """
    绘制特征重要性图
    
    Args:
        xgb_features: 特征名称列表
        feature_importance_scores: 特征重要性分数列表
        output_dir: 输出目录
    """
    if not VISUALIZATION_AVAILABLE:
        return
    
    print("\n   绘制特征重要性图...")
    
    # 排序
    feature_importance = list(zip(xgb_features, feature_importance_scores))
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    # 取前20个
    top_features = feature_importance[:20]
    features = [f[0][:40] for f in top_features]
    scores = [f[1] for f in top_features]
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(features)), scores, color='steelblue', alpha=0.7)
    plt.yticks(range(len(features)), features)
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title('Top 20 Feature Importance (XGBoost)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'feature_importance.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 特征重要性图已保存: {output_path}")


# ==================== 主函数 ====================

def main():
    """主函数：只做特征筛选，不做预处理"""
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 加载数据
    samples = load_data(DATA_PATH)
    
    # 2. 提取特征（不做预处理，直接使用原始数据）
    df, feature_names = extract_features_from_samples(samples)
    
    # 使用全部数据（不划分训练测试集）
    df_all = df.copy()
    
    # 保存 samples 供后续聚合使用（使用全局变量）
    import __main__
    __main__._samples_for_aggregation = samples
    
    print("\n" + "=" * 80)
    print("📊 数据统计")
    print("=" * 80)
    print(f"   总样本数: {len(df_all):,}")
    print(f"   总特征数: {len(feature_names):,}")
    
    # 3. 相关性分析（使用全部数据）
    print("\n" + "=" * 80)
    print("🔍 步骤1: 相关性分析")
    print("=" * 80)
    correlation_results = calculate_correlations(df_all, feature_names)
    
    # 4. 特征选择
    # 一级筛选（过滤法）
    business_core_features = None
    level1_features = level1_filter_selection(df_all, feature_names, correlation_results,
                                             business_core_features)
    
    # 二级筛选（嵌入法）
    lasso_features, xgb_features, level2_features = level2_embedded_selection(
        df_all, level1_features
    )
    
    # 三级筛选（包裹法）
    final_features, rfecv_results = level3_wrapper_selection(df_all, level2_features)
    
    # 5. 使用XGBoost计算最终特征重要性并排序
    print("\n" + "=" * 80)
    print("📊 步骤2: 计算特征重要性并排序")
    print("=" * 80)
    
    if not XGBOOST_AVAILABLE:
        print("⚠️  XGBoost不可用，无法计算特征重要性")
        sorted_features = final_features
        importance_scores = [1.0] * len(final_features)
    else:
        try:
            X = df_all[final_features].values.astype(np.float32)
            y = df_all['target'].values.astype(np.float32)
            
            # 处理缺失值和无穷值
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
            
            model = xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
            model.fit(X, y)
            importance_scores = model.feature_importances_
            
            # 按重要性排序
            feature_importance = list(zip(final_features, importance_scores))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            sorted_features = [f[0] for f in feature_importance]
            importance_scores = [f[1] for f in feature_importance]
            
            print(f"✅ 特征重要性计算完成，共 {len(sorted_features)} 个特征")
        except Exception as e:
            print(f"⚠️  计算特征重要性失败: {e}")
            sorted_features = final_features
            importance_scores = [1.0] * len(final_features)
    
    # 6. 聚合特征重要性（按维度聚合，便于理解）
    print("\n" + "=" * 80)
    print("📊 步骤3: 按维度聚合特征重要性")
    print("=" * 80)
    
    # 定义时序特征组
    temporal_feature_groups = {
        'user_profile': 21,
        'product_selection': 20,
        'livestream_data': 25,
        'event_data': 12,
        'spoken_text': 5
    }
    
    # 找到最大序列长度（用于反向映射）
    # 从之前提取特征时已经知道 max_seq_len，但需要重新获取
    max_seq_len = 0
    # 使用全局保存的 samples
    try:
        import __main__
        samples_for_check = getattr(__main__, '_samples_for_aggregation', [])
    except:
        samples_for_check = []
    
    for sample in samples_for_check[:100]:  # 采样检查
        for feat_name in temporal_feature_groups.keys():
            if feat_name in sample:
                feat_array = np.array(sample[feat_name])
                if feat_array.ndim == 2:
                    seq_len = feat_array.shape[1]
                    max_seq_len = max(max_seq_len, seq_len)
    
    # 如果没找到，从特征名推断（使用第一个特征）
    if max_seq_len == 0 and len(sorted_features) > 0:
        # 从特征名推断：例如 event_data_feat_9533，如果 event_data 有 12 维
        # 那么 max_seq_len 应该使得 9533 < 12 * max_seq_len
        max_indices = []
        for feat_name in sorted_features:
            parts = feat_name.split('_feat_')
            if len(parts) == 2:
                try:
                    idx = int(parts[1])
                    max_indices.append(idx)
                except:
                    pass
        if max_indices:
            max_idx = max(max_indices)
            # 估算 max_seq_len：假设最大索引来自最大的特征组（25维）
            max_seq_len = (max_idx // 25) + 1
            print(f"  从特征索引推断最大序列长度: {max_seq_len}")
    
    if max_seq_len == 0:
        max_seq_len = 300  # 默认值
        print(f"  使用默认最大序列长度: {max_seq_len}")
    
    # 按维度聚合重要性
    dimension_importance = {}  # {特征组: {维度索引: 总重要性}}
    
    for feat_name, importance_score in zip(sorted_features, importance_scores):
        # 解析特征名：{group}_feat_{index}
        parts = feat_name.split('_feat_')
        if len(parts) == 2:
            group = parts[0]
            feat_idx = int(parts[1])
            
            # 判断是否是时序特征
            if group in temporal_feature_groups:
                feat_dim = temporal_feature_groups[group]
                # 反向映射：index = dim_index * max_seq_len + time_step
                dim_index = feat_idx // max_seq_len
                time_step = feat_idx % max_seq_len
                
                # 聚合：同一维度的所有时间步的重要性累加
                if group not in dimension_importance:
                    dimension_importance[group] = {}
                if dim_index not in dimension_importance[group]:
                    dimension_importance[group][dim_index] = 0.0
                dimension_importance[group][dim_index] += importance_score
            elif group in ['product_feat', 'global_feat']:
                # 静态特征：直接使用索引作为维度
                if group not in dimension_importance:
                    dimension_importance[group] = {}
                if feat_idx not in dimension_importance[group]:
                    dimension_importance[group][feat_idx] = 0.0
                dimension_importance[group][feat_idx] += importance_score
    
    # 7. 输出结果（保存详细列表和聚合结果）
    print("\n" + "=" * 80)
    print("📋 最终结果")
    print("=" * 80)
    print(f"原始特征数: {len(feature_names):,}")
    print(f"筛选后特征数: {len(sorted_features):,}")
    
    # 保存详细特征列表
    output_file = os.path.join(OUTPUT_DIR, 'selected_features.txt')
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("特征选择结果（按重要性排序）\n")
        f.write("=" * 80 + "\n")
        f.write(f"原始特征数: {len(feature_names)}\n")
        f.write(f"筛选后特征数: {len(sorted_features)}\n")
        f.write(f"\n特征列表（按重要性从高到低）:\n")
        f.write("-" * 80 + "\n")
        for i, (feat, score) in enumerate(zip(sorted_features, importance_scores), 1):
            if FEATURE_MAPPING_AVAILABLE:
                business_name = map_feature_to_business_name(feat)
                f.write(f"{i:3d}. {feat:50s} (重要性: {score:.6f}) -> {business_name}\n")
            else:
                f.write(f"{i:3d}. {feat:50s} (重要性: {score:.6f})\n")
    
    print(f"\n✅ 详细特征列表已保存: {output_file}")
    
    # 保存按维度聚合的重要性（更易理解）
    output_file_aggregated = os.path.join(OUTPUT_DIR, 'feature_importance_by_dimension.txt')
    with open(output_file_aggregated, 'w', encoding='utf-8') as f:
        f.write("特征重要性（按维度聚合）\n")
        f.write("=" * 80 + "\n")
        f.write("说明：将同一维度的所有时间步的重要性累加，便于理解哪些特征维度更重要\n")
        f.write("=" * 80 + "\n\n")
        
        # 获取特征映射
        if FEATURE_MAPPING_AVAILABLE:
            mappings = get_feature_mapping()
        else:
            mappings = {}
        
        # 按特征组输出
        for group in ['user_profile', 'product_selection', 'livestream_data', 
                      'event_data', 'spoken_text', 'product_feat', 'global_feat']:
            if group not in dimension_importance:
                continue
            
            f.write(f"\n【{group}】\n")
            f.write("-" * 80 + "\n")
            
            # 按重要性排序
            dim_imp_list = list(dimension_importance[group].items())
            dim_imp_list.sort(key=lambda x: x[1], reverse=True)
            
            for dim_idx, total_importance in dim_imp_list:
                # 获取业务含义
                if group in mappings and dim_idx in mappings[group]:
                    business_name = mappings[group][dim_idx]
                else:
                    business_name = f"维度{dim_idx}"
                
                f.write(f"  维度 {dim_idx:2d}: {business_name:40s} (总重要性: {total_importance:.6f})\n")
    
    print(f"✅ 按维度聚合的重要性已保存: {output_file_aggregated}")
    
    # 打印前20个最重要的维度
    print(f"\n前20个最重要的特征维度（按聚合重要性）:")
    all_dim_importance = []
    for group, dim_dict in dimension_importance.items():
        for dim_idx, total_importance in dim_dict.items():
            if FEATURE_MAPPING_AVAILABLE:
                mappings = get_feature_mapping()
                if group in mappings and dim_idx in mappings[group]:
                    business_name = mappings[group][dim_idx]
                else:
                    business_name = f"维度{dim_idx}"
                all_dim_importance.append((f"{group}_dim{dim_idx}", business_name, total_importance, group))
            else:
                all_dim_importance.append((f"{group}_dim{dim_idx}", f"维度{dim_idx}", total_importance, group))
    
    all_dim_importance.sort(key=lambda x: x[2], reverse=True)
    for i, (dim_name, business_name, importance, group) in enumerate(all_dim_importance[:20], 1):
        print(f"   {i:2d}. [{group}] {business_name:40s} (总重要性: {importance:.6f})")
    
    print("=" * 80)


if __name__ == '__main__':
    main()
