"""
工具函数
"""
import os
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_stats(stats_path: str) -> Dict:
    """加载统计量"""
    if os.path.exists(stats_path):
        with open(stats_path, 'rb') as f:
            return pickle.load(f)
    return {}

def save_stats(stats: Dict, stats_path: str):
    """保存统计量"""
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, 'wb') as f:
        pickle.dump(stats, f)

def load_goods_vocab(vocab_path: str) -> Dict[str, int]:
    """加载商品ID到索引的映射"""
    if os.path.exists(vocab_path):
        with open(vocab_path, 'rb') as f:
            return pickle.load(f)
    return {}

def save_goods_vocab(vocab: Dict[str, int], vocab_path: str):
    """保存商品ID到索引的映射"""
    os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
    with open(vocab_path, 'wb') as f:
        pickle.dump(vocab, f)

def parse_time_string(time_str):
    """解析时间字符串，如'9小时37分钟'、'2小时'、'45分钟'等，转换为秒数
    
    Args:
        time_str: 时间字符串，如 '9小时37分钟'、'2小时'、'45分钟'、'120分钟' 等
    
    Returns:
        秒数（float），如果解析失败返回None
    """
    if pd.isna(time_str) or time_str == '':
        return None
    
    # 转换为字符串
    time_str = str(time_str).strip()
    
    # 如果已经是数字，直接返回（假设是秒数）
    try:
        return float(time_str)
    except (ValueError, TypeError):
        pass
    
    total_seconds = 0
    import re
    
    # 匹配小时：如 "9小时"、"9小时30分钟"
    if '小时' in time_str:
        hour_pattern = r'(\d+(?:\.\d+)?)小时'
        hour_match = re.search(hour_pattern, time_str)
        if hour_match:
            hours = float(hour_match.group(1))
            total_seconds += hours * 3600
    
    # 匹配分钟：如 "37分钟"、"30分钟"
    if '分钟' in time_str:
        minute_pattern = r'(\d+(?:\.\d+)?)分钟'
        minute_match = re.search(minute_pattern, time_str)
        if minute_match:
            minutes = float(minute_match.group(1))
            total_seconds += minutes * 60
    
    # 匹配秒：如 "30秒"
    if '秒' in time_str:
        second_pattern = r'(\d+(?:\.\d+)?)秒'
        second_match = re.search(second_pattern, time_str)
        if second_match:
            seconds = float(second_match.group(1))
            total_seconds += seconds
    
    # 如果解析到了任何时间单位，返回总秒数
    if total_seconds > 0:
        return total_seconds
    
    # 如果都没有匹配，返回None
    return None


def safe_divide(numerator, denominator, default=0.0):
    """安全除法，避免除零，支持时间字符串格式"""
    # 处理时间字符串格式的分母
    if isinstance(denominator, str):
        denominator_parsed = parse_time_string(denominator)
        if denominator_parsed is None:
            return default
        denominator = denominator_parsed
    
    # 处理时间字符串格式的分子
    if isinstance(numerator, str):
        numerator_parsed = parse_time_string(numerator)
        if numerator_parsed is None:
            return default
        numerator = numerator_parsed
    
    if isinstance(numerator, (pd.Series, np.ndarray)):
        result = np.zeros_like(numerator, dtype=float)
        mask = denominator != 0
        result[mask] = numerator[mask] / denominator[mask]
        result[~mask] = default
        return result
    else:
        return numerator / denominator if denominator != 0 else default

def clip_values(x, min_val=None, max_val=None):
    """裁剪值"""
    if min_val is not None:
        x = np.maximum(x, min_val)
    if max_val is not None:
        x = np.minimum(x, max_val)
    return x

def forward_fill(x):
    """前向填充"""
    if isinstance(x, pd.Series):
        return x.fillna(method='ffill').fillna(0)
    else:
        x = pd.Series(x)
        return x.fillna(method='ffill').fillna(0).values

def linear_interpolate(x):
    """线性插值"""
    if isinstance(x, pd.Series):
        return x.interpolate(method='linear').fillna(method='ffill').fillna(method='bfill').fillna(0)
    else:
        x = pd.Series(x)
        return x.interpolate(method='linear').fillna(method='ffill').fillna(method='bfill').fillna(0).values

def compute_delta(x):
    """计算差分（分钟增量）"""
    delta = np.zeros_like(x, dtype=float)
    if len(x) > 1:
        delta[1:] = x[1:] - x[:-1]
    return delta

def normalize_traffic_sources(df, source_cols):
    """归一化流量来源（使其和为1）"""
    total = df[source_cols].sum(axis=1)
    for col in source_cols:
        df[col] = safe_divide(df[col], total, default=0.2)  # 默认平均分配
    return df

def get_pca_model(n_components: int, random_state: int = 42):
    """获取PCA模型"""
    return PCA(n_components=n_components, random_state=random_state)

def create_padding_mask(seq_lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """创建padding mask
    
    Args:
        seq_lengths: 每个样本的实际长度 [B]
        max_len: 最大长度
    
    Returns:
        mask: [B, max_len], True表示padding位置
    """
    B = seq_lengths.shape[0]
    positions = torch.arange(max_len, device=seq_lengths.device).unsqueeze(0).expand(B, -1)
    mask = positions >= seq_lengths.unsqueeze(1)
    return mask

def calculate_metrics(y_true, y_pred, y_mean: float = None, y_std: float = None) -> Dict[str, float]:
    """计算评估指标（所有指标都是平均值）
    
    Args:
        y_true: 真实值（tensor或numpy array），在原始空间（未标准化）
                - 单步预测：[N] 或 [N, 1]
                - 多步预测：[N, 4]（每个样本4个步长）
        y_pred: 预测值（tensor或numpy array），在原始空间（未标准化）
                - 单步预测：[N] 或 [N, 1]
                - 多步预测：[N, 4]（每个样本4个步长）
        y_mean: 标签的均值（用于信息记录，实际不使用），可选
        y_std: 标签的标准差（用于信息记录，实际不使用），可选
    
    注意：
    1. 根据训练代码，target在训练时没有进行标准化，所以y_true和y_pred都在原始空间。
    2. 对于多步预测，所有指标都是对所有样本的所有步长计算的平均值（使用flatten展平后计算）。
    3. 所有指标（MAE、MSE、RMSE、MAPE等）都是平均值，不是总和。
    """
    # 转换为numpy
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    # 根据训练代码，target没有标准化，所以y_true和y_pred都在原始空间
    # 直接使用原始值计算指标
    y_true_original = y_true
    y_pred_original = y_pred
    
    # 处理异常值（inf和nan）
    mask = np.isfinite(y_true_original) & np.isfinite(y_pred_original)
    if not np.all(mask):
        n_invalid = np.sum(~mask)
        print(f"⚠️  警告: 发现 {n_invalid} 个无效值（inf或nan），将被忽略")
        y_true_original = y_true_original[mask]
        y_pred_original = y_pred_original[mask]
    
    if len(y_true_original) == 0:
        return {
            'MAE': np.nan,
            'MSE': np.nan,
            'RMSE': np.nan,
            'R2': np.nan,
            'MAPE': np.nan,
            'Correlation': np.nan
        }
    
    mae = np.mean(np.abs(y_true_original - y_pred_original))
    mse = np.mean((y_true_original - y_pred_original) ** 2)
    rmse = np.sqrt(mse) if mse >= 0 else np.nan
    
    # R2
    ss_res = np.sum((y_true_original - y_pred_original) ** 2)
    ss_tot = np.sum((y_true_original - np.mean(y_true_original)) ** 2)
    if ss_tot > 1e-10:  # 避免除零
        r2 = 1 - (ss_res / ss_tot)
    else:
        r2 = np.nan
    
    # MAPE (Mean Absolute Percentage Error)
    # 使用更大的 eps 来避免接近 0 的值导致 MAPE 异常大（特别是归一化空间）
    eps = 0.01  # 1e-2，用于归一化空间（值范围约 [-2, 2]）
    mask = (np.abs(y_true_original) > eps) & np.isfinite(y_true_original) & np.isfinite(y_pred_original)
    if np.any(mask):
        # 在分母中使用 |y_true| + eps 来避免接近 0 的问题
        mape = np.mean(np.abs((y_true_original[mask] - y_pred_original[mask]) / (np.abs(y_true_original[mask]) + eps))) * 100
    else:
        mape = np.nan
    
    # 相关系数
    if len(y_true_original) > 1:
        try:
            correlation = np.corrcoef(y_true_original.flatten(), y_pred_original.flatten())[0, 1]
            if not np.isfinite(correlation):
                correlation = np.nan
        except Exception:
            correlation = np.nan
    else:
        correlation = np.nan
    
    return {
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': float(rmse),
        'R2': float(r2),
        'MAPE': float(mape) if not np.isnan(mape) else np.nan,
        'Correlation': float(correlation) if not np.isnan(correlation) else np.nan
    }

def set_seed(seed: int = 42):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

