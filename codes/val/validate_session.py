"""
场次级验证脚本
用于在单个完整直播场次上评估训练好的 GMV 预测模型
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import argparse
import glob
import re

# 添加项目根目录到路径
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
import dataclasses
from config import (
    PROJECT_ROOT,
    ModelConfig,
    TrainConfig,
    DataConfig,
    MODEL_SAVE_PATH,
    RESULTS_PATH,
    TEXT_FEATURES_CSV,
    DEFAULT_PROCESSED_PKL,
)
from models import LiveStreamGMVModelGraphOMVDV2
from utils import set_seed, calculate_metrics
from preprocessing.data_preprocess import NewDataPreprocessor, rolling_mean

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 复用训练脚本中的函数逻辑（与train_graph_omvd.py保持一致）
# ============================================================================

def normalize_target_single(target_delta: float, target_mean_log: float, target_std_log: float) -> float:
    """归一化单步预测目标（复用训练脚本的逻辑）
    
    与训练脚本 train_graph_omvd.py 中的 LiveStreamDataset.__getitem__ 
    （第339-358行，单步预测分支）的逻辑完全一致
    
    Args:
        target_delta: 平滑后的delta_gmv值（原始空间）
        target_mean_log: log变换后的均值
        target_std_log: log变换后的标准差
        
    Returns:
        float: 归一化后的目标值
    """
    # 步骤1：clip处理（与训练脚本一致）
    eps_small = 1e-6
    target_clipped = np.clip(target_delta, -1 + eps_small, None)
    
    # 步骤2：log变换
    target_log = np.log1p(target_clipped)
    
    # 步骤3：检查finite
    if not np.isfinite(target_log):
        target_log = 0.0
    
    # 步骤4：归一化
    if target_std_log < 1e-6:
        target_std_log = 1.0
    
    target_normalized = (target_log - target_mean_log) / target_std_log
    
    # 步骤5：再次检查finite
    if not np.isfinite(target_normalized):
        target_normalized = 0.0
    
    return float(target_normalized)


def denormalize_prediction(y_pred_normalized: torch.Tensor, target_mean_log: torch.Tensor, 
                          target_std_log: torch.Tensor) -> torch.Tensor:
    """反归一化预测值（复用训练脚本validate函数的逻辑）
    
    与训练脚本 train_graph_omvd.py 中的 validate 函数（第572-581行）的逻辑完全一致
    
    Args:
        y_pred_normalized: 归一化后的预测值（tensor，可以是标量、1D或2D）
        target_mean_log: log变换后的均值（tensor，可以是标量或batch）
        target_std_log: log变换后的标准差（tensor，可以是标量或batch）
        
    Returns:
        torch.Tensor: 反归一化后的预测值（原始空间，已应用expm1）
    """
    # 处理维度匹配（与validate函数一致）
    # 参考：train_graph_omvd.py validate函数第572-581行
    if y_pred_normalized.dim() == 1:
        y_pred_normalized_log = y_pred_normalized * target_std_log + target_mean_log
    else:
        target_mean_expanded = target_mean_log.unsqueeze(1).expand_as(y_pred_normalized)
        target_std_expanded = target_std_log.unsqueeze(1).expand_as(y_pred_normalized)
        y_pred_normalized_log = y_pred_normalized * target_std_expanded + target_mean_expanded
    
    # 从log空间转换回原始空间（expm1：exp(x) - 1）
    # 参考：train_graph_omvd.py validate函数第580行
    y_pred_original = torch.expm1(y_pred_normalized_log)
    
    return y_pred_original


def detect_model_type(checkpoint: dict) -> str:
    """自动检测模型类型
    
    Args:
        checkpoint: 模型checkpoint字典
        
    Returns:
        str: 启发式类型（如 omvd_v2 / graph / omvd / …）；加载时仅 omvd_v2 受支持
    """
    # 检查checkpoint中的模型配置或文件名
    model_config = checkpoint.get('model_config', None)
    if checkpoint.get('model_variant') == 'v2':
        return 'omvd_v2'
    # 检查是否有OMVD相关参数
    if 'patch_filter_window' in checkpoint or 'omvd_tau' in checkpoint:
        return 'omvd'
    
    # 检查是否有graph相关参数
    if 'graph' in str(checkpoint.get('model_config', {})).lower():
        return 'graph'
    
    # 检查模型state_dict的键名
    state_dict = checkpoint.get('model_state_dict', {})
    if len(state_dict) == 0:
        # 如果无法从checkpoint判断，尝试从文件名判断
        return 'unknown'
    
    # 检查是否有graph相关的层
    has_graph = any('graph' in key.lower() or 'gat' in key.lower() for key in state_dict.keys())
    has_omvd = any('omvd' in key.lower() or 'patch' in key.lower() for key in state_dict.keys())
    
    if has_omvd:
        return 'omvd'
    elif has_graph:
        return 'graph'
    else:
        # 检查输出维度，4维通常是新模型（多步预测）
        output_dim = checkpoint.get('output_dim', 1)
        if output_dim == 4:
            return 'new'
        else:
            return 'original'


def load_model(checkpoint_path: str, device: torch.device) -> Tuple[nn.Module, dict]:
    """加载模型和配置
    
    Args:
        checkpoint_path: checkpoint文件路径
        device: 设备
        
    Returns:
        model: 加载的模型
        config: 模型配置信息
    """
    print(f"加载模型: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model_config = checkpoint.get('model_config', ModelConfig())
    if isinstance(model_config, dict):
        valid_keys = {f.name for f in dataclasses.fields(ModelConfig)}
        model_config = ModelConfig(**{k: v for k, v in model_config.items() if k in valid_keys})
    num_categories = checkpoint.get('num_categories', getattr(model_config, 'num_categories', 135))
    model_config.num_categories = num_categories
    # 优先从checkpoint读取output_dim，确保与模型一致
    output_dim = checkpoint.get('output_dim', 1)
    window_size = checkpoint.get('window_size', 5)
    
    # 如果checkpoint中没有output_dim，尝试从state_dict推断
    if 'output_dim' not in checkpoint:
        state_dict = checkpoint.get('model_state_dict', {})
        # 尝试从预测头的权重形状推断output_dim
        if 'predict_head.head.6.weight' in state_dict:
            output_dim = state_dict['predict_head.head.6.weight'].shape[0]
        elif 'predict_head.head.weight' in state_dict:
            # 有些模型可能使用不同的命名
            output_dim = state_dict['predict_head.head.weight'].shape[0]
    
    print(f"检测到的输出维度: {output_dim}")
    
    # 检测模型类型
    model_type = detect_model_type(checkpoint)
    print(f"检测到模型类型: {model_type}")
    
    # 从数据中推断最大序列长度
    max_seq_len = 180  # 默认值，可以从数据中推断
    
    # 仅支持 OMVD V2（已移除旧版 Graph-only livestream_model_graph）
    if model_type == 'omvd_v2':
        patch_filter_window = checkpoint.get('patch_filter_window', 5)
        patch_filter_min_events = checkpoint.get('patch_filter_min_events', 4)
        omvd_tau = checkpoint.get('omvd_tau', 5)
        omvd_lambda_init = checkpoint.get('omvd_lambda_init', 5e-5)
        model = LiveStreamGMVModelGraphOMVDV2(
            model_config,
            max_seq_len,
            output_dim=output_dim,
            patch_filter_window=patch_filter_window,
            patch_filter_min_events=patch_filter_min_events,
            omvd_tau=omvd_tau,
            omvd_lambda_init=omvd_lambda_init
        ).to(device)
    else:
        raise RuntimeError(
            f"本仓库仅保留 LiveStreamGMVModelGraphOMVDV2，无法加载模型类型 {model_type!r}。"
            "请使用 OMVD V2 权重（checkpoint 含 model_variant='v2' 或按 train_graph_omvd_v2 训练）。"
            "旧版 Graph-only 或其它架构权重需使用历史备份代码加载。"
        )
    
    # 加载state_dict，过滤掉channel_counters等运行时状态
    state_dict = checkpoint['model_state_dict'].copy()
    
    # 移除OMVD模型的运行时状态（channel_counters在首次前向传播时动态创建）
    keys_to_remove = [k for k in state_dict.keys() if 'channel_counters' in k]
    if keys_to_remove:
        print(f"移除运行时状态键: {keys_to_remove}")
        for k in keys_to_remove:
            del state_dict[k]
    
    # 尝试加载，如果还有不匹配的键则使用strict=False
    try:
        model.load_state_dict(state_dict, strict=True)
        print("模型状态字典加载成功（严格模式）")
    except RuntimeError as e:
        # 如果严格加载失败，尝试非严格模式
        print(f"严格加载失败，尝试非严格模式: {e}")
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"警告: 缺少以下键: {missing_keys[:5]}...")  # 只显示前5个
        if unexpected_keys:
            print(f"警告: 意外的键: {unexpected_keys[:5]}...")  # 只显示前5个
    
    model.eval()
    
    config = {
        'model_type': model_type,
        'output_dim': output_dim,
        'window_size': window_size,
        'model_config': model_config,
        'epoch': checkpoint.get('epoch', 'unknown'),
        'val_loss': checkpoint.get('val_loss', 'unknown')
    }
    
    print(f"模型加载成功 (epoch={config['epoch']}, val_loss={config['val_loss']}, output_dim={output_dim})")
    return model, config


def select_test_session(data_path: str, test_session: Optional[str] = None, 
                        random_seed: int = 42) -> str:
    """选择测试场次（模仿train.py的数据划分逻辑）
    
    Args:
        data_path: 处理后的数据路径
        test_session: 指定的测试场次路径（如果为None，则自动选择）
        random_seed: 随机种子（用于选择测试场次，默认42）
        
    Returns:
        str: 测试场次路径
    """
    if test_session is not None:
        return test_session
    
    # 加载所有样本（支持新格式 {'samples': [...], 'num_categories': N}）
    with open(data_path, 'rb') as f:
        raw = pickle.load(f)
    all_samples = raw['samples'] if isinstance(raw, dict) and 'samples' in raw else raw
    
    # 完全模仿train.py的数据划分逻辑（伪随机数分割数据集）
    config = TrainConfig()
    
    # 1. 按场次分组样本
    session_to_samples = defaultdict(list)
    for sample in all_samples:
        session_dir = sample.get('session_dir', 'unknown')
        session_to_samples[session_dir].append(sample)
    
    print(f"📊 数据集统计:")
    print(f"   总样本数: {len(all_samples):,}")
    print(f"   总场次数: {len(session_to_samples):,}")
    
    # 2. 获取所有场次并打乱（使用随机种子，与训练时一致）
    sessions = list(session_to_samples.keys())
    np.random.seed(42)  # 使用与训练时相同的随机种子（用于数据划分）
    np.random.shuffle(sessions)
    
    # 3. 按比例划分场次（与train.py完全一致）
    n_sessions = len(sessions)
    n_train_sessions = int(n_sessions * config.train_ratio)
    n_val_sessions = int(n_sessions * config.val_ratio)
    
    train_sessions = sessions[:n_train_sessions]
    val_sessions = sessions[n_train_sessions:n_train_sessions+n_val_sessions]
    test_sessions = sessions[n_train_sessions+n_val_sessions:]
    
    print(f"   训练场次数: {len(train_sessions):,}")
    print(f"   验证场次数: {len(val_sessions):,}")
    print(f"   测试场次数: {len(test_sessions):,}")
    
    # 4. 从测试集中随机选择一个场次（使用新的随机种子）
    if len(test_sessions) > 0:
        # 使用随机种子从测试集中随机选择
        rng = np.random.RandomState(random_seed)
        selected_idx = rng.randint(0, len(test_sessions))
        selected_session = test_sessions[selected_idx]
        print(f"\n✅ 从测试集中随机选择场次 (seed={random_seed}): {selected_session}")
        print(f"   测试集中共有 {len(test_sessions)} 个场次，选择了第 {selected_idx+1} 个")
        return selected_session
    else:
        # 如果没有测试集，从验证集中随机选择
        if len(val_sessions) > 0:
            rng = np.random.RandomState(random_seed)
            selected_idx = rng.randint(0, len(val_sessions))
            selected_session = val_sessions[selected_idx]
            print(f"\n⚠️  测试集为空，从验证集中随机选择场次 (seed={random_seed}): {selected_session}")
            print(f"   验证集中共有 {len(val_sessions)} 个场次，选择了第 {selected_idx+1} 个")
            return selected_session
        else:
            raise ValueError("无法找到可用的测试场次或验证场次")


def load_session_data(session_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """加载场次原始数据
    
    Args:
        session_dir: 场次目录路径
        
    Returns:
        core_df: 核心数据
        product_df: 商品数据
        luckybag_df: 福袋数据
        text_df: 文本特征数据（可选）
    """
    # 检查目录是否存在
    if not os.path.exists(session_dir):
        raise FileNotFoundError(f"场次目录不存在: {session_dir}")
    
    # 查找核心数据文件（尝试多种可能的文件名）
    core_file = os.path.join(session_dir, '场次核心数据.csv')
    if not os.path.exists(core_file):
        # 尝试使用glob模式查找
        core_files = glob.glob(os.path.join(session_dir, '*core*.csv'))
        if len(core_files) == 0:
            # 列出目录中的所有文件以便调试
            all_files = os.listdir(session_dir)
            csv_files = [f for f in all_files if f.endswith('.csv')]
            raise FileNotFoundError(
                f"未找到核心数据文件: {session_dir}\n"
                f"目录中的CSV文件: {csv_files}"
            )
        core_file = core_files[0]
    
    try:
        core_df = pd.read_csv(core_file, encoding='utf-8-sig')
        if 'timeline' in core_df.columns:
            core_df['timeline'] = pd.to_datetime(core_df['timeline'])
    except Exception as e:
        raise RuntimeError(f"读取核心数据文件失败: {core_file}, 错误: {e}")
    
    # 查找商品数据文件
    product_file = os.path.join(session_dir, '商品分钟级数据.csv')
    product_df = pd.DataFrame()
    if os.path.exists(product_file):
        try:
            product_df = pd.read_csv(product_file, encoding='utf-8-sig')
            if 'timeline' in product_df.columns:
                product_df['timeline'] = pd.to_datetime(product_df['timeline'])
        except Exception as e:
            print(f"警告: 读取商品数据文件失败: {e}")
    else:
        # 尝试使用glob模式查找
        product_files = glob.glob(os.path.join(session_dir, '*product*.csv'))
        if len(product_files) > 0:
            try:
                product_df = pd.read_csv(product_files[0], encoding='utf-8-sig')
                if 'timeline' in product_df.columns:
                    product_df['timeline'] = pd.to_datetime(product_df['timeline'])
            except Exception as e:
                print(f"警告: 读取商品数据文件失败: {e}")
    
    # 查找福袋数据文件
    luckybag_file = os.path.join(session_dir, '福袋数据.csv')
    luckybag_df = pd.DataFrame()
    if os.path.exists(luckybag_file):
        try:
            luckybag_df = pd.read_csv(luckybag_file, encoding='utf-8-sig')
            if 'start_time' in luckybag_df.columns:
                luckybag_df['start_time'] = pd.to_datetime(luckybag_df['start_time'])
            if 'end_time' in luckybag_df.columns:
                luckybag_df['end_time'] = pd.to_datetime(luckybag_df['end_time'])
        except Exception as e:
            print(f"警告: 读取福袋数据文件失败: {e}")
    else:
        # 尝试使用glob模式查找
        luckybag_files = glob.glob(os.path.join(session_dir, '*luckybag*.csv'))
        if len(luckybag_files) > 0:
            try:
                luckybag_df = pd.read_csv(luckybag_files[0], encoding='utf-8-sig')
                if 'start_time' in luckybag_df.columns:
                    luckybag_df['start_time'] = pd.to_datetime(luckybag_df['start_time'])
                if 'end_time' in luckybag_df.columns:
                    luckybag_df['end_time'] = pd.to_datetime(luckybag_df['end_time'])
            except Exception as e:
                print(f"警告: 读取福袋数据文件失败: {e}")
    
    # 加载文本特征（可选）
    text_df = None
    text_features_path = TEXT_FEATURES_CSV
    if os.path.exists(text_features_path):
        try:
            text_df = pd.read_csv(text_features_path, encoding='utf-8-sig')
        except Exception as e:
            print(f"警告: 无法加载文本特征: {e}")
    
    print(f"成功加载场次数据: 核心数据 {len(core_df)} 条, "
          f"商品数据 {len(product_df)} 条, 福袋数据 {len(luckybag_df)} 条")
    
    return core_df, product_df, luckybag_df, text_df


def extract_features_for_t(preprocessor: NewDataPreprocessor, core_df: pd.DataFrame,
                          product_df: pd.DataFrame, luckybag_df: pd.DataFrame,
                          text_df: Optional[pd.DataFrame], anchors_df: pd.DataFrame,
                          session_dir: str, t: int) -> Dict[str, np.ndarray]:
    """为时刻t提取特征
    
    Args:
        preprocessor: 数据预处理器
        core_df: 核心数据
        product_df: 商品数据
        luckybag_df: 福袋数据
        text_df: 文本特征数据
        anchors_df: 主播信息
        session_dir: 场次目录
        t: 当前时刻索引
        
    Returns:
        dict: 特征字典
    """
    # 提取5类时序特征
    temporal_features = preprocessor.extract_temporal_features_separate(
        core_df, product_df, luckybag_df, text_df, t
    )
    
    # 提取T时刻商品特征
    product_features = preprocessor.extract_product_features_at_t(core_df, product_df, t)
    
    # 提取全局特征
    global_features = preprocessor.extract_global_static_features(session_dir, core_df, anchors_df)
    
    return {
        'user_profile': temporal_features['user_profile'],
        'product_selection': temporal_features['product_selection'],
        'livestream_data': temporal_features['livestream_data'],
        'event_data': temporal_features['event_data'],
        'spoken_text': temporal_features['spoken_text'],
        'product_features': product_features,
        'global_features': global_features
    }


def predict_session(model: nn.Module, preprocessor: NewDataPreprocessor,
                   core_df: pd.DataFrame, product_df: pd.DataFrame,
                   luckybag_df: pd.DataFrame, text_df: Optional[pd.DataFrame],
                   anchors_df: pd.DataFrame, session_dir: str,
                   min_t: int, window_size: int, device: torch.device,
                   processed_data_path: Optional[str] = None) -> Dict:
    """对场次进行预测
    
    Args:
        model: 模型
        preprocessor: 数据预处理器
        core_df: 核心数据
        product_df: 商品数据
        luckybag_df: 福袋数据
        text_df: 文本特征数据
        anchors_df: 主播信息
        session_dir: 场次目录
        min_t: 最小时间步
        window_size: 窗口大小
        device: 设备
        processed_data_path: 预处理数据路径（用于加载保存的统计量）
        
    Returns:
        dict: 预测结果
    """
    max_t = len(core_df)
    
    all_preds_normalized = []
    all_targets_normalized = []
    all_preds_delta = []
    all_targets_delta = []
    all_preds_cumulative = []
    all_targets_cumulative = []
    all_preds_log_delta = []
    all_targets_log_delta = []
    all_times = []
    
    # 获取初始GMV（用于计算累计GMV）
    initial_gmv = core_df.iloc[0]['gmv'] if 'gmv' in core_df.columns else 0.0
    
    # 加载预处理数据中的统计量（如果提供了路径）
    stats_by_t = {}  # {t: (target_mean_log, target_std_log)} - 按时刻索引的统计量
    if processed_data_path and os.path.exists(processed_data_path):
        try:
            print(f"📦 加载预处理数据中的统计量: {processed_data_path}")
            with open(processed_data_path, 'rb') as f:
                all_samples = pickle.load(f)
            
            # 标准化场次路径（用于匹配）
            session_dir_normalized = os.path.normpath(session_dir)
            session_basename = os.path.basename(session_dir_normalized)
            
            # 构建统计量字典（按时刻索引，提高查找效率）
            matched_count = 0
            for sample in all_samples:
                sample_session_dir = os.path.normpath(sample.get('session_dir', ''))
                sample_t = sample.get('t', -1)
                
                # 匹配场次路径（支持绝对路径和相对路径）
                sample_basename = os.path.basename(sample_session_dir)
                if (sample_session_dir == session_dir_normalized or 
                    sample_session_dir.endswith(session_basename) or
                    session_dir_normalized.endswith(sample_basename) or
                    sample_basename == session_basename):
                    # 只保存 min_t 到 max_t 范围内的统计量
                    if sample_t >= min_t and sample_t < max_t:
                        target_mean_log = sample.get('target_mean_log', 0.0)
                        target_std_log = sample.get('target_std_log', 1.0)
                        stats_by_t[sample_t] = (target_mean_log, target_std_log)
                        matched_count += 1
            
            print(f"✅ 成功加载 {matched_count} 个样本的统计量（场次: {session_basename}）")
            if matched_count == 0:
                print(f"⚠️  警告：未找到匹配的样本，将使用实时计算的统计量")
            else:
                # 检查匹配的样本范围
                matched_t_values = sorted([t for t in stats_by_t.keys()])
                if len(matched_t_values) > 0:
                    print(f"   统计量覆盖范围: t={matched_t_values[0]} 到 t={matched_t_values[-1]} (共{len(matched_t_values)}个时刻)")
                    if len(matched_t_values) < (max_t - min_t):
                        print(f"   ⚠️  警告：只匹配到 {len(matched_t_values)}/{max_t - min_t} 个时刻的统计量")
        except Exception as e:
            print(f"⚠️  加载预处理数据失败: {e}，将使用实时计算的统计量")
            stats_by_t = {}
    else:
        if processed_data_path:
            print(f"⚠️  预处理数据文件不存在: {processed_data_path}，将使用实时计算的统计量")
        else:
            print(f"ℹ️  未提供预处理数据路径，将使用实时计算的统计量")
    
    # 统计信息
    stats_used_count = 0
    stats_computed_count = 0
    
    # 对每个时刻进行预测
    for t in range(min_t, max_t):
        # 优先使用预处理数据中保存的统计量（与训练时完全一致）
        if t in stats_by_t:
            target_mean_log, target_std_log = stats_by_t[t]
            stats_used_count += 1
        else:
            stats_computed_count += 1
            # 如果未找到，则实时计算（fallback）
            # 计算当前时刻的实例归一化统计量（与训练时预处理阶段完全一致）
            # 参考：data_preprocess.py 的 compute_target_stats 方法（第1430-1488行）
            
            gmv_values = core_df['gmv'].fillna(0).values if 'gmv' in core_df.columns else np.zeros(len(core_df))
            
            if t < 1:
                target_mean_log = 0.0
                target_std_log = 1.0
            else:
                # 步骤1：使用历史数据 [0, t-1] 计算 delta_gmv（不包括 t 时刻）
                gmv_for_stats = gmv_values[:t]  # [gmv[0], gmv[1], ..., gmv[t-1]]
                
                if len(gmv_for_stats) < 2:
                    target_mean_log = 0.0
                    target_std_log = 1.0
                else:
                    # 步骤2：计算历史 delta_gmv
                    delta_gmv = np.diff(gmv_for_stats)
                    
                    # 步骤3：滑动窗口平滑
                    delta_gmv_smooth = rolling_mean(delta_gmv, window_size)
                    
                    if len(delta_gmv_smooth) == 0:
                        target_mean_log = 0.0
                        target_std_log = 1.0
                    else:
                        # 步骤4：clip 和 log 变换
                        eps_small = 1e-6
                        delta_gmv_smooth_clipped = np.clip(delta_gmv_smooth, -1 + eps_small, None)
                        delta_gmv_smooth_log = np.log1p(delta_gmv_smooth_clipped)
                        
                        # 步骤5：过滤 NaN 和 Inf
                        valid_mask = np.isfinite(delta_gmv_smooth_log)
                        if valid_mask.sum() == 0:
                            target_mean_log = 0.0
                            target_std_log = 1.0
                        else:
                            delta_gmv_smooth_log_valid = delta_gmv_smooth_log[valid_mask]
                            
                            # 步骤6：计算统计量
                            target_mean_log = float(np.mean(delta_gmv_smooth_log_valid))
                            target_std_log = float(np.std(delta_gmv_smooth_log_valid))
                            
                            if target_std_log < 1e-6:
                                target_std_log = 1.0
        
        # 提取特征
        features = extract_features_for_t(
            preprocessor, core_df, product_df, luckybag_df, text_df,
            anchors_df, session_dir, t
        )
        
        # 转换为tensor
        user_profile = torch.FloatTensor(features['user_profile']).unsqueeze(0).to(device)  # [1, 21, T]
        product_selection = torch.FloatTensor(features['product_selection']).unsqueeze(0).to(device)  # [1, 25, T] 20 数值 + 5 类别
        livestream_data = torch.FloatTensor(features['livestream_data']).unsqueeze(0).to(device)  # [1, 25, T]
        event_data = torch.FloatTensor(features['event_data']).unsqueeze(0).to(device)  # [1, 12, T]
        spoken_text = torch.FloatTensor(features['spoken_text']).unsqueeze(0).to(device)  # [1, 5, T]
        product_features = torch.FloatTensor(features['product_features']).unsqueeze(0).to(device)  # [1, 21] 20 数值 + 1 类别
        global_features = torch.FloatTensor(features['global_features']).unsqueeze(0).to(device)  # [1, 20]
        
        # 预测
        with torch.no_grad():
            y_pred_normalized = model(
                user_profile, product_selection, livestream_data, event_data,
                spoken_text, product_features, global_features
            )
        
        # 处理输出维度并转换为CPU numpy
        if isinstance(y_pred_normalized, torch.Tensor):
            # 先处理维度
            if y_pred_normalized.dim() == 2:
                if y_pred_normalized.shape[1] == 1:
                    y_pred_normalized = y_pred_normalized.squeeze(1)
                else:
                    # 多步预测，只取第一个步长（T+1）
                    y_pred_normalized = y_pred_normalized[:, 0]
            
            # 移动到CPU并转换为numpy
            y_pred_normalized = y_pred_normalized.cpu().numpy()
        
        # 处理numpy array维度
        if isinstance(y_pred_normalized, np.ndarray):
            # 如果是多维数组，先flatten
            if y_pred_normalized.ndim > 1:
                y_pred_normalized = y_pred_normalized.flatten()
            
            # 如果是1维数组
            if y_pred_normalized.ndim == 1:
                if len(y_pred_normalized) == 1:
                    y_pred_normalized = float(y_pred_normalized[0])
                else:
                    # 多步预测，只取第一个步长（T+1）
                    y_pred_normalized = float(y_pred_normalized[0])
            elif y_pred_normalized.ndim == 0:
                # 0维数组（标量）
                y_pred_normalized = float(y_pred_normalized)
            else:
                # 其他情况，取第一个元素
                y_pred_normalized = float(y_pred_normalized.flat[0])
        
        # 确保是标量
        if not isinstance(y_pred_normalized, (int, float)):
            y_pred_normalized = float(y_pred_normalized)
        
        # 反标准化（复用训练脚本的逻辑，与validate函数一致）
        # 转换为tensor以使用复用的函数
        y_pred_normalized_tensor = torch.tensor([y_pred_normalized], dtype=torch.float32)
        target_mean_log_tensor = torch.tensor([target_mean_log], dtype=torch.float32)
        target_std_log_tensor = torch.tensor([target_std_log], dtype=torch.float32)
        
        # 使用复用的反归一化函数（与训练脚本validate函数一致）
        y_pred_original_tensor = denormalize_prediction(
            y_pred_normalized_tensor,
            target_mean_log_tensor,
            target_std_log_tensor
        )
        y_pred_delta = float(y_pred_original_tensor.item())
        
        # 获取真实值（与数据预处理阶段完全一致的计算方式）
        if t + 1 < len(core_df):
            # 数据预处理阶段的compute_target方法使用gmv_values[:t+2]计算所有delta_gmv
            # 然后对整个序列进行rolling_mean平滑
            # 参考：data_preprocess.py 第1362行和第1370行
            gmv_values = core_df['gmv'].fillna(0).values if 'gmv' in core_df.columns else np.zeros(len(core_df))
            
            # 计算所有时刻的delta_gmv（从t=1开始，需要到t+1时刻）
            gmv_for_delta = gmv_values[:t+2]  # [gmv[0], gmv[1], ..., gmv[t+1]]
            
            # 计算增量：delta_gmv[i] = gmv[i] - gmv[i-1]
            # delta_gmv[0] 对应 t=1时刻的增量 (gmv[1] - gmv[0])
            # delta_gmv[t] 对应 t+1时刻的增量 (gmv[t+1] - gmv[t])
            delta_gmv = np.diff(gmv_for_delta)
            
            # 滑动窗口平滑（对整个delta_gmv序列进行平滑，与数据预处理阶段完全一致）
            delta_gmv_smooth = rolling_mean(delta_gmv, window_size)
            
            # 获取 t+1 时刻的平滑增量（对应索引 t）
            if t < len(delta_gmv_smooth):
                target_delta = float(delta_gmv_smooth[t])  # t+1时刻的平滑增量
                # 限制范围，避免极端值（与数据预处理阶段一致）
                target_delta = np.clip(target_delta, -1e6, 1e6)
            else:
                # 如果索引超出范围，使用原始值
                gmv_t = gmv_values[t] if t < len(gmv_values) else 0.0
                gmv_t1 = gmv_values[t+1] if t+1 < len(gmv_values) else 0.0
                target_delta = gmv_t1 - gmv_t
            
            # 计算标准化后的真实值（复用训练脚本的逻辑）
            target_normalized = normalize_target_single(target_delta, target_mean_log, target_std_log)
            
            # 计算累计GMV
            if t == min_t:
                pred_cumulative = initial_gmv + y_pred_delta
                target_cumulative = initial_gmv + target_delta
            else:
                pred_cumulative = all_preds_cumulative[-1] + y_pred_delta
                target_cumulative = all_targets_cumulative[-1] + target_delta
            
            # 计算log变换值
            pred_log_delta = np.log1p(np.maximum(y_pred_delta, 0))
            target_log_delta = np.log1p(np.maximum(target_delta, 0))
            
            # 保存结果
            all_preds_normalized.append(y_pred_normalized)
            all_targets_normalized.append(target_normalized)
            all_preds_delta.append(y_pred_delta)
            all_targets_delta.append(target_delta)
            all_preds_cumulative.append(pred_cumulative)
            all_targets_cumulative.append(target_cumulative)
            all_preds_log_delta.append(pred_log_delta)
            all_targets_log_delta.append(target_log_delta)
            
            # 保存时间戳
            if 'timeline' in core_df.columns:
                all_times.append(core_df.iloc[t]['timeline'])
            else:
                all_times.append(t)
    
    # 输出统计信息
    if stats_used_count + stats_computed_count > 0:
        stats_usage_ratio = stats_used_count / (stats_used_count + stats_computed_count) * 100
        print(f"📊 统计量使用情况: {stats_used_count} 个时刻使用预处理统计量, {stats_computed_count} 个时刻实时计算 ({stats_usage_ratio:.1f}%)")
    
    return {
        'preds_normalized': np.array(all_preds_normalized),
        'targets_normalized': np.array(all_targets_normalized),
        'preds_delta': np.array(all_preds_delta),
        'targets_delta': np.array(all_targets_delta),
        'preds_cumulative': np.array(all_preds_cumulative),
        'targets_cumulative': np.array(all_targets_cumulative),
        'preds_log_delta': np.array(all_preds_log_delta),
        'targets_log_delta': np.array(all_targets_log_delta),
        'times': all_times
    }


def calculate_all_metrics(results: Dict) -> Dict:
    """计算所有评估指标
    
    Args:
        results: 预测结果字典
        
    Returns:
        dict: 指标字典
    """
    metrics = {}
    
    # 1. Normalized指标
    metrics['normalized'] = calculate_metrics(
        torch.tensor(results['targets_normalized']),
        torch.tensor(results['preds_normalized'])
    )
    
    # 2. 累计GMV指标
    metrics['cumulative'] = calculate_metrics(
        torch.tensor(results['targets_cumulative']),
        torch.tensor(results['preds_cumulative'])
    )
    
    # 3. Delta GMV指标
    metrics['delta'] = calculate_metrics(
        torch.tensor(results['targets_delta']),
        torch.tensor(results['preds_delta'])
    )
    
    # 4. Log(1+Delta GMV)指标
    metrics['log_delta'] = calculate_metrics(
        torch.tensor(results['targets_log_delta']),
        torch.tensor(results['preds_log_delta'])
    )
    
    return metrics


def plot_results(results: Dict, session_dir: str, output_dir: str):
    """生成可视化图表
    
    Args:
        results: 预测结果字典
        session_dir: 场次目录
        output_dir: 输出目录
    """
    times = results['times']
    
    # 1. 累计GMV对比图
    plt.figure(figsize=(12, 6))
    plt.plot(times, results['targets_cumulative'], label='真实值', linewidth=2)
    plt.plot(times, results['preds_cumulative'], label='预测值', linewidth=2, linestyle='--')
    plt.xlabel('时间')
    plt.ylabel('累计GMV')
    plt.title('累计GMV预测对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    session_name = os.path.basename(session_dir)
    plt.savefig(os.path.join(output_dir, f'validation_plot_cumulative_{session_name}.png'), dpi=300)
    plt.close()
    
    # 2. Delta GMV对比图
    plt.figure(figsize=(12, 6))
    plt.plot(times, results['targets_delta'], label='真实值', linewidth=2)
    plt.plot(times, results['preds_delta'], label='预测值', linewidth=2, linestyle='--')
    plt.xlabel('时间')
    plt.ylabel('Delta GMV')
    plt.title('Delta GMV预测对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'validation_plot_delta_{session_name}.png'), dpi=300)
    plt.close()
    
    # 3. Log(1+Delta GMV)对比图
    plt.figure(figsize=(12, 6))
    plt.plot(times, results['targets_log_delta'], label='真实值', linewidth=2)
    plt.plot(times, results['preds_log_delta'], label='预测值', linewidth=2, linestyle='--')
    plt.xlabel('时间')
    plt.ylabel('Log(1+Delta GMV)')
    plt.title('Log(1+Delta GMV)预测对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'validation_plot_log_delta_{session_name}.png'), dpi=300)
    plt.close()
    
    print(f"可视化图表已保存到: {output_dir}")


def save_results(results: Dict, metrics: Dict, session_dir: str, model_path: str,
                config: Dict, output_dir: str):
    """保存详细结果到文本文件
    
    Args:
        results: 预测结果字典
        metrics: 指标字典
        session_dir: 场次目录
        model_path: 模型路径
        config: 模型配置
        output_dir: 输出目录
    """
    session_name = os.path.basename(session_dir)
    output_file = os.path.join(output_dir, f'validation_results_{session_name}.txt')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("场次级验证结果\n")
        f.write("=" * 80 + "\n")
        f.write(f"测试场次: {session_dir}\n")
        f.write(f"模型路径: {model_path}\n")
        f.write(f"模型类型: {config['model_type']}\n")
        f.write(f"输出维度: {config['output_dim']}\n")
        f.write(f"窗口大小: {config['window_size']}\n")
        f.write(f"预测样本数: {len(results['preds_normalized'])}\n")
        f.write("\n")
        
        # Normalized指标
        f.write("Normalized指标:\n")
        f.write(f"  MAE:  {metrics['normalized']['MAE']:.4f}\n")
        f.write(f"  MSE:  {metrics['normalized']['MSE']:.4f}\n")
        f.write(f"  RMSE: {metrics['normalized']['RMSE']:.4f}\n")
        f.write(f"  R²:   {metrics['normalized']['R2']:.4f}\n")
        f.write(f"  MAPE: {metrics['normalized']['MAPE']:.2f}%\n")
        f.write(f"  相关性: {metrics['normalized']['Correlation']:.4f}\n")
        f.write("\n")
        
        # 累计GMV指标
        f.write("累计GMV指标:\n")
        f.write(f"  MAE:  {metrics['cumulative']['MAE']:.2f}\n")
        f.write(f"  MSE:  {metrics['cumulative']['MSE']:.2e}\n")
        f.write(f"  RMSE: {metrics['cumulative']['RMSE']:.2f}\n")
        f.write(f"  R²:   {metrics['cumulative']['R2']:.4f}\n")
        f.write(f"  MAPE: {metrics['cumulative']['MAPE']:.2f}%\n")
        f.write(f"  相关性: {metrics['cumulative']['Correlation']:.4f}\n")
        f.write("\n")
        
        # Delta GMV指标
        f.write("Delta GMV指标:\n")
        f.write(f"  MAE:  {metrics['delta']['MAE']:.2f}\n")
        f.write(f"  MSE:  {metrics['delta']['MSE']:.2e}\n")
        f.write(f"  RMSE: {metrics['delta']['RMSE']:.2f}\n")
        f.write(f"  R²:   {metrics['delta']['R2']:.4f}\n")
        f.write(f"  MAPE: {metrics['delta']['MAPE']:.2f}%\n")
        f.write(f"  相关性: {metrics['delta']['Correlation']:.4f}\n")
        f.write("\n")
        
        # Log(1+Delta GMV)指标
        f.write("Log(1+Delta GMV)指标:\n")
        f.write(f"  MAE:  {metrics['log_delta']['MAE']:.4f}\n")
        f.write(f"  MSE:  {metrics['log_delta']['MSE']:.4f}\n")
        f.write(f"  RMSE: {metrics['log_delta']['RMSE']:.4f}\n")
        f.write(f"  R²:   {metrics['log_delta']['R2']:.4f}\n")
        f.write(f"  MAPE: {metrics['log_delta']['MAPE']:.2f}%\n")
        f.write(f"  相关性: {metrics['log_delta']['Correlation']:.4f}\n")
        f.write("\n")
        
        # 详细预测值
        f.write("详细预测值:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'时间':<20} {'真实Delta':<15} {'预测Delta':<15} {'真实累计':<15} {'预测累计':<15}\n")
        f.write("-" * 80 + "\n")
        for i in range(len(results['times'])):
            time_str = str(results['times'][i])[:19] if hasattr(results['times'][i], 'strftime') else str(results['times'][i])
            f.write(f"{time_str:<20} {results['targets_delta'][i]:<15.2f} "
                   f"{results['preds_delta'][i]:<15.2f} {results['targets_cumulative'][i]:<15.2f} "
                   f"{results['preds_cumulative'][i]:<15.2f}\n")
    
    print(f"详细结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='场次级验证脚本')
    parser.add_argument('--model_path', type=str, default=None,
                       help=f'模型checkpoint路径（默认: {os.path.join(MODEL_SAVE_PATH, "best_model_graph.pth")}）')
    parser.add_argument('--data_path', type=str, default=DEFAULT_PROCESSED_PKL,
                       help='处理后的数据路径')
    parser.add_argument('--session_dir', type=str, default=None,
                       help='测试场次目录路径（如果为None，则自动选择）')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU设备ID')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子（用于数据划分和场次选择）')
    parser.add_argument('--test_session_seed', type=int, default=None,
                       help='测试场次选择随机种子（如果为None，则使用--seed）')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录（如果为None，则使用RESULTS_PATH）')
    args = parser.parse_args()
    
    # 设置默认模型路径
    if args.model_path is None:
        args.model_path = os.path.join(MODEL_SAVE_PATH, 'best_model_graph.pth')
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"模型文件不存在: {args.model_path}")
    
    # 设置随机种子（用于数据划分）
    set_seed(args.seed)
    
    # 设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 输出目录
    if args.output_dir is None:
        output_dir = RESULTS_PATH
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载模型
    model, config = load_model(args.model_path, device)
    
    # 选择测试场次（使用test_session_seed或seed）
    test_session_seed = args.test_session_seed if args.test_session_seed is not None else args.seed
    session_dir = select_test_session(args.data_path, args.session_dir, random_seed=test_session_seed)
    
    # 加载场次数据
    print(f"加载场次数据: {session_dir}")
    core_df, product_df, luckybag_df, text_df = load_session_data(session_dir)
    print(f"场次数据加载成功: {len(core_df)} 条记录")
    
    # 初始化数据预处理器
    data_config = DataConfig()
    window_size = config['window_size']
    min_t = data_config.min_t
    
    preprocessor = NewDataPreprocessor(window_size=window_size, min_t=min_t)
    
    # 加载主播信息
    anchors_df = preprocessor.load_anchors_info()
    preprocessor.build_anchor_vocab(anchors_df)
    
    # 加载文本特征
    preprocessor.load_text_features()
    # 加载商品类别映射（选品 25 维 / product_features 21 维）
    preprocessor.load_goods_category_mapping()
    
    # 进行预测
    print(f"开始预测 (min_t={min_t}, max_t={len(core_df)})...")
    results = predict_session(
        model, preprocessor, core_df, product_df, luckybag_df, text_df,
        anchors_df, session_dir, min_t, window_size, device,
        processed_data_path=args.data_path
    )
    
    print(f"预测完成: {len(results['preds_normalized'])} 个样本")
    
    # 计算指标
    print("计算评估指标...")
    metrics = calculate_all_metrics(results)
    
    # 打印指标
    print("\n" + "=" * 80)
    print("验证结果")
    print("=" * 80)
    print(f"测试场次: {session_dir}")
    print(f"模型路径: {args.model_path}")
    print(f"预测样本数: {len(results['preds_normalized'])}\n")
    print("📊 重要说明：")
    print("   - 训练时：使用数据预处理阶段计算并保存的统计量（sample['target_mean_log']等）")
    print("   - 本脚本：优先使用预处理数据中保存的统计量（与训练时完全一致）")
    print("   - 如果预处理数据中找不到对应样本，则实时计算统计量作为fallback")
    print("   - 误差累计：累计GMV通过累加每一步的预测delta得到，每一步的小误差会累积")
    print("   - 建议关注：累计GMV相关性（趋势预测）、Delta GMV指标（单步预测能力）\n")
    
    print("Normalized指标:")
    print(f"  MAE: {metrics['normalized']['MAE']:.4f}, "
          f"MSE: {metrics['normalized']['MSE']:.4f}, "
          f"RMSE: {metrics['normalized']['RMSE']:.4f}, "
          f"R²: {metrics['normalized']['R2']:.4f}, "
          f"MAPE: {metrics['normalized']['MAPE']:.2f}%, "
          f"相关性: {metrics['normalized']['Correlation']:.4f}")
    
    print("\n累计GMV指标:")
    print(f"  MAE: {metrics['cumulative']['MAE']:.2f}, "
          f"MSE: {metrics['cumulative']['MSE']:.2e}, "
          f"RMSE: {metrics['cumulative']['RMSE']:.2f}, "
          f"R²: {metrics['cumulative']['R2']:.4f}, "
          f"MAPE: {metrics['cumulative']['MAPE']:.2f}%, "
          f"相关性: {metrics['cumulative']['Correlation']:.4f}")
    
    print("\nDelta GMV指标:")
    print(f"  MAE: {metrics['delta']['MAE']:.2f}, "
          f"MSE: {metrics['delta']['MSE']:.2e}, "
          f"RMSE: {metrics['delta']['RMSE']:.2f}, "
          f"R²: {metrics['delta']['R2']:.4f}, "
          f"MAPE: {metrics['delta']['MAPE']:.2f}%, "
          f"相关性: {metrics['delta']['Correlation']:.4f}")
    
    print("\nLog(1+Delta GMV)指标:")
    print(f"  MAE: {metrics['log_delta']['MAE']:.4f}, "
          f"MSE: {metrics['log_delta']['MSE']:.4f}, "
          f"RMSE: {metrics['log_delta']['RMSE']:.4f}, "
          f"R²: {metrics['log_delta']['R2']:.4f}, "
          f"MAPE: {metrics['log_delta']['MAPE']:.2f}%, "
          f"相关性: {metrics['log_delta']['Correlation']:.4f}")
    print("=" * 80)
    
    # 生成可视化图表
    print("\n生成可视化图表...")
    plot_results(results, session_dir, output_dir)
    
    # 保存详细结果
    print("\n保存详细结果...")
    save_results(results, metrics, session_dir, args.model_path, config, output_dir)
    
    print("\n验证完成！")


if __name__ == '__main__':
    main()
