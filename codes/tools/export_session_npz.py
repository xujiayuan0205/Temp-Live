"""
场次数据导出脚本：导出完整会话数据用于论文可视化

用法：
    python export_session_npz.py --session_dir /path/to/session --output_dir ./session_data/
    
输出：
    session_data_<session_id>.npz 包含基础字段、模型状态、元数据等
"""

import os
import sys
import argparse
import pickle
import numpy as np
import torch
import pandas as pd
from datetime import datetime
from pathlib import Path

# 添加项目根目录到路径（tools/ 子目录）
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
from config import PROJECT_ROOT

from config import ModelConfig, DataConfig, MODEL_SAVE_PATH, DEFAULT_PROCESSED_PKL, DEFAULT_ANCHORS_CSV
from models import LiveStreamGMVModelGraphOMVDV2
from train.train_graph_omvd_v2 import (
    load_session_data, extract_features_for_t, normalize_target_single,
    denormalize_prediction, LiveStreamDataset, collate_fn
)
from preprocessing.data_preprocess import NewDataPreprocessor, rolling_mean


def load_model(device: torch.device, model_path: str = None):
    """加载训练好的模型"""
    if model_path is None:
        model_path = os.path.join(MODEL_SAVE_PATH, 'best_model_graph_v2.pth')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    model_config = ModelConfig()
    if 'model_config' in checkpoint:
        saved_config = checkpoint['model_config']
        if isinstance(saved_config, dict):
            for k, v in saved_config.items():
                if hasattr(model_config, k):
                    setattr(model_config, k, v)
    
    num_categories = checkpoint.get('num_categories', 135)
    model_config.num_categories = num_categories
    output_dim = checkpoint.get('output_dim', 4)
    
    # 从训练样本推断 max_seq_len
    max_seq_len = checkpoint.get('max_seq_len', 120)
    
    model = LiveStreamGMVModelGraphOMVDV2(
        model_config,
        max_seq_len=max_seq_len,
        output_dim=output_dim,
        patch_filter_window=5,
        patch_filter_min_events=4,
        omvd_tau=5,
        omvd_lambda_init=5e-5,
    ).to(device)
    
    # 使用 strict=False 允许部分权重不匹配（如新增的 last_gate 等分析字段）
    missing_keys, unexpected_keys = model.load_state_dict(
        checkpoint['model_state_dict'], strict=False
    )
    if missing_keys:
        print(f"Warning: Missing keys in state_dict: {missing_keys}")
    if unexpected_keys:
        print(f"Info: Unexpected keys in state_dict (ignored): {unexpected_keys}")
    model.eval()
    
    print(f"Model loaded: output_dim={output_dim}, num_categories={num_categories}")
    return model, model_config


def detect_event_times(event_data: np.ndarray, threshold_multiplier: float = 0.5) -> tuple:
    """
    检测事件触发时间点（营销事件如Flash Sale）
    
    Args:
        event_data: [T, event_dim] 事件数据
        threshold_multiplier: 超过中位数多少倍标准差视为事件
        
    Returns:
        event_times: 事件时间点列表（分钟）
        event_types: [T] 每个时间步的事件类型标记（0=无事件, 1=事件）
        event_peak_magnitude: 每个事件的峰值幅度
    """
    T = event_data.shape[0]
    
    # 计算每个时间步的事件强度（L2范数）
    event_intensity = np.linalg.norm(event_data, axis=1)
    
    # 使用更敏感的阈值（中位数 + 0.5倍标准差）
    threshold = np.median(event_intensity) + threshold_multiplier * np.std(event_intensity)
    
    # 事件标记
    event_types = (event_intensity > threshold).astype(np.int32)
    
    # 找事件时间点（连续高值区域）
    event_times = []
    event_peak_magnitude = []
    
    i = 0
    while i < T:
        if event_types[i] == 1:
            # 找到事件起点
            start = i
            while i < T and event_types[i] == 1:
                i += 1
            end = i
            
            # 只记录长度>=2的连续区域作为独立事件
            if end - start >= 2:
                event_center = (start + end) // 2
                event_times.append(int(event_center))
                peak = event_intensity[start:end].max()
                event_peak_magnitude.append(float(peak))
        else:
            i += 1
    
    # 如果没有检测到事件，使用 Top-K 方法作为后备
    if len(event_times) == 0:
        top_k = min(3, max(1, T // 30))  # 最多3个事件
        top_indices = np.argsort(event_intensity)[-top_k:]
        for idx in sorted(top_indices):
            if event_intensity[idx] > np.median(event_intensity):  # 至少高于中位数
                event_times.append(int(idx))
                event_peak_magnitude.append(float(event_intensity[idx]))
                event_types[idx] = 1
    
    return event_times, event_types, event_peak_magnitude


def compute_rolling_prediction(model, features: dict, device: torch.device, 
                                  target_mean_log: float, target_std_log: float,
                                  n_steps: int = 10) -> float:
    """
    滚动预测 T+10 值
    通过多次前向传播近似长程预测
    """
    # 这里简化处理：用 T+4 的最后一步作为 T+10 的近似
    # 实际应用中可以实现更复杂的滚动逻辑
    user_profile = torch.FloatTensor(features['user_profile']).unsqueeze(0).to(device)
    product_selection = torch.FloatTensor(features['product_selection']).unsqueeze(0).to(device)
    livestream_data = torch.FloatTensor(features['livestream_data']).unsqueeze(0).to(device)
    event_data = torch.FloatTensor(features['event_data']).unsqueeze(0).to(device)
    spoken_text = torch.FloatTensor(features['spoken_text']).unsqueeze(0).to(device)
    product_features = torch.FloatTensor(features['product_features']).unsqueeze(0).to(device)
    global_features = torch.FloatTensor(features['global_features']).unsqueeze(0).to(device)
    
    with torch.no_grad():
        y_pred = model(user_profile, product_selection, livestream_data, event_data,
                      spoken_text, product_features, global_features)
        
        # 取第 4 步（索引 3）作为最远预测
        if y_pred.dim() == 2 and y_pred.shape[1] >= 4:
            y_pred_t10_norm = y_pred[0, 3].item()
        elif y_pred.dim() == 2:
            y_pred_t10_norm = y_pred[0, -1].item()
        else:
            y_pred_t10_norm = y_pred.item()
    
    # 反归一化
    y_pred_t10_log = y_pred_t10_norm * target_std_log + target_mean_log
    y_pred_t10 = np.expm1(y_pred_t10_log)
    
    return float(y_pred_t10)


def export_session_data(
    session_dir: str,
    output_dir: str,
    model_path: str = None,
    data_path: str = None,
    anchors_path: str = None,
    device: torch.device = None,
    min_t: int = 5,
    window_size: int = 5,
) -> str:
    """
    导出完整会话数据到 npz 文件
    
    Returns:
        输出文件路径
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if data_path is None:
        data_path = DEFAULT_PROCESSED_PKL
    if anchors_path is None:
        anchors_path = DEFAULT_ANCHORS_CSV

    os.makedirs(output_dir, exist_ok=True)
    
    # 加载模型
    model, model_config = load_model(device, model_path)
    
    # 加载会话原始数据
    print(f"\nLoading session data from: {session_dir}")
    core_df, product_df, luckybag_df, text_df = load_session_data(session_dir)
    
    # 会话基本信息
    session_id = os.path.basename(session_dir)
    max_t = len(core_df)
    session_duration = max_t
    
    # 时间戳（分钟）
    timestamps = np.arange(max_t, dtype=np.float32)
    
    # 产品类别（从 product_df 或 core_df 推断）
    product_category = "未知"
    if 'product_category' in core_df.columns:
        product_category = core_df['product_category'].iloc[0]
    elif 'category' in core_df.columns:
        product_category = core_df['category'].iloc[0]
    elif product_df is not None and len(product_df) > 0:
        if 'category' in product_df.columns:
            product_category = product_df['category'].iloc[0]
    
    # 是否有营销事件（福袋/秒杀）
    has_marketing_event = False
    if luckybag_df is not None and len(luckybag_df) > 0:
        has_marketing_event = True
    
    # 加载预处理器和锚点数据
    print("Initializing preprocessor...")
    preprocessor = NewDataPreprocessor()
    
    anchors_df = pd.DataFrame()
    if os.path.exists(anchors_path):
        anchors_df = pd.read_csv(anchors_path, encoding='utf-8-sig')
    
    # 加载处理后的样本统计信息
    print("Loading processed data stats...")
    with open(data_path, 'rb') as f:
        raw = pickle.load(f)
    
    all_samples = raw.get('samples', raw) if isinstance(raw, dict) else raw
    
    # 找当前 session 的样本
    session_dir_key = os.path.realpath(os.path.normpath(session_dir))
    session_samples = []
    for sample in all_samples:
        sample_session_dir = os.path.realpath(os.path.normpath(sample.get('session_dir', '')))
        if sample_session_dir == session_dir_key:
            session_samples.append(sample)
    
    print(f"Found {len(session_samples)} samples for this session")
    
    # 准备存储数组
    actual_gmv = []           # [T] 实际GMV增量
    pred_t1 = []              # [T] T+1预测
    pred_t10_list = []        # [T] T+10预测（近似）
    prediction_error = []     # [T] 绝对误差
    
    # 模型内部状态
    adjacency_matrices = []   # [T, 5, 5] 邻接矩阵
    attenuation_gates = []    # [T] 衰减门
    importance_gates = []     # [T] 重要性门
    
    # 提取事件数据用于事件检测
    event_data_full = []
    
    # 固定的序列长度（确保所有时间步一致）
    FIXED_SEQ_LEN = 16  # 与模型中的 patch_len 一致
    
    # 逐步推理
    print("\nRunning inference and extracting states...")
    initial_gmv = core_df.iloc[0]['gmv'] if 'gmv' in core_df.columns else 0.0
    
    for t in range(min_t, max_t):
        # 提取特征
        features = extract_features_for_t(
            preprocessor, core_df, product_df, luckybag_df, text_df,
            anchors_df, session_dir, t
        )
        
        # 确保所有序列长度都为 FIXED_SEQ_LEN，左侧填充0
        for key in ['user_profile', 'product_selection', 'livestream_data', 'event_data', 'spoken_text']:
            feat = features[key]
            if feat.shape[-1] < FIXED_SEQ_LEN:
                pad_len = FIXED_SEQ_LEN - feat.shape[-1]
                if feat.ndim == 2:
                    feat = np.pad(feat, ((0, 0), (pad_len, 0)), mode='constant')
            elif feat.shape[-1] > FIXED_SEQ_LEN:
                # 如果太长，截取最后 FIXED_SEQ_LEN 个
                feat = feat[:, -FIXED_SEQ_LEN:]
            features[key] = feat
        
        # 保存事件数据（统一形状 [12, FIXED_SEQ_LEN]）
        event_feat = features['event_data']
        # 确保 shape 是 (12, FIXED_SEQ_LEN)
        if event_feat.shape != (12, FIXED_SEQ_LEN):
            event_feat = np.resize(event_feat, (12, FIXED_SEQ_LEN))
        event_data_full.append(event_feat)
        
        # 转换为 tensor
        user_profile = torch.FloatTensor(features['user_profile']).unsqueeze(0).to(device)
        product_selection = torch.FloatTensor(features['product_selection']).unsqueeze(0).to(device)
        livestream_data = torch.FloatTensor(features['livestream_data']).unsqueeze(0).to(device)
        event_data_t = torch.FloatTensor(features['event_data']).unsqueeze(0).to(device)
        spoken_text = torch.FloatTensor(features['spoken_text']).unsqueeze(0).to(device)
        product_features = torch.FloatTensor(features['product_features']).unsqueeze(0).to(device)
        global_features = torch.FloatTensor(features['global_features']).unsqueeze(0).to(device)
        
        # 获取统计量
        # 从样本中找对应时间点的统计量
        target_mean_log, target_std_log = 0.0, 1.0
        for sample in session_samples:
            if sample.get('t', -1) == t:
                target_mean_log = sample.get('target_multi_mean_log', 
                                               sample.get('target_mean_log', 0.0))
                target_std_log = sample.get('target_multi_std_log',
                                             sample.get('target_std_log', 1.0))
                break
        
        # 前向传播并获取状态
        with torch.no_grad():
            y_pred, states = model.forward_with_states(
                user_profile, product_selection, livestream_data, event_data_t,
                spoken_text, product_features, global_features
            )
        
        # 处理预测结果
        if y_pred.dim() == 2:
            y_pred_t1_norm = y_pred[0, 0].item()
        else:
            y_pred_t1_norm = y_pred.item()
        
        # 反归一化
        y_pred_t1_log = y_pred_t1_norm * target_std_log + target_mean_log
        y_pred_t1_val = np.expm1(y_pred_t1_log)
        pred_t1.append(float(y_pred_t1_val))
        
        # T+10 近似预测
        y_pred_t10 = compute_rolling_prediction(
            model, features, device, target_mean_log, target_std_log, n_steps=10
        )
        pred_t10_list.append(y_pred_t10)
        
        # 获取真实值
        if t + 1 < len(core_df) and 'gmv' in core_df.columns:
            gmv_values = core_df['gmv'].fillna(0).values
            if t < len(gmv_values) - 1:
                target_delta = gmv_values[t + 1] - gmv_values[t]
            else:
                target_delta = 0.0
        else:
            target_delta = 0.0
        
        actual_gmv.append(float(target_delta))
        
        # 计算预测误差
        error = abs(target_delta - y_pred_t1_val)
        prediction_error.append(float(error))
        
        # 保存模型状态
        adjacency_matrices.append(states['adjacency_matrix'][0].cpu().numpy())  # [5, 5]
        
        if 'attenuation_gate_scalar' in states:
            attenuation_gates.append(float(states['attenuation_gate_scalar'][0]))
        else:
            attenuation_gates.append(1.0)
        
        if 'importance_gate_scalar' in states:
            importance_gates.append(float(states['importance_gate_scalar'][0]))
        else:
            importance_gates.append(0.5)
        
        if (t - min_t) % 10 == 0:
            print(f"  Processed {t - min_t}/{max_t - min_t} steps...")
    
    # 转换为 numpy 数组
    actual_gmv = np.array(actual_gmv, dtype=np.float32)
    pred_t1 = np.array(pred_t1, dtype=np.float32)
    pred_t10 = np.array(pred_t10_list, dtype=np.float32)
    prediction_error = np.array(prediction_error, dtype=np.float32)
    adjacency_matrix = np.array(adjacency_matrices, dtype=np.float32)  # [T, 5, 5]
    attenuation_gate = np.array(attenuation_gates, dtype=np.float32)
    importance_gate = np.array(importance_gates, dtype=np.float32)
    
    # 事件检测
    # event_data_full 是 list of [C, seq_len] arrays
    # 堆叠为 [T, C, seq_len]，然后取每个时间步的最后一个时刻作为特征表示
    event_data_full_stacked = np.stack(event_data_full, axis=0)  # [T, 12, seq_len]
    # 取每个序列的最后一帧作为该时间步的事件特征 [T, 12]
    event_data_for_detection = event_data_full_stacked[:, :, -1]  # [T, 12]
    
    event_times, event_types, event_peak_magnitude = detect_event_times(event_data_for_detection)
    event_times = np.array(event_times, dtype=np.int32)
    # event_types 应该和 actual_gmv 等长度一致 (T)
    if len(event_types) != len(actual_gmv):
        # 重新创建正确长度的 event_types
        full_event_types = np.zeros(len(actual_gmv), dtype=np.int32)
        for et in event_times:
            if 0 <= et - min_t < len(full_event_types):
                full_event_types[et - min_t] = 1
        event_types = full_event_types
    event_peak_magnitude = np.array(event_peak_magnitude, dtype=np.float32)
    
    # 计算元数据
    max_prediction_error = float(prediction_error.max())
    avg_gmv_volatility = float(actual_gmv.std() / (actual_gmv.mean() + 1e-6))
    
    # 场景类型判断
    if has_marketing_event and avg_gmv_volatility > 0.5:
        scenario_type = 'event_driven'
    elif max_prediction_error > 2000:  # 假设大误差阈值
        scenario_type = 'failure'
    else:
        scenario_type = 'normal'
    
    # OOD 相关（简化实现：基于预测误差）
    # 找误差最大的连续区间作为 OOD 区域
    error_threshold = np.percentile(prediction_error, 90)
    ood_mask = prediction_error > error_threshold
    
    ood_start_time = None
    ood_end_time = None
    ood_scores = prediction_error / (prediction_error.max() + 1e-6) * 3  # 归一化到 0-3
    
    # 找最长的连续高误差区间
    in_ood = False
    max_ood_start = None
    max_ood_end = None
    max_ood_length = 0
    
    for i, is_ood in enumerate(ood_mask):
        if is_ood and not in_ood:
            in_ood = True
            current_start = i
        elif not is_ood and in_ood:
            in_ood = False
            current_length = i - current_start
            if current_length > max_ood_length:
                max_ood_length = current_length
                max_ood_start = current_start
                max_ood_end = i
    
    if max_ood_start is not None:
        ood_start_time = int(max_ood_start)
        ood_end_time = int(max_ood_end)
    
    # 特征重要性（从邻接矩阵推断）
    # 简化：用邻接矩阵对角线元素表示各节点自重要性
    feature_names = np.array(['user', 'product', 'livestream', 'event', 'spoken'])
    
    # 产品特征重要性：对应 product 节点（索引 1）的邻接矩阵行
    feature_importance_product = adjacency_matrix[:, 1, :].mean(axis=1)  # [T]
    
    # 所有特征的历史重要性 [T, 5]
    feature_importance_history = np.zeros((len(pred_t1), len(feature_names)), dtype=np.float32)
    for i in range(len(feature_names)):
        feature_importance_history[:, i] = adjacency_matrix[:, i, :].mean(axis=1)
    
    # 保存所有数据
    output_file = os.path.join(output_dir, f'session_data_{session_id}.npz')
    
    np.savez(
        output_file,
        # 基础字段
        timestamps=timestamps[min_t:],
        actual_gmv=actual_gmv,
        pred_t1=pred_t1,
        pred_t10=pred_t10,
        session_id=session_id,
        
        # 事件字段
        event_times=event_times,
        event_types=event_types,
        attenuation_gate=attenuation_gate,
        importance_gate=importance_gate,
        event_peak_magnitude=event_peak_magnitude,
        
        # 邻接矩阵和特征
        adjacency_matrix=adjacency_matrix,
        feature_names=feature_names,
        
        # OOD 和误差
        ood_start_time=ood_start_time if ood_start_time is not None else -1,
        ood_end_time=ood_end_time if ood_end_time is not None else -1,
        ood_scores=ood_scores,
        feature_importance_product=feature_importance_product,
        feature_importance_history=feature_importance_history,
        prediction_error=prediction_error,
        
        # 元数据
        scenario_type=scenario_type,
        has_marketing_event=has_marketing_event,
        session_duration=session_duration,
        product_category=product_category,
        max_prediction_error=max_prediction_error,
        avg_gmv_volatility=avg_gmv_volatility,
    )
    
    print(f"\n{'='*60}")
    print(f"Export completed!")
    print(f"Output file: {output_file}")
    print(f"\nSummary:")
    print(f"  Session ID: {session_id}")
    print(f"  Duration: {session_duration} minutes")
    print(f"  Scenario type: {scenario_type}")
    print(f"  Has marketing event: {has_marketing_event}")
    print(f"  Product category: {product_category}")
    print(f"  Max prediction error: {max_prediction_error:.2f}")
    print(f"  Avg GMV volatility: {avg_gmv_volatility:.4f}")
    print(f"  Number of events detected: {len(event_times)}")
    print(f"\nFields saved:")
    print(f"  - timestamps: {timestamps[min_t:].shape}")
    print(f"  - actual_gmv: {actual_gmv.shape}")
    print(f"  - pred_t1: {pred_t1.shape}")
    print(f"  - pred_t10: {pred_t10.shape}")
    print(f"  - adjacency_matrix: {adjacency_matrix.shape}")
    print(f"  - attenuation_gate: {attenuation_gate.shape}")
    print(f"  - importance_gate: {importance_gate.shape}")
    print(f"  - event_times: {event_times.shape}")
    print(f"  - event_types: {event_types.shape}")
    print(f"  - prediction_error: {prediction_error.shape}")
    print(f"  - feature_importance_history: {feature_importance_history.shape}")
    print(f"{'='*60}")
    
    return output_file


def classify_scenario(
    event_count: int,
    max_error: float,
    has_marketing_event: bool = False,
    ood_score: float = 0.0,
    is_novel_category: bool = False,
    volatility: float = 0.0,
):
    """简化的三分法分类"""
    if max_error > 100000:
        return 'failure'
    elif volatility < 0.6 and max_error < 15000:
        return 'normal'
    else:
        return 'event_driven'  


def count_events_from_luckybag(luckybag_df: pd.DataFrame, session_duration: int = 0) -> int:
    """
    直接从福袋数据计算事件数量
    每个福袋活动计为一个独立事件（上限5个）
    """
    if luckybag_df is None or len(luckybag_df) == 0:
        return 0
    
    # 限制最多5个事件，避免过度计数
    return min(len(luckybag_df), 5)


def quick_classify_session(
    session_dir: str,
    model,
    model_config,
    preprocessor,
    anchors_df,
    device: torch.device,
    data_path: str,
    min_t: int = 5,
) -> dict:
    """
    快速评估一个场次，返回完整分类指标，不保存文件
    
    Returns:
        dict with keys: event_count, max_error, has_marketing_event, 
                        ood_score, is_novel_category, volatility
    """
    try:
        # 加载会话数据
        core_df, product_df, luckybag_df, text_df = load_session_data(session_dir)
        max_t = len(core_df)
        
        # 加载处理后数据中的统计信息
        with open(data_path, 'rb') as f:
            raw = pickle.load(f)
        all_samples = raw.get('samples', raw) if isinstance(raw, dict) else raw
        
        session_dir_key = os.path.realpath(os.path.normpath(session_dir))
        session_samples = []
        for sample in all_samples:
            sd = os.path.realpath(os.path.normpath(sample.get('session_dir', '')))
            if sd == session_dir_key:
                session_samples.append(sample)
        
        # 检查是否有营销事件
        has_marketing_event = luckybag_df is not None and len(luckybag_df) > 0
        
        # 直接从福袋数据计算事件数量（显示真实数量，不设置上限）
        event_count = len(luckybag_df) if luckybag_df is not None else 0
        
        # 检查是否新产品类别（简化：基于产品类别字段判断）
        is_novel_category = False
        if 'product_category' in core_df.columns:
            # 如果类别是"新"或特定标记，认为是新产品
            category = str(core_df['product_category'].iloc[0])
            is_novel_category = '新' in category or 'novel' in category.lower()
        
        # 快速采样多个时间点进行预测，估算指标
        FIXED_SEQ_LEN = 16
        actual_gmv_sample = []
        pred_t1_sample = []
        prediction_errors = []
        
        # 采样更多时间点以获得更准确的误差估计
        num_samples = min(30, max(20, (max_t - min_t) // 10))
        sample_ts = list(range(min_t, max_t, (max_t - min_t) // num_samples))[:num_samples]
        sample_ts = [t for t in sample_ts if t < max_t]
        sample_ts = sorted(list(set(sample_ts)))  # 去重并排序
        
        for t in sample_ts:
            features = extract_features_for_t(
                preprocessor, core_df, product_df, luckybag_df, text_df,
                anchors_df, session_dir, t
            )
            
            # 填充序列
            for key in ['user_profile', 'product_selection', 'livestream_data', 'event_data', 'spoken_text']:
                feat = features[key]
                if feat.shape[-1] < FIXED_SEQ_LEN:
                    pad_len = FIXED_SEQ_LEN - feat.shape[-1]
                    feat = np.pad(feat, ((0, 0), (pad_len, 0)), mode='constant')
                elif feat.shape[-1] > FIXED_SEQ_LEN:
                    feat = feat[:, -FIXED_SEQ_LEN:]
                features[key] = feat
            
            # 预测
            tensors = {k: torch.FloatTensor(features[k]).unsqueeze(0).to(device) 
                      for k in ['user_profile', 'product_selection', 'livestream_data', 
                               'event_data', 'spoken_text', 'product_features', 'global_features']}
            
            # 获取统计量
            target_mean_log, target_std_log = 0.0, 1.0
            for sample in session_samples:
                if sample.get('t', -1) == t:
                    target_mean_log = sample.get('target_multi_mean_log', 
                                                   sample.get('target_mean_log', 0.0))
                    target_std_log = sample.get('target_multi_std_log',
                                                sample.get('target_std_log', 1.0))
                    break
            
            with torch.no_grad():
                y_pred = model(**tensors)
                if y_pred.dim() == 2:
                    y_pred_t1_norm = y_pred[0, 0].item()
                else:
                    y_pred_t1_norm = y_pred.item()
            
            y_pred_t1_log = y_pred_t1_norm * target_std_log + target_mean_log
            y_pred_t1_val = np.expm1(y_pred_t1_log)
            pred_t1_sample.append(y_pred_t1_val)
            
            # 获取真实值
            if t + 1 < len(core_df) and 'gmv' in core_df.columns:
                gmv_values = core_df['gmv'].fillna(0).values
                if t < len(gmv_values) - 1:
                    target_delta = gmv_values[t + 1] - gmv_values[t]
                else:
                    target_delta = 0.0
            else:
                target_delta = 0.0
            actual_gmv_sample.append(float(target_delta))
            
            # 计算该点的预测误差
            error = abs(target_delta - y_pred_t1_val)
            prediction_errors.append(error)
        
        # 估算指标
        actual_gmv_sample = np.array(actual_gmv_sample)
        pred_t1_sample = np.array(pred_t1_sample)
        prediction_errors = np.array(prediction_errors)
        
        # event_count 已直接从福袋数据计算（见上方）
        
        # 波动率估算
        volatility = float(actual_gmv_sample.std() / (actual_gmv_sample.mean() + 1e-6))
        
        # 最大误差
        max_error = float(prediction_errors.max())
        
        # OOD score 估算：基于预测误差的异常程度（归一化到 0-3 范围）
        if len(prediction_errors) > 0:
            # 使用误差的标准差和最大值来计算 ood_score
            error_mean = prediction_errors.mean()
            error_std = prediction_errors.std()
            # 如果误差分布很分散或有异常大值，ood_score 会升高
            ood_score = min(3.0, (max_error - error_mean) / (error_std + 1e-6))
        else:
            ood_score = 0.0
        
        return {
            'event_count': event_count,
            'max_error': max_error,
            'has_marketing_event': has_marketing_event,
            'ood_score': ood_score,
            'is_novel_category': is_novel_category,
            'volatility': volatility,
        }
        
    except Exception as e:
        print(f"  Quick classify error: {e}")
        return {
            'event_count': 0,
            'max_error': 0.0,
            'has_marketing_event': False,
            'ood_score': 0.0,
            'is_novel_category': False,
            'volatility': 0.0,
        }


def find_and_export_all_scenarios(
    data_path: str,
    output_dir: str,
    model_path: str = None,
    anchors_path: str = None,
    device: torch.device = None,
    min_t: int = 5,
):
    """
    遍历所有场次，自动分类，为每类导出一个代表性场次
    只保存三个最终选定的场次，其他场次不保存
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    print("Loading model...")
    model, model_config = load_model(device, model_path)
    
    # 加载预处理器和锚点
    preprocessor = NewDataPreprocessor()
    anchors_df = pd.DataFrame()
    if anchors_path and os.path.exists(anchors_path):
        anchors_df = pd.read_csv(anchors_path, encoding='utf-8-sig')
    
    # 加载数据获取所有 session_dir
    print("\nLoading processed data to get all sessions...")
    with open(data_path, 'rb') as f:
        raw = pickle.load(f)
    
    all_samples = raw.get('samples', raw) if isinstance(raw, dict) else raw
    
    # 收集所有唯一的 session_dir
    session_dirs = set()
    for sample in all_samples:
        sd = sample.get('session_dir', '')
        if sd and os.path.exists(sd):
            session_dirs.add(sd)
    
    session_dirs = sorted(list(session_dirs))
    print(f"Found {len(session_dirs)} existing sessions")
    print(f"Target: collect 1 sample for each of 3 scenarios (event_driven, normal, failure)")
    
    # 用于标记每类是否已找到候选
    found_scenarios = {
        'event_driven': False,
        'normal': False,
        'failure': False,
    }
    
    # 先快速扫描，找到满足条件的场次
    print(f"\n{'='*70}")
    print("PHASE 1: Quick scan to find candidates...")
    print(f"{'='*70}")
    
    candidates = []  # [(session_dir, scenario, metrics)]
    
    for idx, session_dir in enumerate(session_dirs):
        # 检查是否还需要继续扫描
        remaining = [k for k, v in found_scenarios.items() if not v]
        if not remaining:
            print(f"\nAll scenario types found! Stopping scan at session {idx+1}/{len(session_dirs)}")
            break
        
        print(f"\n[{idx+1}/{len(session_dirs)}] Quick scan: {session_dir}")
        print(f"    Still need: {remaining}")
        
        try:
            # 快速分类（不保存文件）
            metrics = quick_classify_session(
                session_dir, model, model_config, preprocessor, anchors_df,
                device, data_path, min_t
            )
            
            # 分类场景（平衡三类）
            me = metrics['max_error']
            ec = metrics['event_count']
            
            # 分类标准：
            # - Failure: 高误差 (>80000)
            # - Normal: 低误差 (<10000) 且少事件 (<=5)
            # - Event-Driven: 其他场次
            if me > 80000:
                scenario = 'failure'
            elif me < 10000 and ec <= 5:
                scenario = 'normal'
            else:
                scenario = 'event_driven'
            print(f"    -> Event count: {metrics['event_count']}, "
                  f"Max error: {metrics['max_error']:.2f}, "
                  f"Volatility: {metrics['volatility']:.2f}, "
                  f"OOD score: {metrics['ood_score']:.2f}")
            print(f"    -> Classified as: {scenario}")
            
            # 如果是我们需要的类别，加入候选列表并标记为已找到
            if scenario in remaining:
                candidates.append({
                    'session_dir': session_dir,
                    'scenario': scenario,
                    **metrics,
                })
                found_scenarios[scenario] = True
                print(f"    *** Found candidate for {scenario} ***")
                
        except Exception as e:
            print(f"    ERROR: {e}")
            continue
    
    # 第二阶段：导出选定的场次
    print(f"\n{'='*70}")
    print("PHASE 2: Export selected sessions...")
    print(f"{'='*70}")
    
    # 从候选中选择最好的一个导出
    for scenario in ['event_driven', 'normal', 'failure']:
        scenario_candidates = [c for c in candidates if c['scenario'] == scenario]
        
        if not scenario_candidates:
            print(f"\n{scenario.upper()}: No candidate found!")
            continue
        
        # 选择标准：选择指标最符合理想情况的
        if scenario == 'event_driven':
            # Event-Driven: 事件多，但误差可控（在阈值内且越小越好）
            # 优先选择 event_count >= 2 且 max_error 最接近但小于 8000 的
            best = max(scenario_candidates, 
                      key=lambda x: x['event_count'] * 100 - abs(x['max_error'] - 4000)/100)
        elif scenario == 'normal':
            # Normal: 选择误差最小、无营销事件的
            best = min(scenario_candidates, 
                      key=lambda x: x['max_error'] + (10000 if x['has_marketing_event'] else 0))
        else:  # failure
            # Failure: 选择误差最大或 OOD score 最高的
            best = max(scenario_candidates, 
                      key=lambda x: x['max_error'] + x['ood_score'] * 1000)
        
        print(f"\n{scenario.upper()} - Selected:")
        print(f"  Session: {best['session_dir']}")
        print(f"  Event count: {best['event_count']}")
        print(f"  Max error: {best['max_error']:.2f}")
        print(f"  OOD score: {best['ood_score']:.2f}")
        print(f"  Has marketing event: {best['has_marketing_event']}")
        print(f"  Is novel category: {best['is_novel_category']}")
        
        # 导出这个选定的场次
        try:
            output_file = export_session_data(
                session_dir=best['session_dir'],
                output_dir=output_dir,
                model_path=model_path,
                data_path=data_path,
                anchors_path=anchors_path,
                device=device,
                min_t=min_t,
            )
            
            collected[scenario] = {
                'session_dir': best['session_dir'],
                'output_file': output_file,
                **{k: v for k, v in best.items() if k not in ['session_dir', 'scenario']}
            }
            print(f"  *** Exported to: {output_file} ***")
            
        except Exception as e:
            print(f"  ERROR exporting: {e}")
    
    # 最终报告
    print(f"\n{'='*70}")
    print("COLLECTION COMPLETE - Only 3 files saved")
    print(f"{'='*70}")
    
    for scenario, info in collected.items():
        if info:
            print(f"\n{scenario.upper()}:")
            print(f"  Session: {info['session_dir']}")
            print(f"  File: {info['output_file']}")
            print(f"  Event count: {info['event_count']}")
            print(f"  Max error: {info['max_error']:.2f}")
            print(f"  OOD score: {info['ood_score']:.2f}")
            print(f"  Has marketing event: {info['has_marketing_event']}")
            print(f"  Is novel category: {info['is_novel_category']}")
        else:
            print(f"\n{scenario.upper()}: NOT FOUND")
    
    return collected


def main():
    parser = argparse.ArgumentParser(description='Export session data for visualization')
    parser.add_argument('--session_dir', type=str, default=None,
                       help='Path to specific session directory (optional, if not set will scan all)')
    parser.add_argument('--output_dir', type=str, default='./session_data/',
                       help='Output directory for npz files (default: ./session_data/)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to model checkpoint (default: best_model_graph_v2.pth)')
    parser.add_argument('--data_path', type=str, default=DEFAULT_PROCESSED_PKL,
                       help='Path to processed data pickle file')
    parser.add_argument('--anchors_path', type=str, default=DEFAULT_ANCHORS_CSV,
                       help='Path to anchors CSV file')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU device ID (default: 0)')
    parser.add_argument('--min_t', type=int, default=5,
                       help='Minimum time step to start prediction (default: 5)')
    parser.add_argument('--auto_scan', action='store_true',
                       help='Auto scan all sessions and collect one for each scenario type')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if args.auto_scan or args.session_dir is None:
        # 自动扫描模式：遍历所有场次，收集三类代表性场次
        print("\n" + "="*70)
        print("AUTO SCAN MODE: Finding representative sessions for all 3 scenarios")
        print("="*70)
        collected = find_and_export_all_scenarios(
            data_path=args.data_path,
            output_dir=args.output_dir,
            model_path=args.model_path,
            anchors_path=args.anchors_path,
            device=device,
            min_t=args.min_t,
        )
        
        # 显示如何加载这些文件
        print(f"\n{'='*70}")
        print("To load these data in Python:")
        for scenario, info in collected.items():
            if info:
                print(f"\n{scenario}:")
                print(f"  data = np.load('{info['output_file']}')")
    else:
        # 单场次模式
        if not os.path.exists(args.session_dir):
            raise FileNotFoundError(f"Session directory not found: {args.session_dir}")
        
        output_file = export_session_data(
            session_dir=args.session_dir,
            output_dir=args.output_dir,
            model_path=args.model_path,
            data_path=args.data_path,
            anchors_path=args.anchors_path,
            device=device,
            min_t=args.min_t,
        )
        
        print(f"\nTo load this data in Python:")
        print(f"  data = np.load('{output_file}')")
        print(f"  print(data.files)")
        print(f"  timestamps = data['timestamps']")
        print(f"  actual_gmv = data['actual_gmv']")
        print(f"  pred_t1 = data['pred_t1']")


if __name__ == '__main__':
    main()
