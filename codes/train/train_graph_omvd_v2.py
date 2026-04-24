"""
训练脚本（动态图注意力模型 + OMVD事件处理）V2
使用动态图注意力 + OMVD 架构，邻接矩阵 A 由 global_features 与 product_features 共同决定。

与 LSTM-GRU 基线对齐（缩小 1～2 点差距）：默认 lr/weight_decay/early_stop 偏保守，
可传参对齐后再比，例如：
  python train/train_graph_omvd_v2.py --lr 1e-4 --weight_decay 1e-4 --early_stop_patience 30 --warmup_steps 200
"""
import os
import sys

# 添加 codes/ 到路径，以便导入 config、models、utils 等（仓库根见 config.PROJECT_ROOT）
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)

# 禁用tqdm进度条，防止日志文件过大
os.environ['TQDM_DISABLE'] = '1'
os.environ['TQDM_MININTERVAL'] = '999999'  # 设置最小更新间隔为极大值

import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import argparse
from datetime import datetime
from collections import defaultdict
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import glob

from config import (
    ModelConfig,
    TrainConfig,
    DataConfig,
    MODEL_SAVE_PATH,
    RESULTS_PATH,
    PROJECT_ROOT,
    TEXT_FEATURES_CSV,
    DEFAULT_PROCESSED_PKL,
)
import shutil

# 在全局获取ModelConfig实例，确保维度一致
_model_config = ModelConfig()
from models import LiveStreamGMVModelGraphOMVDV2  # 图注意力 + OMVD，邻接矩阵 global+product
from models.livestream_model_graph_omvd_v2 import CombinedNormalizedOriginalLoss
from utils import set_seed, calculate_metrics
from preprocessing.data_preprocess import NewDataPreprocessor, rolling_mean

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 黑名单文件路径（使用项目根目录的相对路径）
BLACKLIST_FILE = os.path.join(PROJECT_ROOT, 'log', 'anomalous_sessions.txt')

def _log_disk_usage_for_path(path: str, log_print=print):
    """打印某个路径所在分区的磁盘空间，辅助定位 torch.save 写盘失败问题。"""
    try:
        usage = shutil.disk_usage(os.path.dirname(path) if os.path.dirname(path) else path)
        total_gb = usage.total / (1024 ** 3)
        used_gb = usage.used / (1024 ** 3)
        free_gb = usage.free / (1024 ** 3)
        log_print(f"📦 磁盘空间: path={path}, total={total_gb:.2f}GB, used={used_gb:.2f}GB, free={free_gb:.2f}GB")
    except Exception as e:
        log_print(f"⚠️  无法获取磁盘空间信息: path={path}, err={e}")

def _safe_torch_save(obj: dict, save_path: str, log_print=print) -> bool:
    """安全保存：写盘失败时不让训练进程直接崩溃，并输出原因提示。"""
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(obj, save_path)
        return True
    except Exception as e:
        log_print(f"❌ torch.save 失败: {save_path}")
        log_print(f"   错误: {e}")
        _log_disk_usage_for_path(save_path, log_print=log_print)
        log_print("💡 常见原因：磁盘已满 / 配额限制 / 权限问题 / 网络盘短暂IO失败。")
        log_print("💡 建议：清理旧checkpoint或把 MODEL_SAVE_PATH 改到空间充足的盘。")
        return False


# ============================================================================
# 场次预测相关函数（复用validate_session.py的逻辑）
# ============================================================================

def normalize_target_single(target_delta: float, target_mean_log: float, target_std_log: float) -> float:
    """归一化单步预测目标（复用训练脚本的逻辑）"""
    eps_small = 1e-6
    target_clipped = np.clip(target_delta, -1 + eps_small, None)
    target_log = np.log1p(target_clipped)
    
    if not np.isfinite(target_log):
        target_log = 0.0
    
    if target_std_log < 1e-6:
        target_std_log = 1.0
    
    target_normalized = (target_log - target_mean_log) / target_std_log
    
    if not np.isfinite(target_normalized):
        target_normalized = 0.0
    
    return float(target_normalized)


def denormalize_prediction(y_pred_normalized: torch.Tensor, target_mean_log: torch.Tensor, 
                          target_std_log: torch.Tensor) -> torch.Tensor:
    """反归一化预测值（复用训练脚本validate函数的逻辑）"""
    if y_pred_normalized.dim() == 1:
        y_pred_normalized_log = y_pred_normalized * target_std_log + target_mean_log
    else:
        target_mean_expanded = target_mean_log.unsqueeze(1).expand_as(y_pred_normalized)
        target_std_expanded = target_std_log.unsqueeze(1).expand_as(y_pred_normalized)
        y_pred_normalized_log = y_pred_normalized * target_std_expanded + target_mean_expanded
    
    y_pred_original = torch.expm1(y_pred_normalized_log)
    return y_pred_original


def load_session_data(session_dir: str):
    """加载场次原始数据"""
    if not os.path.exists(session_dir):
        raise FileNotFoundError(f"场次目录不存在: {session_dir}")
    
    # 查找核心数据文件
    core_file = os.path.join(session_dir, '场次核心数据.csv')
    if not os.path.exists(core_file):
        core_files = glob.glob(os.path.join(session_dir, '*core*.csv'))
        if len(core_files) == 0:
            all_files = os.listdir(session_dir)
            csv_files = [f for f in all_files if f.endswith('.csv')]
            raise FileNotFoundError(
                f"未找到核心数据文件: {session_dir}\n目录中的CSV文件: {csv_files}"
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
        product_files = glob.glob(os.path.join(session_dir, '*product*.csv'))
        if len(product_files) > 0:
            try:
                product_df = pd.read_csv(product_files[0], encoding='utf-8-sig')
                if 'timeline' in product_df.columns:
                    product_df['timeline'] = pd.to_datetime(product_df['timeline'])
            except Exception as e:
                print(f"警告: 读取商品数据文件失败: {e}")
    
    # 查找福袋数据文件（与预处理脚本对齐：优先 '福袋.csv'，兼容旧命名 '福袋数据.csv'）
    luckybag_file = os.path.join(session_dir, '福袋.csv')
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
        # 兼容：旧命名
        luckybag_file_legacy = os.path.join(session_dir, '福袋数据.csv')
        if os.path.exists(luckybag_file_legacy):
            try:
                luckybag_df = pd.read_csv(luckybag_file_legacy, encoding='utf-8-sig')
                if 'start_time' in luckybag_df.columns:
                    luckybag_df['start_time'] = pd.to_datetime(luckybag_df['start_time'])
                if 'end_time' in luckybag_df.columns:
                    luckybag_df['end_time'] = pd.to_datetime(luckybag_df['end_time'])
            except Exception as e:
                print(f"警告: 读取福袋数据文件失败: {e}")
        else:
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
    
    return core_df, product_df, luckybag_df, text_df


def extract_features_for_t(preprocessor: NewDataPreprocessor, core_df: pd.DataFrame,
                          product_df: pd.DataFrame, luckybag_df: pd.DataFrame,
                          text_df, anchors_df: pd.DataFrame, session_dir: str, t: int):
    """为时刻t提取特征"""
    temporal_features = preprocessor.extract_temporal_features_separate(
        core_df, product_df, luckybag_df, text_df, t
    )
    
    product_features = preprocessor.extract_product_features_at_t(core_df, product_df, t)
    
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


# 复用所有损失函数和数据集类（从train.py复制）
class WeightedSmoothL1Loss(nn.Module):
    """加权SmoothL1损失函数，用于多步预测任务"""
    def __init__(self, weights, reduction='mean'):
        super(WeightedSmoothL1Loss, self).__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.reduction = reduction
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')
    
    def forward(self, pred, target):
        if pred.dim() == 1:
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)
        
        if pred.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"预测维度 {pred.shape[1]} 与权重数量 {self.weights.shape[0]} 不匹配。"
            )
        
        losses = self.smooth_l1(pred, target)
        weights = self.weights.to(pred.device).view(1, -1).expand_as(losses)
        weighted_losses = losses * weights
        
        if self.reduction == 'mean':
            return weighted_losses.mean()
        elif self.reduction == 'sum':
            return weighted_losses.sum()
        else:
            return weighted_losses


class WeightedMSELoss(nn.Module):
    """加权MSE损失函数，用于多步预测任务"""
    def __init__(self, weights, reduction='mean'):
        super(WeightedMSELoss, self).__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.reduction = reduction
        self.mse = nn.MSELoss(reduction='none')
    
    def forward(self, pred, target):
        if pred.dim() == 1:
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)
        
        if pred.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"预测维度 {pred.shape[1]} 与权重数量 {self.weights.shape[0]} 不匹配。"
            )
        
        losses = self.mse(pred, target)
        weights = self.weights.to(pred.device).view(1, -1).expand_as(losses)
        weighted_losses = losses * weights
        
        if self.reduction == 'mean':
            return weighted_losses.mean()
        elif self.reduction == 'sum':
            return weighted_losses.sum()
        else:
            return weighted_losses


class MAELoss(nn.Module):
    """MAE损失函数，用于单步预测任务"""
    def __init__(self, reduction='mean'):
        super(MAELoss, self).__init__()
        self.reduction = reduction
        self.mae = nn.L1Loss(reduction=reduction)
    
    def forward(self, pred, target):
        if pred.dim() > 1:
            pred = pred.squeeze()
        if target.dim() > 1:
            target = target.squeeze()
        
        return self.mae(pred, target)


class WeightedMAELoss(nn.Module):
    """加权MAE损失函数，用于多步预测任务"""
    def __init__(self, weights, reduction='mean'):
        super(WeightedMAELoss, self).__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.reduction = reduction
    
    def forward(self, pred, target):
        if pred.dim() == 1:
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)
        
        if pred.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"预测维度 {pred.shape[1]} 与权重数量 {self.weights.shape[0]} 不匹配。"
            )
        
        losses = torch.abs(pred - target)
        weights = self.weights.to(pred.device).view(1, -1).expand_as(losses)
        weighted_losses = losses * weights
        
        if self.reduction == 'mean':
            return weighted_losses.mean()
        elif self.reduction == 'sum':
            return weighted_losses.sum()
        else:
            return weighted_losses


class MAPELoss(nn.Module):
    """MAPE损失函数，用于单步预测任务"""
    def __init__(self, eps=1e-2, reduction='mean'):
        super(MAPELoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
    
    def forward(self, pred, target):
        if pred.dim() > 1:
            pred = pred.squeeze()
        if target.dim() > 1:
            target = target.squeeze()
        
        valid_mask = torch.isfinite(target) & torch.isfinite(pred) & (torch.abs(target) > self.eps)
        
        if valid_mask.sum() == 0:
            return torch.tensor(1e6, device=pred.device, requires_grad=True)
        
        pred_valid = pred[valid_mask]
        target_valid = target[valid_mask]
        
        abs_error = torch.abs(pred_valid - target_valid)
        abs_target = torch.abs(target_valid) + self.eps
        percentage_error = abs_error / abs_target
        
        if self.reduction == 'mean':
            return percentage_error.mean()
        elif self.reduction == 'sum':
            return percentage_error.sum()
        else:
            return percentage_error


class WeightedMAPELoss(nn.Module):
    """加权MAPE损失函数，用于多步预测任务"""
    def __init__(self, weights, eps=1e-2, reduction='mean'):
        super(WeightedMAPELoss, self).__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.eps = eps
        self.reduction = reduction
    
    def forward(self, pred, target):
        if pred.dim() == 1:
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)
        
        if pred.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"预测维度 {pred.shape[1]} 与权重数量 {self.weights.shape[0]} 不匹配。"
            )
        
        abs_target = torch.abs(target) + self.eps
        valid_mask = torch.isfinite(target) & torch.isfinite(pred) & (torch.abs(target) > self.eps)
        
        if valid_mask.sum() == 0:
            return torch.tensor(1e6, device=pred.device, requires_grad=True)
        
        abs_error = torch.abs(pred - target)
        losses = abs_error / abs_target
        
        losses = torch.where(valid_mask, losses, torch.zeros_like(losses))
        
        weights = self.weights.to(pred.device).view(1, -1).expand_as(losses)
        weighted_losses = losses * weights
        
        if self.reduction == 'mean':
            return weighted_losses[valid_mask].mean() if valid_mask.sum() > 0 else torch.tensor(1e6, device=pred.device, requires_grad=True)
        elif self.reduction == 'sum':
            return weighted_losses[valid_mask].sum() if valid_mask.sum() > 0 else torch.tensor(1e6, device=pred.device, requires_grad=True)
        else:
            return weighted_losses


class SMAPELoss(nn.Module):
    """SMAPE损失函数，用于单步预测任务"""
    def __init__(self, eps=1e-8, reduction='mean'):
        super(SMAPELoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
    
    def forward(self, pred, target):
        if pred.dim() > 1:
            pred = pred.squeeze()
        if target.dim() > 1:
            target = target.squeeze()
        
        abs_error = torch.abs(pred - target)
        abs_sum = torch.abs(pred) + torch.abs(target) + self.eps
        percentage_error = 2.0 * abs_error / abs_sum
        
        if self.reduction == 'mean':
            return percentage_error.mean()
        elif self.reduction == 'sum':
            return percentage_error.sum()
        else:
            return percentage_error


class WeightedSMAPELoss(nn.Module):
    """加权SMAPE损失函数，用于多步预测任务"""
    def __init__(self, weights, eps=1e-8, reduction='mean'):
        super(WeightedSMAPELoss, self).__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.eps = eps
        self.reduction = reduction
    
    def forward(self, pred, target):
        if pred.dim() == 1:
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)
        
        if pred.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"预测维度 {pred.shape[1]} 与权重数量 {self.weights.shape[0]} 不匹配。"
            )
        
        abs_error = torch.abs(pred - target)
        abs_sum = torch.abs(pred) + torch.abs(target) + self.eps
        losses = 2.0 * abs_error / abs_sum
        
        weights = self.weights.to(pred.device).view(1, -1).expand_as(losses)
        weighted_losses = losses * weights
        
        if self.reduction == 'mean':
            return weighted_losses.mean()
        elif self.reduction == 'sum':
            return weighted_losses.sum()
        else:
            return weighted_losses


class LiveStreamDataset(Dataset):
    """直播间数据集（复用train.py的实现）"""
    
    def __init__(self, samples: list, stats: dict, loss_type: str = 'smooth_l1', use_log_target: bool = False):
        self.samples = samples
        self.stats = stats
        self.loss_type = loss_type
        self.use_log_target = use_log_target
        self.use_multi_step = loss_type in ['weighted_smooth_l1', 'weighted_mse', 'weighted_mae', 'weighted_mape', 'weighted_smape', 'combined_normalized_original']
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        user_profile = torch.FloatTensor(sample['user_profile'])
        product_selection = torch.FloatTensor(sample['product_selection'])
        livestream_data = torch.FloatTensor(sample['livestream_data'])
        event_data = torch.FloatTensor(sample['event_data'])
        spoken_text = torch.FloatTensor(sample['spoken_text'])
        product_features = torch.FloatTensor(sample['product_features'])
        global_features = torch.FloatTensor(sample['global_features'])
        
        if self.use_multi_step:
            if 'target_multi' in sample and sample['target_multi'] is not None:
                target = np.array(sample['target_multi'], dtype=np.float32)
                eps_small = 1e-6
                target = np.clip(target, -1 + eps_small, None)
                target = np.log1p(target)
                target = np.where(np.isfinite(target), target, 0.0)
                
                target_multi_mean = sample.get('target_multi_mean_log', 0.0)
                target_multi_std = sample.get('target_multi_std_log', 1.0)
                
                if target_multi_std < 1e-6:
                    target_multi_std = 1.0
                
                target = (target - target_multi_mean) / target_multi_std
                target = np.where(np.isfinite(target), target, 0.0)
                
                target = torch.FloatTensor(target)
                target_mean = target_multi_mean
                target_std = target_multi_std
            else:
                target_single = sample['target']
                eps_small = 1e-6
                target_single = np.clip(target_single, -1 + eps_small, None)
                target_single = np.log1p(target_single)
                
                if not np.isfinite(target_single):
                    target_single = 0.0
                
                target_mean = sample.get('target_mean_log', 0.0)
                target_std = sample.get('target_std_log', 1.0)
                
                if target_std < 1e-6:
                    target_std = 1.0
                
                target_normalized = (target_single - target_mean) / target_std
                
                if not np.isfinite(target_normalized):
                    target_normalized = 0.0
                
                target = torch.FloatTensor([target_normalized] * 4)
        else:
            target_single = sample['target']
            eps_small = 1e-6
            target_single = np.clip(target_single, -1 + eps_small, None)
            target_single = np.log1p(target_single)
            
            if not np.isfinite(target_single):
                target_single = 0.0
            
            target_mean = sample.get('target_mean_log', 0.0)
            target_std = sample.get('target_std_log', 1.0)
            
            if target_std < 1e-6:
                target_std = 1.0
            
            target_normalized = (target_single - target_mean) / target_std
            
            if not np.isfinite(target_normalized):
                target_normalized = 0.0
            
            target = torch.FloatTensor([target_normalized])[0]
        
        return {
            'user_profile': user_profile,
            'product_selection': product_selection,
            'livestream_data': livestream_data,
            'event_data': event_data,
            'spoken_text': spoken_text,
            'product_features': product_features,
            'global_features': global_features,
            'target': target,
            'target_mean': target_mean,
            'target_std': target_std,
            'use_log_target': True
        }


def collate_fn(batch):
    """自定义collate函数处理变长序列（复用train.py的实现）"""
    max_seq_len = max([item['user_profile'].shape[-1] for item in batch])
    
    def pad_feature(feature_list, feat_dim):
        padded_list = []
        seq_lengths = []
        for feat in feature_list:
            seq_len = feat.shape[-1]
            seq_lengths.append(seq_len)
            if seq_len < max_seq_len:
                padding = torch.zeros(feat_dim, max_seq_len - seq_len)
                feat_padded = torch.cat([feat, padding], dim=-1)
            else:
                feat_padded = feat
            padded_list.append(feat_padded)
        return torch.stack(padded_list, dim=0), torch.tensor(seq_lengths, dtype=torch.long)
    
    user_profile, seq_lengths = pad_feature([item['user_profile'] for item in batch], 21)
    # 选品时序：新数据 [25,T]，旧数据 [20,T] 需先补到 25 维再做序列 pad
    ps_list = []
    for item in batch:
        ps = item['product_selection']
        if not isinstance(ps, torch.Tensor):
            ps = torch.FloatTensor(ps)
        if ps.dim() == 2 and ps.shape[0] == 20:
            ps = torch.cat([ps, torch.zeros(5, ps.shape[1])], dim=0)
        ps_list.append(ps)
    product_selection, _ = pad_feature(ps_list, 25)
    livestream_data, _ = pad_feature([item['livestream_data'] for item in batch], 25)
    event_data, _ = pad_feature([item['event_data'] for item in batch], 12)
    spoken_text, _ = pad_feature([item['spoken_text'] for item in batch], 5)
    
    product_features = torch.stack([item['product_features'] for item in batch], dim=0)
    if product_features.shape[1] == 20:
        product_features = torch.nn.functional.pad(product_features, (0, 1), value=0.0)  # [B, 21]
    global_features = torch.stack([item['global_features'] for item in batch], dim=0)
    
    target_list = [item['target'] for item in batch]
    if target_list[0].dim() == 0:
        target = torch.stack(target_list, dim=0)
    else:
        target = torch.stack(target_list, dim=0)
    
    target_mean_list = []
    target_std_list = []
    for item in batch:
        target_mean_val = item['target_mean']
        target_std_val = item['target_std']
        if isinstance(target_mean_val, (int, float)):
            target_mean_list.append(torch.tensor([target_mean_val], dtype=torch.float32))
        else:
            target_mean_list.append(torch.tensor(target_mean_val, dtype=torch.float32))
        if isinstance(target_std_val, (int, float)):
            target_std_list.append(torch.tensor([target_std_val], dtype=torch.float32))
        else:
            target_std_list.append(torch.tensor(target_std_val, dtype=torch.float32))
    
    if target_mean_list[0].dim() == 0 or (target_mean_list[0].dim() == 1 and target_mean_list[0].shape[0] == 1):
        target_mean = torch.stack([t.squeeze() if t.dim() > 0 else t for t in target_mean_list], dim=0)
        target_std = torch.stack([t.squeeze() if t.dim() > 0 else t for t in target_std_list], dim=0)
    else:
        target_mean = torch.stack([t.squeeze() if t.dim() > 0 else t for t in target_mean_list], dim=0)
        target_std = torch.stack([t.squeeze() if t.dim() > 0 else t for t in target_std_list], dim=0)
    
    use_log_target = True
    
    return {
        'user_profile': user_profile,
        'product_selection': product_selection,
        'livestream_data': livestream_data,
        'event_data': event_data,
        'spoken_text': spoken_text,
        'product_features': product_features,
        'global_features': global_features,
        'target': target,
        'target_mean': target_mean,
        'target_std': target_std,
        'use_log_target': use_log_target,
        'seq_lengths': seq_lengths
    }


# 复用train.py的训练和验证函数
def train_epoch(model, dataloader, optimizer, criterion, device, config: TrainConfig, warmup_scheduler=None, global_step=0, warmup_steps=0, warmup_scheduler_ref=None):
    """训练一个epoch（复用train.py的实现）"""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        user_profile = batch['user_profile'].to(device)
        product_selection = batch['product_selection'].to(device)
        livestream_data = batch['livestream_data'].to(device)
        event_data = batch['event_data'].to(device)
        spoken_text = batch['spoken_text'].to(device)
        product_features = batch['product_features'].to(device)
        global_features = batch['global_features'].to(device)
        y_true = batch['target'].to(device)
        
        optimizer.zero_grad()
        
        y_pred = model(user_profile, product_selection, livestream_data, event_data,
                      spoken_text, product_features, global_features)
        
        if y_pred.dim() == 2 and y_pred.shape[1] == 1:
            y_pred_squeezed = y_pred.squeeze(1)
        else:
            y_pred_squeezed = y_pred
        
        if config.loss_type == 'combined_normalized_original':
            target_mean = batch['target_mean'].to(device)
            target_std = batch['target_std'].to(device)
            loss = criterion(y_pred_squeezed, y_true, target_mean, target_std)
        else:
            loss = criterion(y_pred_squeezed, y_true)
        
        loss_value = loss.item()
        
        if batch_idx < 3:
            y_pred_min = y_pred_squeezed.min().item()
            y_pred_max = y_pred_squeezed.max().item()
            y_true_min = y_true.min().item()
            y_true_max = y_true.max().item()
            print(f"  [DEBUG] Batch {batch_idx}: loss={loss_value:.4f}, "
                  f"y_pred_range=[{y_pred_min:.4f}, {y_pred_max:.4f}], "
                  f"y_true_range=[{y_true_min:.4f}, {y_true_max:.4f}], "
                  f"y_pred_mean={y_pred_squeezed.mean().item():.4f}, y_true_mean={y_true.mean().item():.4f}", flush=True)
        
        if config.loss_type == 'mse':
            loss_threshold = 2000.0
        elif config.loss_type in ['mape', 'weighted_mape', 'smape', 'weighted_smape']:
            loss_threshold = 1000000.0
        else:
            loss_threshold = 1e8
        if not (torch.isfinite(loss) and loss_value < loss_threshold):
            print(f"⚠️  警告：跳过异常batch (batch_idx={batch_idx}), loss={loss_value:.4f}, threshold={loss_threshold}", flush=True)
            continue
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        
        global_step += 1
        if warmup_scheduler is not None and global_step <= warmup_steps:
            warmup_scheduler.step()
        elif warmup_scheduler is not None and global_step == warmup_steps + 1:
            for param_group in optimizer.param_groups:
                param_group['lr'] = config.learning_rate
            if warmup_scheduler_ref is not None:
                warmup_scheduler_ref[0] = None
        
        total_loss += loss_value
        n_batches += 1
        
        current_lr = optimizer.param_groups[0]['lr']
        if (batch_idx + 1) % config.log_every == 0:
            avg_loss = total_loss / n_batches
            print(f"Batch {batch_idx+1}/{len(dataloader)}, Loss: {avg_loss:.4f}, LR: {current_lr:.2e}", flush=True)
    
    return total_loss / n_batches if n_batches > 0 else 0.0, global_step


def validate(model, dataloader, criterion, device, config, stats=None):
    """验证（复用train.py的实现）"""
    model.eval()
    total_loss = 0.0
    n_valid_batches = 0
    all_preds = []
    all_targets = []
    all_preds_original = []
    all_targets_original = []
    
    with torch.no_grad():
        for batch in dataloader:
            user_profile = batch['user_profile'].to(device)
            product_selection = batch['product_selection'].to(device)
            livestream_data = batch['livestream_data'].to(device)
            event_data = batch['event_data'].to(device)
            spoken_text = batch['spoken_text'].to(device)
            product_features = batch['product_features'].to(device)
            global_features = batch['global_features'].to(device)
            y_true = batch['target'].to(device)
            
            target_mean = batch['target_mean'].to(device)
            target_std = batch['target_std'].to(device)
            use_log_target = batch.get('use_log_target', True)
            
            y_pred = model(user_profile, product_selection, livestream_data, event_data,
                          spoken_text, product_features, global_features)
            
            if y_pred.dim() == 2 and y_pred.shape[1] == 1:
                y_pred_squeezed = y_pred.squeeze(1)
            else:
                y_pred_squeezed = y_pred
            
            if config.loss_type == 'combined_normalized_original':
                loss = criterion(y_pred_squeezed, y_true, target_mean, target_std)
            else:
                loss = criterion(y_pred_squeezed, y_true)
            loss_value = loss.item()
            
            if config.loss_type == 'mse':
                loss_threshold = 2000.0
            elif config.loss_type in ['mape', 'weighted_mape', 'smape', 'weighted_smape']:
                loss_threshold = 1000000.0
            else:
                loss_threshold = 1e8
            if not (torch.isfinite(loss) and loss_value < loss_threshold):
                print(f"⚠️  警告：跳过异常验证batch, loss={loss_value:.4f}, threshold={loss_threshold}", flush=True)
                continue
            
            total_loss += loss_value
            n_valid_batches += 1
            
            if y_pred_squeezed.dim() == 1:
                y_pred_normalized = y_pred_squeezed * target_std + target_mean
                y_true_normalized = y_true * target_std + target_mean
            else:
                target_mean_expanded = target_mean.unsqueeze(1).expand_as(y_pred_squeezed)
                target_std_expanded = target_std.unsqueeze(1).expand_as(y_pred_squeezed)
                y_pred_normalized = y_pred_squeezed * target_std_expanded + target_mean_expanded
                y_true_normalized = y_true * target_std_expanded + target_mean_expanded
            
            y_pred_original = torch.expm1(y_pred_normalized)
            y_true_original = torch.expm1(y_true_normalized)
            
            all_preds.append(y_pred_squeezed.cpu().numpy())
            all_targets.append(y_true.cpu().numpy())
            all_preds_original.append(y_pred_original.cpu().numpy())
            all_targets_original.append(y_true_original.cpu().numpy())
    
    avg_loss = total_loss / n_valid_batches if n_valid_batches > 0 else 0.0
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    all_preds_original = np.concatenate(all_preds_original)
    all_targets_original = np.concatenate(all_targets_original)
    
    metrics_normalized = calculate_metrics(
        torch.tensor(all_targets), 
        torch.tensor(all_preds)
    )
    
    is_weighted = config.loss_type in ['weighted_smooth_l1', 'weighted_mse', 'weighted_mae', 'weighted_mape', 'weighted_smape', 'combined_normalized_original']
    metrics_normalized_t1 = None
    if is_weighted and all_preds.ndim == 2 and all_preds.shape[1] == 4:
        all_preds_normalized_t1 = all_preds[:, 0]
        all_targets_normalized_t1 = all_targets[:, 0]
        metrics_normalized_t1 = calculate_metrics(
            torch.tensor(all_targets_normalized_t1),
            torch.tensor(all_preds_normalized_t1)
        )
    
    if is_weighted and all_preds_original.ndim == 2 and all_preds_original.shape[1] == 4:
        all_preds_original_t1 = all_preds_original[:, 0]
        all_targets_original_t1 = all_targets_original[:, 0]
        metrics_original = calculate_metrics(
            torch.tensor(all_targets_original_t1),
            torch.tensor(all_preds_original_t1)
        )
    else:
        metrics_original = calculate_metrics(
            torch.tensor(all_targets_original),
            torch.tensor(all_preds_original)
        )
    
    return avg_loss, metrics_normalized, metrics_original, metrics_normalized_t1


def predict_session_on_test(model: nn.Module, preprocessor: NewDataPreprocessor,
                           core_df: pd.DataFrame, product_df: pd.DataFrame,
                           luckybag_df: pd.DataFrame, text_df,
                           anchors_df: pd.DataFrame, session_dir: str,
                           min_t: int, window_size: int, device: torch.device,
                           processed_data_path: str, all_samples: list, config: TrainConfig) -> dict:
    """对场次进行逐步预测"""
    max_t = len(core_df)
    
    all_preds_normalized = []
    all_targets_normalized = []
    all_preds_delta = []
    all_targets_delta = []
    all_preds_cumulative = []
    all_targets_cumulative = []
    all_times = []
    
    initial_gmv = core_df.iloc[0]['gmv'] if 'gmv' in core_df.columns else 0.0
    
    # 加载预处理数据中的统计量和已归一化的目标值
    # 关键：必须“严格”对齐到同一个 session_dir，否则会把不同日期但同名（如“第0场”）的样本混进来。
    stats_by_t = {}
    targets_normalized_by_t = {}  # 保存预处理时的归一化目标值（T+1维）
    targets_delta_by_t = {}  # 保存预处理时的原始delta值（用于累计GMV）

    # 用 realpath+normpath 消除软链接/路径分隔差异，尽量做到与预处理时保存的 session_dir 精确匹配
    session_dir_key = os.path.realpath(os.path.normpath(session_dir))
    
    matched_count = 0
    for sample in all_samples:
        sample_session_dir = os.path.realpath(os.path.normpath(sample.get('session_dir', '')))
        sample_t = sample.get('t', -1)
        if sample_session_dir == session_dir_key:
            if sample_t >= min_t and sample_t < max_t:
                # 训练/validate 中，weighted 多步预测（target_multi存在时）使用的是 target_multi_mean_log/std_log
                is_weighted = config.loss_type in ['weighted_smooth_l1', 'weighted_mse', 'weighted_mae', 'weighted_mape', 'weighted_smape', 'combined_normalized_original']
                has_target_multi = ('target_multi' in sample and sample['target_multi'] is not None)

                if is_weighted and has_target_multi:
                    mean_log = sample.get('target_multi_mean_log', 0.0)
                    std_log = sample.get('target_multi_std_log', 1.0)
                else:
                    mean_log = sample.get('target_mean_log', 0.0)
                    std_log = sample.get('target_std_log', 1.0)

                stats_by_t[sample_t] = (mean_log, std_log)
                
                # 尝试获取预处理时保存的归一化目标值（关键：直接使用预处理的值）
                # 如果使用多步预测，需要重新计算归一化值
                if is_weighted:
                    # 多步预测：从target_multi计算，或使用target_single
                    if has_target_multi:
                        target_multi = np.array(sample['target_multi'], dtype=np.float32)
                        target_multi_mean_log = sample.get('target_multi_mean_log', mean_log)
                        target_multi_std_log = sample.get('target_multi_std_log', std_log)
                        
                        # 归一化处理（与LiveStreamDataset一致）
                        eps_small = 1e-6
                        target_multi_clipped = np.clip(target_multi, -1 + eps_small, None)
                        target_multi_log = np.log1p(target_multi_clipped)
                        target_multi_log = np.where(np.isfinite(target_multi_log), target_multi_log, 0.0)
                        
                        if target_multi_std_log < 1e-6:
                            target_multi_std_log = 1.0
                        
                        target_multi_normalized = (target_multi_log - target_multi_mean_log) / target_multi_std_log
                        target_multi_normalized = np.where(np.isfinite(target_multi_normalized), target_multi_normalized, 0.0)
                        
                        # 只取第一维（T+1）
                        targets_normalized_by_t[sample_t] = float(target_multi_normalized[0])
                        
                        # 保存原始delta值（用于累计GMV计算）
                        targets_delta_by_t[sample_t] = float(target_multi[0])
                    else:
                        # 回退到单步预测的target
                        target_single = sample.get('target', None)
                        if target_single is not None:
                            # 重新计算归一化值（与LiveStreamDataset一致）
                            eps_small = 1e-6
                            target_single_clipped = np.clip(target_single, -1 + eps_small, None)
                            target_single_log = np.log1p(target_single_clipped)
                            
                            if not np.isfinite(target_single_log):
                                target_single_log = 0.0
                            
                            if std_log < 1e-6:
                                std_log = 1.0
                            
                            target_normalized = (target_single_log - mean_log) / std_log
                            if not np.isfinite(target_normalized):
                                target_normalized = 0.0
                            
                            targets_normalized_by_t[sample_t] = float(target_normalized)
                            targets_delta_by_t[sample_t] = float(target_single)
                else:
                    # 单步预测：直接从target计算归一化值
                    target_single = sample.get('target', None)
                    if target_single is not None:
                        # 重新计算归一化值（与LiveStreamDataset一致）
                        eps_small = 1e-6
                        target_single_clipped = np.clip(target_single, -1 + eps_small, None)
                        target_single_log = np.log1p(target_single_clipped)
                        
                        if not np.isfinite(target_single_log):
                            target_single_log = 0.0
                        
                        if std_log < 1e-6:
                            std_log = 1.0
                        
                        target_normalized = (target_single_log - mean_log) / std_log
                        if not np.isfinite(target_normalized):
                            target_normalized = 0.0
                        
                        targets_normalized_by_t[sample_t] = float(target_normalized)
                        targets_delta_by_t[sample_t] = float(target_single)
                
                matched_count += 1
    
    # 统计统计量使用情况
    max_t = len(core_df)
    total_t = max_t - min_t
    
    # 对每个时刻进行预测
    for t in range(min_t, max_t):
        if t in stats_by_t:
            target_mean_log, target_std_log = stats_by_t[t]
        else:
            # 实时计算统计量
            gmv_values = core_df['gmv'].fillna(0).values if 'gmv' in core_df.columns else np.zeros(len(core_df))
            
            if t < 1:
                target_mean_log = 0.0
                target_std_log = 1.0
            else:
                gmv_for_stats = gmv_values[:t]
                
                if len(gmv_for_stats) < 2:
                    target_mean_log = 0.0
                    target_std_log = 1.0
                else:
                    delta_gmv = np.diff(gmv_for_stats)
                    delta_gmv_smooth = rolling_mean(delta_gmv, window_size)
                    
                    if len(delta_gmv_smooth) == 0:
                        target_mean_log = 0.0
                        target_std_log = 1.0
                    else:
                        eps_small = 1e-6
                        delta_gmv_smooth_clipped = np.clip(delta_gmv_smooth, -1 + eps_small, None)
                        delta_gmv_smooth_log = np.log1p(delta_gmv_smooth_clipped)
                        
                        valid_mask = np.isfinite(delta_gmv_smooth_log)
                        if valid_mask.sum() == 0:
                            target_mean_log = 0.0
                            target_std_log = 1.0
                        else:
                            delta_gmv_smooth_log_valid = delta_gmv_smooth_log[valid_mask]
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
        user_profile = torch.FloatTensor(features['user_profile']).unsqueeze(0).to(device)
        product_selection = torch.FloatTensor(features['product_selection']).unsqueeze(0).to(device)
        livestream_data = torch.FloatTensor(features['livestream_data']).unsqueeze(0).to(device)
        event_data = torch.FloatTensor(features['event_data']).unsqueeze(0).to(device)
        spoken_text = torch.FloatTensor(features['spoken_text']).unsqueeze(0).to(device)
        product_features = torch.FloatTensor(features['product_features']).unsqueeze(0).to(device)
        global_features = torch.FloatTensor(features['global_features']).unsqueeze(0).to(device)
        
        # 预测
        with torch.no_grad():
            y_pred_normalized = model(
                user_profile, product_selection, livestream_data, event_data,
                spoken_text, product_features, global_features
            )
        
        # 处理输出维度
        if isinstance(y_pred_normalized, torch.Tensor):
            if y_pred_normalized.dim() == 2:
                if y_pred_normalized.shape[1] == 1:
                    y_pred_normalized = y_pred_normalized.squeeze(1)
                else:
                    y_pred_normalized = y_pred_normalized[:, 0]
            y_pred_normalized = y_pred_normalized.cpu().numpy()
        
        if isinstance(y_pred_normalized, np.ndarray):
            if y_pred_normalized.ndim > 1:
                y_pred_normalized = y_pred_normalized.flatten()
            if y_pred_normalized.ndim == 1:
                if len(y_pred_normalized) == 1:
                    y_pred_normalized = float(y_pred_normalized[0])
                else:
                    y_pred_normalized = float(y_pred_normalized[0])
            elif y_pred_normalized.ndim == 0:
                y_pred_normalized = float(y_pred_normalized)
            else:
                y_pred_normalized = float(y_pred_normalized.flat[0])
        
        if not isinstance(y_pred_normalized, (int, float)):
            y_pred_normalized = float(y_pred_normalized)
        
        # 反标准化
        y_pred_normalized_tensor = torch.tensor([y_pred_normalized], dtype=torch.float32)
        target_mean_log_tensor = torch.tensor([target_mean_log], dtype=torch.float32)
        target_std_log_tensor = torch.tensor([target_std_log], dtype=torch.float32)
        
        y_pred_original_tensor = denormalize_prediction(
            y_pred_normalized_tensor,
            target_mean_log_tensor,
            target_std_log_tensor
        )
        y_pred_delta = float(y_pred_original_tensor.item())
        
        # 获取真实值（优先使用预处理数据中的值）
        if t + 1 < len(core_df):
            # 优先使用预处理数据中的归一化目标值（关键修改：保证与验证集一致）
            if t in targets_normalized_by_t:
                # 使用预处理时保存的归一化目标值（与validate函数一致）
                target_normalized = targets_normalized_by_t[t]
                
                # 获取原始delta值（用于累计GMV计算）
                if t in targets_delta_by_t:
                    target_delta = targets_delta_by_t[t]
                else:
                    # 如果没有保存原始delta值，需要反归一化计算
                    # 但这里使用实时计算作为fallback（不应该发生）
                    gmv_values = core_df['gmv'].fillna(0).values if 'gmv' in core_df.columns else np.zeros(len(core_df))
                    gmv_for_delta = gmv_values[:t+2]
                    delta_gmv = np.diff(gmv_for_delta)
                    delta_gmv_smooth = rolling_mean(delta_gmv, window_size)
                    
                    if t < len(delta_gmv_smooth):
                        target_delta = float(delta_gmv_smooth[t])
                        target_delta = np.clip(target_delta, -1e6, 1e6)
                    else:
                        gmv_t = gmv_values[t] if t < len(gmv_values) else 0.0
                        gmv_t1 = gmv_values[t+1] if t+1 < len(gmv_values) else 0.0
                        target_delta = gmv_t1 - gmv_t
            else:
                # Fallback：如果预处理数据中没有，实时计算（不应该经常发生）
                gmv_values = core_df['gmv'].fillna(0).values if 'gmv' in core_df.columns else np.zeros(len(core_df))
                gmv_for_delta = gmv_values[:t+2]
                delta_gmv = np.diff(gmv_for_delta)
                delta_gmv_smooth = rolling_mean(delta_gmv, window_size)
                
                if t < len(delta_gmv_smooth):
                    target_delta = float(delta_gmv_smooth[t])
                    target_delta = np.clip(target_delta, -1e6, 1e6)
                else:
                    gmv_t = gmv_values[t] if t < len(gmv_values) else 0.0
                    gmv_t1 = gmv_values[t+1] if t+1 < len(gmv_values) else 0.0
                    target_delta = gmv_t1 - gmv_t
                
                # 实时归一化（与预处理逻辑一致）
                target_normalized = normalize_target_single(target_delta, target_mean_log, target_std_log)
            
            # 计算累计GMV
            if t == min_t:
                pred_cumulative = initial_gmv + y_pred_delta
                target_cumulative = initial_gmv + target_delta
            else:
                pred_cumulative = all_preds_cumulative[-1] + y_pred_delta
                target_cumulative = all_targets_cumulative[-1] + target_delta
            
            # 保存结果
            all_preds_normalized.append(y_pred_normalized)
            all_targets_normalized.append(target_normalized)
            all_preds_delta.append(y_pred_delta)
            all_targets_delta.append(target_delta)
            all_preds_cumulative.append(pred_cumulative)
            all_targets_cumulative.append(target_cumulative)
            
            # 保存时间戳
            if 'timeline' in core_df.columns:
                all_times.append(core_df.iloc[t]['timeline'])
            else:
                all_times.append(t)
    
    # 输出统计量使用情况（用于调试）
    stats_computed_count = total_t - len(stats_by_t)
    targets_used_count = len(targets_normalized_by_t)
    targets_computed_count = total_t - targets_used_count
    if total_t > 0:
        stats_usage_ratio = len(stats_by_t) / total_t * 100
        targets_usage_ratio = targets_used_count / total_t * 100
        print(f"📊 统计量使用情况: {len(stats_by_t)}/{total_t} 个时刻使用预处理统计量 ({stats_usage_ratio:.1f}%), "
              f"{stats_computed_count} 个时刻实时计算")
        print(f"📊 目标值使用情况: {targets_used_count}/{total_t} 个时刻使用预处理归一化目标值 ({targets_usage_ratio:.1f}%), "
              f"{targets_computed_count} 个时刻实时计算")
        if len(stats_by_t) < total_t * 0.8:
            print(f"⚠️  警告：超过20%的时刻使用实时计算的统计量，这可能导致Normalized指标与验证集不一致！")
            print(f"   原因：未从预处理数据中找到足够的统计量匹配")
            print(f"   建议：检查场次路径匹配逻辑或预处理数据路径")
        if targets_used_count < total_t * 0.8:
            print(f"⚠️  警告：超过20%的时刻使用实时计算的归一化目标值，这可能导致Normalized指标与验证集不一致！")
            print(f"   原因：未从预处理数据中找到足够的归一化目标值匹配")
            print(f"   建议：检查场次路径匹配逻辑或预处理数据路径")
    
    return {
        'preds_normalized': np.array(all_preds_normalized),
        'targets_normalized': np.array(all_targets_normalized),
        'preds_delta': np.array(all_preds_delta),
        'targets_delta': np.array(all_targets_delta),
        'preds_cumulative': np.array(all_preds_cumulative),
        'targets_cumulative': np.array(all_targets_cumulative),
        'times': all_times
    }


def plot_and_save_session_results(results: dict, session_dir: str, epoch: int, output_dir: str):
    """生成可视化图表并保存"""
    times = results['times']
    session_name = os.path.basename(session_dir)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 累计GMV对比图
    plt.figure(figsize=(12, 6))
    plt.plot(times, results['targets_cumulative'], label='真实值', linewidth=2)
    plt.plot(times, results['preds_cumulative'], label='预测值', linewidth=2, linestyle='--')
    plt.xlabel('时间')
    plt.ylabel('累计GMV')
    plt.title(f'累计GMV预测对比 (Epoch {epoch+1})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'session_test_epoch_{epoch+1}_{session_name}_cumulative.png'), dpi=300)
    plt.close()
    
    # Delta GMV对比图
    plt.figure(figsize=(12, 6))
    plt.plot(times, results['targets_delta'], label='真实值', linewidth=2)
    plt.plot(times, results['preds_delta'], label='预测值', linewidth=2, linestyle='--')
    plt.xlabel('时间')
    plt.ylabel('Delta GMV')
    plt.title(f'Delta GMV预测对比 (Epoch {epoch+1})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'session_test_epoch_{epoch+1}_{session_name}_delta.png'), dpi=300)
    plt.close()


def save_session_metrics(results: dict, metrics: dict, session_dir: str, epoch: int, output_dir: str):
    """保存详细结果到文本文件"""
    session_name = os.path.basename(session_dir)
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f'session_test_epoch_{epoch+1}_{session_name}_metrics.txt')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"场次测试结果 (Epoch {epoch+1})\n")
        f.write("=" * 80 + "\n")
        f.write(f"测试场次: {session_dir}\n")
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


def load_blacklist(blacklist_file: str):
    """从异常场次检测报告中加载黑名单（复用train.py的实现）"""
    blacklist_sessions = set()
    
    if not os.path.exists(blacklist_file):
        print(f"ℹ️  黑名单文件不存在: {blacklist_file}，将不使用黑名单")
        return blacklist_sessions
    
    try:
        with open(blacklist_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            if '场次=' in line:
                parts = line.split('场次=')
                if len(parts) >= 2:
                    session_path = parts[1].split(',')[0].strip()
                    if session_path and session_path.startswith('/'):
                        blacklist_sessions.add(session_path)
        
        if len(blacklist_sessions) > 0:
            print(f"✅ 成功加载 {len(blacklist_sessions)} 个黑名单场次:")
            for session in sorted(blacklist_sessions):
                print(f"   - {session}")
        else:
            print(f"ℹ️  黑名单为空，未发现异常场次")
            
    except Exception as e:
        print(f"⚠️  加载黑名单文件失败: {e}")
        print(f"   将继续处理所有场次（不应用黑名单）")
        blacklist_sessions = set()
    
    return blacklist_sessions


def filter_blacklist_samples(samples: list, blacklist: set):
    """过滤掉黑名单场次的样本（复用train.py的实现）"""
    if len(blacklist) == 0:
        return samples, 0
    
    filtered_samples = []
    removed_count = 0
    
    for sample in samples:
        session_dir = sample.get('session_dir', '')
        if session_dir not in blacklist:
            filtered_samples.append(sample)
        else:
            removed_count += 1
    
    return filtered_samples, removed_count


def run_one_training(
    train_samples,
    val_samples,
    test_samples,
    stats,
    num_categories,
    device,
    model_class,
    model_kwargs=None,
    variant_name="full",
    config=None,
    log_print=None,
):
    """
    单次训练入口，供消融脚本等复用。使用 model_class(**kwargs) 构建模型，
    保存最佳权重到 best_model_graph_v2_ablation_{variant_name}.pth，最后在 test 上评估并返回指标。
    """
    if model_kwargs is None:
        model_kwargs = {}
    if config is None:
        config = TrainConfig()
    if log_print is None:
        log_print = print

    model_config = ModelConfig()
    model_config.num_categories = num_categories
    max_seq_len = max(
        s["user_profile"].shape[-1]
        for s in train_samples + val_samples + test_samples
    )
    output_dim = 4

    train_dataset = LiveStreamDataset(
        train_samples, stats, loss_type=config.loss_type, use_log_target=config.use_log_target
    )
    val_dataset = LiveStreamDataset(
        val_samples, stats, loss_type=config.loss_type, use_log_target=config.use_log_target
    )
    test_dataset = LiveStreamDataset(
        test_samples, stats, loss_type=config.loss_type, use_log_target=config.use_log_target
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
    )

    model = model_class(
        model_config,
        max_seq_len,
        output_dim=output_dim,
        patch_filter_window=5,
        patch_filter_min_events=4,
        omvd_tau=5,
        omvd_lambda_init=5e-5,
        **model_kwargs,
    ).to(device)

    if config.loss_type == "combined_normalized_original":
        weights = getattr(config, "loss_weights", [0.8, 0.6, 0.4, 0.3])
        lambda_orig = getattr(config, "loss_lambda_orig", 0.1)
        criterion = CombinedNormalizedOriginalLoss(
            weights=weights, lambda_orig=lambda_orig, beta=1.0
        )
    else:
        weights = getattr(config, "loss_weights", [0.8, 0.6, 0.4, 0.3])
        criterion = WeightedSmoothL1Loss(weights=weights, reduction="mean")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=getattr(config, "weight_decay", 0.0),
    )
    warmup_steps = getattr(config, "warmup_steps", 0)
    warmup_ratio = getattr(config, "warmup_ratio", 0.1)
    if warmup_steps > 0:
        def warmup_lambda(step):
            actual = step + 1
            if actual < warmup_steps:
                return warmup_ratio + (1.0 - warmup_ratio) * (actual / warmup_steps)
            return 1.0
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=warmup_lambda
        )
        for g in optimizer.param_groups:
            g["lr"] = config.learning_rate * warmup_ratio
    else:
        warmup_scheduler = None
    warmup_scheduler_ref = [warmup_scheduler]

    scheduler_type = getattr(config, "scheduler_type", "plateau")
    if scheduler_type == "cosine":
        batches_per_epoch = len(train_loader)
        warmup_epochs = max(1, int(np.ceil(warmup_steps / batches_per_epoch))) if warmup_steps > 0 else 0
        cosine_epochs = config.num_epochs - warmup_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_epochs, eta_min=config.learning_rate * 0.01
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5,
            threshold=1e-4, cooldown=0,
        )

    best_val_loss = float("inf")
    patience_counter = 0
    global_step = 0
    save_path_best = os.path.join(
        MODEL_SAVE_PATH, f"best_model_graph_v2_ablation_{variant_name}.pth"
    )
    best_val_metrics = None
    last_val_metrics = None  # 用于从未保存时兜底返回

    for epoch in range(config.num_epochs):
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, criterion, device, config,
            warmup_scheduler=warmup_scheduler_ref[0], global_step=global_step,
            warmup_steps=warmup_steps, warmup_scheduler_ref=warmup_scheduler_ref,
        )
        val_loss, val_metrics_normalized, val_metrics_original, val_metrics_normalized_t1 = validate(
            model, val_loader, criterion, device, config, stats=stats
        )
        last_val_metrics = (val_metrics_normalized, val_metrics_original, val_metrics_normalized_t1)
        if global_step >= warmup_steps:
            if scheduler_type == "cosine":
                scheduler.step()
            else:
                scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_val_metrics = last_val_metrics
            _safe_torch_save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_metrics_normalized": val_metrics_normalized,
                "val_metrics_original": val_metrics_original,
                "model_config": model_config.__dict__ if hasattr(model_config, "__dict__") else model_config,
                "output_dim": output_dim,
                "num_categories": num_categories,
            }, save_path_best)
        else:
            patience_counter += 1
        if patience_counter >= config.early_stop_patience:
            break

    # 加载最佳权重并在 test 上评估
    if os.path.exists(save_path_best):
        ckpt = torch.load(save_path_best, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    test_loss, test_metrics_normalized, test_metrics_original, test_metrics_normalized_t1 = validate(
        model, test_loader, criterion, device, config, stats=stats
    )

    use_metrics = best_val_metrics if best_val_metrics is not None else last_val_metrics
    if use_metrics is None:
        use_metrics = ({}, {}, None)
    return {
        "variant": variant_name,
        "best_val_loss": best_val_loss,
        "val_metrics": use_metrics[0],
        "val_metrics_original": use_metrics[1],
        "val_metrics_normalized_t1": use_metrics[2],
        "test_metrics_normalized": test_metrics_normalized,
        "test_metrics_normalized_t1": test_metrics_normalized_t1,
        "test_metrics": test_metrics_original,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--data_path', type=str, default=DEFAULT_PROCESSED_PKL)
    parser.add_argument('--loss_type', type=str, default='',
                        help='覆盖 config 的 loss_type，如 combined_normalized_original 使用组合损失')
    parser.add_argument('--normalize_mode', type=str, default='per_sample',
                        choices=['per_sample', 'global'],
                        help='标准化模式: per_sample=每样本用自身 mean/std; global=全局 mean/std（训练集）')
    # 与 run_lstm_gru_* 对齐、缩小与朴素 LSTM-GRU 的 1～2 点差距（见脚本内注释）
    parser.add_argument('--lr', type=float, default=None, help='学习率，不传则用 config.learning_rate（默认 5e-5）')
    parser.add_argument('--weight_decay', type=float, default=None, help='L2 权重衰减，不传则用 config')
    parser.add_argument('--early_stop_patience', type=int, default=None, help='早停 patience，不传则用 config（默认 15）')
    parser.add_argument('--warmup_steps', type=int, default=None, help='warmup 步数，0=关闭，不传则用 config')
    parser.add_argument('--scheduler_type', type=str, default=None, choices=['cosine', 'plateau', ''], help='cosine/plateau，不传则用 config')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"使用模型: LiveStreamGMVModelGraphOMVDV2 (动态图注意力 + OMVD，邻接矩阵 global+product)")
    
    # 加载黑名单
    print("\n📋 加载黑名单...")
    blacklist = load_blacklist(BLACKLIST_FILE)
    
    # 加载数据（支持新格式：{'samples': [...], 'num_categories': N}）
    print("\nLoading data...")
    with open(args.data_path, 'rb') as f:
        raw = pickle.load(f)
    if isinstance(raw, dict) and 'samples' in raw:
        all_samples = raw['samples']
        num_categories = raw.get('num_categories', getattr(ModelConfig(), 'num_categories', 135))
        print(f"num_categories from data: {num_categories}")
    else:
        all_samples = raw
        num_categories = getattr(ModelConfig(), 'num_categories', 135)
    
    print(f"原始样本数: {len(all_samples):,}")
    
    # 应用黑名单过滤
    if len(blacklist) > 0:
        print(f"\n🚫 应用黑名单过滤...")
        all_samples, removed_count = filter_blacklist_samples(all_samples, blacklist)
        print(f"过滤掉 {removed_count:,} 个异常场次的样本")
        print(f"剩余样本数: {len(all_samples):,}")
    
    # 加载统计量
    stats_path = DataConfig().stats_path
    stats = pickle.load(open(stats_path, 'rb')) if os.path.exists(stats_path) else {}
    
    # 数据划分与训练超参（可被 CLI 覆盖，便于与 LSTM-GRU 对齐）
    # 根因：LSTM-GRU 用 lr=1e-3/weight_decay=1e-4/无早停/100 epoch；本脚本默认 lr=5e-5/weight_decay=1e-3/early_stop=15/plateau，
    # 导致图模型有效训练轮次少、正则过强，易差 1～2 个点。对齐建议: --lr 1e-4 --weight_decay 1e-4 --early_stop_patience 30 --warmup_steps 200
    config = TrainConfig()
    if args.loss_type:
        config.loss_type = args.loss_type
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay
    if args.early_stop_patience is not None:
        config.early_stop_patience = args.early_stop_patience
    if args.warmup_steps is not None:
        config.warmup_steps = args.warmup_steps
    if args.scheduler_type:
        config.scheduler_type = args.scheduler_type

    session_to_samples = defaultdict(list)
    for sample in all_samples:
        session_dir = sample.get('session_dir', 'unknown')
        session_to_samples[session_dir].append(sample)
    
    print(f"📊 数据集统计:")
    print(f"   总样本数: {len(all_samples):,}")
    print(f"   总场次数: {len(session_to_samples):,}")
    
    sessions = list(session_to_samples.keys())
    np.random.shuffle(sessions)
    
    n_sessions = len(sessions)
    n_train_sessions = int(n_sessions * config.train_ratio)
    n_val_sessions = int(n_sessions * config.val_ratio)
    
    train_sessions = sessions[:n_train_sessions]
    val_sessions = sessions[n_train_sessions:n_train_sessions+n_val_sessions]
    test_sessions = sessions[n_train_sessions+n_val_sessions:]
    
    print(f"   训练场次数: {len(train_sessions):,}")
    print(f"   验证场次数: {len(val_sessions):,}")
    print(f"   测试场次数: {len(test_sessions):,}")
    
    train_samples = []
    val_samples = []
    test_samples = []
    
    for session in train_sessions:
        train_samples.extend(session_to_samples[session])
    
    for session in val_sessions:
        val_samples.extend(session_to_samples[session])
    
    for session in test_sessions:
        test_samples.extend(session_to_samples[session])
    
    print(f"\n📦 样本划分结果:")
    print(f"   Train: {len(train_samples):,} 个样本 ({len(train_samples)/len(all_samples)*100:.2f}%)")
    print(f"   Val: {len(val_samples):,} 个样本 ({len(val_samples)/len(all_samples)*100:.2f}%)")
    print(f"   Test: {len(test_samples):,} 个样本 ({len(test_samples)/len(all_samples)*100:.2f}%)")
    
    # 创建数据集和数据加载器
    train_dataset = LiveStreamDataset(train_samples, stats, loss_type=config.loss_type, use_log_target=config.use_log_target)
    val_dataset = LiveStreamDataset(val_samples, stats, loss_type=config.loss_type, use_log_target=config.use_log_target)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    # 创建模型（使用新的图注意力模型，num_categories 来自数据或 config）
    model_config = ModelConfig()
    model_config.num_categories = num_categories
    max_seq_len = max([s['user_profile'].shape[-1] for s in all_samples])
    
    output_dim = 4 if config.loss_type in ['weighted_smooth_l1', 'weighted_mse', 'weighted_mae', 'weighted_mape', 'weighted_smape', 'combined_normalized_original'] else 1
    
    model = LiveStreamGMVModelGraphOMVDV2(
        model_config,
        max_seq_len,
        output_dim=output_dim,
        patch_filter_window=5,
        patch_filter_min_events=4,
        omvd_tau=5,
        omvd_lambda_init=5e-5,
    ).to(device)
    print(f"模型输出维度: {output_dim} ({'多步预测' if output_dim == 4 else '单步预测'})")
    
    # 损失函数（复用train.py的逻辑）
    if config.loss_type == 'smooth_l1':
        criterion = nn.SmoothL1Loss()
        print(f"使用损失函数: SmoothL1Loss")
    elif config.loss_type == 'mse':
        criterion = nn.MSELoss()
        print(f"使用损失函数: MSELoss")
    elif config.loss_type == 'mae':
        criterion = MAELoss(reduction='mean')
        print(f"使用损失函数: MAELoss")
    elif config.loss_type == 'mape':
        criterion = MAPELoss(eps=1e-8, reduction='mean')
        print(f"使用损失函数: MAPELoss")
    elif config.loss_type == 'weighted_smooth_l1':
        weights = getattr(config, 'loss_weights', [1.0, 0.8, 0.6, 0.4])
        criterion = WeightedSmoothL1Loss(weights=weights, reduction='mean')
        print(f"使用损失函数: WeightedSmoothL1Loss (权重: {weights})")
    elif config.loss_type == 'combined_normalized_original':
        weights = getattr(config, 'loss_weights', [0.8, 0.6, 0.4, 0.3])
        lambda_orig = getattr(config, 'loss_lambda_orig', 0.1)
        criterion = CombinedNormalizedOriginalLoss(weights=weights, lambda_orig=lambda_orig, beta=1.0)
        print(f"使用损失函数: CombinedNormalizedOriginalLoss (权重: {weights}, lambda_orig: {lambda_orig})")
    elif config.loss_type == 'weighted_mse':
        weights = getattr(config, 'loss_weights', [1.0, 0.8, 0.6, 0.4])
        criterion = WeightedMSELoss(weights=weights, reduction='mean')
        print(f"使用损失函数: WeightedMSELoss (权重: {weights})")
    elif config.loss_type == 'weighted_mae':
        weights = getattr(config, 'loss_weights', [1.0, 0.8, 0.6, 0.4])
        criterion = WeightedMAELoss(weights=weights, reduction='mean')
        print(f"使用损失函数: WeightedMAELoss (权重: {weights})")
    elif config.loss_type == 'weighted_mape':
        weights = getattr(config, 'loss_weights', [1.0, 0.8, 0.6, 0.4])
        criterion = WeightedMAPELoss(weights=weights, eps=1e-8, reduction='mean')
        print(f"使用损失函数: WeightedMAPELoss (权重: {weights})")
    elif config.loss_type == 'smape':
        criterion = SMAPELoss(eps=1e-8, reduction='mean')
        print(f"使用损失函数: SMAPELoss")
    elif config.loss_type == 'weighted_smape':
        weights = getattr(config, 'loss_weights', [1.0, 0.8, 0.6, 0.4])
        criterion = WeightedSMAPELoss(weights=weights, eps=1e-8, reduction='mean')
        print(f"使用损失函数: WeightedSMAPELoss (权重: {weights})")
    else:
        criterion = nn.SmoothL1Loss()
        print(f"未知损失函数类型 '{config.loss_type}'，使用默认: SmoothL1Loss")
    
    # 优化器
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config.learning_rate,
        weight_decay=getattr(config, 'weight_decay', 0.0)
    )
    
    # Warmup学习率调度器
    warmup_steps = getattr(config, 'warmup_steps', 0)
    warmup_ratio = getattr(config, 'warmup_ratio', 0.1)
    
    if warmup_steps > 0:
        def warmup_lambda(step):
            actual_step = step + 1
            if actual_step < warmup_steps:
                return warmup_ratio + (1.0 - warmup_ratio) * (actual_step / warmup_steps)
            else:
                return 1.0
        
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=warmup_lambda
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = config.learning_rate * warmup_ratio
    else:
        warmup_scheduler = None
    
    # 主学习率调度器
    scheduler_type = getattr(config, 'scheduler_type', 'cosine')
    
    try:
        is_output_redirected = not sys.stdout.isatty()
    except (AttributeError, OSError):
        is_output_redirected = True
    
    if is_output_redirected:
        log_file = None
        def log_print(*args, **kwargs):
            kwargs.setdefault("flush", True)
            print(*args, **kwargs)
    else:
        log_file = os.path.join(RESULTS_PATH, f'training_log_graph_v2_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        
        def log_print(*args, **kwargs):
            print(*args, **kwargs, flush=True)
            with open(log_file, 'a', encoding='utf-8') as f:
                print(*args, **kwargs, file=f)
                f.flush()
    
    if scheduler_type == 'cosine':
        batches_per_epoch = len(train_loader)
        warmup_epochs = max(1, int(np.ceil(warmup_steps / batches_per_epoch))) if warmup_steps > 0 else 0
        cosine_epochs = config.num_epochs - warmup_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_epochs, eta_min=config.learning_rate * 0.01
        )
        log_print(f"Using CosineAnnealingLR scheduler: T_max={cosine_epochs} epochs (after {warmup_epochs} warmup epochs), eta_min={config.learning_rate * 0.01:.2e}")
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5,
            threshold=1e-4, cooldown=0
        )
        log_print("Using ReduceLROnPlateau scheduler")
    
    if log_file:
        log_print(f"Training log saved to: {log_file}")
    log_print("=" * 80)
    log_print(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_print(f"Model: LiveStreamGMVModelGraphOMVDV2 (动态图注意力 + OMVD，邻接矩阵 global+product)")
    log_print(f"Model config: {model_config}")
    log_print(f"Train config: {config}")
    log_print("=" * 80)
    
    # 训练循环
    best_val_loss = float('inf')
    patience_counter = 0
    global_step = 0
    
    log_print("Starting training...")
    if warmup_steps > 0:
        log_print(f"Warmup enabled: {warmup_steps} steps, starting LR: {config.learning_rate * warmup_ratio:.2e}")
        warmup_scheduler_ref = [warmup_scheduler]
    else:
        warmup_scheduler_ref = [None]
    
    for epoch in range(config.num_epochs):
        log_print(f"\nEpoch {epoch+1}/{config.num_epochs}")
        
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, criterion, device, config,
            warmup_scheduler=warmup_scheduler_ref[0], global_step=global_step, 
            warmup_steps=warmup_steps, warmup_scheduler_ref=warmup_scheduler_ref
        )
        
        warmup_scheduler = warmup_scheduler_ref[0]
        
        val_loss, val_metrics_normalized, val_metrics_original, val_metrics_normalized_t1 = validate(model, val_loader, criterion, device, config, stats=stats)
        
        current_lr = optimizer.param_groups[0]['lr']
        log_print(f"Train Loss: {train_loss:.4f}")
        log_print(f"Val Loss: {val_loss:.4f}")
        log_print(f"Learning Rate: {current_lr:.2e}")
        log_print(f"Val Metrics (Normalized): {val_metrics_normalized}")
        if val_metrics_normalized_t1 is not None:
            log_print(f"Val Metrics (Normalized, T+1): {val_metrics_normalized_t1}")
        log_print(f"Val Metrics (Original): {val_metrics_original}")
        
        lr_before = optimizer.param_groups[0]['lr']
        
        if global_step >= warmup_steps:
            if scheduler_type == 'cosine':
                scheduler.step()
            else:
                scheduler.step(val_loss)
            
            lr_after = optimizer.param_groups[0]['lr']
            
            if abs(lr_after - lr_before) > 1e-8:
                log_print(f"Learning rate: {lr_before:.2e} → {lr_after:.2e}")
            
            if scheduler_type == 'plateau' and hasattr(scheduler, 'num_bad_epochs'):
                log_print(f"Scheduler state: num_bad_epochs={scheduler.num_bad_epochs}/{scheduler.patience}, best={scheduler.best:.6f}")
            elif scheduler_type == 'cosine':
                current_epoch_in_scheduler = scheduler.last_epoch
                batches_per_epoch = len(train_loader)
                warmup_epochs = max(1, int(np.ceil(warmup_steps / batches_per_epoch))) if warmup_steps > 0 else 0
                cosine_epochs = config.num_epochs - warmup_epochs
                log_print(f"Cosine scheduler: step {current_epoch_in_scheduler}/{cosine_epochs}")
        else:
            remaining_steps = warmup_steps - global_step
            log_print(f"Warmup: {remaining_steps} steps remaining (LR: {lr_before:.2e})")
        
        # 保存最佳模型（使用不同的文件名以区分）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            save_path = os.path.join(MODEL_SAVE_PATH, 'best_model_graph_v2.pth')
            saved = _safe_torch_save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics_normalized': val_metrics_normalized,
                'val_metrics_original': val_metrics_original,
                'model_config': model_config.__dict__ if hasattr(model_config, '__dict__') else model_config,
                'output_dim': output_dim,
                'num_categories': getattr(model_config, 'num_categories', 135),
                'window_size': 5,
                'patch_filter_window': 5,
                'patch_filter_min_events': 4,
                'omvd_tau': 5,
                'omvd_lambda_init': 5e-5,
                'model_variant': 'v2',
            }, save_path)
            if saved:
                log_print(f"Saved best model to {save_path}")
        else:
            patience_counter += 1
        
        # 早停
        if patience_counter >= config.early_stop_patience:
            log_print(f"Early stopping at epoch {epoch+1}")
            break
        
        # 定期保存
        if (epoch + 1) % config.save_every == 0:
            save_path = os.path.join(MODEL_SAVE_PATH, f'checkpoint_graph_v2_epoch_{epoch+1}.pth')
            _safe_torch_save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'model_config': model_config.__dict__ if hasattr(model_config, '__dict__') else model_config,
                'output_dim': output_dim,
                'num_categories': getattr(model_config, 'num_categories', 135),
                'window_size': 5,
                'patch_filter_window': 5,
                'patch_filter_min_events': 4,
                'omvd_tau': 5,
                'omvd_lambda_init': 5e-5,
                'model_variant': 'v2',
            }, save_path)
    
    log_print("=" * 80)
    log_print(f"Training completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_print(f"Best validation loss: {best_val_loss:.4f}")
    log_print("=" * 80)


if __name__ == '__main__':
    main()
