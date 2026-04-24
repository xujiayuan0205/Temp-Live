# -*- coding: utf-8 -*-
"""
数据预处理脚本
特征分类：
- 时序特征（0到T-1，83维 × T）
- T时刻商品特征（20维）
- 全局特征（20维，场次级别）

预测目标：
- 单步预测：delta_gmv_{t+1}（经过窗口平滑），其中 delta_gmv_{t} = gmv_{t} - gmv_{t-1}
- 多步预测（weighted模式）：[gmv_{t+1}-gmv_t, gmv_{t+3}-gmv_t, gmv_{t+5}-gmv_t, gmv_{t+10}-gmv_t]
"""
import os
import glob
import re
import time
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import pickle
import warnings
try:
    import psutil
except ImportError:
    psutil = None  # 可选依赖，仅用于内存统计
import gc
import sys
warnings.filterwarnings('ignore')

# ==================== 配置区域 ====================
# 获取项目根目录
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
from config import (
    DATA_DIR,
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    TEXT_FEATURES_CSV,
)

ANCHORS_CSV = os.path.join(DATA_DIR, "livestream_anchors.csv")
# 商品ID -> 类别ID 映射（格式：goods_id \t name \t category_id）
GOODS_CATEGORY_MAPPING = os.path.join(DATA_DIR, "goods_id_name_mapping_with_category_v4.txt")
OUTPUT_DIR = PROCESSED_DATA_PATH
WINDOW_SIZE = 5  # delta_gmv平滑窗口大小
# 与训练配置对齐：训练侧 DataConfig.min_t = 2
MIN_T = 2  # 最小时间步数（需要至少30步历史序列）


def get_memory_usage():
    """获取当前进程的内存使用情况（MB）"""
    if psutil is None:
        return {'rss': 0, 'vms': 0, 'percent': 0}
    try:
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        return {
            'rss': mem_info.rss / 1024 / 1024,  # 物理内存（MB）
            'vms': mem_info.vms / 1024 / 1024,  # 虚拟内存（MB）
            'percent': process.memory_percent()  # 内存使用百分比
        }
    except Exception:
        return {'rss': 0, 'vms': 0, 'percent': 0}

def print_memory_info(stage: str):
    """打印内存使用信息"""
    mem = get_memory_usage()
    print(f"📊 [{stage}] 内存使用: RSS={mem['rss']:.2f}MB, VMS={mem['vms']:.2f}MB, 占比={mem['percent']:.2f}%")
    return mem

def safe_divide(a, b, default=0.0):
    """安全除法（标量版本）"""
    if b == 0 or pd.isna(b) or pd.isna(a):
        return default
    return float(a) / float(b)

def safe_divide_vectorized(a, b, default=0.0):
    """向量化安全除法"""
    result = np.zeros_like(a, dtype=float)
    # 处理NaN和零值
    mask = (b != 0) & ~np.isnan(b) & ~np.isnan(a)
    result[mask] = a[mask] / b[mask]
    result[~mask] = default
    return result


def rolling_mean(data: np.ndarray, window: int) -> np.ndarray:
    """滚动窗口平均"""
    if len(data) < window:
        # 如果数据不足窗口大小，使用可用数据
        return np.concatenate([np.full(window - len(data), data[0]), data]) if len(data) > 0 else np.zeros(window)
    
    result = np.zeros_like(data, dtype=float)
    for i in range(len(data)):
        start_idx = max(0, i - window + 1)
        result[i] = np.mean(data[start_idx:i+1])
    return result


class NewDataPreprocessor:
    """新的数据预处理器"""
    
    def __init__(self, window_size: int = 5, min_t: int = 2, goods_category_path: str = GOODS_CATEGORY_MAPPING):
        self.window_size = window_size
        self.min_t = min_t
        self.anchor_vocab = {}  # 主播ID到索引的映射
        self.anchor_vocab_reverse = {}  # 索引到主播ID的映射
        self.text_index = None  # 文本特征索引缓存（日期+时间 -> 特征向量）
        self.goods_category_path = goods_category_path
        self.goods_category_map = {}  # goods_id (str) -> category_id (int)，未命中为 0
        self.num_categories = 1  # 嵌入表大小 = max(category_id) + 1
        
    def load_anchors_info(self) -> pd.DataFrame:
        """加载主播信息CSV"""
        if not os.path.exists(ANCHORS_CSV):
            print(f"⚠️  主播信息文件不存在: {ANCHORS_CSV}")
            return pd.DataFrame()
        
        df = pd.read_csv(ANCHORS_CSV, encoding='utf-8-sig')
        print(f"✅ 加载主播信息: {len(df)} 条记录")
        return df
    
    def build_anchor_vocab(self, anchors_df: pd.DataFrame):
        """构建主播词汇表"""
        print("构建主播词汇表...")
        anchor_set = set()
        
        # 收集所有主播名称
        for col in ['主播1', '主播2', '主播3', '主播4', '主播5', '主播6']:
            if col in anchors_df.columns:
                anchor_set.update(anchors_df[col].dropna().unique())
        
        # 移除空字符串
        anchor_set.discard('')
        
        # 创建映射：0为"无数据"，1开始为实际主播
        self.anchor_vocab = {'无数据': 0}
        self.anchor_vocab_reverse = {0: '无数据'}
        
        for idx, anchor_name in enumerate(sorted(anchor_set), start=1):
            self.anchor_vocab[str(anchor_name)] = idx
            self.anchor_vocab_reverse[idx] = str(anchor_name)
        
        print(f"✅ 主播总数（含'无数据'）: {len(self.anchor_vocab)}")
    
    def encode_anchors(self, anchors_list: List[str], max_len: int = 6) -> np.ndarray:
        """编码主播列表为固定长度向量
        
        Args:
            anchors_list: 主播名称列表
            max_len: 最大长度（默认6）
        
        Returns:
            np.ndarray: 长度为max_len的编码向量
        """
        encoded = np.zeros(max_len, dtype=int)
        
        for i, anchor in enumerate(anchors_list[:max_len]):
            if anchor and str(anchor) != '' and not pd.isna(anchor):
                encoded[i] = self.anchor_vocab.get(str(anchor), 0)
            else:
                encoded[i] = 0  # 无数据
        
        return encoded
    
    def load_text_features(self) -> Optional[pd.DataFrame]:
        """加载口播文本特征并构建索引"""
        if not os.path.exists(TEXT_FEATURES_CSV):
            print(f"⚠️  口播特征文件不存在: {TEXT_FEATURES_CSV}，将使用全零矩阵")
            self.text_index = {}
            return None
        
        try:
            df = pd.read_csv(TEXT_FEATURES_CSV, encoding='utf-8-sig')
            print(f"✅ 加载口播特征: {len(df)} 条记录")
            
            # 构建文本特征索引（一次性构建，避免重复）
            self.text_index = {}
            if '日期' in df.columns and '时间' in df.columns:
                # 使用向量化操作构建索引，避免iterrows
                dates = df['日期'].astype(str).values
                times = df['时间'].astype(str).values
                feature_cols = ['核心指令', '产品相关', '价格福利', '信任保障', '互动衔接']
                feature_values = df[feature_cols].fillna(0).values.astype(float)
                
                for i in range(len(df)):
                    key = (dates[i], times[i])
                    if key not in self.text_index:
                        self.text_index[key] = feature_values[i]
            
            print(f"✅ 构建文本特征索引: {len(self.text_index)} 个唯一键")
            return df
        except Exception as e:
            print(f"⚠️  加载口播特征失败: {e}，将使用全零矩阵")
            self.text_index = {}
            return None
    
    def load_goods_category_mapping(self) -> None:
        """加载商品ID -> 类别ID 映射（goods_id_name_mapping_with_category_v4.txt 格式：id \\t name \\t category_id）"""
        if not os.path.exists(self.goods_category_path):
            print(f"⚠️  商品类别映射文件不存在: {self.goods_category_path}，选品类别将全部为 0")
            self.goods_category_map = {}
            self.num_categories = 1
            return
        try:
            max_cat = 0
            with open(self.goods_category_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split('\t')
                    if len(parts) >= 3:
                        gid = str(parts[0]).strip()
                        cid = int(parts[2])
                        self.goods_category_map[gid] = cid
                        if cid > max_cat:
                            max_cat = cid
            self.num_categories = max_cat + 1  # 0 留给未知
            print(f"✅ 加载商品类别映射: {len(self.goods_category_map)} 条，num_categories={self.num_categories}")
        except Exception as e:
            print(f"⚠️  加载商品类别映射失败: {e}，选品类别将全部为 0")
            self.goods_category_map = {}
            self.num_categories = 1
    
    def get_text_features_at_time(self, text_df: Optional[pd.DataFrame], 
                                  date_str: str, time_str: str) -> np.ndarray:
        """获取指定时间的口播特征（5维0-1特征）
        
        Args:
            text_df: 口播特征DataFrame
            date_str: 日期字符串，格式 'YYYY-MM-DD'
            time_str: 时间字符串，格式 'HH:MM'
        
        Returns:
            np.ndarray: 5维特征向量
        """
        if text_df is None or len(text_df) == 0:
            return np.zeros(5, dtype=float)
        
        # 查找匹配的记录
        mask = (text_df['日期'] == date_str) & (text_df['时间'] == time_str)
        matched = text_df[mask]
        
        if len(matched) == 0:
            return np.zeros(5, dtype=float)
        
        # 如果有多条记录，取第一条（或可以聚合）
        row = matched.iloc[0]
        
        # 提取5个类别特征
        features = np.array([
            row.get('核心指令', 0),
            row.get('产品相关', 0),
            row.get('价格福利', 0),
            row.get('信任保障', 0),
            row.get('互动衔接', 0)
        ], dtype=float)
        
        return features
    
    def find_all_sessions(self) -> List[str]:
        """查找所有场次数据目录"""
        session_dirs = []
        date_dirs = glob.glob(os.path.join(RAW_DATA_PATH, '*'))
        for date_dir in date_dirs:
            session_dirs.extend(glob.glob(os.path.join(date_dir, '第*场')))
        return sorted(session_dirs)
    
    def load_session_data(self, session_dir: str) -> Dict[str, pd.DataFrame]:
        """加载单个场次的所有数据"""
        data = {}
        
        # 场次核心数据
        core_file = os.path.join(session_dir, '场次核心数据.csv')
        if os.path.exists(core_file):
            data['core'] = pd.read_csv(core_file)
            if 'timeline' in data['core'].columns:
                data['core']['timeline'] = pd.to_datetime(data['core']['timeline'])
                data['core'] = data['core'].sort_values('timeline').reset_index(drop=True)
        
        # 商品分钟级数据
        product_file = os.path.join(session_dir, '商品分钟级数据.csv')
        if os.path.exists(product_file):
            data['product'] = pd.read_csv(product_file)
            if 'timeline' in data['product'].columns:
                data['product']['timeline'] = pd.to_datetime(data['product']['timeline'])
                data['product'] = data['product'].sort_values('timeline').reset_index(drop=True)
        
        # 福袋数据（event数据）
        luckybag_file = os.path.join(session_dir, '福袋.csv')
        if os.path.exists(luckybag_file):
            try:
                data['luckybag'] = pd.read_csv(luckybag_file)
                if 'start_time' in data['luckybag'].columns:
                    data['luckybag']['start_time'] = pd.to_datetime(data['luckybag']['start_time'])
                if 'end_time' in data['luckybag'].columns:
                    data['luckybag']['end_time'] = pd.to_datetime(data['luckybag']['end_time'])
            except Exception:
                data['luckybag'] = pd.DataFrame()
        
        return data
    
    def extract_temporal_features(self, core_df: pd.DataFrame, product_df: pd.DataFrame,
                                  luckybag_df: pd.DataFrame, text_df: Optional[pd.DataFrame],
                                  t: int) -> np.ndarray:
        """提取5类时序特征（0到T-1历史序列）
        
        按照图片设计，包含：
        1. 每时刻用户画像
        2. 每时刻选品及特征
        3. 直播间时序数据
        4. event数据（福袋等）
        5. 口播文本(处理后的)
        
        Args:
            core_df: 场次核心数据
            product_df: 商品分钟级数据
            luckybag_df: 福袋数据
            text_df: 口播特征DataFrame
            t: 当前时刻索引
        
        Returns:
            np.ndarray: 时序特征矩阵 [feature_dim, seq_len]
        """
        # 截取历史数据 [0, t-1]
        hist_df = core_df.iloc[:t].copy()
        
        if len(hist_df) == 0:
            return np.zeros((100, 1))  # 默认特征维度，后续会根据实际计算调整
        
        T = len(hist_df)
        features = []
        
        # 1. 每时刻用户画像（21维）
        # 年龄（7维）
        age_cols = [f'all_{age}_watch' for age in ['18_24', '25_30', '31_35', '36_40', '41_45', '46_50', '50+']]
        if 'watch_user_cnt' in hist_df.columns:
            watch_cnt = hist_df['watch_user_cnt'].fillna(0).values + 1
            for col in age_cols:
                if col in hist_df.columns:
                    ratio = np.array([safe_divide(hist_df.iloc[i][col], watch_cnt[i], 0.0) for i in range(T)])
                else:
                    ratio = np.zeros(T)
                features.append(ratio.reshape(1, -1))
        else:
            for _ in range(7):
                features.append(np.zeros((1, T)))
        
        # 性别（2维）
        for col in ['all_man_watch', 'all_woman_watch']:
            if col in hist_df.columns and 'watch_user_cnt' in hist_df.columns:
                watch_cnt = hist_df['watch_user_cnt'].fillna(0).values + 1
                ratio = np.array([safe_divide(hist_df.iloc[i][col], watch_cnt[i], 0.0) for i in range(T)])
            else:
                ratio = np.zeros(T)
            features.append(ratio.reshape(1, -1))
        
        # 消费能力（5维）
        price_cols = [f'all_{price}_watch' for price in ['0_1999', '2000_3999', '4000_6999', '7000_8999', '9000+']]
        if 'watch_user_cnt' in hist_df.columns:
            watch_cnt = hist_df['watch_user_cnt'].fillna(0).values + 1
            for col in price_cols:
                if col in hist_df.columns:
                    ratio = np.array([safe_divide(hist_df.iloc[i][col], watch_cnt[i], 0.0) for i in range(T)])
                else:
                    ratio = np.zeros(T)
                features.append(ratio.reshape(1, -1))
        else:
            for _ in range(5):
                features.append(np.zeros((1, T)))
        
        # 人群标签（7维）
        tag_cols = ['town_youth', 'Z', 'exquisite_mother', 'new_white', 'deep_middle', 'city_blue', 'city_old']
        if 'watch_user_cnt' in hist_df.columns:
            watch_cnt = hist_df['watch_user_cnt'].fillna(0).values + 1
            for tag in tag_cols:
                col = f'all_{tag}_watch'
                if col in hist_df.columns:
                    ratio = np.array([safe_divide(hist_df.iloc[i][col], watch_cnt[i], 0.0) for i in range(T)])
                else:
                    ratio = np.zeros(T)
                features.append(ratio.reshape(1, -1))
        else:
            for _ in range(7):
                features.append(np.zeros((1, T)))
        
        # 2. 每时刻选品及特征（20维）
        # Top5商品ID编码（5维）- 简化处理，使用商品ID的hash值
        for i in range(1, 6):
            col = f'pro_top_{i}'
            if col in hist_df.columns:
                # 将商品ID转换为数值（简化处理）
                pro_ids = hist_df[col].fillna('').astype(str).values
                pro_encoded = np.array([hash(pid) % 10000 if pid and pid != 'nan' else 0 for pid in pro_ids], dtype=float)
            else:
                pro_encoded = np.zeros(T)
            features.append(pro_encoded.reshape(1, -1))
        
        # Top5商品支付用户数占比（5维）
        if 'live_deal_user_cnt' in hist_df.columns:
            total_pay = hist_df['live_deal_user_cnt'].fillna(0).values + 1
            for i in range(1, 6):
                col = f'all_pro_top_{i}_pay'
                if col in hist_df.columns:
                    ratio = np.array([safe_divide(hist_df.iloc[j][col], total_pay[j], 0.0) for j in range(T)])
                else:
                    ratio = np.zeros(T)
                features.append(ratio.reshape(1, -1))
        else:
            for _ in range(5):
                features.append(np.zeros((1, T)))
        
        # Top5商品观看用户数占比（5维）
        if 'watch_user_cnt' in hist_df.columns:
            watch_cnt = hist_df['watch_user_cnt'].fillna(0).values + 1
            for i in range(1, 6):
                col = f'all_pro_top_{i}_watch'
                if col in hist_df.columns:
                    ratio = np.array([safe_divide(hist_df.iloc[j][col], watch_cnt[j], 0.0) for j in range(T)])
                else:
                    ratio = np.zeros(T)
                features.append(ratio.reshape(1, -1))
        else:
            for _ in range(5):
                features.append(np.zeros((1, T)))
        
        # Top5商品GPM（5维）
        for i in range(1, 6):
            pay_col = f'all_pro_top_{i}_pay'
            watch_col = f'all_pro_top_{i}_watch'
            if pay_col in hist_df.columns and watch_col in hist_df.columns:
                gpm = np.array([
                    safe_divide(hist_df.iloc[j][pay_col] * 1000, hist_df.iloc[j][watch_col] + 1, 0.0)
                    for j in range(T)
                ])
            else:
                gpm = np.zeros(T)
            features.append(gpm.reshape(1, -1))
        
        # Top5 商品类别（5维，用于嵌入）
        for i in range(1, 6):
            col = f'pro_top_{i}'
            if col in hist_df.columns:
                pro_ids = hist_df[col].fillna('').astype(str).values
                cat_ids = np.array([self.goods_category_map.get(pid, 0) for pid in pro_ids], dtype=float)
            else:
                cat_ids = np.zeros(T)
            features.append(cat_ids.reshape(1, -1))
        
        # 3. 直播间时序数据（25维）
        # GMV相关（5维）
        if 'gmv' in hist_df.columns:
            gmv = hist_df['gmv'].fillna(0).values
            features.append(np.log(gmv + 1).reshape(1, -1))  # log(gmv)
            delta_gmv = np.diff(np.concatenate([[gmv[0]], gmv]))
            features.append(delta_gmv.reshape(1, -1))  # delta_gmv
            if 'live_second' in hist_df.columns:
                live_second = hist_df['live_second'].fillna(1).values
                gmv_rate = np.array([safe_divide(gmv[i], live_second[i], 0.0) for i in range(T)])
            else:
                gmv_rate = np.zeros(T)
            features.append(gmv_rate.reshape(1, -1))  # gmv_rate
            if 'watch_user_cnt' in hist_df.columns:
                watch_cnt = hist_df['watch_user_cnt'].fillna(0).values + 1
                arpu = np.array([safe_divide(gmv[i], watch_cnt[i], 0.0) for i in range(T)])
            else:
                arpu = np.zeros(T)
            features.append(arpu.reshape(1, -1))  # arpu
            if len(gmv) > 2:
                gmv_acc = np.zeros_like(gmv, dtype=float)
                gmv_acc[2:] = gmv[2:] - 2 * gmv[1:-1] + gmv[:-2]
            else:
                gmv_acc = np.zeros(T)
            features.append(gmv_acc.reshape(1, -1))  # gmv_acceleration
        else:
            for _ in range(5):
                features.append(np.zeros((1, T)))
        
        # 用户行为（6维）
        for col in ['watch_user_cnt', 'stay_user_cnt', 'new_fans_cnt_single', 'like_cnt', 'comment_cnt', 'share_cnt']:
            if col in hist_df.columns:
                val = hist_df[col].fillna(0).values
                features.append(val.reshape(1, -1))
            else:
                features.append(np.zeros((1, T)))
        
        # 转化效率（4维）
        for col in ['click_deal_rate', 'deal_fans_rate', 'watch_pay_ucnt_ratio', 'product_show_click_ucnt_ratio']:
            if col in hist_df.columns:
                rate = hist_df[col].fillna(0).values
                features.append(rate.reshape(1, -1))
            else:
                features.append(np.zeros((1, T)))
        
        # 流量来源（5维）
        source_cols = ['nature_scoure', 'pay_scoure', 'qianchuan_scoure', 'video_scoure', 'focus_scoure']
        for col in source_cols:
            if col in hist_df.columns:
                val = hist_df[col].fillna(0).values
                features.append(val.reshape(1, -1))
            else:
                features.append(np.zeros((1, T)))
        
        # 直播间状态（5维）
        for col in ['heat', 'stay_time_length_avg', 'new_fans_group_cnt', 'living_ranking', 'live_second']:
            if col in hist_df.columns:
                val = hist_df[col].fillna(0).values
                features.append(val.reshape(1, -1))
            else:
                features.append(np.zeros((1, T)))
        
        # 4. event数据（福袋等，12维）
        if len(luckybag_df) > 0 and 'timeline' in hist_df.columns:
            # 对每个历史时刻，检查是否有活跃的福袋
            has_luckybag = np.zeros(T, dtype=float)
            luckybag_type = np.zeros(T, dtype=float)
            luckybag_progress = np.zeros(T, dtype=float)
            participant_rate = np.zeros(T, dtype=float)
            luckybag_intensity = np.zeros(T, dtype=float)
            prize_value = np.zeros(T, dtype=float)
            targeting = np.zeros(T, dtype=float)
            frequency = np.zeros(T, dtype=float)
            event_overlap = np.zeros(T, dtype=float)
            conversion_lift = np.zeros(T, dtype=float)
            post_retention = np.zeros(T, dtype=float)
            failure_risk = np.zeros(T, dtype=float)
            
            for i in range(T):
                timeline_t = hist_df.iloc[i]['timeline']
                # 查找活跃的福袋
                if 'start_time' in luckybag_df.columns and 'end_time' in luckybag_df.columns:
                    active_luckybags = luckybag_df[
                        (luckybag_df['start_time'] <= timeline_t) & 
                        (luckybag_df['end_time'] >= timeline_t)
                    ]
                    
                    if len(active_luckybags) > 0:
                        has_luckybag[i] = 1.0
                        # 简化处理：取第一个活跃福袋的特征
                        lb = active_luckybags.iloc[0]
                        # luckybag_type
                        task_type = str(lb.get('task_type', ''))
                        if '普通' in task_type:
                            luckybag_type[i] = 1.0
                        elif '粉丝' in task_type:
                            luckybag_type[i] = 2.0
                        elif '会员' in task_type:
                            luckybag_type[i] = 3.0
                        
                        # participant_rate
                        participant_cnt = lb.get('participant_cnt', 0)
                        watch_cnt = hist_df.iloc[i].get('watch_user_cnt', 1)
                        participant_rate[i] = safe_divide(participant_cnt, watch_cnt, 0.0)
                        
                        # luckybag_intensity
                        prize_num = lb.get('prize_num', 0)
                        luckybag_intensity[i] = participant_cnt * prize_num
                        
                        # prize_value
                        prize_value[i] = float(lb.get('price', 0))
                        
                        # targeting
                        fans_limit = lb.get('fans_club_limit', '')
                        member_limit = lb.get('member_level_limit', '')
                        targeting[i] = 1.0 if (pd.notna(fans_limit) and str(fans_limit) != '') or (pd.notna(member_limit) and str(member_limit) != '') else 0.0
                        
                        # event_overlap
                        event_overlap[i] = len(active_luckybags)
                        
                        # failure_risk
                        limit_user_num = lb.get('limit_user_num', 1)
                        failure_risk[i] = safe_divide(participant_cnt, limit_user_num, 0.0)
            
            features.append(has_luckybag.reshape(1, -1))
            features.append(luckybag_type.reshape(1, -1))
            features.append(luckybag_progress.reshape(1, -1))
            features.append(participant_rate.reshape(1, -1))
            features.append(luckybag_intensity.reshape(1, -1))
            features.append(prize_value.reshape(1, -1))
            features.append(targeting.reshape(1, -1))
            features.append(frequency.reshape(1, -1))
            features.append(event_overlap.reshape(1, -1))
            features.append(conversion_lift.reshape(1, -1))
            features.append(post_retention.reshape(1, -1))
            features.append(failure_risk.reshape(1, -1))
        else:
            for _ in range(12):
                features.append(np.zeros((1, T)))
        
        # 5. 口播文本(处理后的)（5维）
        if text_df is not None and len(text_df) > 0 and 'timeline' in hist_df.columns:
            text_features = np.zeros((5, T), dtype=float)
            for i in range(T):
                timeline_t = hist_df.iloc[i]['timeline']
                # 处理numpy.datetime64类型，转换为pandas Timestamp
                if isinstance(timeline_t, np.datetime64):
                    timeline_t = pd.Timestamp(timeline_t)
                date_str = timeline_t.strftime('%Y-%m-%d')
                time_str = timeline_t.strftime('%H:%M')
                text_feat = self.get_text_features_at_time(text_df, date_str, time_str)
                text_features[:, i] = text_feat
            for j in range(5):
                features.append(text_features[j, :].reshape(1, -1))
        else:
            for _ in range(5):
                features.append(np.zeros((1, T)))
        
        # 堆叠所有特征
        X_temporal = np.concatenate(features, axis=0)  # [feature_dim, T]
        
        return X_temporal
    
    def extract_temporal_features_separate(self, core_df: pd.DataFrame, product_df: pd.DataFrame,
                                          luckybag_df: pd.DataFrame, text_df: Optional[pd.DataFrame],
                                          t: int) -> Dict[str, np.ndarray]:
        """分别提取5类时序特征（用于新模型结构）
        
        Returns:
            dict: {
                'user_profile': [21, T],
                'product_selection': [20, T],
                'livestream_data': [25, T],
                'event_data': [12, T],
                'spoken_text': [5, T]
            }
        """
        # 截取历史数据 [0, t-1] - 避免copy，直接使用视图（后续只读不写）
        if t <= 0:
            return {
                'user_profile': np.zeros((21, 1)),
                'product_selection': np.zeros((20, 1)),
                'livestream_data': np.zeros((25, 1)),
                'event_data': np.zeros((12, 1)),
                'spoken_text': np.zeros((5, 1))
            }
        
        hist_df = core_df.iloc[:t]  # 使用视图，不copy（后续只读不写）
        T = len(hist_df)
        result = {}
        
        # 预处理：将DataFrame转换为numpy数组，避免重复访问（优化：使用fillna一次性处理）
        hist_values = {}
        hist_df_filled = hist_df.fillna(0)  # 一次性填充所有NaN
        for col in hist_df.columns:
            hist_values[col] = hist_df_filled[col].values
        
        # 预计算公共值（只计算一次）
        watch_cnt = hist_values.get('watch_user_cnt', np.zeros(T)) + 1
        total_pay = hist_values.get('live_deal_user_cnt', np.zeros(T)) + 1
        
        # 1. 每时刻用户画像（21维）- 向量化优化
        user_features = []
        # 年龄（7维）
        age_cols = [f'all_{age}_watch' for age in ['18_24', '25_30', '31_35', '36_40', '41_45', '46_50', '50+']]
        for col in age_cols:
            if col in hist_values:
                col_values = hist_values[col]
                ratio = safe_divide_vectorized(col_values, watch_cnt, 0.0)
            else:
                ratio = np.zeros(T)
            user_features.append(ratio.reshape(1, -1))
        
        # 性别（2维）
        for col in ['all_man_watch', 'all_woman_watch']:
            if col in hist_values:
                col_values = hist_values[col]
                ratio = safe_divide_vectorized(col_values, watch_cnt, 0.0)
            else:
                ratio = np.zeros(T)
            user_features.append(ratio.reshape(1, -1))
        
        # 消费能力（5维）
        price_cols = [f'all_{price}_watch' for price in ['0_1999', '2000_3999', '4000_6999', '7000_8999', '9000+']]
        for col in price_cols:
            if col in hist_values:
                col_values = hist_values[col]
                ratio = safe_divide_vectorized(col_values, watch_cnt, 0.0)
            else:
                ratio = np.zeros(T)
            user_features.append(ratio.reshape(1, -1))
        
        # 人群标签（7维）
        tag_cols = ['town_youth', 'Z', 'exquisite_mother', 'new_white', 'deep_middle', 'city_blue', 'city_old']
        for tag in tag_cols:
            col = f'all_{tag}_watch'
            if col in hist_values:
                col_values = hist_values[col]
                ratio = safe_divide_vectorized(col_values, watch_cnt, 0.0)
            else:
                ratio = np.zeros(T)
            user_features.append(ratio.reshape(1, -1))
        
        result['user_profile'] = np.concatenate(user_features, axis=0)  # [21, T]
        
        # 2. 每时刻选品及特征（20维）- 向量化优化
        product_features = []
        # Top5商品ID编码（5维）- 优化：批量处理
        for i in range(1, 6):
            col = f'pro_top_{i}'
            if col in hist_values:
                pro_ids = hist_values[col]
                # 直接使用numpy数组，避免Series转换
                pro_ids_str = pro_ids.astype(str)
                # 批量hash计算（Python的hash函数无法完全向量化，但至少减少类型转换）
                pro_encoded = np.zeros(T, dtype=float)
                for j in range(T):
                    pid = pro_ids_str[j]
                    if pid and pid != 'nan' and pid != '0':
                        pro_encoded[j] = hash(pid) % 10000
            else:
                pro_encoded = np.zeros(T)
            product_features.append(pro_encoded.reshape(1, -1))
        
        # Top5商品支付用户数占比（5维）
        for i in range(1, 6):
            col = f'all_pro_top_{i}_pay'
            if col in hist_values:
                col_values = hist_values[col]
                ratio = safe_divide_vectorized(col_values, total_pay, 0.0)
            else:
                ratio = np.zeros(T)
            product_features.append(ratio.reshape(1, -1))
        
        # Top5商品观看用户数占比（5维）
        for i in range(1, 6):
            col = f'all_pro_top_{i}_watch'
            if col in hist_values:
                col_values = hist_values[col]
                ratio = safe_divide_vectorized(col_values, watch_cnt, 0.0)
            else:
                ratio = np.zeros(T)
            product_features.append(ratio.reshape(1, -1))
        
        # Top5商品GPM（5维）
        for i in range(1, 6):
            pay_col = f'all_pro_top_{i}_pay'
            watch_col = f'all_pro_top_{i}_watch'
            if pay_col in hist_values and watch_col in hist_values:
                pay_values = hist_values[pay_col]
                watch_values = hist_values[watch_col] + 1
                gpm = safe_divide_vectorized(pay_values * 1000, watch_values, 0.0)
            else:
                gpm = np.zeros(T)
            product_features.append(gpm.reshape(1, -1))
        
        # Top5 商品类别（5维，用于嵌入）
        for i in range(1, 6):
            col = f'pro_top_{i}'
            if col in hist_values:
                pro_ids = hist_values[col].astype(str)
                cat_ids = np.array([self.goods_category_map.get(str(pid), 0) for pid in pro_ids], dtype=float)
            else:
                cat_ids = np.zeros(T)
            product_features.append(cat_ids.reshape(1, -1))
        
        result['product_selection'] = np.concatenate(product_features, axis=0)  # [25, T]
        
        # 3. 直播间时序数据（25维）- 向量化优化
        livestream_features = []
        # GMV相关（5维）
        if 'gmv' in hist_values:
            gmv = hist_values['gmv']
            livestream_features.append(np.log(gmv + 1).reshape(1, -1))  # log(gmv)
            delta_gmv = np.diff(np.concatenate([[gmv[0]], gmv]))
            livestream_features.append(delta_gmv.reshape(1, -1))  # delta_gmv
            if 'live_second' in hist_values:
                live_second = hist_values['live_second']
                live_second = np.where(live_second == 0, 1, live_second)  # 避免除零
                gmv_rate = safe_divide_vectorized(gmv, live_second, 0.0)
            else:
                gmv_rate = np.zeros(T)
            livestream_features.append(gmv_rate.reshape(1, -1))  # gmv_rate
            arpu = safe_divide_vectorized(gmv, watch_cnt, 0.0)
            livestream_features.append(arpu.reshape(1, -1))  # arpu
            if len(gmv) > 2:
                gmv_acc = np.zeros_like(gmv, dtype=float)
                gmv_acc[2:] = gmv[2:] - 2 * gmv[1:-1] + gmv[:-2]
            else:
                gmv_acc = np.zeros(T)
            livestream_features.append(gmv_acc.reshape(1, -1))  # gmv_acceleration
        else:
            for _ in range(5):
                livestream_features.append(np.zeros((1, T)))
        
        # 用户行为（6维）
        for col in ['watch_user_cnt', 'stay_user_cnt', 'new_fans_cnt_single', 'like_cnt', 'comment_cnt', 'share_cnt']:
            if col in hist_values:
                val = hist_values[col]
                livestream_features.append(val.reshape(1, -1))
            else:
                livestream_features.append(np.zeros((1, T)))
        
        # 转化效率（4维）
        for col in ['click_deal_rate', 'deal_fans_rate', 'watch_pay_ucnt_ratio', 'product_show_click_ucnt_ratio']:
            if col in hist_values:
                rate = hist_values[col]
                livestream_features.append(rate.reshape(1, -1))
            else:
                livestream_features.append(np.zeros((1, T)))
        
        # 流量来源（5维）
        source_cols = ['nature_scoure', 'pay_scoure', 'qianchuan_scoure', 'video_scoure', 'focus_scoure']
        for col in source_cols:
            if col in hist_values:
                val = hist_values[col]
                livestream_features.append(val.reshape(1, -1))
            else:
                livestream_features.append(np.zeros((1, T)))
        
        # 直播间状态（5维）
        for col in ['heat', 'stay_time_length_avg', 'new_fans_group_cnt', 'living_ranking', 'live_second']:
            if col in hist_values:
                val = hist_values[col]
                livestream_features.append(val.reshape(1, -1))
            else:
                livestream_features.append(np.zeros((1, T)))
        
        result['livestream_data'] = np.concatenate(livestream_features, axis=0)  # [25, T]
        
        # 4. event数据（福袋等，12维）- 优化：预构建索引
        event_features = []
        if len(luckybag_df) > 0 and 'timeline' in hist_df.columns:
            # 预构建时刻时间索引
            timelines = hist_df['timeline'].values
            
            # 初始化数组
            has_luckybag = np.zeros(T, dtype=float)
            luckybag_type = np.zeros(T, dtype=float)
            participant_rate = np.zeros(T, dtype=float)
            luckybag_intensity = np.zeros(T, dtype=float)
            prize_value = np.zeros(T, dtype=float)
            targeting = np.zeros(T, dtype=float)
            event_overlap = np.zeros(T, dtype=float)
            failure_risk = np.zeros(T, dtype=float)
            
            if 'start_time' in luckybag_df.columns and 'end_time' in luckybag_df.columns:
                # 预提取福袋数据为numpy数组，避免重复访问DataFrame
                start_times = luckybag_df['start_time'].values
                end_times = luckybag_df['end_time'].values
                task_types = luckybag_df.get('task_type', pd.Series([''] * len(luckybag_df))).astype(str).values
                participant_cnts = luckybag_df.get('participant_cnt', pd.Series([0] * len(luckybag_df))).fillna(0).values
                prize_nums = luckybag_df.get('prize_num', pd.Series([0] * len(luckybag_df))).fillna(0).values
                prices = luckybag_df.get('price', pd.Series([0] * len(luckybag_df))).fillna(0).astype(float).values
                fans_limits = luckybag_df.get('fans_club_limit', pd.Series([''] * len(luckybag_df))).astype(str).values
                member_limits = luckybag_df.get('member_level_limit', pd.Series([''] * len(luckybag_df))).astype(str).values
                limit_user_nums = luckybag_df.get('limit_user_num', pd.Series([1] * len(luckybag_df))).fillna(1).values
                
                # 对每个时刻，向量化查找活跃福袋
                for i in range(T):
                    timeline_t = timelines[i]
                    # 向量化查找活跃福袋
                    active_mask = (start_times <= timeline_t) & (end_times >= timeline_t)
                    active_indices = np.where(active_mask)[0]
                    
                    if len(active_indices) > 0:
                        has_luckybag[i] = 1.0
                        # 取第一个活跃福袋
                        idx = active_indices[0]
                        
                        # 处理任务类型
                        task_type = task_types[idx]
                        if '普通' in task_type:
                            luckybag_type[i] = 1.0
                        elif '粉丝' in task_type:
                            luckybag_type[i] = 2.0
                        elif '会员' in task_type:
                            luckybag_type[i] = 3.0
                        
                        # 参与率
                        participant_cnt = participant_cnts[idx]
                        watch_cnt_val = watch_cnt[i] - 1  # watch_cnt已经+1了，需要减回来
                        participant_rate[i] = participant_cnt / max(watch_cnt_val, 1.0)
                        
                        # 福袋强度
                        luckybag_intensity[i] = participant_cnt * prize_nums[idx]
                        
                        # 奖品价值
                        prize_value[i] = prices[idx]
                        
                        # 定向
                        fans_limit = fans_limits[idx]
                        member_limit = member_limits[idx]
                        targeting[i] = 1.0 if (fans_limit and fans_limit != '') or (member_limit and member_limit != '') else 0.0
                        
                        # 事件重叠
                        event_overlap[i] = len(active_indices)
                        
                        # 失败风险
                        limit_user_num = limit_user_nums[idx]
                        failure_risk[i] = participant_cnt / max(limit_user_num, 1.0)
            
            event_features.append(has_luckybag.reshape(1, -1))
            event_features.append(luckybag_type.reshape(1, -1))
            event_features.append(np.zeros((1, T)))  # luckybag_progress
            event_features.append(participant_rate.reshape(1, -1))
            event_features.append(luckybag_intensity.reshape(1, -1))
            event_features.append(prize_value.reshape(1, -1))
            event_features.append(targeting.reshape(1, -1))
            event_features.append(np.zeros((1, T)))  # frequency
            event_features.append(event_overlap.reshape(1, -1))
            event_features.append(np.zeros((1, T)))  # conversion_lift
            event_features.append(np.zeros((1, T)))  # post_retention
            event_features.append(failure_risk.reshape(1, -1))
        else:
            for _ in range(12):
                event_features.append(np.zeros((1, T)))
        
        result['event_data'] = np.concatenate(event_features, axis=0)  # [12, T]
        # 事件数据尺度统一：大数值维 log(1+x)，再按维 min-max 到 [0,1]，便于 OMVD/ActivePatchFilter 多维均衡
        _ed = result['event_data']
        _eps = 1e-8
        for _d in [4, 5, 8]:  # luckybag_intensity, prize_value, event_overlap
            _ed[_d, :] = np.log1p(np.maximum(_ed[_d, :], 0.0))
        for _d in range(_ed.shape[0]):
            _x = _ed[_d, :]
            _lo, _hi = _x.min(), _x.max()
            if _hi > _lo:
                _ed[_d, :] = (_x - _lo) / (_hi - _lo + _eps)

        # 5. 口播文本(处理后的)（5维）- 优化：使用预构建的索引
        text_features_list = []
        if self.text_index is not None and len(self.text_index) > 0 and 'timeline' in hist_df.columns:
            # 批量查找特征（使用类级别的索引）
            text_features = np.zeros((5, T), dtype=float)
            timelines = hist_df['timeline'].values
            
            # 批量转换时间格式（优化：使用pandas的dt访问器批量处理）
            if T > 0:
                # 转换为pandas Series以使用dt访问器（批量操作）
                timeline_series = pd.Series(timelines)
                dates = timeline_series.dt.strftime('%Y-%m-%d').values
                times = timeline_series.dt.strftime('%H:%M').values
                
                # 批量查找
                for i in range(T):
                    key = (dates[i], times[i])
                    if key in self.text_index:
                        text_features[:, i] = self.text_index[key]
            
            for j in range(5):
                text_features_list.append(text_features[j, :].reshape(1, -1))
        else:
            for _ in range(5):
                text_features_list.append(np.zeros((1, T)))
        
        result['spoken_text'] = np.concatenate(text_features_list, axis=0)  # [5, T]
        
        return result
    
    def extract_product_features_at_t(self, core_df: pd.DataFrame, product_df: pd.DataFrame, t: int) -> np.ndarray:
        """提取T时刻的商品A特征（21维，含1维类别用于嵌入）
        
        Args:
            core_df: 场次核心数据
            product_df: 商品分钟级数据
            t: 当前时刻索引
        
        Returns:
            np.ndarray: 商品特征向量（21维）
        """
        features = np.zeros(21, dtype=float)
        
        if t >= len(core_df):
            return features
        
        row_t = core_df.iloc[t]
        
        # 商品ID（简化处理）
        goods_id = str(row_t.get('pro_top_1', '')) if 'pro_top_1' in row_t.index else ''
        goods_encoded = hash(goods_id) % 10000 if goods_id and goods_id != 'nan' else 0
        features[0] = float(goods_encoded)
        
        # 商品价格（从product_df获取，简化处理）
        goods_price = 0.0
        goods_gpm = 0.0
        goods_click_rate = 0.0
        goods_stock = 1000.0
        goods_explain_cnt = 0.0
        goods_refund_rate = 0.03
        
        if len(product_df) > 0 and 'goods_id' in product_df.columns and goods_id:
            try:
                # 查找该时刻的商品数据
                if 'timeline' in product_df.columns:
                    timeline_t = row_t.get('timeline')
                    if timeline_t is not None:
                        product_at_t = product_df[
                            (product_df['goods_id'].astype(str) == goods_id) & 
                            (product_df['timeline'] <= timeline_t)
                        ]
                    else:
                        product_at_t = product_df[product_df['goods_id'].astype(str) == goods_id]
                else:
                    product_at_t = product_df[product_df['goods_id'].astype(str) == goods_id]
                
                if len(product_at_t) > 0:
                    product_row = product_at_t.iloc[-1]  # 取最新的记录
                    if 'market_price' in product_row.index:
                        goods_price = float(product_row['market_price']) if not pd.isna(product_row['market_price']) else 0.0
                    if 'gpm' in product_row.index:
                        goods_gpm = float(product_row['gpm']) if not pd.isna(product_row['gpm']) else 0.0
                    if 'goods_click_rate' in product_row.index:
                        goods_click_rate = float(product_row['goods_click_rate']) if not pd.isna(product_row['goods_click_rate']) else 0.0
                    if 'stock_cnt' in product_row.index:
                        goods_stock = float(product_row['stock_cnt']) if not pd.isna(product_row['stock_cnt']) else 1000.0
                    if 'explain_cnt' in product_row.index:
                        goods_explain_cnt = float(product_row['explain_cnt']) if not pd.isna(product_row['explain_cnt']) else 0.0
            except Exception:
                pass
        
        # 商品支付占比
        goods_pay_ratio = 0.0
        if 'live_deal_user_cnt' in row_t.index:
            total_pay = row_t.get('live_deal_user_cnt', 0) + 1
            pay_col = 'all_pro_top_1_pay' if 'all_pro_top_1_pay' in row_t.index else None
            if pay_col:
                goods_pay_ratio = safe_divide(row_t[pay_col], total_pay, 0.0)
        
        # 商品观看占比
        goods_watch_ratio = 0.0
        if 'watch_user_cnt' in row_t.index:
            watch_cnt = row_t.get('watch_user_cnt', 0) + 1
            watch_col = 'all_pro_top_1_watch' if 'all_pro_top_1_watch' in row_t.index else None
            if watch_col:
                goods_watch_ratio = safe_divide(row_t[watch_col], watch_cnt, 0.0)
        
        # 存储商品特征
        features[0] = float(goods_encoded)
        features[1] = np.log(goods_price + 1) if goods_price > 0 else 0.0
        features[2] = goods_gpm
        features[3] = goods_click_rate
        features[4] = goods_pay_ratio
        features[5] = goods_watch_ratio
        features[6] = goods_stock
        features[7] = goods_explain_cnt
        features[8] = goods_refund_rate
        # 主推商品类别（第10维，用于嵌入）
        features[9] = float(self.goods_category_map.get(goods_id, 0))
        # features[10:21] 已是 0
        
        return features
    
    def extract_static_features_temporal(self, core_df: pd.DataFrame, product_df: pd.DataFrame,
                                         global_features: np.ndarray, t: int) -> np.ndarray:
        """提取3类静态特征（按时序存储）
        
        按照图片设计，包含：
        1. T时刻商品A的特征（按时序存储）
        2. T时刻其他context（按时序存储）
        3. 全局特征（按时序存储，每个时间步都相同）
        
        Args:
            core_df: 场次核心数据
            product_df: 商品分钟级数据
            global_features: 全局静态特征向量
            t: 当前时刻索引
        
        Returns:
            np.ndarray: 静态特征矩阵 [feature_dim, seq_len]，seq_len = t
        """
        # 截取历史数据 [0, t-1]
        hist_df = core_df.iloc[:t].copy()
        
        if len(hist_df) == 0:
            return np.zeros((50, 1))  # 默认特征维度
        
        T = len(hist_df)
        features = []
        
        # 1. T时刻商品A的特征（按时序存储，20维）
        # 初始化商品特征数组
        goods_features = np.zeros((20, T), dtype=float)
        
        # 获取每个时刻的商品（简化：使用Top1商品）
        for i in range(T):
            row_t = hist_df.iloc[i]
            # 商品ID（简化处理）
            goods_id = str(row_t.get('pro_top_1', '')) if 'pro_top_1' in row_t.index else ''
            goods_encoded = hash(goods_id) % 10000 if goods_id and goods_id != 'nan' else 0
            
            # 商品价格（从product_df获取，简化处理）
            goods_price = 0.0
            goods_gpm = 0.0
            goods_click_rate = 0.0
            goods_pay_ratio = 0.0
            goods_stock = 1000.0
            goods_explain_cnt = 0.0
            goods_refund_rate = 0.03
            
            if len(product_df) > 0 and 'goods_id' in product_df.columns and goods_id:
                try:
                    # 查找该时刻的商品数据
                    if 'timeline' in product_df.columns:
                        timeline_t = row_t.get('timeline')
                        if timeline_t is not None:
                            product_at_t = product_df[
                                (product_df['goods_id'].astype(str) == goods_id) & 
                                (product_df['timeline'] <= timeline_t)
                            ]
                        else:
                            product_at_t = product_df[product_df['goods_id'].astype(str) == goods_id]
                    else:
                        product_at_t = product_df[product_df['goods_id'].astype(str) == goods_id]
                    
                    if len(product_at_t) > 0:
                        product_row = product_at_t.iloc[-1]  # 取最新的记录
                        if 'market_price' in product_row.index:
                            goods_price = float(product_row['market_price']) if not pd.isna(product_row['market_price']) else 0.0
                        if 'gpm' in product_row.index:
                            goods_gpm = float(product_row['gpm']) if not pd.isna(product_row['gpm']) else 0.0
                        if 'goods_click_rate' in product_row.index:
                            goods_click_rate = float(product_row['goods_click_rate']) if not pd.isna(product_row['goods_click_rate']) else 0.0
                        if 'stock_cnt' in product_row.index:
                            goods_stock = float(product_row['stock_cnt']) if not pd.isna(product_row['stock_cnt']) else 1000.0
                        if 'explain_cnt' in product_row.index:
                            goods_explain_cnt = float(product_row['explain_cnt']) if not pd.isna(product_row['explain_cnt']) else 0.0
                except Exception:
                    pass
            
            # 商品支付占比
            if 'live_deal_user_cnt' in row_t.index:
                total_pay = row_t.get('live_deal_user_cnt', 0) + 1
                pay_col = 'all_pro_top_1_pay' if 'all_pro_top_1_pay' in row_t.index else None
                if pay_col:
                    goods_pay_ratio = safe_divide(row_t[pay_col], total_pay, 0.0)
            
            # 商品观看占比
            goods_watch_ratio = 0.0
            if 'watch_user_cnt' in row_t.index:
                watch_cnt = row_t.get('watch_user_cnt', 0) + 1
                watch_col = 'all_pro_top_1_watch' if 'all_pro_top_1_watch' in row_t.index else None
                if watch_col:
                    goods_watch_ratio = safe_divide(row_t[watch_col], watch_cnt, 0.0)
            
            # 存储当前时刻的商品特征
            goods_features[0, i] = float(goods_encoded)
            goods_features[1, i] = np.log(goods_price + 1) if goods_price > 0 else 0.0
            goods_features[2, i] = goods_gpm
            goods_features[3, i] = goods_click_rate
            goods_features[4, i] = goods_pay_ratio
            goods_features[5, i] = goods_watch_ratio
            goods_features[6, i] = goods_stock
            goods_features[7, i] = goods_explain_cnt
            goods_features[8, i] = goods_refund_rate
        
        # 添加其他商品特征（简化处理，用0填充）
        for j in range(9, 20):
            goods_features[j, :] = np.zeros(T)
        
        # 将商品特征添加到features列表
        for j in range(20):
            features.append(goods_features[j, :].reshape(1, -1))
        
        # 2. T时刻其他context（按时序存储，15维）
        # 直播间状态快照
        context_cols = ['live_second', 'heat', 'stay_user_cnt', 'watch_user_cnt', 
                       'click_deal_rate', 'deal_fans_rate', 'watch_pay_ucnt_ratio',
                       'stay_time_length_avg', 'new_fans_group_cnt', 'gmv',
                       'living_ranking', 'share_cnt', 'like_cnt', 'comment_cnt', 'new_fans_cnt_single']
        for col in context_cols:
            if col in hist_df.columns:
                val = hist_df[col].fillna(0).values
                features.append(val.reshape(1, -1))
            else:
                features.append(np.zeros((1, T)))
        
        # 3. 全局特征（按时序存储，每个时间步都相同，20维）
        # 全局特征在每个时间步都重复
        global_temporal = np.tile(global_features.reshape(-1, 1), (1, T))  # [global_dim, T]
        # 将全局特征拆分成多个特征向量
        for j in range(global_temporal.shape[0]):
            features.append(global_temporal[j, :].reshape(1, -1))
        
        # 堆叠所有特征
        X_static_temporal = np.concatenate(features, axis=0)  # [feature_dim, T]
        
        return X_static_temporal
    
    def extract_global_static_features(self, session_dir: str, core_df: pd.DataFrame,
                                       anchors_df: pd.DataFrame) -> np.ndarray:
        """提取全局静态特征（1类）
        
        场次级别的静态特征，包括：
        - 主播编码（6维）
        - 是否周末（1维）
        - 是否节假日（1维）
        - 开播时段（4维：早场/午场/晚场/夜场）
        - 是否黄金时段（1维）
        - 其他全局特征（7维）
        
        Args:
            session_dir: 场次目录路径
            core_df: 场次核心数据（用于获取开播时间）
            anchors_df: 主播信息DataFrame
        
        Returns:
            np.ndarray: 全局静态特征向量（20维）
        """
        features = []
        
        # 从session_dir提取日期和场次信息
        parts = session_dir.split('/')
        date_part = None
        session_part = None
        
        for part in parts:
            if '_' in part and part.replace('_', '').isdigit():
                date_part = part
            elif '场' in part:
                session_part = part
        
        # 1. 主播编码（6维）
        anchor_encoding = np.zeros(6, dtype=int)
        
        if date_part and session_part and len(anchors_df) > 0:
            try:
                date_parts = date_part.split('_')
                if len(date_parts) == 3:
                    year, month, day = int(date_parts[0]), int(date_parts[1]), int(date_parts[2])
                    date_str = f"{year}-{month:02d}-{day:02d}"
                    
                    import re
                    match = re.search(r'第(\d+)场', session_part)
                    if match:
                        session_num = int(match.group(1))
                        mask = (anchors_df['日期'] == date_str) & (anchors_df['场次编号'] == session_num)
                        matched = anchors_df[mask]
                        
                        if len(matched) > 0:
                            row = matched.iloc[0]
                            anchors_list = []
                            for col in ['主播1', '主播2', '主播3', '主播4', '主播5', '主播6']:
                                if col in row.index:
                                    anchor = row[col]
                                    if anchor and str(anchor) != '' and not pd.isna(anchor):
                                        anchors_list.append(str(anchor))
                            anchor_encoding = self.encode_anchors(anchors_list, max_len=6)
            except Exception as e:
                pass
        
        features.extend(anchor_encoding.tolist())
        
        # 2. 是否周末（1维）
        if date_part:
            try:
                date_parts = date_part.split('_')
                if len(date_parts) == 3:
                    year, month, day = int(date_parts[0]), int(date_parts[1]), int(date_parts[2])
                    from datetime import datetime
                    date_obj = datetime(year, month, day)
                    is_weekend = 1.0 if date_obj.weekday() >= 5 else 0.0  # 周六、周日
                else:
                    is_weekend = 0.0
            except Exception:
                is_weekend = 0.0
        else:
            is_weekend = 0.0
        features.append(is_weekend)
        
        # 3. 是否节假日（1维）- 简化处理，暂时设为0
        is_holiday = 0.0
        features.append(is_holiday)
        
        # 4. 开播时段（4维：早场/午场/晚场/夜场）
        start_time_slot = np.zeros(4, dtype=float)
        if len(core_df) > 0 and 'timeline' in core_df.columns:
            try:
                start_time = pd.to_datetime(core_df.iloc[0]['timeline'])
                hour = start_time.hour
                if 6 <= hour < 12:
                    start_time_slot[0] = 1.0  # 早场
                elif 12 <= hour < 18:
                    start_time_slot[1] = 1.0  # 午场
                elif 18 <= hour < 22:
                    start_time_slot[2] = 1.0  # 晚场
                else:
                    start_time_slot[3] = 1.0  # 夜场
            except Exception:
                pass
        features.extend(start_time_slot.tolist())
        
        # 5. 是否黄金时段（1维）- 19-22点
        is_prime_time = 0.0
        if len(core_df) > 0 and 'timeline' in core_df.columns:
            try:
                start_time = pd.to_datetime(core_df.iloc[0]['timeline'])
                hour = start_time.hour
                is_prime_time = 1.0 if 19 <= hour <= 22 else 0.0
            except Exception:
                pass
        features.append(is_prime_time)
        
        # 6. 其他全局特征（7维）
        # 场次编号、日期特征等
        if date_part:
            try:
                date_parts = date_part.split('_')
                if len(date_parts) == 3:
                    year, month, day = int(date_parts[0]), int(date_parts[1]), int(date_parts[2])
                    # 月份（归一化到0-1）
                    features.append(month / 12.0)
                    # 日期（归一化到0-1）
                    features.append(day / 31.0)
                    # 星期几（归一化到0-1）
                    from datetime import datetime
                    date_obj = datetime(year, month, day)
                    features.append(date_obj.weekday() / 6.0)
                else:
                    features.extend([0.0, 0.0, 0.0])
            except Exception:
                features.extend([0.0, 0.0, 0.0])
        else:
            features.extend([0.0, 0.0, 0.0])
        
        # 场次编号（如果有）
        if session_part:
            try:
                import re
                match = re.search(r'第(\d+)场', session_part)
                if match:
                    session_num = int(match.group(1))
                    features.append(session_num / 10.0)  # 归一化
                else:
                    features.append(0.0)
            except Exception:
                features.append(0.0)
        else:
            features.append(0.0)
        
        # 场次时长（预估，从core_df获取）
        if len(core_df) > 0:
            duration_seconds = 0.0
            if 'live_duration' in core_df.columns:
                duration = core_df.iloc[-1].get('live_duration', 0)
                if pd.isna(duration):
                    duration_seconds = 0.0
                else:
                    # 尝试解析时间字符串格式（如"18小时30分钟"）
                    try:
                        if isinstance(duration, str):
                            # 解析"X小时Y分钟"格式
                            hours = 0
                            minutes = 0
                            hour_match = re.search(r'(\d+)小时', duration)
                            minute_match = re.search(r'(\d+)分钟', duration)
                            if hour_match:
                                hours = int(hour_match.group(1))
                            if minute_match:
                                minutes = int(minute_match.group(1))
                            duration_seconds = hours * 3600 + minutes * 60
                        else:
                            # 如果是数字，假设单位是秒
                            duration_seconds = float(duration)
                    except (ValueError, AttributeError):
                        duration_seconds = 0.0
                features.append(duration_seconds / 14400.0)  # 归一化（假设最大4小时）
            else:
                # 如果没有live_duration，使用live_second估算
                if 'live_second' in core_df.columns:
                    last_second = core_df.iloc[-1].get('live_second', 0)
                    if pd.isna(last_second):
                        last_second = 0
                    features.append(float(last_second) / 14400.0)
                else:
                    features.append(0.0)
        else:
            features.append(0.0)
        
        # 添加年份特征（归一化）
        if date_part:
            try:
                date_parts = date_part.split('_')
                if len(date_parts) == 3:
                    year = int(date_parts[0])
                    features.append((year - 2020) / 10.0)  # 归一化（假设2020-2030）
                else:
                    features.append(0.0)
            except Exception:
                features.append(0.0)
        else:
            features.append(0.0)
        
        # 确保正好20维
        if len(features) < 20:
            # 填充到20维
            features.extend([0.0] * (20 - len(features)))
        elif len(features) > 20:
            # 截断到20维
            features = features[:20]
        
        return np.array(features, dtype=float)
    
    def compute_target(self, core_df: pd.DataFrame, t: int, multi_step: bool = False) -> Optional[float]:
        """计算预测目标
        
        单步预测（multi_step=False）：直接预测 delta_gmv_{t+1}（经过窗口平滑）
        多步预测（multi_step=True）：预测 [gmv_{t+1}-gmv_t, gmv_{t+3}-gmv_t, gmv_{t+5}-gmv_t, gmv_{t+10}-gmv_t]
                                     使用平滑后的 delta_gmv 累计计算
        
        其中 delta_gmv_{t} = gmv_{t} - gmv_{t-1}（瞬时增量）
        由于 gmv 是累计值，gmv_{t+step} - gmv_t = delta_gmv_{t+1} + ... + delta_gmv_{t+step}（累计增量）
        为了与单步预测保持一致，先对 delta_gmv 进行窗口平滑，再累计求和
        
        Args:
            core_df: 场次核心数据
            t: 当前时刻索引
            multi_step: 是否进行多步预测，默认False（单步预测）
        
        Returns:
            float 或 np.ndarray: 
                - 单步预测：返回 delta_gmv_{t+1}（平滑后）的标量值
                - 多步预测：返回 [gmv_{t+1}-gmv_t, gmv_{t+3}-gmv_t, gmv_{t+5}-gmv_t, gmv_{t+10}-gmv_t] 的数组
                  （使用平滑后的 delta_gmv 累计计算）
                如果无法计算则返回None
        """
        if 'gmv' not in core_df.columns:
            return None
        
        gmv_values = core_df['gmv'].fillna(0).values
        gmv_t = gmv_values[t] if t < len(gmv_values) else None
        
        if gmv_t is None:
            return None
        
        if not multi_step:
            # 单步预测：直接预测 delta_gmv_{t+1}（平滑后）
            # 需要t+1时刻的数据，所以需要t+2个时刻
            if t + 2 >= len(core_df) or t < 1:
                return None
            
            # 计算所有时刻的delta_gmv（从t=1开始，因为t=0时没有前一个时刻）
            # 需要到t+1时刻，所以需要t+2个gmv值
            gmv_for_delta = gmv_values[:t+2]  # [gmv[0], gmv[1], ..., gmv[t+1]]
            
            # 计算增量：delta_gmv[i] = gmv[i] - gmv[i-1]
            # delta_gmv[0] 对应 t=1时刻的增量 (gmv[1] - gmv[0])
            # delta_gmv[t] 对应 t+1时刻的增量 (gmv[t+1] - gmv[t])
            delta_gmv = np.diff(gmv_for_delta)
            
            # 步骤2：滑动窗口平滑（对原始 delta_gmv 进行平滑）
            delta_gmv_smooth = rolling_mean(delta_gmv, self.window_size)
            
            # 返回 t+1 时刻的平滑增量（原始值，未 log 变换）
            # 注意：log 变换将在数据加载时进行（train.py 的 __getitem__ 方法中）
            # 流程：原始 delta_gmv -> 滑动窗口平滑 -> (存储) -> 数据加载时：log1p -> 归一化
            if t < len(delta_gmv_smooth):
                delta_t_plus_1 = delta_gmv_smooth[t]  # t+1时刻的平滑增量（原始值）
                # 限制范围，避免极端值
                delta_t_plus_1 = np.clip(delta_t_plus_1, -1e6, 1e6)
                return float(delta_t_plus_1)
            
            return None
        else:
            # 多步预测：预测未来多个时间点的 gmv 与 t 时刻 gmv 的差值（使用平滑后的 delta_gmv）
            # 预测时间点：t+1, t+3, t+5, t+10 分钟
            # 由于 gmv 是累计值，gmv_{t+step} - gmv_t = delta_gmv_{t+1} + ... + delta_gmv_{t+step}
            # 为了与单步预测保持一致，先对 delta_gmv 进行平滑，再累计求和
            
            future_steps = [1, 3, 5, 10]
            max_step = max(future_steps)  # 10
            
            # 需要到 t+max_step 时刻的数据
            if t + max_step >= len(gmv_values) or t < 1:
                return None
            
            # 计算所有时刻的 delta_gmv（从 t=1 开始，需要到 t+max_step）
            # 需要 t+max_step+1 个 gmv 值来计算到 t+max_step 的增量
            gmv_for_delta = gmv_values[:t+max_step+1]  # [gmv[0], gmv[1], ..., gmv[t+max_step]]
            
            # 计算增量：delta_gmv[i] = gmv[i] - gmv[i-1]
            # delta_gmv[0] 对应 t=1 时刻的增量 (gmv[1] - gmv[0])
            # delta_gmv[t-1] 对应 t 时刻的增量 (gmv[t] - gmv[t-1])
            # delta_gmv[t] 对应 t+1 时刻的增量 (gmv[t+1] - gmv[t])
            # ...
            # delta_gmv[t+max_step-1] 对应 t+max_step 时刻的增量
            delta_gmv = np.diff(gmv_for_delta)
            
            # 步骤2：滑动窗口平滑（对原始 delta_gmv 进行平滑，与单步预测保持一致）
            delta_gmv_smooth = rolling_mean(delta_gmv, self.window_size)
            
            # 步骤3：计算累计增量（使用平滑后的 delta_gmv）
            # 注意：返回的是平滑后的累计增量（原始值，未 log 变换）
            # log 变换将在数据加载时进行（train.py 的 __getitem__ 方法中）
            targets = []
            for step in future_steps:
                # 累计从 t+1 到 t+step 的平滑增量
                # delta_gmv_smooth 的索引：
                #   索引 t-1 对应 t 时刻的增量（不需要）
                #   索引 t 对应 t+1 时刻的增量（需要）
                #   索引 t+step-1 对应 t+step 时刻的增量（需要）
                # 所以需要累计索引 [t, t+step-1] 的平滑增量
                if t + step - 1 >= len(delta_gmv_smooth):
                    return None
                
                # 累计从 t 到 t+step-1 的平滑增量（对应 t+1 到 t+step 时刻的增量）
                cumulative = np.sum(delta_gmv_smooth[t:t+step])
                targets.append(float(cumulative))
            
            return np.array(targets, dtype=np.float32)
    
    def compute_target_stats(self, core_df: pd.DataFrame, t: int, multi_step: bool = False) -> dict:
        """
        计算目标值的实例归一化统计量
        
        Args:
            core_df: 场次核心数据
            t: 当前时刻索引
            multi_step: 是否是多步预测，默认False
        
        Returns:
            dict: 包含 'mean' 和 'std' 的字典，用于实例归一化
        """
        if 'gmv' not in core_df.columns or t < 1:
            return {'mean': 0.0, 'std': 1.0, 'mean_log': 0.0, 'std_log': 1.0}
        
        gmv_values = core_df['gmv'].fillna(0).values
        
        if not multi_step:
            # 单步预测：使用历史 delta_gmv 的统计量
            # 重要：只使用 [0, t-1] 的数据（不包括 t 时刻），因为 t 时刻的 gmv 在推理时是未知的
            # 这与输入特征的时间范围保持一致（输入特征也是 [0, t-1]）
            if t < 1:
                return {'mean': 0.0, 'std': 1.0, 'mean_log': 0.0, 'std_log': 1.0}
            
            # 使用历史数据 [0, t-1] 计算 delta_gmv（不包括 t 时刻）
            gmv_for_stats = gmv_values[:t]  # [gmv[0], gmv[1], ..., gmv[t-1]]
            
            if len(gmv_for_stats) < 2:
                return {'mean': 0.0, 'std': 1.0, 'mean_log': 0.0, 'std_log': 1.0}
            
            # 步骤1：计算历史 delta_gmv
            delta_gmv = np.diff(gmv_for_stats)  # [delta_gmv_1, delta_gmv_2, ..., delta_gmv_{t-1}]
            
            # 步骤2：滑动窗口平滑（对原始 delta_gmv 进行平滑）
            delta_gmv_smooth = rolling_mean(delta_gmv, self.window_size)
            
            if len(delta_gmv_smooth) == 0:
                return {'mean': 0.0, 'std': 1.0, 'mean_log': 0.0, 'std_log': 1.0}
            
            # 步骤3：对平滑后的值加一，然后取对数：log(1 + delta_gmv_smooth)
            # 注意：如果 delta_gmv_smooth < -1，log1p 会返回 NaN，需要先 clip
            eps_small = 1e-6
            delta_gmv_smooth_clipped = np.clip(delta_gmv_smooth, -1 + eps_small, None)
            delta_gmv_smooth_log = np.log1p(delta_gmv_smooth_clipped)  # log(1+x)
            
            # 检查并过滤 NaN 和 Inf 值
            valid_mask = np.isfinite(delta_gmv_smooth_log)
            if valid_mask.sum() == 0:
                return {'mean': 0.0, 'std': 1.0, 'mean_log': 0.0, 'std_log': 1.0}
            delta_gmv_smooth_log = delta_gmv_smooth_log[valid_mask]
            
            # 步骤4：计算均值和标准差
            # 原始值（平滑后但未 log 变换）
            mean = np.mean(delta_gmv_smooth[valid_mask])
            std = np.std(delta_gmv_smooth[valid_mask])
            
            # log 变换后的统计量（用于归一化）
            mean_log = np.mean(delta_gmv_smooth_log)
            std_log = np.std(delta_gmv_smooth_log)
        else:
            # 多步预测：使用历史累计增量的统计量
            # 需要计算历史多个时间点的累计增量
            future_steps = [1, 3, 5, 10]
            max_step = max(future_steps)  # 10
            
            if t + max_step >= len(gmv_values) or t < 1:
                return {'mean': 0.0, 'std': 1.0, 'mean_log': 0.0, 'std_log': 1.0}
            
            # 计算历史累计增量（从历史时刻开始）
            historical_cumulative = []
            # 从 min_t 开始，计算每个历史时刻的累计增量
            start_t = max(1, t - 20)  # 使用最近20个时刻的历史数据
            for hist_t in range(start_t, t):
                # 计算 hist_t 时刻的累计增量（类似多步预测的计算方式）
                # 重要：确保 hist_t + max_step < t（严格小于），因为 t 时刻的 gmv 在推理时是未知的
                # 这与输入特征的时间范围保持一致（输入特征也是 [0, t-1]）
                if hist_t + max_step >= t:
                    # 如果这个历史时刻的累计增量计算需要用到 t 时刻或未来数据，跳过
                    continue
                
                # 只使用到 hist_t + max_step 的数据（严格小于 t）
                # 由于已经检查了 hist_t + max_step < t，所以这里不会用到 t 时刻的数据
                gmv_for_delta = gmv_values[:hist_t+max_step+1]
                
                if len(gmv_for_delta) < hist_t + max_step + 1:
                    continue
                
                # 步骤1：计算 delta_gmv
                delta_gmv = np.diff(gmv_for_delta)
                
                # 步骤2：滑动窗口平滑
                delta_gmv_smooth = rolling_mean(delta_gmv, self.window_size)
                
                if len(delta_gmv_smooth) < hist_t + max_step:
                    continue
                
                # 计算每个步长的累计增量（累计平滑后的 delta_gmv）
                for step in future_steps:
                    # 再次检查：确保 hist_t + step < t（严格小于，因为 t 时刻的 gmv 在推理时是未知的）
                    if hist_t + step >= t:
                        continue  # 跳过需要 t 时刻或未来数据的步长
                    
                    if hist_t + step - 1 < len(delta_gmv_smooth):
                        # 累计平滑后的 delta_gmv
                        cumulative = np.sum(delta_gmv_smooth[hist_t:hist_t+step])
                        historical_cumulative.append(cumulative)
            
            if len(historical_cumulative) == 0:
                return {'mean': 0.0, 'std': 1.0, 'mean_log': 0.0, 'std_log': 1.0}
            
            historical_cumulative = np.array(historical_cumulative)
            
            # 步骤3：对平滑后的累计增量加一，然后取对数：log(1 + cumulative_smooth)
            eps_small = 1e-6
            historical_cumulative_clipped = np.clip(historical_cumulative, -1 + eps_small, None)
            historical_cumulative_log = np.log1p(historical_cumulative_clipped)  # log(1+x)
            
            # 检查并过滤 NaN 和 Inf 值
            valid_mask = np.isfinite(historical_cumulative_log)
            if valid_mask.sum() == 0:
                return {'mean': 0.0, 'std': 1.0, 'mean_log': 0.0, 'std_log': 1.0}
            historical_cumulative_log = historical_cumulative_log[valid_mask]
            
            # 步骤4：计算均值和标准差
            # 原始值（平滑后的累计增量，未 log 变换）
            mean = np.mean(historical_cumulative[valid_mask])
            std = np.std(historical_cumulative[valid_mask])
            
            # log 变换后的统计量（用于归一化）
            mean_log = np.mean(historical_cumulative_log)
            std_log = np.std(historical_cumulative_log)
        
        # 避免除零
        if std < 1e-6:
            std = 1.0
        if std_log < 1e-6:
            std_log = 1.0
        
        return {
            'mean': float(mean), 
            'std': float(std),
            'mean_log': float(mean_log),  # log 变换后的均值
            'std_log': float(std_log)     # log 变换后的标准差
        }
    
    def process_all_sessions(self):
        """处理所有场次数据"""
        print("=" * 70)
        print("🚀 开始新的数据预处理")
        print("=" * 70)
        
        # 打印初始内存状态
        print_memory_info("程序启动")
        
        # 1. 加载主播信息
        anchors_df = self.load_anchors_info()
        self.build_anchor_vocab(anchors_df)
        print_memory_info("加载主播信息后")
        
        # 2. 加载口播特征
        text_df = self.load_text_features()
        print_memory_info("加载口播特征后")
        
        # 2.5 加载商品类别映射（用于选品类别嵌入）
        self.load_goods_category_mapping()
        print_memory_info("加载商品类别映射后")
        
        # 3. 查找所有场次
        all_sessions = self.find_all_sessions()
        print(f"📁 找到 {len(all_sessions)} 个场次")
        
        # 4. 处理每个场次
        all_samples = []
        session_idx = 0
        
        # 定期打印内存使用情况
        MEMORY_CHECK_INTERVAL = 10  # 每处理10个场次检查一次内存
        
        # 设置 tqdm 参数以减少日志输出频率
        # mininterval: 最小更新间隔（秒），设置为 5 秒以减少输出
        # miniters: 最小迭代次数，设置为每 10 个场次更新一次
        for session_dir in tqdm(all_sessions, desc="处理场次", mininterval=5.0, miniters=10):
            session_start_time = time.time()
            session_idx += 1
            
            # 定期检查内存
            if session_idx % MEMORY_CHECK_INTERVAL == 0:
                mem = print_memory_info(f"处理场次{session_idx}前")
                print(f"  └─ 当前样本数: {len(all_samples)}")
                # 如果内存使用超过90%，发出警告
                if mem['percent'] > 90:
                    print(f"  ⚠️  警告: 内存使用率超过90%!")
            
            # 初始化时间统计
            timings = {
                'load_data': 0.0,
                'extract_global': 0.0,
                'extract_temporal': 0.0,
                'extract_product': 0.0,
                'compute_target': 0.0,
                'build_sample': 0.0,
                'total_t_steps': 0.0,
                'n_samples': 0
            }
            
            try:
                # 加载场次数据
                t0 = time.time()
                data = self.load_session_data(session_dir)
                timings['load_data'] = time.time() - t0
                
                if 'core' not in data or len(data['core']) < self.min_t + 1:
                    session_name = os.path.basename(session_dir)
                    print(f"\n【场次 {session_idx}/{len(all_sessions)}: {session_name}】 ⏭️  跳过（数据不足）")
                    continue
                
                core_df = data['core']
                product_df = data.get('product', pd.DataFrame())
                luckybag_df = data.get('luckybag', pd.DataFrame())
                
                # 提取全局静态特征（场次级别，只需提取一次）
                t0 = time.time()
                global_features = self.extract_global_static_features(session_dir, core_df, anchors_df)
                timings['extract_global'] = time.time() - t0
                
                # 对每个时刻t采样
                # 单步预测需要 t+2 时刻，多步预测需要 t+10 时刻，取最大值
                max_t = len(core_df) - 11  # 需要 t+10 时刻才能计算多步预测（最大步长为10）
                if max_t < self.min_t:
                    # 如果数据不足，至少尝试单步预测（需要 t+2）
                    max_t = len(core_df) - 2
                t_steps_start = time.time()
                
                for t in range(self.min_t, max_t):
                    # 提取5类时序特征（0到T-1，不包括t时刻）
                    t0 = time.time()
                    temporal_features_dict = self.extract_temporal_features_separate(
                        core_df, product_df, luckybag_df, text_df, t
                    )
                    timings['extract_temporal'] += time.time() - t0
                    
                    # 提取T时刻的商品特征（20维，单个时刻）
                    t0 = time.time()
                    product_features = self.extract_product_features_at_t(
                        core_df, product_df, t
                    )
                    timings['extract_product'] += time.time() - t0
                    
                    # 全局特征（20维，场次级别，已经在上面提取）
                    
                    # 计算目标值
                    # 单步预测：delta_gmv_{t+1}（平滑后）
                    # 多步预测：[gmv_{t+1}-gmv_t, gmv_{t+3}-gmv_t, gmv_{t+5}-gmv_t, gmv_{t+10}-gmv_t]
                    t0 = time.time()
                    target_single = self.compute_target(core_df, t, multi_step=False)
                    target_multi = self.compute_target(core_df, t, multi_step=True)
                    timings['compute_target'] += time.time() - t0
                    
                    # 至少需要单步目标有效
                    if target_single is None or np.isnan(target_single) or np.isinf(target_single):
                        continue
                    
                    # 计算实例归一化所需的统计量
                    # 单步预测：使用历史 delta_gmv 的统计量
                    target_stats_single = self.compute_target_stats(core_df, t, multi_step=False)
                    # 多步预测：使用历史累计增量的统计量
                    target_stats_multi = self.compute_target_stats(core_df, t, multi_step=True)
                    
                    # 构建样本
                    t0 = time.time()
                    sample = {
                        'session_dir': session_dir,
                        't': t,
                        'user_profile': temporal_features_dict['user_profile'],      # [21, seq_len]
                        'product_selection': temporal_features_dict['product_selection'],  # [20, seq_len]
                        'livestream_data': temporal_features_dict['livestream_data'],      # [25, seq_len]
                        'event_data': temporal_features_dict['event_data'],                # [12, seq_len]
                        'spoken_text': temporal_features_dict['spoken_text'],              # [5, seq_len]
                        'product_features': product_features,    # [20] T时刻的商品特征
                        'global_features': global_features,      # [20] 全局静态特征
                        'target': target_single,  # 单步目标：delta_gmv_{t+1}（平滑后）
                        'target_multi': target_multi,  # 多步目标：[gmv_{t+1}-gmv_t, ...]（可能为None）
                        'target_mean': target_stats_single['mean'],  # 单步预测的统计量（历史 delta_gmv 的均值）
                        'target_std': target_stats_single['std'],    # 单步预测的统计量（历史 delta_gmv 的标准差）
                        'target_multi_mean': target_stats_multi['mean'],  # 多步预测的统计量（历史累计增量的均值）
                        'target_multi_std': target_stats_multi['std'],     # 多步预测的统计量（历史累计增量的标准差）
                        # log 变换后的统计量（用于 log(1+delta_gmv) 目标）
                        'target_mean_log': target_stats_single.get('mean_log', 0.0),  # 单步预测的 log 统计量
                        'target_std_log': target_stats_single.get('std_log', 1.0),    # 单步预测的 log 统计量
                        'target_multi_mean_log': target_stats_multi.get('mean_log', 0.0),  # 多步预测的 log 统计量
                        'target_multi_std_log': target_stats_multi.get('std_log', 1.0)     # 多步预测的 log 统计量
                    }
                    timings['build_sample'] += time.time() - t0
                    
                    all_samples.append(sample)
                    timings['n_samples'] += 1
                
                timings['total_t_steps'] = time.time() - t_steps_start
                session_total_time = time.time() - session_start_time
                
                # 打印该场次的关键信息（简化时间统计）
                session_name = os.path.basename(session_dir)
                n_t_steps = max_t - self.min_t
                # 只输出关键信息：场次名称和样本数
                if session_idx % 10 == 0 or timings['n_samples'] > 0:  # 每10个场次或生成样本时输出
                    print(f"\n【场次 {session_idx}/{len(all_sessions)}: {session_name}】 ✅ 生成样本数: {timings['n_samples']}/{n_t_steps}")
            
            except Exception as e:
                session_name = os.path.basename(session_dir)
                print(f"\n【场次 {session_idx}/{len(all_sessions)}: {session_name}】 ❌ 处理失败")
                print(f"  ⚠️  错误: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\n✅ 处理完成，共生成 {len(all_samples)} 个样本")
        print_memory_info("所有场次处理完成后")
        
        # 估算样本占用的内存
        if len(all_samples) > 0:
            sample = all_samples[0]
            # 估算单个样本的内存占用（粗略）
            sample_size_mb = 0
            for key in ['user_profile', 'product_selection', 'livestream_data', 'event_data', 'spoken_text', 
                       'product_features', 'global_features']:
                if key in sample:
                    arr = sample[key]
                    sample_size_mb += arr.nbytes / 1024 / 1024
            total_samples_size_mb = sample_size_mb * len(all_samples)
            print(f"📊 估算样本总内存: {total_samples_size_mb:.2f}MB")
        
        # 5. 保存为CSV格式
        try:
            self.save_to_csv(all_samples)
        except Exception as e:
            print(f"❌ 保存CSV失败: {e}")
            print_memory_info("保存CSV失败时")
            # 即使CSV保存失败，也尝试保存PKL
            import traceback
            traceback.print_exc()
        
        # 6. 保存为PKL格式（用于训练）
        try:
            self.save_to_pkl(all_samples)
        except Exception as e:
            print(f"❌ 保存PKL失败: {e}")
            print_memory_info("保存PKL失败时")
            import traceback
            traceback.print_exc()
        
        return all_samples
    
    def save_to_csv(self, samples: List[Dict]):
        """保存样本到CSV文件（使用分批保存以避免内存溢出）"""
        print("\n💾 保存数据到CSV...")
        
        if len(samples) == 0:
            print("⚠️  没有样本可保存")
            return
        
        # 确保输出目录存在
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        print(f"📦 总样本数: {len(samples)}")
        
        # 计算每个样本的特征维度（用于估算内存）
        if len(samples) > 0:
            sample = samples[0]
            total_feat_dim = 0
            for feat_name in ['user_profile', 'product_selection', 'livestream_data', 'event_data', 'spoken_text']:
                total_feat_dim += sample[feat_name].size
            total_feat_dim += sample['product_features'].size
            total_feat_dim += sample['global_features'].size
            print(f"📐 每个样本特征总数: {total_feat_dim}")
            print(f"💾 预估内存需求: {len(samples) * total_feat_dim * 8 / 1024 / 1024:.2f}MB (仅特征数据)")
        
        # 分批保存参数
        BATCH_SIZE = 10000  # 每批处理的样本数
        output_path = os.path.join(OUTPUT_DIR, 'processed_features.csv')
        
        try:
            # 计算特征列名（从第一个样本获取）
            if len(samples) > 0:
                sample = samples[0]
                # 构建列名
                column_names = ['session_dir', 't', 'target']
                
                # 5类时序特征列名
                for feat_name in ['user_profile', 'product_selection', 'livestream_data', 'event_data', 'spoken_text']:
                    feat_size = sample[feat_name].size
                    for i in range(feat_size):
                        column_names.append(f'{feat_name}_feat_{i}')
                
                # 商品特征列名
                product_size = sample['product_features'].size
                for i in range(product_size):
                    column_names.append(f'product_feat_{i}')
                
                # 全局特征列名
                global_size = sample['global_features'].size
                for i in range(global_size):
                    column_names.append(f'global_feat_{i}')
                
                print(f"📋 总列数: {len(column_names)}")
            
            # 分批处理并保存
            first_batch = True
            n_batches = (len(samples) + BATCH_SIZE - 1) // BATCH_SIZE
            
            for batch_idx in range(n_batches):
                start_idx = batch_idx * BATCH_SIZE
                end_idx = min((batch_idx + 1) * BATCH_SIZE, len(samples))
                batch_samples = samples[start_idx:end_idx]
                
                print(f"\n🔄 处理批次 {batch_idx + 1}/{n_batches} (样本 {start_idx}-{end_idx-1})")
                
                # 准备当前批次的数据
                rows = []
                # 设置 tqdm 参数以减少日志输出频率
                for sample in tqdm(batch_samples, desc=f"转换批次{batch_idx+1}数据格式", leave=False, mininterval=2.0, miniters=100):
                    try:
                        # 构建行数据
                        row = {
                            'session_dir': sample['session_dir'],
                            't': sample['t'],
                            'target': sample['target']
                        }
                        
                        # 添加5类时序特征（展平）
                        for feat_name in ['user_profile', 'product_selection', 'livestream_data', 'event_data', 'spoken_text']:
                            feat_flat = sample[feat_name].flatten()
                            for i, val in enumerate(feat_flat):
                                row[f'{feat_name}_feat_{i}'] = val
                        
                        # 添加商品特征（展平）
                        product_flat = sample['product_features'].flatten()
                        for i, val in enumerate(product_flat):
                            row[f'product_feat_{i}'] = val
                        
                        # 添加全局特征（展平）
                        global_flat = sample['global_features'].flatten()
                        for i, val in enumerate(global_flat):
                            row[f'global_feat_{i}'] = val
                        
                        rows.append(row)
                    except Exception as e:
                        print(f"⚠️  处理样本时出错 (idx={start_idx + len(rows)}): {e}")
                        continue
                
                # 创建DataFrame
                try:
                    df_batch = pd.DataFrame(rows)
                    print(f"  └─ DataFrame形状: {df_batch.shape}")
                except Exception as e:
                    print(f"❌ 创建DataFrame失败: {e}")
                    raise
                
                # 保存到CSV（追加模式）
                try:
                    if first_batch:
                        # 第一批：写入模式（包含表头）
                        df_batch.to_csv(output_path, index=False, encoding='utf-8-sig', mode='w')
                        first_batch = False
                    else:
                        # 后续批次：追加模式（不包含表头）
                        df_batch.to_csv(output_path, index=False, encoding='utf-8-sig', mode='a', header=False)
                    
                except Exception as e:
                    print(f"❌ 保存CSV失败: {e}")
                    raise
                
                # 清理内存
                del rows, df_batch
                gc.collect()
            
            # 验证保存的文件
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path) / 1024 / 1024  # MB
                print(f"✅ 数据已保存到: {output_path}")
                print(f"📁 文件大小: {file_size:.2f}MB")
                
                # 读取第一行验证
                try:
                    df_check = pd.read_csv(output_path, nrows=1)
                    print(f"📊 CSV列数: {len(df_check.columns)}")
                    print(f"📊 CSV形状验证: {df_check.shape}")
                except Exception as e:
                    print(f"⚠️  验证CSV文件时出错: {e}")
            else:
                print(f"❌ 文件未成功创建: {output_path}")
                
        except MemoryError as e:
            print(f"\n❌ 内存不足错误!")
            print_memory_info("内存错误时")
            print(f"💡 建议: 减小BATCH_SIZE或增加系统内存")
            raise
        except Exception as e:
            print(f"\n❌ 保存CSV时发生错误: {e}")
            print_memory_info("错误发生时")
            import traceback
            traceback.print_exc()
            raise
        
        # 保存特征维度信息
        info_path = os.path.join(OUTPUT_DIR, 'feature_info.txt')
        with open(info_path, 'w', encoding='utf-8') as f:
            f.write("特征维度信息\n")
            f.write("=" * 50 + "\n")
            f.write(f"用户画像维度: {samples[0]['user_profile'].shape}\n")
            f.write(f"选品特征维度: {samples[0]['product_selection'].shape}\n")
            f.write(f"直播间数据维度: {samples[0]['livestream_data'].shape}\n")
            f.write(f"Event数据维度: {samples[0]['event_data'].shape}\n")
            f.write(f"口播文本维度: {samples[0]['spoken_text'].shape}\n")
            f.write(f"商品特征维度: {samples[0]['product_features'].shape}\n")
            f.write(f"全局特征维度: {samples[0]['global_features'].shape}\n")
            f.write(f"总样本数: {len(samples)}\n")
            f.write(f"窗口大小: {self.window_size}\n")
            f.write(f"最小时间步: {self.min_t}\n")
            f.write("\n特征分类说明:\n")
            f.write("=" * 50 + "\n")
            f.write("【输入特征】\n")
            f.write("1. 时序特征（5类，0到T-1）\n")
            f.write("   - 用户画像（21维 × T）：年龄、性别、消费能力、人群标签\n")
            f.write("   - 选品及特征（20维 × T）：Top5商品ID、支付占比、观看占比、GPM\n")
            f.write("   - 直播间时序数据（25维 × T）：GMV相关、用户行为、转化效率、流量来源、直播间状态\n")
            f.write("   - event数据（12维 × T）：福袋状态、参与热度、活动质量等\n")
            f.write("   - 口播文本（5维 × T）：核心指令、产品相关、价格福利、信任保障、互动衔接\n")
            f.write("2. T时刻商品特征（20维）\n")
            f.write("   - 商品ID、价格、GPM、点击率、支付占比、观看占比、库存等\n")
            f.write("3. 全局特征（20维）\n")
            f.write("   - 主播编码（6维）、是否周末、是否节假日、开播时段（4维）、是否黄金时段、其他（7维）\n")
            f.write("\n【预测目标】\n")
            f.write("delta_gmv_{t+1} / delta_gmv_{t} (经过窗口平滑)\n")
            f.write("其中 delta_gmv_{t} = gmv_{t} - gmv_{t-1}\n")
        
        print(f"✅ 特征信息已保存到: {info_path}")
        
        # 打印目标值统计
        targets = [s['target'] for s in samples]
        print(f"\n📈 目标值统计:")
        print(f"  均值: {np.mean(targets):.4f}")
        print(f"  标准差: {np.std(targets):.4f}")
        print(f"  最小值: {np.min(targets):.4f}")
        print(f"  最大值: {np.max(targets):.4f}")
    
    def save_to_pkl(self, samples: List[Dict]):
        """保存样本到PKL文件（用于训练）"""
        print("\n💾 保存数据到PKL...")
        
        if len(samples) == 0:
            print("⚠️  没有样本可保存")
            return
        
        print(f"📦 总样本数: {len(samples)}")
        
        # 确保输出目录存在
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 保存样本数据（含 num_categories 供模型嵌入表使用）
        output_path = os.path.join(OUTPUT_DIR, 'processed_data.pkl')
        try:
            print("💾 正在写入PKL文件...")
            payload = {
                'samples': samples,
                'num_categories': getattr(self, 'num_categories', 1),
            }
            with open(output_path, 'wb') as f:
                pickle.dump(payload, f)
            
            # 检查文件大小
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path) / 1024 / 1024  # MB
                print(f"✅ 数据已保存到: {output_path}")
                print(f"📁 文件大小: {file_size:.2f}MB")
            else:
                print(f"❌ 文件未成功创建: {output_path}")
                
        except MemoryError as e:
            print(f"❌ 保存PKL时内存不足!")
            print(f"💡 建议: 减少样本数量或增加系统内存")
            raise
        except Exception as e:
            print(f"❌ 保存PKL时发生错误: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        # 计算并保存统计量（如果需要标准化）
        try:
            print("📊 计算统计量...")
            targets = np.array([s['target'] for s in samples])
            stats = {
                'y_mean': float(np.mean(targets)),
                'y_std': float(np.std(targets)),
                'y_min': float(np.min(targets)),
                'y_max': float(np.max(targets)),
            }
            
            stats_path = os.path.join(OUTPUT_DIR, 'stats.pkl')
            with open(stats_path, 'wb') as f:
                pickle.dump(stats, f)
            
            print(f"✅ 统计量已保存到: {stats_path}")
            print(f"  目标值均值: {stats['y_mean']:.4f}")
            print(f"  目标值标准差: {stats['y_std']:.4f}")
        except Exception as e:
            print(f"⚠️  计算统计量时出错: {e}")
            import traceback
            traceback.print_exc()
        


if __name__ == '__main__':
    preprocessor = NewDataPreprocessor(window_size=WINDOW_SIZE, min_t=MIN_T)
    samples = preprocessor.process_all_sessions()

