"""
配置文件：定义所有超参数和路径
"""
import os
from dataclasses import dataclass, field

# 本文件位于 codes/config.py：仓库根（含 data/、log/、docs&figs/）为上一级
_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_CODES_DIR)
# 供脚本导入：与源码、训练、模型同层的 codes/ 根路径
CODES_DIR = _CODES_DIR

# ---------------------------------------------------------------------------
# 路径配置（均相对于仓库根 PROJECT_ROOT；他人使用时将数据/权重放到对应目录即可）
# - data/raw/          原始场次等数据
# - data/processed/    预处理产出（processed_data.pkl、stats.pkl、文本特征 CSV 等）
# - checkpoints/       训练保存的模型权重（.pth）
# - results/           实验与验证输出
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
MODEL_SAVE_PATH = CHECKPOINTS_DIR
RESULTS_PATH = os.path.join(PROJECT_ROOT, "results")

# 常用文件默认位置（供 argparse 与脚本使用）
DEFAULT_PROCESSED_PKL = os.path.join(PROCESSED_DATA_PATH, "processed_data.pkl")
DEFAULT_ANCHORS_CSV = os.path.join(PROCESSED_DATA_PATH, "anchors.csv")
TEXT_FEATURES_CSV = os.path.join(PROCESSED_DATA_PATH, "livestream_text_classified.csv")
# 第三方下载的 LLM 等（可选脚本使用）
EXTERNAL_MODELS_DIR = os.path.join(DATA_DIR, "external_models")

for _d in (
    DATA_DIR,
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    CHECKPOINTS_DIR,
    RESULTS_PATH,
    EXTERNAL_MODELS_DIR,
):
    os.makedirs(_d, exist_ok=True)

@dataclass
class ModelConfig:
    """模型配置"""
    # PatchTST Backbone
    patch_len: int = 16
    stride: int = 8
    # 适应静态特征增加，提升模型容量
    d_model: int = 96 # 从80提升到96，适应更多静态特征
    n_heads: int = 6 # 96/6=16，每个head 16维
    n_layers: int = 3 # 从2增加到3，增强表达能力
    d_ff: int = 192 # 从160提升到192，匹配增加后的d_model
    dropout: float = 0.4 # 从0.35增加到0.4，适度增强正则化
    attn_dropout: float = 0.35
    revin: bool = True
    individual: bool = False  # channel-independent
    
    # 特征维度
    temporal_dim: int = 83  # 时序特征维度（0到T-1）
    # 83维 = 21(用户画像) + 20(选品及特征) + 25(直播间时序数据) + 12(event数据) + 5(口播文本)
    product_dim: int = 20  # T时刻商品特征维度
    # 20维 = 商品ID、价格、GPM、点击率、支付占比、观看占比、库存等
    global_dim: int = 20   # 全局特征维度（场次级别）
    # 20维 = 主播编码（6维）+ 时间特征（6维）+ 日期特征（5维）+ 其他（3维）
    static_dim: int = 41   # 静态特征总维度（global_features + product_features）
    # 41维 = global_features(20) + product_features(21)
    
    # 编码器隐藏维度：进一步降低以抑制过拟合
    encoder_hidden: int = 192 # 从192降到160，匹配降低后的d_model
    
    # 预测头隐藏维度（用于中间层），与d_model配合
    head_hidden: int = 96 # 从96降到80，匹配降低后的d_model

@dataclass
class DataConfig:
    """数据配置"""
    # 序列长度
    min_seq_len: int = 30  # 最小序列长度
    max_seq_len: int = 180  # 最大序列长度
    default_seq_len: int = 120  # 默认序列长度
    
    # 采样
    min_t: int = 2  # T的最小取值（至少要有足够的历史数据）
    
    # 统计量保存路径
    stats_path: str = os.path.join(PROCESSED_DATA_PATH, 'stats.pkl')
    
    # 商品ID映射
    goods_vocab_path: str = os.path.join(PROCESSED_DATA_PATH, 'goods_vocab.pkl')

@dataclass
class TrainConfig:
    """训练配置"""
    batch_size: int = 64  # 保持64，更大的batch size有助于稳定训练和抑制过拟合
    learning_rate: float = 5e-5  # 从8e-5降到5e-5，进一步降低学习率以减少过拟合，训练更稳定
    weight_decay: float = 1e-3  # 从5e-4增加到1e-3，进一步增强L2正则化以抑制过拟合
    num_epochs: int = 100
    early_stop_patience: int = 40  # 与 LSTM-GRU 对比时建议调大（如 30）或通过 train_graph_omvd_v2 --early_stop_patience 覆盖
    grad_clip: float = 1.0
    
    # Warmup配置
    warmup_steps: int = 500  # 温和的warmup
    warmup_ratio: float = 0.1  # Warmup起始学习率比例（从0.1倍学习率开始）
    
    # 学习率调度器类型
    scheduler_type: str = 'plateau'  # 'cosine' 或 'plateau'
    
    # 损失函数
    loss_type: str = 'weighted_smooth_l1'  # 'smooth_l1', 'mse', 'weighted_smooth_l1', 'weighted_mse', 'quantile'
    # 损失函数说明：
    # - 'smooth_l1': 对所有时间步等权重，对异常值更鲁棒，训练稳定，推荐用于多步预测
    # - 'mse': 对所有时间步等权重，对极端值敏感，可能导致训练不稳定
    # - 'weighted_smooth_l1': 为不同时间步设置不同权重，短期预测权重更高，推荐用于多步预测
    # - 'weighted_mse': 为不同时间步设置不同权重的MSE损失，对极端值敏感但可控制不同时间步的重要性
    # 多步预测任务（预测未来1、3、5、10分钟的delta_gmv）推荐使用smooth_l1或weighted_smooth_l1
    
    # 多步预测权重（当loss_type='weighted_smooth_l1'或'weighted_mse'时使用）
    # 对应未来1、3、5、10分钟的预测权重，短期预测权重更高
    loss_weights: list = field(default_factory=lambda: [0.8,0.6,0.4,0.3])
    
    # 目标特征变换（固定使用 log(1+delta_gmv)）
    use_log_target: bool = True  # 固定使用 log(1+delta_gmv) 作为预测目标
    
    # 数据划分
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # 保存
    save_every: int = 5  # 每N个epoch保存一次
    log_every: int = 100  # 每N个batch打印一次

