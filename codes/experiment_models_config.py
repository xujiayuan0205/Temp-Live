# -*- coding: utf-8 -*-
"""
对比实验：模型类型与核心对比目标配置
所有参与对比的模型在此注册；模型代码未实现的项会返回占位 Runner，在 run_comparison_experiments 中跳过训练并记录 NOT_IMPLEMENTED。
"""
from dataclasses import dataclass, field
from typing import List, Optional, Any, Callable

@dataclass
class ExperimentEntry:
    """单条实验配置"""
    model_type: str      # 模型类型（统计/线性/传统时序等）
    model_name: str      # 模型名称（用于日志与结果表）
    model_key: str       # 注册表键，用于获取 Runner 工厂
    core_goal: str       # 核心对比目标说明


# 所有对比实验条目（主模型 + baselines，与 train_graph_omvd_v2 / 消融实验配置对齐）
EXPERIMENT_LIST: List[ExperimentEntry] = [
    # 主模型（与消融实验、对比实验同一配置）
    ExperimentEntry(
        model_type="主模型",
        model_name="Graph OMVD V2 (PatchTST+图+OMVD)",
        model_key="graph_omvd_v2",
        core_goal="动态图注意力 + OMVD 事件处理，邻接矩阵由 global+product 决定",
    ),
    # 经典时序模型
    ExperimentEntry(
        model_type="经典时序模型",
        model_name="ARIMA/SARIMA（多变量）",
        model_key="arima_sarima",
        core_goal="对 83 维时序特征做多变量自回归建模，拼接静态特征作为外生变量",
    ),
    ExperimentEntry(
        model_type="经典时序模型",
        model_name="Prophet（多变量适配）",
        model_key="prophet",
        core_goal="以时间戳为核心，融入静态 / 时序特征作为回归项",
    ),
    # 树模型（时序）
    ExperimentEntry(
        model_type="树模型（时序）",
        model_name="XGBoost/LightGBM",
        model_key="xgboost_lightgbm",
        core_goal="时序特征工程（滚动窗口统计、滞后特征）+ 静态特征拼接，多步预测用直接回归",
    ),
    # 基础深度学习
    ExperimentEntry(
        model_type="基础深度学习",
        model_name="LSTM/GRU（多变量）",
        model_key="lstm_gru",
        core_goal="时序分支（83 维）+ 静态分支（41 维），拼接后经全连接层输出 4 维预测值",
    ),
    ExperimentEntry(
        model_type="基础深度学习",
        model_name="TCN（时间卷积网络）",
        model_key="tcn",
        core_goal="时序分支用因果卷积编码，静态特征拼接后输出",
    ),
    # Transformer 类
    ExperimentEntry(
        model_type="Transformer 类",
        model_name="Vanilla Transformer",
        model_key="vanilla_transformer",
        core_goal="参考 PatchTST 输入格式，移除 Patch 划分，直接对时序序列做自注意力",
    ),
    # 时序 SOTA
    ExperimentEntry(
        model_type="时序 SOTA",
        model_name="Informer/Autoformer",
        model_key="informer_autoformer",
        core_goal="适配多变量输入，用 ProbSparse Attention / Decomposition 模块建模长时序依赖",
    ),
    ExperimentEntry(
        model_type="时序 SOTA",
        model_name="PatchTST（纯 backbone）",
        model_key="patchtst_backbone",
        core_goal="仅保留本项目的 PatchTST 主干，移除动态图注意力、OMVD 事件处理模块",
    ),
    ExperimentEntry(
        model_type="时序 SOTA",
        model_name="FEDformer/TimesNet",
        model_key="fedformer_timesnet",
        core_goal="分别用频率域分解、时空建模适配多变量时序输入",
    ),
    ExperimentEntry(
        model_type="时序 SOTA",
        model_name="DLinear/Nonstationary Transformer",
        model_key="dlinear_nonstationary",
        core_goal="按原始论文配置，适配多变量时序 + 静态特征输入",
    ),
    # 图时序模型
    ExperimentEntry(
        model_type="图时序模型",
        model_name="MTGNN（多变量时序图网络）",
        model_key="mtgnn",
        core_goal="将时序特征按分支构建图节点，用图卷积 + 时序卷积建模",
    ),
    ExperimentEntry(
        model_type="图时序模型",
        model_name="Graph Attention LSTM",
        model_key="graph_attention_lstm",
        core_goal="LSTM 编码时序，图注意力融合多分支特征",
    ),
]


def get_experiment_list() -> List[ExperimentEntry]:
    """返回当前所有对比实验配置（只读）"""
    return list(EXPERIMENT_LIST)


def get_experiment_by_key(model_key: str) -> Optional[ExperimentEntry]:
    """根据 model_key 获取实验配置"""
    for e in EXPERIMENT_LIST:
        if e.model_key == model_key:
            return e
    return None
