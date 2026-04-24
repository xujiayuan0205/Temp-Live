# -*- coding: utf-8 -*-
"""
对比实验脚本：一次训练、验证并评估所有注册模型。
- 模型未实现时跳过训练，在结果表中标记为 NOT_IMPLEMENTED。
- 实验列表见 experiment_models_config.py；各 model_key 在 MODEL_RUNNERS 中注册后即可接入同一流程。
"""
from __future__ import annotations

import os
import sys
import csv
import pickle
import argparse
import importlib.util
import traceback
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
try:
    import torch
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except (ModuleNotFoundError, ImportError) as e:
    # ImportError 含 MKL/iJIT_NotifyEvent 等运行时符号错误，视为当前环境 torch 不可用
    torch = None
    DataLoader = Any
    TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = e

# 源码根 codes/（config、train、models）；仓库根见 config.PROJECT_ROOT
_CODES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _CODES_DIR)

# 禁用 tqdm 避免日志刷屏
os.environ.setdefault("TQDM_DISABLE", "1")

from config import (
    ModelConfig,
    TrainConfig,
    DataConfig,
    RESULTS_PATH,
    MODEL_SAVE_PATH,
    PROJECT_ROOT,
    DEFAULT_PROCESSED_PKL,
)
from experiment_models_config import get_experiment_list, ExperimentEntry, get_experiment_by_key

# 黑名单与数据路径（与 train_graph_omvd 一致）
BLACKLIST_FILE = os.path.join(PROJECT_ROOT, "log", "anomalous_sessions.txt")
DEFAULT_DATA_PATH = DEFAULT_PROCESSED_PKL

# 需要 torch 的模型（主模型 + 深度学习/图时序 baselines）
TORCH_REQUIRED_MODELS = {
    "graph_omvd_v2",
    "lstm_gru",
    "tcn",
    "vanilla_transformer",
    "informer_autoformer",
    "patchtst_backbone",
    "fedformer_timesnet",
    "dlinear_nonstationary",
    "mtgnn",
    "graph_attention_lstm",
}


def _to_numpy(x: Any) -> np.ndarray:
    """将输入转换为 numpy 数组，兼容 torch tensor（若可用）"""
    if TORCH_AVAILABLE and torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def set_seed(seed: int = 42) -> None:
    """设置随机种子（torch 可用时同时设置 torch 随机种子）"""
    np.random.seed(seed)
    if TORCH_AVAILABLE and torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def calculate_metrics(y_true: Any, y_pred: Any) -> Dict[str, float]:
    """计算 MAE/MSE/RMSE/R2/MAPE/Correlation 指标"""
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.all(mask):
        y_true = y_true[mask]
        y_pred = y_pred[mask]
    if y_true.size == 0:
        return {
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "MAPE": np.nan,
            "Correlation": np.nan,
        }

    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse) if mse >= 0 else np.nan

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 1e-10 else np.nan

    eps = 0.01
    m = np.abs(y_true) > eps
    mape = np.mean(np.abs((y_true[m] - y_pred[m]) / (np.abs(y_true[m]) + eps))) * 100 if np.any(m) else np.nan

    try:
        corr = np.corrcoef(y_true.flatten(), y_pred.flatten())[0, 1] if y_true.size > 1 else np.nan
        if not np.isfinite(corr):
            corr = np.nan
    except Exception:
        corr = np.nan

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2) if not np.isnan(r2) else np.nan,
        "MAPE": float(mape) if not np.isnan(mape) else np.nan,
        "Correlation": float(corr) if not np.isnan(corr) else np.nan,
    }


# ---------------------------------------------------------------------------
# 数据加载（复用 train_graph_omvd 逻辑）
# ---------------------------------------------------------------------------

def load_blacklist(blacklist_file: str) -> set:
    """从异常场次文件中加载黑名单（兼容 detect_anomalous_sessions 报告格式）"""
    blacklist_sessions = set()
    if not os.path.exists(blacklist_file):
        return blacklist_sessions
    try:
        with open(blacklist_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # 兼容报告行：
                # [1] 样本索引=8314, 场次=<绝对路径>/第2场, t=5
                if "场次=" in line:
                    try:
                        seg = line.split("场次=", 1)[1]
                        path = seg.split(", t=", 1)[0].strip()
                        if path and os.path.isabs(path):
                            blacklist_sessions.add(os.path.realpath(os.path.normpath(path)))
                        continue
                    except Exception:
                        pass

                # 兼容纯路径行（若后续文件格式调整）
                path = line.split("\t")[0].strip() if "\t" in line else line.strip()
                if path and os.path.isabs(path):
                    blacklist_sessions.add(os.path.realpath(os.path.normpath(path)))
    except Exception:
        pass
    return blacklist_sessions


def filter_blacklist_samples(samples: list, blacklist: set) -> Tuple[list, int]:
    """过滤掉黑名单场次的样本"""
    if not blacklist:
        return samples, 0
    filtered = []
    removed = 0
    for s in samples:
        session_dir = s.get("session_dir", "") or ""
        session_dir = os.path.realpath(os.path.normpath(session_dir))
        if session_dir not in blacklist:
            filtered.append(s)
        else:
            removed += 1
    return filtered, removed


# 复用训练脚本的 Dataset 与 collate_fn（优先 train_graph_omvd_v2，与主模型/消融对齐）
def _import_train_components():
    """延迟导入：优先 train_graph_omvd_v2（与主模型、消融实验一致），否则 train_graph_omvd。
    用 importlib 按文件路径加载，避免 conda run 下 sys.path/包名 导致导入失败。
    """
    codes_root = os.path.abspath(_CODES_DIR)
    train_dir = os.path.join(codes_root, "train")
    if codes_root not in sys.path:
        sys.path.insert(0, codes_root)
    old_cwd = os.getcwd()
    try:
        os.chdir(codes_root)
    except Exception:
        pass
    try:
        # 1) 按路径加载 train_graph_omvd_v2.py（codes/ 在 path 最前，供模块内 from config / from models 使用）
        v2_path = os.path.abspath(os.path.join(train_dir, "train_graph_omvd_v2.py"))
        if os.path.isfile(v2_path):
            try:
                while codes_root in sys.path:
                    sys.path.remove(codes_root)
                sys.path.insert(0, codes_root)
                spec = importlib.util.spec_from_file_location("train_graph_omvd_v2", v2_path)
                t_v2 = importlib.util.module_from_spec(spec)
                t_v2.__file__ = v2_path
                sys.modules["train_graph_omvd_v2"] = t_v2
                sys.modules["train.train_graph_omvd_v2"] = t_v2
                spec.loader.exec_module(t_v2)
                if hasattr(t_v2, "LiveStreamDataset") and hasattr(t_v2, "collate_fn"):
                    return t_v2.LiveStreamDataset, t_v2.collate_fn
            except Exception:
                sys.stderr.write("_import_train_components (train_graph_omvd_v2) 失败:\n")
                traceback.print_exc(file=sys.stderr)

        # 2) 按路径加载 train_graph_omvd.py
        omvd_path = os.path.join(train_dir, "train_graph_omvd.py")
        if os.path.isfile(omvd_path):
            try:
                spec = importlib.util.spec_from_file_location(
                    "train_graph_omvd", omvd_path, submodule_search_locations=[train_dir]
                )
                t_omvd = importlib.util.module_from_spec(spec)
                sys.modules["train_graph_omvd"] = t_omvd
                spec.loader.exec_module(t_omvd)
                if hasattr(t_omvd, "LiveStreamDataset") and hasattr(t_omvd, "collate_fn"):
                    return t_omvd.LiveStreamDataset, t_omvd.collate_fn
            except Exception:
                sys.stderr.write("_import_train_components (train_graph_omvd) 失败:\n")
                traceback.print_exc(file=sys.stderr)
        return None, None
    finally:
        try:
            os.chdir(old_cwd)
        except Exception:
            pass


def load_data_and_split(
    data_path: str,
    blacklist_file: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[list, list, list, dict, int]:
    """
    加载 pkl 数据、应用黑名单、按场次划分 train/val/test。
    返回: train_samples, val_samples, test_samples, stats, num_categories
    """
    set_seed(seed)
    blacklist = load_blacklist(blacklist_file)
    if blacklist:
        print(f"Loaded blacklist sessions: {len(blacklist)}", flush=True)
    with open(data_path, "rb") as f:
        raw = pickle.load(f)
    if isinstance(raw, dict) and "samples" in raw:
        all_samples = raw["samples"]
        num_categories = raw.get("num_categories", 135)
    else:
        all_samples = raw
        num_categories = 135

    if blacklist:
        before = len(all_samples)
        all_samples, removed = filter_blacklist_samples(all_samples, blacklist)
        print(f"Applied blacklist filtering: removed={removed}, remaining={len(all_samples)} (before={before})", flush=True)

    session_to_samples = defaultdict(list)
    for s in all_samples:
        session_to_samples[s.get("session_dir", "unknown")].append(s)
    sessions = list(session_to_samples.keys())
    np.random.shuffle(sessions)
    n = len(sessions)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_sessions = sessions[:n_train]
    val_sessions = sessions[n_train : n_train + n_val]
    test_sessions = sessions[n_train + n_val :]

    train_samples = []
    for sid in train_sessions:
        train_samples.extend(session_to_samples[sid])
    val_samples = []
    for sid in val_sessions:
        val_samples.extend(session_to_samples[sid])
    test_samples = []
    for sid in test_sessions:
        test_samples.extend(session_to_samples[sid])

    stats_path = DataConfig().stats_path
    stats = {}
    if os.path.exists(stats_path):
        with open(stats_path, "rb") as f:
            stats = pickle.load(f)

    return train_samples, val_samples, test_samples, stats, num_categories


# ---------------------------------------------------------------------------
# 滚动平均基线（统计基准）：无训练，预测 = 训练集目标均值
# ---------------------------------------------------------------------------

def run_rolling_avg_baseline(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """
    滚动平均基线：用训练集上 4 步目标的均值作为所有样本的预测。
    返回: dict 含 val_loss, val_metrics, test_metrics, status='OK'
    """
    # 收集训练集目标（归一化空间），形状 [N, 4]
    all_targets = []
    for batch in train_loader:
        t = batch["target"]
        if isinstance(t, torch.Tensor):
            t = t.cpu().numpy()
        all_targets.append(t)
    if not all_targets:
        return {"status": "SKIP", "reason": "empty_train"}
    y_train = np.concatenate(all_targets, axis=0)
    if y_train.ndim == 1:
        y_train = y_train.reshape(-1, 1)
    pred_mean = np.mean(y_train, axis=0)
    if pred_mean.size == 1:
        pred_mean = np.array([pred_mean.item()] * 4, dtype=np.float32)
    elif pred_mean.size != 4:
        pred_mean = np.broadcast_to(np.mean(pred_mean), 4).astype(np.float32)

    def eval_loader(loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        all_true = []
        for batch in loader:
            t = batch["target"]
            if isinstance(t, torch.Tensor):
                t = t.cpu().numpy()
            all_true.append(t)
        if not all_true:
            return float("nan"), {}
        y_true = np.concatenate(all_true, axis=0)
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
        B = y_true.shape[0]
        y_pred = np.tile(pred_mean, (B, 1))
        mse = np.mean((y_true - y_pred) ** 2)
        metrics = calculate_metrics(y_true, y_pred)
        return float(mse), metrics

    val_loss, val_metrics = eval_loader(val_loader)
    _, test_metrics = eval_loader(test_loader)

    return {
        "status": "OK",
        "best_val_loss": val_loss,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def _build_tree_features_and_targets(
    samples: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    从样本构建树模型特征与 4 步目标。
    特征工程（轻量版）：
    - 时序特征按通道提取统计量：last / mean_last5 / std_last5 / mean_all / std_all / trend
    - 拼接静态特征：global_features + product_features
    """
    temporal_keys = ["user_profile", "product_selection", "livestream_data", "event_data", "spoken_text"]
    X_rows = []
    y_norm_rows = []
    y_raw_rows = []
    y_mean_rows = []
    y_std_rows = []

    for s in samples:
        feats = []
        for key in temporal_keys:
            if key not in s or s[key] is None:
                continue
            arr = np.asarray(s[key], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2:
                continue
            c, t = arr.shape
            w = min(5, t)
            tail = arr[:, -w:]
            last = arr[:, -1]
            mean_last = tail.mean(axis=1)
            std_last = tail.std(axis=1)
            mean_all = arr.mean(axis=1)
            std_all = arr.std(axis=1)
            trend = arr[:, -1] - arr[:, 0]
            feats.extend([last, mean_last, std_last, mean_all, std_all, trend])

        # 静态特征
        for key in ["global_features", "product_features"]:
            if key in s and s[key] is not None:
                feats.append(np.asarray(s[key], dtype=np.float32).reshape(-1))

        # 增加序列长度作为一个辅助特征
        if "user_profile" in s and s["user_profile"] is not None:
            t = np.asarray(s["user_profile"]).shape[-1]
            feats.append(np.asarray([t], dtype=np.float32))

        x = np.concatenate(feats, axis=0) if feats else np.zeros((1,), dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        X_rows.append(x)

        # 多步目标：优先 target_multi，退化到 target（复制为4步）
        if "target_multi" in s and s["target_multi"] is not None:
            y_raw = np.asarray(s["target_multi"], dtype=np.float32).reshape(-1)
            if y_raw.size >= 4:
                y_raw = y_raw[:4]
            elif y_raw.size == 1:
                y_raw = np.repeat(y_raw, 4)
            else:
                y_raw = np.pad(y_raw, (0, 4 - y_raw.size), mode="edge")
            y_mean = float(s.get("target_multi_mean_log", 0.0))
            y_std = float(s.get("target_multi_std_log", 1.0))
        else:
            y0 = float(s.get("target", 0.0))
            y_raw = np.asarray([y0, y0, y0, y0], dtype=np.float32)
            y_mean = float(s.get("target_mean_log", 0.0))
            y_std = float(s.get("target_std_log", 1.0))

        y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
        if y_std < 1e-6:
            y_std = 1.0

        # 与 LiveStreamDataset 对齐：clip -> log1p -> z-score
        eps_small = 1e-6
        y_clipped = np.clip(y_raw, -1 + eps_small, None)
        y_log = np.log1p(y_clipped)
        y_log = np.where(np.isfinite(y_log), y_log, 0.0)
        y_norm = (y_log - y_mean) / y_std
        y_norm = np.where(np.isfinite(y_norm), y_norm, 0.0).astype(np.float32)

        y_norm_rows.append(y_norm)
        y_raw_rows.append(y_raw.astype(np.float32))
        y_mean_rows.append(np.asarray([y_mean], dtype=np.float32))
        y_std_rows.append(np.asarray([y_std], dtype=np.float32))

    # 对齐特征长度（不同样本可能有轻微不一致）
    max_dim = max(len(x) for x in X_rows) if X_rows else 1
    X = np.zeros((len(X_rows), max_dim), dtype=np.float32)
    for i, x in enumerate(X_rows):
        X[i, : len(x)] = x
    y_norm = np.vstack(y_norm_rows).astype(np.float32) if y_norm_rows else np.zeros((0, 4), dtype=np.float32)
    y_raw = np.vstack(y_raw_rows).astype(np.float32) if y_raw_rows else np.zeros((0, 4), dtype=np.float32)
    y_mean = np.vstack(y_mean_rows).astype(np.float32).reshape(-1) if y_mean_rows else np.zeros((0,), dtype=np.float32)
    y_std = np.vstack(y_std_rows).astype(np.float32).reshape(-1) if y_std_rows else np.zeros((0,), dtype=np.float32)
    return X, y_norm, y_raw, y_mean, y_std


def _build_sequence_dataset(
    samples: List[Dict[str, Any]],
    max_len: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    从样本构建序列输入：X_seq [N,T,C]、X_static [N,41]、y_norm/y_raw/y_mean/y_std。
    供 run_lstm_gru_incremental_ablation_comparison_style 等复用，与对比实验口径一致。
    """
    temporal_keys = ["user_profile", "product_selection", "livestream_data", "event_data", "spoken_text"]
    seq_list = []
    static_list = []
    y_norm_rows = []
    y_raw_rows = []
    y_mean_rows = []
    y_std_rows = []

    for s in samples:
        mats = []
        for key in temporal_keys:
            arr = np.asarray(s.get(key), dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim == 2:
                mats.append(arr)
        if len(mats) == 0:
            seq = np.zeros((max_len, 1), dtype=np.float32)
        else:
            m = np.concatenate(mats, axis=0)
            t = m.shape[1]
            if t >= max_len:
                m = m[:, -max_len:]
            else:
                pad = np.zeros((m.shape[0], max_len - t), dtype=np.float32)
                m = np.concatenate([pad, m], axis=1)
            seq = m.T  # [T,C]
        seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)
        seq_list.append(seq)

        g = np.asarray(s.get("global_features", np.zeros((20,), dtype=np.float32)), dtype=np.float32).reshape(-1)
        p = np.asarray(s.get("product_features", np.zeros((21,), dtype=np.float32)), dtype=np.float32).reshape(-1)
        st = np.concatenate([g, p], axis=0)
        st = np.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)
        static_list.append(st)

        if "target_multi" in s and s["target_multi"] is not None:
            y_raw = np.asarray(s["target_multi"], dtype=np.float32).reshape(-1)
            if y_raw.size >= 4:
                y_raw = y_raw[:4]
            elif y_raw.size == 1:
                y_raw = np.repeat(y_raw, 4)
            else:
                y_raw = np.pad(y_raw, (0, 4 - y_raw.size), mode="edge")
            y_mean = float(s.get("target_multi_mean_log", 0.0))
            y_std = float(s.get("target_multi_std_log", 1.0))
        else:
            y0 = float(s.get("target", 0.0))
            y_raw = np.asarray([y0, y0, y0, y0], dtype=np.float32)
            y_mean = float(s.get("target_mean_log", 0.0))
            y_std = float(s.get("target_std_log", 1.0))
        y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
        if y_std < 1e-6:
            y_std = 1.0
        eps_small = 1e-6
        y_log = np.log1p(np.clip(y_raw, -1 + eps_small, None))
        y_log = np.where(np.isfinite(y_log), y_log, 0.0)
        y_norm = (y_log - y_mean) / y_std
        y_norm = np.where(np.isfinite(y_norm), y_norm, 0.0).astype(np.float32)
        y_norm_rows.append(y_norm)
        y_raw_rows.append(y_raw.astype(np.float32))
        y_mean_rows.append(np.asarray([y_mean], dtype=np.float32))
        y_std_rows.append(np.asarray([y_std], dtype=np.float32))

    X_seq = np.stack(seq_list, axis=0).astype(np.float32) if seq_list else np.zeros((0, max_len, 1), dtype=np.float32)
    X_static = np.stack(static_list, axis=0).astype(np.float32) if static_list else np.zeros((0, 41), dtype=np.float32)
    y_norm = np.vstack(y_norm_rows).astype(np.float32) if y_norm_rows else np.zeros((0, 4), dtype=np.float32)
    y_raw = np.vstack(y_raw_rows).astype(np.float32) if y_raw_rows else np.zeros((0, 4), dtype=np.float32)
    y_mean = np.vstack(y_mean_rows).astype(np.float32).reshape(-1) if y_mean_rows else np.zeros((0,), dtype=np.float32)
    y_std = np.vstack(y_std_rows).astype(np.float32).reshape(-1) if y_std_rows else np.zeros((0,), dtype=np.float32)
    return X_seq, X_static, y_norm, y_raw, y_mean, y_std


def _weighted_smooth_l1_loss_numpy(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    weights: List[float],
    beta: float = 1.0,
) -> float:
    """对齐 WeightedSmoothL1Loss（默认 beta=1.0）"""
    y_pred = np.asarray(y_pred, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float32)
    diff = np.abs(y_pred - y_true)
    if beta <= 0:
        per = diff
    else:
        per = np.where(diff < beta, 0.5 * (diff ** 2) / beta, diff - 0.5 * beta)
    w = np.asarray(weights, dtype=np.float32).reshape(1, -1)
    if per.ndim == 1:
        per = per.reshape(-1, 1)
    if per.shape[1] != w.shape[1]:
        if per.shape[1] == 1:
            w = np.ones((1, 1), dtype=np.float32)
        else:
            w = np.ones((1, per.shape[1]), dtype=np.float32)
    return float(np.mean(per * w))


def _inverse_norm_to_original(y_norm: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray) -> np.ndarray:
    """与 validate 一致：反标准化到 log 空间后 expm1 回原始空间。
    对 y_log 做 clip 避免 expm1 溢出（对比实验轻量模型+短训时易产生较大 y_norm，导致 Original 指标 inf/-inf）。"""
    y_norm = np.asarray(y_norm, dtype=np.float32)
    y_mean = np.asarray(y_mean, dtype=np.float32).reshape(-1)
    y_std = np.asarray(y_std, dtype=np.float32).reshape(-1)
    if y_norm.ndim == 1:
        y_norm = y_norm.reshape(-1, 1)
    mean_exp = np.repeat(y_mean.reshape(-1, 1), y_norm.shape[1], axis=1)
    std_exp = np.repeat(y_std.reshape(-1, 1), y_norm.shape[1], axis=1)
    y_log = y_norm * std_exp + mean_exp
    # 防止 expm1 溢出：log 空间裁剪到安全范围（对应原始空间约 0 ~ exp(50) 量级）
    y_log = np.clip(y_log, -1.0, 50.0)
    y_raw = np.expm1(y_log)
    return y_raw


def _pack_metrics_result(
    y_val_norm: np.ndarray,
    y_val_pred_norm: np.ndarray,
    y_val_raw: np.ndarray,
    y_val_mean: np.ndarray,
    y_val_std: np.ndarray,
    y_test_norm: np.ndarray,
    y_test_pred_norm: np.ndarray,
    y_test_raw: np.ndarray,
    y_test_mean: np.ndarray,
    y_test_std: np.ndarray,
) -> Dict[str, Any]:
    """根据 val/test 的归一化预测与真实值，计算 Val Loss、Normalized/Original 指标并打包。供消融脚本等复用。"""
    weights = getattr(TrainConfig(), "loss_weights", [1.0, 0.5, 0.3, 0.2])
    val_loss = _weighted_smooth_l1_loss_numpy(y_val_pred_norm, y_val_norm, weights=weights, beta=1.0)
    val_metrics_normalized = calculate_metrics(y_val_norm, y_val_pred_norm)
    val_metrics_normalized_t1 = calculate_metrics(y_val_norm[:, 0], y_val_pred_norm[:, 0])
    y_val_pred_raw = _inverse_norm_to_original(y_val_pred_norm, y_val_mean, y_val_std)
    y_test_pred_raw = _inverse_norm_to_original(y_test_pred_norm, y_test_mean, y_test_std)
    val_metrics_original = calculate_metrics(y_val_raw[:, 0], y_val_pred_raw[:, 0])
    test_metrics_original = calculate_metrics(y_test_raw[:, 0], y_test_pred_raw[:, 0])
    test_metrics_normalized = calculate_metrics(y_test_norm, y_test_pred_norm)
    test_metrics_normalized_t1 = calculate_metrics(y_test_norm[:, 0], y_test_pred_norm[:, 0])
    return {
        "best_val_loss": val_loss,
        "val_metrics": val_metrics_normalized,
        "val_metrics_normalized_t1": val_metrics_normalized_t1,
        "val_metrics_original": val_metrics_original,
        "test_metrics": test_metrics_original,
        "test_metrics_normalized": test_metrics_normalized,
        "test_metrics_normalized_t1": test_metrics_normalized_t1,
    }


# ---------------------------------------------------------------------------
# 供 run_lstm_gru_incremental_ablation_comparison_style 等复用的 LSTM 骨架与 loss
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE and torch is not None:
    def _weighted_smooth_l1_torch(
        pred: "torch.Tensor",
        target: "torch.Tensor",
        weights: List[float],
        beta: float = 1.0,
    ) -> "torch.Tensor":
        """与 WeightedSmoothL1Loss 对齐的 torch 实现"""
        diff = torch.abs(pred - target)
        if beta <= 0:
            loss = diff
        else:
            loss = torch.where(diff < beta, 0.5 * (diff ** 2) / beta, diff - 0.5 * beta)
        w = torch.tensor(weights, dtype=pred.dtype, device=pred.device).view(1, -1)
        if w.shape[1] != loss.shape[1]:
            w = torch.ones((1, loss.shape[1]), dtype=pred.dtype, device=pred.device)
        return (loss * w).mean()

    class _SeqRegressor(torch.nn.Module):
        """统一时序回归骨架（LSTM + static MLP + head），供 comparison 与消融脚本复用。"""

        def __init__(self, seq_dim: int, static_dim: int, out_dim: int, model_kind: str = "lstm_gru", hidden: int = 96):
            super().__init__()
            self.model_kind = model_kind
            self.seq_dim = seq_dim
            self.hidden = hidden
            if model_kind in {"lstm_gru", "graph_attention_lstm"}:
                self.rnn = torch.nn.LSTM(seq_dim, hidden, num_layers=1, batch_first=True, bidirectional=False)
                if model_kind == "graph_attention_lstm":
                    self.attn = torch.nn.MultiheadAttention(embed_dim=hidden, num_heads=4, batch_first=True)
            else:
                self.rnn = torch.nn.LSTM(seq_dim, hidden, num_layers=1, batch_first=True, bidirectional=False)
            self.static_mlp = torch.nn.Sequential(
                torch.nn.Linear(static_dim, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, hidden),
                torch.nn.ReLU(),
            )
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden * 2, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, out_dim),
            )

        def forward(self, x_seq: "torch.Tensor", x_static: "torch.Tensor") -> "torch.Tensor":
            if self.model_kind == "graph_attention_lstm":
                h, _ = self.rnn(x_seq)
                h2, _ = self.attn(h, h, h)
                seq_repr = h2.mean(dim=1)
            else:
                h, _ = self.rnn(x_seq)
                seq_repr = h[:, -1, :]
            st_repr = self.static_mlp(x_static)
            fused = torch.cat([seq_repr, st_repr], dim=1)
            return self.head(fused)

    class _TCNRegressor(torch.nn.Module):
        """TCN：因果卷积编码时序，拼接静态特征后 FC 输出 4 维。"""

        def __init__(self, seq_dim: int, static_dim: int, out_dim: int = 4, n_channels: int = 64, kernel_size: int = 3):
            super().__init__()
            self.conv1 = torch.nn.Conv1d(seq_dim, n_channels, kernel_size, padding=0)
            self.conv2 = torch.nn.Conv1d(n_channels, n_channels, kernel_size, padding=0)
            self.kernel_size = kernel_size
            self.static_mlp = torch.nn.Sequential(
                torch.nn.Linear(static_dim, n_channels),
                torch.nn.ReLU(),
            )
            self.head = torch.nn.Linear(n_channels * 2, out_dim)

        def forward(self, x_seq: "torch.Tensor", x_static: "torch.Tensor") -> "torch.Tensor":
            x = x_seq.permute(0, 2, 1)
            pad_left = self.kernel_size - 1
            x = torch.nn.functional.pad(x, (pad_left, 0))
            x = torch.nn.functional.relu(self.conv1(x))
            x = torch.nn.functional.pad(x, (pad_left, 0))
            x = torch.nn.functional.relu(self.conv2(x))
            seq_repr = x.mean(dim=2)
            st_repr = self.static_mlp(x_static)
            return self.head(torch.cat([seq_repr, st_repr], dim=1))

    class _DLinearRegressor(torch.nn.Module):
        """DLinear：取序列最后一拍 + 静态特征，线性映射到 4 维。"""

        def __init__(self, seq_dim: int, static_dim: int, out_dim: int = 4):
            super().__init__()
            self.linear = torch.nn.Linear(seq_dim + static_dim, out_dim)

        def forward(self, x_seq: "torch.Tensor", x_static: "torch.Tensor") -> "torch.Tensor":
            last = x_seq[:, -1, :]
            fused = torch.cat([last, x_static], dim=1)
            return self.linear(fused)

    class _VanillaTransformerRegressor(torch.nn.Module):
        """Vanilla Transformer：序列自注意力 + 静态 MLP，无 Patch。"""

        def __init__(self, seq_dim: int, static_dim: int, out_dim: int = 4, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
            super().__init__()
            self.proj = torch.nn.Linear(seq_dim, d_model)
            self.pos = torch.nn.Parameter(torch.zeros(1, 1024, d_model))
            enc_layer = torch.nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 4, batch_first=True, dropout=0.1)
            self.encoder = torch.nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.static_mlp = torch.nn.Sequential(torch.nn.Linear(static_dim, d_model), torch.nn.ReLU())
            self.head = torch.nn.Linear(d_model * 2, out_dim)

        def forward(self, x_seq: "torch.Tensor", x_static: "torch.Tensor") -> "torch.Tensor":
            B, T, _ = x_seq.shape
            x = self.proj(x_seq) + self.pos[:, :T, :]
            x = self.encoder(x)
            seq_repr = x.mean(dim=1)
            st_repr = self.static_mlp(x_static)
            return self.head(torch.cat([seq_repr, st_repr], dim=1))

    class _PatchTSTBackboneRegressor(torch.nn.Module):
        """PatchTST 风格：Patch 嵌入 + Transformer + 静态融合，输出 4 维。"""

        def __init__(self, seq_dim: int, static_dim: int, out_dim: int = 4, patch_len: int = 8, d_model: int = 64, nhead: int = 4):
            super().__init__()
            self.patch_len = patch_len
            self.patch_proj = torch.nn.Linear(patch_len, d_model)
            enc_layer = torch.nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 4, batch_first=True, dropout=0.1)
            self.encoder = torch.nn.TransformerEncoder(enc_layer, num_layers=2)
            self.static_mlp = torch.nn.Sequential(torch.nn.Linear(static_dim, d_model), torch.nn.ReLU())
            self.head = torch.nn.Linear(d_model * 2, out_dim)

        def forward(self, x_seq: "torch.Tensor", x_static: "torch.Tensor") -> "torch.Tensor":
            B, T, C = x_seq.shape
            P = self.patch_len
            num_patches = (T + P - 1) // P
            patches = []
            for i in range(num_patches):
                start = i * P
                end = min(start + P, T)
                patch = x_seq[:, start:end, :]
                if patch.shape[1] < P:
                    patch = torch.nn.functional.pad(patch, (0, 0, 0, P - patch.shape[1]))
                patches.append(patch)
            x = torch.stack(patches, dim=1)
            x = x.permute(0, 1, 3, 2).reshape(B * num_patches * C, P)
            x = self.patch_proj(x).reshape(B, num_patches, C, -1).mean(dim=2)
            x = self.encoder(x)
            seq_repr = x.mean(dim=1)
            st_repr = self.static_mlp(x_static)
            return self.head(torch.cat([seq_repr, st_repr], dim=1))

    class _FEDformerTimesNetRegressor(torch.nn.Module):
        """FEDformer/TimesNet 风格：频域线性 + 静态，简化实现。"""

        def __init__(self, seq_dim: int, static_dim: int, out_dim: int = 4, d_model: int = 64, seq_len: int = 120):
            super().__init__()
            self.d_model = d_model
            rfft_len = seq_len // 2 + 1
            self.seq_proj = torch.nn.Linear(seq_dim * rfft_len * 2, d_model)
            self.static_mlp = torch.nn.Sequential(torch.nn.Linear(static_dim, d_model), torch.nn.ReLU())
            self.head = torch.nn.Linear(d_model * 2, out_dim)

        def forward(self, x_seq: "torch.Tensor", x_static: "torch.Tensor") -> "torch.Tensor":
            B, T, C = x_seq.shape
            x = x_seq.permute(0, 2, 1)
            x_fft = torch.fft.rfft(x, dim=-1)
            x_real = x_fft.real
            x_imag = x_fft.imag
            x_f = torch.cat([x_real, x_imag], dim=-1).reshape(B, -1)
            seq_repr = torch.nn.functional.relu(self.seq_proj(x_f))
            st_repr = self.static_mlp(x_static)
            return self.head(torch.cat([seq_repr, st_repr], dim=1))

    class _InformerAutoformerRegressor(torch.nn.Module):
        """Informer/Autoformer 风格：Transformer + 简化分解（moving avg），输出 4 维。输入需已 z-score 并 clip，内部加 LayerNorm 防 nan。"""

        def __init__(self, seq_dim: int, static_dim: int, out_dim: int = 4, d_model: int = 64, nhead: int = 4):
            super().__init__()
            self.proj = torch.nn.Linear(seq_dim, d_model)
            self.seq_ln = torch.nn.LayerNorm(d_model)
            enc_layer = torch.nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 4, batch_first=True, dropout=0.1)
            self.encoder = torch.nn.TransformerEncoder(enc_layer, num_layers=2)
            self.static_mlp = torch.nn.Sequential(torch.nn.Linear(static_dim, d_model), torch.nn.LayerNorm(d_model), torch.nn.ReLU())
            self.head = torch.nn.Linear(d_model * 2, out_dim)
            # 较小初始化，避免首轮爆炸
            for m in [self.proj, self.head]:
                if hasattr(m, "weight"):
                    torch.nn.init.xavier_uniform_(m.weight, gain=0.5)
                if hasattr(m, "bias") and m.bias is not None:
                    m.bias.data.zero_()

        def forward(self, x_seq: "torch.Tensor", x_static: "torch.Tensor") -> "torch.Tensor":
            x = self.proj(x_seq)
            x = self.seq_ln(x)
            x = self.encoder(x)
            seq_repr = x.mean(dim=1)
            st_repr = self.static_mlp(x_static)
            return self.head(torch.cat([seq_repr, st_repr], dim=1))

    class _MTGNNRegressor(torch.nn.Module):
        """MTGNN 风格：图卷积（邻接来自通道相关性，在 seq_dim 维做）+ 时序卷积，输出 4 维。"""

        def __init__(self, seq_dim: int, static_dim: int, out_dim: int = 4, hidden: int = 64):
            super().__init__()
            self.seq_dim = seq_dim
            self.gcn_w = torch.nn.Linear(seq_dim, hidden)
            self.tcn = torch.nn.Conv1d(hidden, hidden, 3, padding=1)
            self.static_mlp = torch.nn.Sequential(torch.nn.Linear(static_dim, hidden), torch.nn.ReLU())
            self.head = torch.nn.Linear(hidden * 2, out_dim)

        def forward(self, x_seq: "torch.Tensor", x_static: "torch.Tensor", adj: Optional["torch.Tensor"] = None) -> "torch.Tensor":
            B, T, C = x_seq.shape
            # 邻接 adj 为 [C, C]，须在通道维 C 上做图卷积，再做线性投影（先图卷积后 Linear）
            if adj is not None and adj.shape[0] == C and adj.shape[1] == C:
                x = torch.einsum("ij,btj->bti", adj, x_seq)
            else:
                x = x_seq
            x = self.gcn_w(x)
            x = x.permute(0, 2, 1)
            x = torch.nn.functional.relu(self.tcn(x)).mean(dim=2)
            st_repr = self.static_mlp(x_static)
            return self.head(torch.cat([x, st_repr], dim=1))


def _run_xgboost_lightgbm(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    树模型基线（优先 LightGBM，其次 XGBoost）：
    - 时序统计特征 + 静态特征拼接
    - 4 个步长分别训练一个回归器（直接多步）
    """
    train_samples = kwargs.get("train_samples")
    val_samples = kwargs.get("val_samples")
    test_samples = kwargs.get("test_samples")
    if train_samples is None or val_samples is None or test_samples is None:
        return {"status": "ERROR", "reason": "xgboost_lightgbm 需要 train/val/test samples 输入"}

    # 构建特征
    X_train, y_train_norm, y_train_raw, y_train_mean, y_train_std = _build_tree_features_and_targets(train_samples)
    X_val, y_val_norm, y_val_raw, y_val_mean, y_val_std = _build_tree_features_and_targets(val_samples)
    X_test, y_test_norm, y_test_raw, y_test_mean, y_test_std = _build_tree_features_and_targets(test_samples)
    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        return {"status": "SKIP", "reason": "empty feature matrix"}

    backend = None
    ModelClass = None
    model_kwargs = {}
    try:
        import lightgbm as lgb
        ModelClass = lgb.LGBMRegressor
        backend = "lightgbm"
        model_kwargs = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
        }
    except Exception:
        try:
            from xgboost import XGBRegressor
            ModelClass = XGBRegressor
            backend = "xgboost"
            model_kwargs = {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "max_depth": 8,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "objective": "reg:squarederror",
                "random_state": 42,
                "n_jobs": -1,
            }
        except Exception:
            return {"status": "NOT_IMPLEMENTED", "reason": "未检测到 lightgbm/xgboost，可在 env_modern_ml 安装后重试"}

    print(f"  [xgboost_lightgbm] backend={backend}, train_shape={X_train.shape}, val_shape={X_val.shape}", flush=True)

    models = []
    for h in range(4):
        m = ModelClass(**model_kwargs)
        m.fit(X_train, y_train_norm[:, h])
        models.append(m)
        print(f"  [xgboost_lightgbm] horizon_{h+1} fitted", flush=True)

    y_val_pred_norm = np.column_stack([m.predict(X_val) for m in models]).astype(np.float32)
    y_test_pred_norm = np.column_stack([m.predict(X_test) for m in models]).astype(np.float32)

    # 对齐大模型.log：Val Loss = weighted smooth l1 on normalized space
    weights = getattr(TrainConfig(), "loss_weights", [1.0, 0.5, 0.3, 0.2])
    val_loss = _weighted_smooth_l1_loss_numpy(y_val_pred_norm, y_val_norm, weights=weights, beta=1.0)

    # 对齐大模型.log：Normalized 全步、Normalized T+1、Original(T+1)
    val_metrics_normalized = calculate_metrics(y_val_norm, y_val_pred_norm)
    val_metrics_normalized_t1 = calculate_metrics(y_val_norm[:, 0], y_val_pred_norm[:, 0])

    y_val_pred_raw = _inverse_norm_to_original(y_val_pred_norm, y_val_mean, y_val_std)
    y_test_pred_raw = _inverse_norm_to_original(y_test_pred_norm, y_test_mean, y_test_std)
    val_metrics_original = calculate_metrics(y_val_raw[:, 0], y_val_pred_raw[:, 0])
    test_metrics_original = calculate_metrics(y_test_raw[:, 0], y_test_pred_raw[:, 0])
    test_metrics_normalized = calculate_metrics(y_test_norm, y_test_pred_norm)
    test_metrics_normalized_t1 = calculate_metrics(y_test_norm[:, 0], y_test_pred_norm[:, 0])

    return {
        "status": "OK",
        "best_val_loss": val_loss,
        "val_metrics": val_metrics_normalized,
        "val_metrics_normalized_t1": val_metrics_normalized_t1,
        "val_metrics_original": val_metrics_original,
        "test_metrics": test_metrics_original,
        "test_metrics_normalized": test_metrics_normalized,
        "test_metrics_normalized_t1": test_metrics_normalized_t1,
        "backend": backend,
        "feature_dim": int(X_train.shape[1]),
    }


# ---------------------------------------------------------------------------
# 经典时序：ARIMA/SARIMA 多变量（简化：线性自回归 + 外生变量，与树模型同特征）
# ---------------------------------------------------------------------------

def _run_arima_sarima(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """ARIMA/SARIMA 风格基线：多变量线性 + 外生变量，用 Ridge 回归（与树模型同特征，保证可复现、可跑通）。"""
    train_samples = kwargs.get("train_samples")
    val_samples = kwargs.get("val_samples")
    test_samples = kwargs.get("test_samples")
    if not all([train_samples, val_samples, test_samples]):
        return {"status": "ERROR", "reason": "arima_sarima 需要 train/val/test samples"}
    X_train, y_train_norm, y_train_raw, y_train_mean, y_train_std = _build_tree_features_and_targets(train_samples)
    X_val, y_val_norm, y_val_raw, y_val_mean, y_val_std = _build_tree_features_and_targets(val_samples)
    X_test, y_test_norm, y_test_raw, y_test_mean, y_test_std = _build_tree_features_and_targets(test_samples)
    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        return {"status": "SKIP", "reason": "empty feature matrix"}
    try:
        from sklearn.linear_model import Ridge
    except ImportError:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 sklearn"}
    models = []
    for h in range(4):
        m = Ridge(alpha=1.0, random_state=42)
        m.fit(X_train, y_train_norm[:, h])
        models.append(m)
    y_val_pred_norm = np.column_stack([m.predict(X_val) for m in models]).astype(np.float32)
    y_test_pred_norm = np.column_stack([m.predict(X_test) for m in models]).astype(np.float32)
    weights = getattr(TrainConfig(), "loss_weights", [1.0, 0.5, 0.3, 0.2])
    val_loss = _weighted_smooth_l1_loss_numpy(y_val_pred_norm, y_val_norm, weights=weights, beta=1.0)
    val_metrics_normalized = calculate_metrics(y_val_norm, y_val_pred_norm)
    val_metrics_normalized_t1 = calculate_metrics(y_val_norm[:, 0], y_val_pred_norm[:, 0])
    y_val_pred_raw = _inverse_norm_to_original(y_val_pred_norm, y_val_mean, y_val_std)
    y_test_pred_raw = _inverse_norm_to_original(y_test_pred_norm, y_test_mean, y_test_std)
    val_metrics_original = calculate_metrics(y_val_raw[:, 0], y_val_pred_raw[:, 0])
    test_metrics_original = calculate_metrics(y_test_raw[:, 0], y_test_pred_raw[:, 0])
    test_metrics_normalized = calculate_metrics(y_test_norm, y_test_pred_norm)
    test_metrics_normalized_t1 = calculate_metrics(y_test_norm[:, 0], y_test_pred_norm[:, 0])
    return {
        "status": "OK",
        "best_val_loss": val_loss,
        "val_metrics": val_metrics_normalized,
        "val_metrics_normalized_t1": val_metrics_normalized_t1,
        "val_metrics_original": val_metrics_original,
        "test_metrics": test_metrics_original,
        "test_metrics_normalized": test_metrics_normalized,
        "test_metrics_normalized_t1": test_metrics_normalized_t1,
    }


# ---------------------------------------------------------------------------
# 经典时序：Prophet 多变量适配（简化：带趋势的线性回归 + 回归项，与树模型同特征）
# ---------------------------------------------------------------------------

def _run_prophet(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Prophet 风格基线：时间/趋势 + 回归项，用带多项式趋势的 Ridge（与树模型同特征）。"""
    train_samples = kwargs.get("train_samples")
    val_samples = kwargs.get("val_samples")
    test_samples = kwargs.get("test_samples")
    if not all([train_samples, val_samples, test_samples]):
        return {"status": "ERROR", "reason": "prophet 需要 train/val/test samples"}
    X_train, y_train_norm, y_train_raw, y_train_mean, y_train_std = _build_tree_features_and_targets(train_samples)
    X_val, y_val_norm, y_val_raw, y_val_mean, y_val_std = _build_tree_features_and_targets(val_samples)
    X_test, y_test_norm, y_test_raw, y_test_mean, y_test_std = _build_tree_features_and_targets(test_samples)
    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        return {"status": "SKIP", "reason": "empty feature matrix"}
    try:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import PolynomialFeatures
    except ImportError:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 sklearn"}
    n_train, n_val, n_test = len(X_train), len(X_val), len(X_test)
    trend_train = np.arange(n_train, dtype=np.float32).reshape(-1, 1) / max(n_train, 1)
    trend_val = np.arange(n_val, dtype=np.float32).reshape(-1, 1) / max(n_val, 1)
    trend_test = np.arange(n_test, dtype=np.float32).reshape(-1, 1) / max(n_test, 1)
    poly = PolynomialFeatures(degree=2, include_bias=True)
    trend_train_p = poly.fit_transform(trend_train)
    trend_val_p = poly.transform(trend_val)
    trend_test_p = poly.transform(trend_test)
    X_train_p = np.hstack([np.asarray(X_train), trend_train_p])
    X_val_p = np.hstack([np.asarray(X_val), trend_val_p])
    X_test_p = np.hstack([np.asarray(X_test), trend_test_p])
    models = []
    for h in range(4):
        m = Ridge(alpha=1.0, random_state=42)
        m.fit(X_train_p, y_train_norm[:, h])
        models.append(m)
    y_val_pred_norm = np.column_stack([m.predict(X_val_p) for m in models]).astype(np.float32)
    y_test_pred_norm = np.column_stack([m.predict(X_test_p) for m in models]).astype(np.float32)
    weights = getattr(TrainConfig(), "loss_weights", [1.0, 0.5, 0.3, 0.2])
    val_loss = _weighted_smooth_l1_loss_numpy(y_val_pred_norm, y_val_norm, weights=weights, beta=1.0)
    val_metrics_normalized = calculate_metrics(y_val_norm, y_val_pred_norm)
    val_metrics_normalized_t1 = calculate_metrics(y_val_norm[:, 0], y_val_pred_norm[:, 0])
    y_val_pred_raw = _inverse_norm_to_original(y_val_pred_norm, y_val_mean, y_val_std)
    y_test_pred_raw = _inverse_norm_to_original(y_test_pred_norm, y_test_mean, y_test_std)
    val_metrics_original = calculate_metrics(y_val_raw[:, 0], y_val_pred_raw[:, 0])
    test_metrics_original = calculate_metrics(y_test_raw[:, 0], y_test_pred_raw[:, 0])
    test_metrics_normalized = calculate_metrics(y_test_norm, y_test_pred_norm)
    test_metrics_normalized_t1 = calculate_metrics(y_test_norm[:, 0], y_test_pred_norm[:, 0])
    return {
        "status": "OK",
        "best_val_loss": val_loss,
        "val_metrics": val_metrics_normalized,
        "val_metrics_normalized_t1": val_metrics_normalized_t1,
        "val_metrics_original": val_metrics_original,
        "test_metrics": test_metrics_original,
        "test_metrics_normalized": test_metrics_normalized,
        "test_metrics_normalized_t1": test_metrics_normalized_t1,
    }


# ---------------------------------------------------------------------------
# 主模型：Graph OMVD V2（与 train_graph_omvd_v2 / 消融实验同一配置）
# ---------------------------------------------------------------------------

def _run_graph_omvd_v2(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """主模型：调用 train_graph_omvd_v2.run_one_training，超参与 train_graph_omvd_v2_nohup.log 对齐。"""
    train_samples = kwargs.get("train_samples")
    val_samples = kwargs.get("val_samples")
    test_samples = kwargs.get("test_samples")
    stats = kwargs.get("stats")
    num_categories = kwargs.get("num_categories")
    if not all([train_samples, val_samples, test_samples]):
        return {"status": "ERROR", "reason": "graph_omvd_v2 需要 train/val/test samples"}
    if stats is None:
        stats = {}
    if num_categories is None:
        num_categories = 135
    try:
        from train import train_graph_omvd_v2 as t_v2
        from models import LiveStreamGMVModelGraphOMVDV2
    except Exception as e:
        return {"status": "ERROR", "reason": f"导入 graph_omvd_v2 失败: {e}"}
    # 与 train_graph_omvd_v2_nohup.log 一致：lr=1e-4, weight_decay=1e-4, early_stop=30, warmup=200, plateau, loss_weights=[0.8,0.6,0.4,0.3]
    config = TrainConfig()
    config.learning_rate = 0.0001
    config.weight_decay = 0.0001
    config.early_stop_patience = 30
    config.warmup_steps = 200
    config.scheduler_type = "plateau"
    config.loss_weights = [0.8, 0.6, 0.4, 0.3]
    config.loss_type = "weighted_smooth_l1"
    res = t_v2.run_one_training(
        train_samples,
        val_samples,
        test_samples,
        stats,
        num_categories,
        device,
        model_class=LiveStreamGMVModelGraphOMVDV2,
        model_kwargs={},
        variant_name="full",
        config=config,
    )
    res["status"] = "OK"
    return res


# ---------------------------------------------------------------------------
# LSTM/GRU 基线（序列+静态，与 comparison 口径一致）
# ---------------------------------------------------------------------------

def _run_lstm_gru(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """LSTM-GRU 基线：_build_sequence_dataset + _SeqRegressor，训练/验证/测试与对比口径一致。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    train_samples = kwargs.get("train_samples")
    val_samples = kwargs.get("val_samples")
    test_samples = kwargs.get("test_samples")
    if not all([train_samples, val_samples, test_samples]):
        return {"status": "ERROR", "reason": "lstm_gru 需要 train/val/test samples"}
    max_len = 120
    try:
        lengths = [
            (s.get("user_profile") or np.zeros((1, 1))).shape[-1]
            for s in train_samples + val_samples + test_samples
            if s.get("user_profile") is not None
        ]
        if lengths:
            max_len = max(max(lengths), 64)
    except Exception:
        pass
    X_train_seq, X_train_static, y_train_norm, y_train_raw, y_train_mean, y_train_std = _build_sequence_dataset(
        train_samples, max_len=max_len
    )
    X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std = _build_sequence_dataset(
        val_samples, max_len=max_len
    )
    X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std = _build_sequence_dataset(
        test_samples, max_len=max_len
    )
    if len(X_train_seq) == 0 or len(X_val_seq) == 0 or len(X_test_seq) == 0:
        return {"status": "SKIP", "reason": "empty sequence data"}
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    weights = getattr(TrainConfig(), "loss_weights", [0.8, 0.6, 0.4, 0.3])
    config = TrainConfig()
    epochs = min(getattr(config, "num_epochs", 100), 80)
    patience = getattr(config, "early_stop_patience", 15)
    lr = getattr(config, "learning_rate", 1e-4)
    batch_size = min(getattr(config, "batch_size", 64), 128)

    model = _SeqRegressor(seq_dim, static_dim, 4, "lstm_gru", hidden=96).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=getattr(config, "weight_decay", 1e-4))
    best_val_loss = float("inf")
    best_state = None
    patience_count = 0

    def to_tensor(*arrs):
        return [torch.from_numpy(np.asarray(a)).float().to(device) for a in arrs]

    # 与 train_graph_omvd_v2_nohup.log 一致的逐 epoch 日志格式，便于 nohup_comparison.log 查看
    print("\n[lstm_gru] 开始训练...", flush=True)
    print("=" * 80, flush=True)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(X_train_seq))
        n_batches = max(1, len(perm) // batch_size)
        ep_loss = 0.0
        for b in range(n_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            x_s, x_st, y = to_tensor(X_train_seq[idx], X_train_static[idx], y_train_norm[idx])
            opt.zero_grad()
            pred = model(x_s, x_st)
            loss = _weighted_smooth_l1_torch(pred, y, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
        ep_loss /= n_batches
        model.eval()
        with torch.no_grad():
            x_s, x_st, y = to_tensor(X_val_seq, X_val_static, y_val_norm)
            pred = model(x_s, x_st)
            val_loss = _weighted_smooth_l1_torch(pred, y, weights).item()
            val_pred_np = pred.cpu().numpy()
            val_true_np = y.cpu().numpy()
        val_metrics = calculate_metrics(val_true_np, val_pred_np)
        print(f"\nEpoch {ep+1}/{epochs}", flush=True)
        print(f"Train Loss: {ep_loss:.4f}", flush=True)
        print(f"Val Loss: {val_loss:.4f}", flush=True)
        print(f"Learning Rate: {lr:.2e}", flush=True)
        print(f"Val Metrics (Normalized): {val_metrics}", flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
            print("Saved best model (in memory)", flush=True)
        else:
            patience_count += 1
        if patience_count >= patience:
            print(f"Early stopping at epoch {ep+1}", flush=True)
            break
    print("=" * 80, flush=True)
    print("[lstm_gru] 训练结束", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    with torch.no_grad():
        x_s, x_st, _ = to_tensor(X_val_seq, X_val_static, y_val_norm)
        y_val_pred_norm = model(x_s, x_st).cpu().numpy()
        x_s, x_st, _ = to_tensor(X_test_seq, X_test_static, y_test_norm)
        y_test_pred_norm = model(x_s, x_st).cpu().numpy()
    out = _pack_metrics_result(
        y_val_norm, y_val_pred_norm, y_val_raw, y_val_mean, y_val_std,
        y_test_norm, y_test_pred_norm, y_test_raw, y_test_mean, y_test_std,
    )
    out["status"] = "OK"
    return out


def _run_graph_attention_lstm(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Graph Attention LSTM 基线：与 lstm_gru 相同流程，model_kind='graph_attention_lstm'。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    train_samples = kwargs.get("train_samples")
    val_samples = kwargs.get("val_samples")
    test_samples = kwargs.get("test_samples")
    if not all([train_samples, val_samples, test_samples]):
        return {"status": "ERROR", "reason": "graph_attention_lstm 需要 train/val/test samples"}
    max_len = 120
    try:
        lengths = [
            (s.get("user_profile") or np.zeros((1, 1))).shape[-1]
            for s in train_samples + val_samples + test_samples
            if s.get("user_profile") is not None
        ]
        if lengths:
            max_len = max(max(lengths), 64)
    except Exception:
        pass
    X_train_seq, X_train_static, y_train_norm, y_train_raw, y_train_mean, y_train_std = _build_sequence_dataset(
        train_samples, max_len=max_len
    )
    X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std = _build_sequence_dataset(
        val_samples, max_len=max_len
    )
    X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std = _build_sequence_dataset(
        test_samples, max_len=max_len
    )
    if len(X_train_seq) == 0 or len(X_val_seq) == 0 or len(X_test_seq) == 0:
        return {"status": "SKIP", "reason": "empty sequence data"}
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    weights = getattr(TrainConfig(), "loss_weights", [0.8, 0.6, 0.4, 0.3])
    config = TrainConfig()
    epochs = min(getattr(config, "num_epochs", 100), 80)
    patience = getattr(config, "early_stop_patience", 15)
    lr = getattr(config, "learning_rate", 1e-4)
    batch_size = min(getattr(config, "batch_size", 64), 128)

    model = _SeqRegressor(seq_dim, static_dim, 4, "graph_attention_lstm", hidden=96).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=getattr(config, "weight_decay", 1e-4))
    best_val_loss = float("inf")
    best_state = None
    patience_count = 0

    def to_tensor(*arrs):
        return [torch.from_numpy(np.asarray(a)).float().to(device) for a in arrs]

    print("\n[graph_attention_lstm] 开始训练...", flush=True)
    print("=" * 80, flush=True)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(X_train_seq))
        n_batches = max(1, len(perm) // batch_size)
        ep_loss = 0.0
        for b in range(n_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            x_s, x_st, y = to_tensor(X_train_seq[idx], X_train_static[idx], y_train_norm[idx])
            opt.zero_grad()
            pred = model(x_s, x_st)
            loss = _weighted_smooth_l1_torch(pred, y, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
        ep_loss /= n_batches
        model.eval()
        with torch.no_grad():
            x_s, x_st, y = to_tensor(X_val_seq, X_val_static, y_val_norm)
            pred = model(x_s, x_st)
            val_loss = _weighted_smooth_l1_torch(pred, y, weights).item()
            val_pred_np = pred.cpu().numpy()
            val_true_np = y.cpu().numpy()
        val_metrics = calculate_metrics(val_true_np, val_pred_np)
        print(f"\nEpoch {ep+1}/{epochs}", flush=True)
        print(f"Train Loss: {ep_loss:.4f}", flush=True)
        print(f"Val Loss: {val_loss:.4f}", flush=True)
        print(f"Learning Rate: {lr:.2e}", flush=True)
        print(f"Val Metrics (Normalized): {val_metrics}", flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
            print("Saved best model (in memory)", flush=True)
        else:
            patience_count += 1
        if patience_count >= patience:
            print(f"Early stopping at epoch {ep+1}", flush=True)
            break
    print("=" * 80, flush=True)
    print("[graph_attention_lstm] 训练结束", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    with torch.no_grad():
        x_s, x_st, _ = to_tensor(X_val_seq, X_val_static, y_val_norm)
        y_val_pred_norm = model(x_s, x_st).cpu().numpy()
        x_s, x_st, _ = to_tensor(X_test_seq, X_test_static, y_test_norm)
        y_test_pred_norm = model(x_s, x_st).cpu().numpy()
    out = _pack_metrics_result(
        y_val_norm, y_val_pred_norm, y_val_raw, y_val_mean, y_val_std,
        y_test_norm, y_test_pred_norm, y_test_raw, y_test_mean, y_test_std,
    )
    out["status"] = "OK"
    return out


# ---------------------------------------------------------------------------
# 通用：序列+静态 Torch 基线训练与评估（供 TCN/DLinear/VanillaTransformer 等复用）
# ---------------------------------------------------------------------------

def _train_eval_seq_static_torch(
    model: Any,
    model_name: str,
    X_train_seq: np.ndarray,
    X_train_static: np.ndarray,
    y_train_norm: np.ndarray,
    X_val_seq: np.ndarray,
    X_val_static: np.ndarray,
    y_val_norm: np.ndarray,
    y_val_raw: np.ndarray,
    y_val_mean: np.ndarray,
    y_val_std: np.ndarray,
    X_test_seq: np.ndarray,
    X_test_static: np.ndarray,
    y_test_norm: np.ndarray,
    y_test_raw: np.ndarray,
    y_test_mean: np.ndarray,
    y_test_std: np.ndarray,
    device: Any,
    forward_extra_fn: Optional[callable] = None,
    override_lr: Optional[float] = None,
) -> Dict[str, Any]:
    """训练并评估一个 (x_seq, x_static) -> pred 的 torch 模型，返回 _pack_metrics_result 格式。override_lr 用于易 nan 模型（如 Informer）降低学习率。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    weights = getattr(TrainConfig(), "loss_weights", [0.8, 0.6, 0.4, 0.3])
    config = TrainConfig()
    epochs = min(getattr(config, "num_epochs", 100), 80)
    patience = getattr(config, "early_stop_patience", 15)
    lr = override_lr if override_lr is not None else getattr(config, "learning_rate", 1e-4)
    batch_size = min(getattr(config, "batch_size", 64), 128)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=getattr(config, "weight_decay", 1e-4))
    best_val_loss = float("inf")
    best_state = None
    patience_count = 0

    def to_tensor(*arrs):
        return [torch.from_numpy(np.asarray(a)).float().to(device) for a in arrs]

    def forward_batch(x_s: Any, x_st: Any, extra: Optional[dict] = None):
        if extra:
            return model(x_s, x_st, **extra)
        return model(x_s, x_st)

    extra = forward_extra_fn(device) if forward_extra_fn else None
    print("\n[%s] 开始训练..." % model_name, flush=True)
    print("=" * 80, flush=True)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(X_train_seq))
        n_batches = max(1, len(perm) // batch_size)
        ep_loss = 0.0
        for b in range(n_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            x_s, x_st, y = to_tensor(X_train_seq[idx], X_train_static[idx], y_train_norm[idx])
            opt.zero_grad()
            pred = forward_batch(x_s, x_st, extra)
            loss = _weighted_smooth_l1_torch(pred, y, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
        ep_loss /= n_batches
        model.eval()
        with torch.no_grad():
            x_s, x_st, y = to_tensor(X_val_seq, X_val_static, y_val_norm)
            pred = forward_batch(x_s, x_st, extra)
            val_loss = _weighted_smooth_l1_torch(pred, y, weights).item()
            val_pred_np = pred.cpu().numpy()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"Epoch {ep+1}/{epochs} Train Loss: {ep_loss:.4f} Val Loss: {val_loss:.4f}", flush=True)
        if patience_count >= patience:
            print(f"Early stopping at epoch {ep+1}", flush=True)
            break
    print("=" * 80, flush=True)
    print("[%s] 训练结束" % model_name, flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    with torch.no_grad():
        x_s, x_st, _ = to_tensor(X_val_seq, X_val_static, y_val_norm)
        y_val_pred_norm = forward_batch(x_s, x_st, extra).cpu().numpy()
        x_s, x_st, _ = to_tensor(X_test_seq, X_test_static, y_test_norm)
        y_test_pred_norm = forward_batch(x_s, x_st, extra).cpu().numpy()
    out = _pack_metrics_result(
        y_val_norm, y_val_pred_norm, y_val_raw, y_val_mean, y_val_std,
        y_test_norm, y_test_pred_norm, y_test_raw, y_test_mean, y_test_std,
    )
    out["status"] = "OK"
    return out


def _get_seq_static_data(kwargs: Any, max_len: int = 120) -> Optional[Tuple]:
    """从 kwargs 取 train/val/test samples 并构建序列数据集；失败返回 None。"""
    train_samples = kwargs.get("train_samples")
    val_samples = kwargs.get("val_samples")
    test_samples = kwargs.get("test_samples")
    if not all([train_samples, val_samples, test_samples]):
        return None
    try:
        lengths = [
            (s.get("user_profile") or np.zeros((1, 1))).shape[-1]
            for s in train_samples + val_samples + test_samples
            if s.get("user_profile") is not None
        ]
        if lengths:
            max_len = max(max(lengths), 64)
    except Exception:
        pass
    X_train_seq, X_train_static, y_train_norm, y_train_raw, y_train_mean, y_train_std = _build_sequence_dataset(
        train_samples, max_len=max_len
    )
    X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std = _build_sequence_dataset(val_samples, max_len=max_len)
    X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std = _build_sequence_dataset(test_samples, max_len=max_len)
    if len(X_train_seq) == 0 or len(X_val_seq) == 0 or len(X_test_seq) == 0:
        return None
    return (
        X_train_seq, X_train_static, y_train_norm, y_train_raw, y_train_mean, y_train_std,
        X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
        X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std,
    )


def _run_tcn(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """TCN 基线：因果卷积 + 静态，与 LSTM 同数据口径。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    data = _get_seq_static_data(kwargs)
    if data is None:
        return {"status": "ERROR", "reason": "tcn 需要 train/val/test samples"}
    (X_train_seq, X_train_static, y_train_norm, _, _, _,
     X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
     X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std) = data
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    model = _TCNRegressor(seq_dim, static_dim, 4).to(device)
    return _train_eval_seq_static_torch(
        model, "tcn",
        X_train_seq, X_train_static, y_train_norm,
        X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
        X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std,
        device,
    )


def _run_vanilla_transformer(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Vanilla Transformer 基线：序列自注意力 + 静态。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    data = _get_seq_static_data(kwargs)
    if data is None:
        return {"status": "ERROR", "reason": "vanilla_transformer 需要 train/val/test samples"}
    (X_train_seq, X_train_static, y_train_norm, _, _, _,
     X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
     X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std) = data
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    model = _VanillaTransformerRegressor(seq_dim, static_dim, 4).to(device)
    return _train_eval_seq_static_torch(
        model, "vanilla_transformer",
        X_train_seq, X_train_static, y_train_norm,
        X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
        X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std,
        device,
    )


def _run_patchtst_backbone(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """PatchTST 纯 backbone 基线：Patch 嵌入 + Transformer + 静态。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    data = _get_seq_static_data(kwargs)
    if data is None:
        return {"status": "ERROR", "reason": "patchtst_backbone 需要 train/val/test samples"}
    (X_train_seq, X_train_static, y_train_norm, _, _, _,
     X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
     X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std) = data
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    model = _PatchTSTBackboneRegressor(seq_dim, static_dim, 4).to(device)
    return _train_eval_seq_static_torch(
        model, "patchtst_backbone",
        X_train_seq, X_train_static, y_train_norm,
        X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
        X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std,
        device,
    )


def _run_fedformer_timesnet(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """FEDformer/TimesNet 风格基线：频域 + 静态。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    data = _get_seq_static_data(kwargs)
    if data is None:
        return {"status": "ERROR", "reason": "fedformer_timesnet 需要 train/val/test samples"}
    (X_train_seq, X_train_static, y_train_norm, _, _, _,
     X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
     X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std) = data
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    seq_len = int(X_train_seq.shape[1])
    model = _FEDformerTimesNetRegressor(seq_dim, static_dim, 4, seq_len=seq_len).to(device)
    return _train_eval_seq_static_torch(
        model, "fedformer_timesnet",
        X_train_seq, X_train_static, y_train_norm,
        X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
        X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std,
        device,
    )


def _run_dlinear_nonstationary(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """DLinear 基线：最后一拍 + 静态线性。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    data = _get_seq_static_data(kwargs)
    if data is None:
        return {"status": "ERROR", "reason": "dlinear_nonstationary 需要 train/val/test samples"}
    (X_train_seq, X_train_static, y_train_norm, _, _, _,
     X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
     X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std) = data
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    model = _DLinearRegressor(seq_dim, static_dim, 4).to(device)
    return _train_eval_seq_static_torch(
        model, "dlinear_nonstationary",
        X_train_seq, X_train_static, y_train_norm,
        X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
        X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std,
        device,
    )


def _run_informer_autoformer(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Informer/Autoformer 风格基线：Transformer + 静态。输入做 z-score + clip 防 nan。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    data = _get_seq_static_data(kwargs)
    if data is None:
        return {"status": "ERROR", "reason": "informer_autoformer 需要 train/val/test samples"}
    (X_train_seq, X_train_static, y_train_norm, _, _, _,
     X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
     X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std) = data
    # 序列与静态按训练集 z-score 并 clip 到 [-10, 10]，避免 Transformer 输入尺度过大导致 nan
    X_train_seq = np.nan_to_num(X_train_seq, nan=0.0, posinf=0.0, neginf=0.0)
    X_train_static = np.nan_to_num(X_train_static, nan=0.0, posinf=0.0, neginf=0.0)
    seq_mean = X_train_seq.reshape(-1, X_train_seq.shape[-1]).mean(axis=0, keepdims=True)
    seq_std = X_train_seq.reshape(-1, X_train_seq.shape[-1]).std(axis=0, keepdims=True)
    seq_std = np.where(seq_std < 1e-6, 1.0, seq_std)
    st_mean = X_train_static.mean(axis=0, keepdims=True)
    st_std = X_train_static.std(axis=0, keepdims=True)
    st_std = np.where(st_std < 1e-6, 1.0, st_std)
    X_train_seq = np.clip((X_train_seq - seq_mean) / seq_std, -10.0, 10.0).astype(np.float32)
    X_train_static = np.clip((X_train_static - st_mean) / st_std, -10.0, 10.0).astype(np.float32)
    X_val_seq = np.clip((np.nan_to_num(X_val_seq, nan=0.0, posinf=0.0, neginf=0.0) - seq_mean) / seq_std, -10.0, 10.0).astype(np.float32)
    X_val_static = np.clip((np.nan_to_num(X_val_static, nan=0.0, posinf=0.0, neginf=0.0) - st_mean) / st_std, -10.0, 10.0).astype(np.float32)
    X_test_seq = np.clip((np.nan_to_num(X_test_seq, nan=0.0, posinf=0.0, neginf=0.0) - seq_mean) / seq_std, -10.0, 10.0).astype(np.float32)
    X_test_static = np.clip((np.nan_to_num(X_test_static, nan=0.0, posinf=0.0, neginf=0.0) - st_mean) / st_std, -10.0, 10.0).astype(np.float32)
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    model = _InformerAutoformerRegressor(seq_dim, static_dim, 4).to(device)
    # 使用较低学习率避免 Transformer 训练中段出现 nan
    return _train_eval_seq_static_torch(
        model, "informer_autoformer",
        X_train_seq, X_train_static, y_train_norm,
        X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
        X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std,
        device,
        override_lr=5e-5,
    )


def _run_mtgnn(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """MTGNN 风格基线：图（通道相关）+ 时序卷积 + 静态。"""
    if not TORCH_AVAILABLE or torch is None:
        return {"status": "NOT_IMPLEMENTED", "reason": "需要 torch"}
    data = _get_seq_static_data(kwargs)
    if data is None:
        return {"status": "ERROR", "reason": "mtgnn 需要 train/val/test samples"}
    (X_train_seq, X_train_static, y_train_norm, _, _, _,
     X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
     X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std) = data
    seq_dim = int(X_train_seq.shape[2])
    static_dim = int(X_train_static.shape[1])
    model = _MTGNNRegressor(seq_dim, static_dim, 4).to(device)
    corr = np.corrcoef(X_train_seq.reshape(-1, X_train_seq.shape[2]).T)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    adj = np.abs(corr)
    adj = (adj + adj.T) / 2
    adj = torch.from_numpy(adj.astype(np.float32)).to(device)

    def extra_fn(dev: Any):
        return {"adj": adj}

    return _train_eval_seq_static_torch(
        model, "mtgnn",
        X_train_seq, X_train_static, y_train_norm,
        X_val_seq, X_val_static, y_val_norm, y_val_raw, y_val_mean, y_val_std,
        X_test_seq, X_test_static, y_test_norm, y_test_raw, y_test_mean, y_test_std,
        device,
        forward_extra_fn=extra_fn,
    )


# ---------------------------------------------------------------------------
# 模型 Runner 注册表：model_key -> (run_fn or None)
# ---------------------------------------------------------------------------

def _run_not_implemented(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    **kwargs: Any,
) -> Dict[str, Any]:
    """占位：模型未实现时返回 NOT_IMPLEMENTED"""
    return {"status": "NOT_IMPLEMENTED", "reason": f"模型 {model_key} 尚未实现，请在实现后于本脚本中注册"}


def _run_rolling_avg(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    **kwargs: Any,
) -> Dict[str, Any]:
    return run_rolling_avg_baseline(train_loader, val_loader, test_loader, device)


# model_key -> 运行函数 (train_loader, val_loader, test_loader, device, **kwargs) -> result_dict
MODEL_RUNNERS: Dict[str, callable] = {
    # 主模型
    "graph_omvd_v2": _run_graph_omvd_v2,
    # 经典时序
    "arima_sarima": _run_arima_sarima,
    "prophet": _run_prophet,
    # 树模型
    "xgboost_lightgbm": _run_xgboost_lightgbm,
    # 基础深度学习
    "lstm_gru": _run_lstm_gru,
    "tcn": _run_tcn,
    # Transformer 类
    "vanilla_transformer": _run_vanilla_transformer,
    # 时序 SOTA
    "informer_autoformer": _run_informer_autoformer,
    "patchtst_backbone": _run_patchtst_backbone,
    "fedformer_timesnet": _run_fedformer_timesnet,
    "dlinear_nonstationary": _run_dlinear_nonstationary,
    # 图时序
    "mtgnn": _run_mtgnn,
    "graph_attention_lstm": _run_graph_attention_lstm,
}


def get_runner(model_key: str):
    """获取模型运行函数；若未注册则返回占位函数"""
    return MODEL_RUNNERS.get(model_key, lambda **kw: {"status": "NOT_IMPLEMENTED", "reason": f"未注册: {model_key}"})


# ---------------------------------------------------------------------------
# 主流程：遍历实验、运行、写表
# ---------------------------------------------------------------------------

def run_one_experiment(
    entry: ExperimentEntry,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: Any,
    train_samples: Optional[list] = None,
    val_samples: Optional[list] = None,
    test_samples: Optional[list] = None,
    stats: Optional[dict] = None,
    num_categories: Optional[int] = None,
) -> Dict[str, Any]:
    """单条实验：根据 model_key 调用对应 Runner，返回统一结果字典"""
    run_fn = get_runner(entry.model_key)
    result = run_fn(
        model_key=entry.model_key,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        stats=stats,
        num_categories=num_categories,
    )
    result["model_type"] = entry.model_type
    result["model_name"] = entry.model_name
    result["core_goal"] = entry.core_goal
    result["model_key"] = entry.model_key
    return result


def results_to_row(result: Dict[str, Any]) -> Dict[str, Any]:
    """将单条实验结果转为表格行（便于写 CSV）"""
    row = {
        "model_type": result.get("model_type", ""),
        "model_name": result.get("model_name", ""),
        "model_key": result.get("model_key", ""),
        "core_goal": result.get("core_goal", ""),
        "status": result.get("status", "UNKNOWN"),
        "best_val_loss": "",
        "val_MAE": "",
        "val_R2": "",
        "val_Correlation": "",
        "val_t1_MAE": "",
        "val_t1_R2": "",
        "val_t1_Correlation": "",
        "val_original_MAE": "",
        "val_original_R2": "",
        "val_original_Correlation": "",
        "test_MAE": "",
        "test_R2": "",
        "test_Correlation": "",
    }
    if result.get("status") != "OK":
        row["reason"] = result.get("reason", "")
        return row
    row["best_val_loss"] = result.get("best_val_loss", "")
    vm = result.get("val_metrics") or {}
    row["val_MAE"] = vm.get("MAE", "")
    row["val_R2"] = vm.get("R2", "")
    row["val_Correlation"] = vm.get("Correlation", "")
    vm_t1 = result.get("val_metrics_normalized_t1") or {}
    row["val_t1_MAE"] = vm_t1.get("MAE", "")
    row["val_t1_R2"] = vm_t1.get("R2", "")
    row["val_t1_Correlation"] = vm_t1.get("Correlation", "")
    vm_org = result.get("val_metrics_original") or {}
    row["val_original_MAE"] = vm_org.get("MAE", "")
    row["val_original_R2"] = vm_org.get("R2", "")
    row["val_original_Correlation"] = vm_org.get("Correlation", "")
    tm = result.get("test_metrics") or {}
    row["test_MAE"] = tm.get("MAE", "")
    row["test_R2"] = tm.get("R2", "")
    row["test_Correlation"] = tm.get("Correlation", "")
    return row


def main():
    parser = argparse.ArgumentParser(description="对比实验：训练/验证/评估所有注册模型")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH, help="processed_data.pkl 路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_csv", type=str, default="", help="结果 CSV 路径，默认 RESULTS_PATH/comparison_results_<time>.csv")
    parser.add_argument("--append", action="store_true", help="若 output_csv 已存在则追加行（用于多环境调度时合并到同一 CSV）")
    parser.add_argument("--models", type=str, nargs="*", default=[], help="仅运行指定 model_key，默认全部")
    args = parser.parse_args()

    set_seed(args.seed)

    # nohup 重定向时让 stdout 行缓冲，便于在 nohup_comparison.log 中实时看到每个 epoch
    try:
        if not sys.stdout.isatty():
            sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    # 实验列表
    experiments = get_experiment_list()
    if args.models:
        experiments = [e for e in experiments if e.model_key in args.models]
        if not experiments:
            print("未匹配到任何 model_key，退出", flush=True)
            sys.exit(1)

    requested_keys = {e.model_key for e in experiments}
    needs_torch = any(k in TORCH_REQUIRED_MODELS for k in requested_keys)
    if needs_torch and not TORCH_AVAILABLE:
        err_msg = getattr(sys.modules[__name__], "_TORCH_IMPORT_ERROR", None)
        err_str = str(err_msg) if err_msg else "未安装或导入失败"
        print("当前环境 PyTorch 不可用，需要 torch 的模型将被跳过。", flush=True)
        print("  import 错误: %s" % (err_str[:200] + "..." if len(str(err_str)) > 200 else err_str), flush=True)

    if TORCH_AVAILABLE:
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}", flush=True)
    else:
        device = "cpu(no-torch)"
        print("Using device: cpu(no-torch)", flush=True)

    # 加载数据（与 train_graph_omvd_v2 / 消融实验对齐：同一 train_ratio / val_ratio / seed）
    if not os.path.exists(args.data_path):
        print(f"数据文件不存在: {args.data_path}", flush=True)
        sys.exit(1)
    train_config = TrainConfig()
    train_samples, val_samples, test_samples, stats, num_categories = load_data_and_split(
        args.data_path,
        BLACKLIST_FILE,
        train_ratio=train_config.train_ratio,
        val_ratio=train_config.val_ratio,
        test_ratio=getattr(train_config, "test_ratio", 0.15),
        seed=args.seed,
    )
    print(f"Train: {len(train_samples):,}  Val: {len(val_samples):,}  Test: {len(test_samples):,}", flush=True)

    # 仅在需要 torch 且当前环境 torch 可用时才构建 DataLoader
    if needs_torch and TORCH_AVAILABLE:
        LiveStreamDataset, collate_fn = _import_train_components()
        if LiveStreamDataset is None or collate_fn is None:
            print("无法导入 LiveStreamDataset / collate_fn，请确保 train/train_graph_omvd_v2.py 或 train_graph_omvd.py 可用", flush=True)
            sys.exit(1)

        config = TrainConfig()
        loss_type = getattr(config, "loss_type", "weighted_smooth_l1")
        use_log_target = getattr(config, "use_log_target", True)
        train_dataset = LiveStreamDataset(train_samples, stats, loss_type=loss_type, use_log_target=use_log_target)
        val_dataset = LiveStreamDataset(val_samples, stats, loss_type=loss_type, use_log_target=use_log_target)
        test_dataset = LiveStreamDataset(test_samples, stats, loss_type=loss_type, use_log_target=use_log_target)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    else:
        train_loader = None
        val_loader = None
        test_loader = None

    results: List[Dict[str, Any]] = []
    for i, entry in enumerate(experiments):
        print(f"\n[{i+1}/{len(experiments)}] {entry.model_type} | {entry.model_name} | {entry.core_goal}", flush=True)
        res = run_one_experiment(
            entry,
            train_loader,
            val_loader,
            test_loader,
            device,
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            stats=stats,
            num_categories=num_categories,
        )
        results.append(res)
        row = results_to_row(res)
        if res.get("status") == "OK":
            print(f"  Val Loss: {row.get('best_val_loss')}  Val R2: {row.get('val_R2')}  Test R2: {row.get('test_R2')}", flush=True)
            if "val_metrics" in res:
                print(f"  Val Metrics (Normalized): {res.get('val_metrics')}", flush=True)
            if "val_metrics_normalized_t1" in res and res.get("val_metrics_normalized_t1") is not None:
                print(f"  Val Metrics (Normalized, T+1): {res.get('val_metrics_normalized_t1')}", flush=True)
            if "val_metrics_original" in res:
                print(f"  Val Metrics (Original): {res.get('val_metrics_original')}", flush=True)
            if "test_metrics_normalized" in res:
                print(f"  Test Metrics (Normalized): {res.get('test_metrics_normalized')}", flush=True)
            if "test_metrics_normalized_t1" in res and res.get("test_metrics_normalized_t1") is not None:
                print(f"  Test Metrics (Normalized, T+1): {res.get('test_metrics_normalized_t1')}", flush=True)
            if "test_metrics" in res:
                print(f"  Test Metrics (Original): {res.get('test_metrics')}", flush=True)
        else:
            print(f"  Status: {res.get('status')}  {res.get('reason', '')}", flush=True)

    # 写 CSV
    os.makedirs(RESULTS_PATH, exist_ok=True)
    out_csv = args.output_csv or os.path.join(RESULTS_PATH, f"comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    fieldnames = [
        "model_type",
        "model_name",
        "model_key",
        "core_goal",
        "status",
        "best_val_loss",
        "val_MAE",
        "val_R2",
        "val_Correlation",
        "val_t1_MAE",
        "val_t1_R2",
        "val_t1_Correlation",
        "val_original_MAE",
        "val_original_R2",
        "val_original_Correlation",
        "test_MAE",
        "test_R2",
        "test_Correlation",
        "reason",
    ]
    file_exists = os.path.isfile(out_csv)
    write_header = not (getattr(args, "append", False) and file_exists)
    with open(out_csv, "a" if (getattr(args, "append", False) and file_exists) else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for res in results:
            w.writerow(results_to_row(res))
    print(f"\n结果已写入: {out_csv}" + (" (追加)" if getattr(args, "append", False) and file_exists else ""), flush=True)

    # 控制台简表
    print("\n" + "=" * 100, flush=True)
    print("对比实验汇总", flush=True)
    print("=" * 100, flush=True)
    for res in results:
        row = results_to_row(res)
        print(f"  {row['model_name']:20s} | {row['status']:18s} | val_loss={str(row.get('best_val_loss')):10s} | test_R2={str(row.get('test_R2')):8s} | {row.get('core_goal', '')[:50]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
