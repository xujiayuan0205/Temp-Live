# -*- coding: utf-8 -*-
"""
数据集统计脚本：输出论文所需的数据集各项统计（场次、样本数、特征维度、目标分布等）。
用法：
  python dataset_statistics.py --data_path /path/to/processed_data.pkl [--blacklist log/anomalous_sessions.txt] [--seed 42] [--out dataset_stats.txt]
"""
from __future__ import annotations

import os
import sys
import argparse
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional

import numpy as np

# 项目根目录（preprocessing 的上级）
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODES_DIR not in sys.path:
    sys.path.insert(0, _CODES_DIR)
from config import PROJECT_ROOT, DEFAULT_PROCESSED_PKL


def load_blacklist(blacklist_file: str) -> set:
    """加载黑名单场次路径集合（与 run_comparison_experiments 一致）"""
    blacklist_sessions = set()
    if not blacklist_file or not os.path.isfile(blacklist_file):
        return blacklist_sessions
    try:
        with open(blacklist_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "场次=" in line:
                    try:
                        seg = line.split("场次=", 1)[1]
                        path = seg.split(", t=", 1)[0].strip()
                        if path and os.path.isabs(path):
                            blacklist_sessions.add(os.path.realpath(os.path.normpath(path)))
                        continue
                    except Exception:
                        pass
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


def split_by_sessions(
    samples: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict], Dict[str, List[str]]]:
    """按场次划分 train/val/test，与 run_comparison_experiments.load_data_and_split 一致"""
    np.random.seed(seed)
    session_to_samples = defaultdict(list)
    for s in samples:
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

    session_ids = {
        "train": train_sessions,
        "val": val_sessions,
        "test": test_sessions,
    }
    return train_samples, val_samples, test_samples, session_ids


def get_feature_dims(sample: Dict) -> Dict[str, Any]:
    """从单样本推断特征维度"""
    dims = {}
    temporal_keys = ["user_profile", "product_selection", "livestream_data", "event_data", "spoken_text"]
    temporal_total = 0
    for key in temporal_keys:
        arr = sample.get(key)
        if arr is not None:
            arr = np.asarray(arr)
            if arr.ndim == 2:
                temporal_total += arr.shape[0]
            elif arr.ndim == 1:
                temporal_total += 1
    dims["temporal_dim"] = temporal_total

    g = sample.get("global_features")
    global_dim = int(np.asarray(g).size) if g is not None else 0
    p = sample.get("product_features")
    product_dim = int(np.asarray(p).size) if p is not None else 0
    dims["global_dim"] = global_dim
    dims["product_dim"] = product_dim
    dims["static_dim"] = global_dim + product_dim
    dims["target_steps"] = 4  # 多步 T+1, T+3, T+5, T+10
    return dims


def collect_target_raw(samples: List[Dict]) -> np.ndarray:
    """收集所有样本的 target_multi 原始值，形状 (N, 4)"""
    rows = []
    for s in samples:
        if "target_multi" in s and s["target_multi"] is not None:
            y = np.asarray(s["target_multi"], dtype=np.float64).reshape(-1)
            if y.size >= 4:
                y = y[:4]
            elif y.size == 1:
                y = np.repeat(y, 4)
            else:
                y = np.pad(y, (0, 4 - y.size), mode="edge")
        else:
            t = float(s.get("target", 0.0))
            y = np.array([t, t, t, t], dtype=np.float64)
        rows.append(y)
    if not rows:
        return np.zeros((0, 4), dtype=np.float64)
    return np.vstack(rows)


def target_distribution(y: np.ndarray) -> Dict[str, Any]:
    """计算目标分布的均值、方差、分位数"""
    if y.size == 0:
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "percentiles": {}}
    y_flat = y[np.isfinite(y)]
    if y_flat.size == 0:
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "percentiles": {}}
    pct = [1, 5, 25, 50, 75, 95, 99]
    percentiles = {q: float(np.nanpercentile(y_flat, q)) for q in pct}
    return {
        "mean": float(np.mean(y_flat)),
        "std": float(np.std(y_flat)),
        "min": float(np.min(y_flat)),
        "max": float(np.max(y_flat)),
        "percentiles": percentiles,
    }


def run_statistics(
    data_path: str,
    blacklist_file: Optional[str] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """执行完整统计，返回结构化字典"""
    import pickle

    with open(data_path, "rb") as f:
        raw = pickle.load(f)
    if isinstance(raw, dict) and "samples" in raw:
        all_samples = raw["samples"]
    else:
        all_samples = raw

    n_total_before_blacklist = len(all_samples)
    blacklist = load_blacklist(blacklist_file) if blacklist_file else set()
    use_blacklist = len(blacklist) > 0
    if use_blacklist:
        all_samples, n_removed = filter_blacklist_samples(all_samples, blacklist)
    else:
        n_removed = 0
    n_total = len(all_samples)

    train_samples, val_samples, test_samples, session_ids = split_by_sessions(
        all_samples, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )
    n_sessions_total = len(session_ids["train"]) + len(session_ids["val"]) + len(session_ids["test"])
    n_train_s, n_val_s, n_test_s = len(session_ids["train"]), len(session_ids["val"]), len(session_ids["test"])
    n_train, n_val, n_test = len(train_samples), len(val_samples), len(test_samples)

    # 特征维度（取第一个有效样本）
    feature_dims = {}
    for s in all_samples:
        try:
            feature_dims = get_feature_dims(s)
            break
        except Exception:
            continue
    if not feature_dims:
        feature_dims = {"temporal_dim": 83, "global_dim": 20, "product_dim": 21, "static_dim": 41, "target_steps": 4}

    # 目标分布：整体 + 各划分
    y_all = collect_target_raw(all_samples)
    y_train = collect_target_raw(train_samples)
    y_val = collect_target_raw(val_samples)
    y_test = collect_target_raw(test_samples)

    target_all = target_distribution(y_all)
    target_train = target_distribution(y_train)
    target_val = target_distribution(y_val)
    target_test = target_distribution(y_test)

    # 按步长（T+1, T+3, T+5, T+10）的统计
    step_names = ["T+1", "T+3", "T+5", "T+10"]
    target_by_step = {}
    for i, name in enumerate(step_names):
        if y_all.shape[1] > i:
            col = y_all[:, i]
            target_by_step[name] = target_distribution(col)

    return {
        "data_path": data_path,
        "blacklist_file": blacklist_file,
        "use_blacklist": use_blacklist,
        "n_blacklist_sessions": len(blacklist),
        "n_samples_before_blacklist": n_total_before_blacklist,
        "n_samples_removed_by_blacklist": n_removed,
        "n_samples_total": n_total,
        "n_sessions_total": n_sessions_total,
        "n_sessions_train": n_train_s,
        "n_sessions_val": n_val_s,
        "n_sessions_test": n_test_s,
        "n_samples_train": n_train,
        "n_samples_val": n_val,
        "n_samples_test": n_test,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "feature_dims": feature_dims,
        "target_distribution_all": target_all,
        "target_distribution_train": target_train,
        "target_distribution_val": target_val,
        "target_distribution_test": target_test,
        "target_by_step": target_by_step,
    }


def format_report(stats: Dict[str, Any]) -> str:
    """格式化为可写入论文/文档的文本报告"""
    lines = []
    lines.append("=" * 60)
    lines.append("数据集统计报告（论文用）")
    lines.append("=" * 60)
    lines.append(f"数据路径: {stats['data_path']}")
    lines.append(f"是否使用黑名单: {stats['use_blacklist']}")
    if stats["blacklist_file"]:
        lines.append(f"黑名单文件: {stats['blacklist_file']}")
    if stats["use_blacklist"]:
        lines.append(f"黑名单场次数: {stats['n_blacklist_sessions']}")
        lines.append(f"应用黑名单前样本数: {stats['n_samples_before_blacklist']}")
        lines.append(f"黑名单过滤样本数: {stats['n_samples_removed_by_blacklist']}")
        pct = 100.0 * stats["n_samples_removed_by_blacklist"] / max(1, stats["n_samples_before_blacklist"])
        lines.append(f"黑名单过滤比例: {pct:.2f}%")
    lines.append("")
    lines.append("--- 场次与样本数 ---")
    lines.append(f"场次总数: {stats['n_sessions_total']}")
    lines.append(f"  - 训练场次: {stats['n_sessions_train']} ({100*stats['train_ratio']:.0f}%)")
    lines.append(f"  - 验证场次: {stats['n_sessions_val']} ({100*stats['val_ratio']:.0f}%)")
    lines.append(f"  - 测试场次: {stats['n_sessions_test']} ({100*stats['test_ratio']:.0f}%)")
    lines.append(f"样本总数（划分后）: {stats['n_samples_total']}")
    lines.append(f"  - 训练样本: {stats['n_samples_train']}")
    lines.append(f"  - 验证样本: {stats['n_samples_val']}")
    lines.append(f"  - 测试样本: {stats['n_samples_test']}")
    lines.append(f"划分种子: {stats['seed']}")
    lines.append("")
    dims = stats["feature_dims"]
    lines.append("--- 特征维度 ---")
    lines.append(f"时序特征维度: {dims['temporal_dim']} (user_profile + product_selection + livestream_data + event_data + spoken_text)")
    lines.append(f"全局特征维度: {dims['global_dim']} (场次级)")
    lines.append(f"商品特征维度: {dims['product_dim']}")
    lines.append(f"静态特征总维度: {dims['static_dim']} (global + product)")
    lines.append(f"预测目标步数: {dims['target_steps']} (T+1, T+3, T+5, T+10)")
    lines.append("")
    lines.append("--- 目标分布（原始空间，多步累计 GMV 增量）---")
    for scope, key in [("全体", "target_distribution_all"), ("训练集", "target_distribution_train"), ("验证集", "target_distribution_val"), ("测试集", "target_distribution_test")]:
        t = stats[key]
        lines.append(f"  [{scope}] mean={t['mean']:.4f}, std={t['std']:.4f}, min={t['min']:.4f}, max={t['max']:.4f}")
        lines.append(f"    分位数: p1={t['percentiles'].get(1, np.nan):.4f}, p25={t['percentiles'].get(25, np.nan):.4f}, p50={t['percentiles'].get(50, np.nan):.4f}, p75={t['percentiles'].get(75, np.nan):.4f}, p99={t['percentiles'].get(99, np.nan):.4f}")
    lines.append("")
    lines.append("--- 按步长目标分布（全体）---")
    for step_name, t in stats["target_by_step"].items():
        lines.append(f"  {step_name}: mean={t['mean']:.4f}, std={t['std']:.4f}, min={t['min']:.4f}, max={t['max']:.4f}")
    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)


def format_markdown_table(stats: Dict[str, Any]) -> str:
    """生成可直接粘贴到论文 MD 的 Markdown 表格"""
    lines = []
    lines.append("### 数据集统计表")
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|------|------|")
    lines.append(f"| 场次总数 | {stats['n_sessions_total']} |")
    lines.append(f"| 训练场次 | {stats['n_sessions_train']} |")
    lines.append(f"| 验证场次 | {stats['n_sessions_val']} |")
    lines.append(f"| 测试场次 | {stats['n_sessions_test']} |")
    lines.append(f"| 样本总数 | {stats['n_samples_total']} |")
    lines.append(f"| 训练样本数 | {stats['n_samples_train']} |")
    lines.append(f"| 验证样本数 | {stats['n_samples_val']} |")
    lines.append(f"| 测试样本数 | {stats['n_samples_test']} |")
    if stats["use_blacklist"]:
        lines.append(f"| 是否使用黑名单 | 是 |")
        lines.append(f"| 黑名单过滤样本数 | {stats['n_samples_removed_by_blacklist']} |")
        pct = 100.0 * stats["n_samples_removed_by_blacklist"] / max(1, stats["n_samples_before_blacklist"])
        lines.append(f"| 黑名单过滤比例 | {pct:.2f}% |")
    else:
        lines.append("| 是否使用黑名单 | 否 |")
    dims = stats["feature_dims"]
    lines.append(f"| 时序特征维度 | {dims['temporal_dim']} |")
    lines.append(f"| 静态特征维度 | {dims['static_dim']} |")
    lines.append(f"| 预测目标步数 | {dims['target_steps']} |")
    lines.append("")
    lines.append("**目标分布（原始空间，全体）**")
    t = stats["target_distribution_all"]
    lines.append("")
    lines.append("| 统计量 | 值 |")
    lines.append("|--------|-----|")
    lines.append(f"| 均值 | {t['mean']:.4f} |")
    lines.append(f"| 标准差 | {t['std']:.4f} |")
    lines.append(f"| 最小值 | {t['min']:.4f} |")
    lines.append(f"| 最大值 | {t['max']:.4f} |")
    for q in [25, 50, 75]:
        lines.append(f"| {q}% 分位数 | {t['percentiles'].get(q, np.nan):.4f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="数据集统计：场次、样本数、特征维度、目标分布")
    parser.add_argument("--data_path", type=str, default=DEFAULT_PROCESSED_PKL, help="processed_data.pkl 路径")
    parser.add_argument("--blacklist", type=str, default=None, help="黑名单文件路径，如 log/anomalous_sessions.txt；不传则不做黑名单过滤")
    parser.add_argument("--seed", type=int, default=42, help="划分随机种子")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--out", type=str, default=None, help="输出报告到文件；不传则只打印到 stdout")
    parser.add_argument("--format", type=str, choices=["text", "md"], default="text", help="text=完整报告, md=仅 Markdown 表格")
    args = parser.parse_args()

    if args.blacklist and not os.path.isabs(args.blacklist):
        args.blacklist = os.path.join(PROJECT_ROOT, args.blacklist)

    stats = run_statistics(
        data_path=args.data_path,
        blacklist_file=args.blacklist,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    if args.format == "md":
        report = format_markdown_table(stats)
    else:
        report = format_report(stats)
    print(report)
    if args.out:
        out_path = args.out if os.path.isabs(args.out) else os.path.join(PROJECT_ROOT, args.out)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n报告已写入: {out_path}")


if __name__ == "__main__":
    main()
