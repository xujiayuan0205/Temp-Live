#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Graph OMVD V2（PatchTST backbone）的 remove-one 消融实验。

以 full 为锚，每次去掉一个模块：full_no_omvd, full_no_graph, full_no_event, full_no_fusion, full_no_post。
数据、seed、训练超参与 train_graph_omvd_v2.py 一致；结果写入 CSV。
"""
from __future__ import annotations

import os
import sys
import csv
import pickle
import argparse
from datetime import datetime
from collections import defaultdict

_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)

os.environ["TQDM_DISABLE"] = "1"

import numpy as np
import torch
import torch.nn as nn

from config import (
    ModelConfig,
    TrainConfig,
    DataConfig,
    RESULTS_PATH,
    MODEL_SAVE_PATH,
    PROJECT_ROOT,
    DEFAULT_PROCESSED_PKL,
)
from utils import set_seed
from models import LiveStreamGMVModelGraphOMVDV2
import importlib.util

# 动态按路径加载 train_graph_omvd_v2.py，避免与 train/train.py 命名冲突
_train_v2_path = os.path.join(_CODES_DIR, "train", "train_graph_omvd_v2.py")
spec = importlib.util.spec_from_file_location("train_graph_omvd_v2", _train_v2_path)
base_train = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(base_train)


REMOVE_ONE_VARIANTS = [
    "full",
    "full_no_omvd",
    "full_no_graph",
    "full_no_event",
    "full_no_fusion",
    "full_no_post",
]


# ---------------------------------------------------------------------------
# Identity 模块（消融时替换为透传，与 LSTM-GRU min ablation 同思路）
# ---------------------------------------------------------------------------

class IdentityOMVD(nn.Module):
    def forward(self, event_emb: torch.Tensor, is_training: bool = True) -> torch.Tensor:
        return event_emb


class IdentityAdjacency(nn.Module):
    def forward(self, V: torch.Tensor, X_static: torch.Tensor) -> torch.Tensor:
        bsz, n_nodes, _ = V.shape
        eye = torch.eye(n_nodes, device=V.device, dtype=V.dtype).unsqueeze(0)
        return eye.expand(bsz, -1, -1)


class IdentityGraphAttention(nn.Module):
    def forward(self, V: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        return V


class IdentityEventTemporalCrossAttention(nn.Module):
    def forward(self, V_fusion: torch.Tensor, E_decay: torch.Tensor) -> torch.Tensor:
        return V_fusion


class IdentityGatedFusion(nn.Module):
    """消融门控融合：forward 只返回 F_et，但保留 static 分支供主 forward 计算 S_ext。"""

    def __init__(self, original_gated_fusion: nn.Module):
        super().__init__()
        self.global_encoder = original_gated_fusion.global_encoder
        self.product_encoder = original_gated_fusion.product_encoder
        self.fusion_weight = original_gated_fusion.fusion_weight
        self.static_proj = original_gated_fusion.static_proj

    def forward(
        self,
        F_et: torch.Tensor,
        global_features: torch.Tensor,
        product_features: torch.Tensor,
    ) -> torch.Tensor:
        return F_et


class IdentityStaticTemporalCrossAttention(nn.Module):
    def forward(self, F_gate: torch.Tensor, S_ext: torch.Tensor) -> torch.Tensor:
        return F_gate


# ---------------------------------------------------------------------------
# Remove-one 消融模型（基于 PatchTST 的 LiveStreamGMVModelGraphOMVDV2）
# ---------------------------------------------------------------------------

class LiveStreamGMVModelGraphOMVDV2RemoveOneAblation(LiveStreamGMVModelGraphOMVDV2):
    """
    以 full 为锚，每次去掉一个模块的消融变体：
    - full: 完整模型
    - full_no_omvd: 去掉 OMVD
    - full_no_graph: 去掉动态图（dynamic_adj + graph_attn）
    - full_no_event: 去掉事件-时序交叉注意力
    - full_no_fusion: 去掉门控融合（F_et 直接往后传，保留 static 编码用于 S_ext）
    - full_no_post: 去掉静态-时序交叉注意力
    """

    def __init__(self, *args, ablation_variant: str = "full", **kwargs):
        super().__init__(*args, **kwargs)
        self.ablation_variant = ablation_variant
        disabled = set()
        if ablation_variant == "full_no_omvd":
            disabled = {"omvd"}
        elif ablation_variant == "full_no_graph":
            disabled = {"dynamic_adj", "graph_attn"}
        elif ablation_variant == "full_no_event":
            disabled = {"event_temporal_cross_attn"}
        elif ablation_variant == "full_no_fusion":
            disabled = {"gated_fusion"}
        elif ablation_variant == "full_no_post":
            disabled = {"static_temporal_cross_attn"}
        elif ablation_variant != "full":
            raise ValueError(f"未知 ablation_variant: {ablation_variant}")

        if "omvd" in disabled:
            self.omvd = IdentityOMVD()
        if "dynamic_adj" in disabled:
            self.dynamic_adj = IdentityAdjacency()
        if "graph_attn" in disabled:
            self.graph_attn = IdentityGraphAttention()
        if "event_temporal_cross_attn" in disabled:
            self.event_temporal_cross_attn = IdentityEventTemporalCrossAttention()
        if "gated_fusion" in disabled:
            self.gated_fusion = IdentityGatedFusion(self.gated_fusion)
        if "static_temporal_cross_attn" in disabled:
            self.static_temporal_cross_attn = IdentityStaticTemporalCrossAttention()


def build_model_class_for_variant(variant: str):
    def __init__(self, *args, **kwargs):
        LiveStreamGMVModelGraphOMVDV2RemoveOneAblation.__init__(
            self, *args, ablation_variant=variant, **kwargs
        )

    return type(
        f"LiveStreamGMVModelGraphOMVDV2RemoveOneAblation_{variant}",
        (LiveStreamGMVModelGraphOMVDV2RemoveOneAblation,),
        {"__init__": __init__},
    )


def load_data_and_split(data_path: str, blacklist_file: str, seed: int):
    """与 train_graph_omvd_v2 一致：按场次划分 train/val/test。"""
    set_seed(seed)
    with open(data_path, "rb") as f:
        raw = pickle.load(f)
    if isinstance(raw, dict) and "samples" in raw:
        all_samples = raw["samples"]
        num_categories = raw.get("num_categories", getattr(ModelConfig(), "num_categories", 135))
    else:
        all_samples = raw
        num_categories = getattr(ModelConfig(), "num_categories", 135)

    blacklist = base_train.load_blacklist(blacklist_file)
    if blacklist:
        all_samples, _ = base_train.filter_blacklist_samples(all_samples, blacklist)

    session_to_samples = defaultdict(list)
    for sample in all_samples:
        session_to_samples[sample.get("session_dir", "unknown")].append(sample)
    sessions = list(session_to_samples.keys())
    np.random.seed(seed)
    np.random.shuffle(sessions)

    config = TrainConfig()
    n = len(sessions)
    n_train = int(n * config.train_ratio)
    n_val = int(n * config.val_ratio)
    train_sessions = sessions[:n_train]
    val_sessions = sessions[n_train : n_train + n_val]
    test_sessions = sessions[n_train + n_val :]

    train_samples = []
    for s in train_sessions:
        train_samples.extend(session_to_samples[s])
    val_samples = []
    for s in val_sessions:
        val_samples.extend(session_to_samples[s])
    test_samples = []
    for s in test_sessions:
        test_samples.extend(session_to_samples[s])

    stats_path = DataConfig().stats_path
    stats = pickle.load(open(stats_path, "rb")) if os.path.exists(stats_path) else {}
    return train_samples, val_samples, test_samples, stats, num_categories


def main():
    parser = argparse.ArgumentParser(
        description="Graph OMVD V2 (PatchTST) remove-one 消融"
    )
    parser.add_argument("--data_path", type=str, default=DEFAULT_PROCESSED_PKL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output_csv", type=str, default="")
    parser.add_argument("--no_blacklist", action="store_true", help="不使用黑名单")
    args = parser.parse_args()

    data_path = args.data_path
    if not os.path.exists(data_path):
        data_path = DEFAULT_PROCESSED_PKL
    blacklist_file = "" if args.no_blacklist else os.path.join(PROJECT_ROOT, "log", "anomalous_sessions.txt")

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    train_samples, val_samples, test_samples, stats, num_categories = load_data_and_split(
        data_path, blacklist_file, args.seed
    )
    print(f"Train: {len(train_samples):,}  Val: {len(val_samples):,}  Test: {len(test_samples):,}", flush=True)

    print("=" * 90, flush=True)
    print(f"Graph OMVD V2 (PatchTST) remove-one ablation, seed={args.seed}, variants={REMOVE_ONE_VARIANTS}", flush=True)
    print("=" * 90, flush=True)

    config = TrainConfig()
    results = []
    for i, variant in enumerate(REMOVE_ONE_VARIANTS, 1):
        print(f"\n[{i}/{len(REMOVE_ONE_VARIANTS)}] variant={variant}", flush=True)
        model_class = build_model_class_for_variant(variant)
        res = base_train.run_one_training(
            train_samples,
            val_samples,
            test_samples,
            stats,
            num_categories,
            device,
            model_class=model_class,
            model_kwargs={},
            variant_name=variant,
            config=config,
        )
        results.append(res)
        print(f"  Best Val Loss: {res.get('best_val_loss')}", flush=True)
        print(f"  Val Metrics (Normalized): {res.get('val_metrics')}", flush=True)
        print(f"  Test Metrics (Normalized): {res.get('test_metrics_normalized')}", flush=True)
        print(f"  Test Metrics (Original): {res.get('test_metrics')}", flush=True)

    os.makedirs(RESULTS_PATH, exist_ok=True)
    out_csv = args.output_csv or os.path.join(
        RESULTS_PATH,
        f"graph_omvd_v2_remove_one_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )
    fieldnames = [
        "variant",
        "best_val_loss",
        "val_mae", "val_r2", "val_corr",
        "val_t1_mae", "val_t1_r2", "val_t1_corr",
        "val_orig_mae", "val_orig_r2",
        "test_mae", "test_r2", "test_corr",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            vm = r.get("val_metrics") or {}
            vmt1 = r.get("val_metrics_normalized_t1") or {}
            vmo = r.get("val_metrics_original") or {}
            tm = r.get("test_metrics_normalized") or {}
            writer.writerow({
                "variant": r.get("variant"),
                "best_val_loss": r.get("best_val_loss"),
                "val_mae": vm.get("MAE"),
                "val_r2": vm.get("R2"),
                "val_corr": vm.get("Correlation"),
                "val_t1_mae": vmt1.get("MAE"),
                "val_t1_r2": vmt1.get("R2"),
                "val_t1_corr": vmt1.get("Correlation"),
                "val_orig_mae": vmo.get("MAE"),
                "val_orig_r2": vmo.get("R2"),
                "test_mae": tm.get("MAE"),
                "test_r2": tm.get("R2"),
                "test_corr": tm.get("Correlation"),
            })

    print("\n" + "=" * 90, flush=True)
    print(f"结果已保存: {out_csv}", flush=True)
    print("=" * 90, flush=True)


if __name__ == "__main__":
    main()
