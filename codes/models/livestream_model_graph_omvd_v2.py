"""
直播间GMV预测模型（动态图注意力架构 + OMVD事件处理）V2
核心创新（同 OMVD）：
1. 动态图注意力交互层
2. OMVD机制：动态遗忘长时间未更新的事件嵌入通道
3. 主动Patch阈值过滤
4. 事件-时序交叉注意力
5. 门控融合

V2 修改：邻接矩阵 A 由节点 V 与静态特征（global + product）共同决定，使用显式的 DynamicAdjacencyMatrixStatic（static_dim = global_dim + product_dim）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List
import sys, os
# 添加PatchTST路径（项目内部路径）
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
sys.path.insert(0, os.path.join(_CODES_DIR, 'models', 'PatchTST_supervised', 'PatchTST_supervised'))
from layers.PatchTST_backbone import PatchTST_backbone
from layers.RevIN import RevIN
from layers.PatchTST_layers import positional_encoding, get_activation_fn, Transpose
from config import ModelConfig

# ---------------------------------------------------------------------------
# 以下为 V2 自包含的图编码子模块（PatchTST 图节点管线）
# ---------------------------------------------------------------------------

class PatchTSTEncoder(nn.Module):
    __doc__ = "PatchTST编码器（输出patch表示，不池化）"

    def __init__(self, config, feat_dim, max_seq_len=180):
        super().__init__()
        self.config = config
        self.feat_dim = feat_dim
        self.max_seq_len = max_seq_len
        self.revin = config.revin
        if self.revin:
            self.revin_layer = RevIN(feat_dim, affine=True, subtract_last=False)
        
        # Patching参数（总是需要）
        self.patch_len = config.patch_len
        self.stride = config.stride
        self.padding_patch = "end"
        self.W_P = nn.Linear(config.patch_len, config.d_model)
        large_max_patch = 300
        self.W_pos_base = positional_encoding("zeros", learn_pe=True, q_len=large_max_patch, d_model=(config.d_model))
        self.dropout = nn.Dropout(config.dropout)
        
        # Encoder
        from layers.PatchTST_backbone import TSTEncoder
        self.encoder = TSTEncoder(q_len=large_max_patch,
              d_model=(config.d_model),
              n_heads=(config.n_heads),
              d_ff=(config.d_ff),
              norm="BatchNorm",
              attn_dropout=(config.attn_dropout),
              dropout=(config.dropout),
              activation="gelu",
              res_attention=True,
              n_layers=(config.n_layers),
              pre_norm=False,
              store_attn=False)
        
        # Padding layer
        if self.padding_patch == "end":
            self.padding_patch_layer = nn.ReplicationPad1d((0, config.stride))
        else:
            self.padding_patch_layer = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, feat_dim, seq_len]
        Returns:
            h: [B, patch_num, d_model] patch表示（不池化）
        """
        B, nvars, seq_len = x.shape
        if self.revin:
            z = x.permute(0, 2, 1)
            z = self.revin_layer(z, "norm")
            z = z.permute(0, 2, 1)
        else:
            z = x
        if self.padding_patch == "end":
            if self.padding_patch_layer is not None:
                z = self.padding_patch_layer(z)
                seq_len = z.shape[-1]
        elif seq_len < self.patch_len:
            pad_len = self.patch_len - seq_len
            z = F.pad(z, (0, pad_len), mode="replicate")
            seq_len = z.shape[-1]
        z = z.unfold(dimension=(-1), size=(self.patch_len), step=(self.stride))
        patch_num = z.shape[2]
        z = z.permute(0, 1, 3, 2)
        z = z.permute(0, 1, 3, 2)
        z = self.W_P(z)
        z = z.permute(0, 1, 2, 3)
        u = z.reshape(B * nvars, patch_num, self.config.d_model)
        W_pos_base_shape = self.W_pos_base.shape[0]
        if patch_num <= W_pos_base_shape:
            W_pos_actual = self.W_pos_base[:patch_num, :]
        else:
            last_pos = self.W_pos_base[-1:, :]
            additional = last_pos.repeat(patch_num - W_pos_base_shape, 1)
            W_pos_actual = torch.cat([self.W_pos_base, additional], dim=0)
        u = self.dropout(u + W_pos_actual)
        z = self.encoder(u)
        z = z.reshape(B, nvars, patch_num, self.config.d_model)
        z = z.mean(dim=1)
        return z


class InnerSelfAttention(nn.Module):
    __doc__ = "内层：单特征时序自注意力（强化特征内时序关联）"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.self_attn = nn.MultiheadAttention(embed_dim=(config.d_model),
          num_heads=(config.n_heads),
          dropout=(config.attn_dropout),
          batch_first=True)
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, patch_num, d_model]
        Returns:
            x': [B, patch_num, d_model]
        """
        attn_out, _ = self.self_attn(x, x, x)
        out = self.norm(attn_out + x)
        out = self.dropout(out)
        return out


class GraphNodePooling(nn.Module):
    __doc__ = "图节点池化子模块：将时序patch编码池化为图节点表示"

    def __init__(self, config, temperature=0.1):
        super().__init__()
        self.config = config
        self.temperature = temperature
        self.attention_mlp = nn.Sequential(nn.Linear(config.d_model, config.d_model // 2), nn.GELU(), nn.Linear(config.d_model // 2, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: [B, patch_num, d_model] 内层自注意力输出
        Returns:
            v: [B, d_model] 图节点表示（池化后）
        """
        attn_scores = self.attention_mlp(h)
        attn_scores = attn_scores / self.temperature
        attn_weights = F.softmax(attn_scores, dim=1)
        v = (h * attn_weights).sum(dim=1)
        return v

class GraphAttentionPropagation(nn.Module):
    __doc__ = "图注意力传播子模块：基于动态邻接矩阵进行信息聚合"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, V: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        Args:
            V: [B, 5, d_model] 图节点表示
            A: [B, 5, 5] 动态邻接矩阵
        Returns:
            V': [B, 5, d_model] 融合上下文的节点表示
        """
        V_aggregated = torch.bmm(A, V)
        V_prime = self.norm(V + V_aggregated)
        V_prime = self.dropout(V_prime)
        return V_prime


class TemporalFeatureFusion(nn.Module):
    __doc__ = "时序特征融合子模块：门控融合5个节点的自适应权重\n    \n    根据方案文档：beta_i = Sigmoid(w_i · v_i' + b_i)\n    其中 w_i · v_i' 是向量点积（线性变换），w_i 是权重向量，b_i 是偏置\n    "

    def __init__(self, config):
        super().__init__()
        self.config = config
        num_nodes = 5
        self.gate_weights = nn.Parameter(torch.ones(num_nodes, config.d_model))
        self.gate_biases = nn.Parameter(torch.zeros(num_nodes))
        with torch.no_grad():
            nn.init.xavier_uniform_(self.gate_weights)
            self.gate_weights.data[1] *= 2.0
            self.gate_weights.data[4] *= 2.0

    def forward(self, V_prime: torch.Tensor) -> torch.Tensor:
        """
        Args:
            V_prime: [B, 5, d_model] 融合后节点表示
        Returns:
            H_ts: [B, d_model] 时序特征全局融合表示
        """
        gate_logits = (V_prime * self.gate_weights.unsqueeze(0)).sum(dim=(-1)) + self.gate_biases.unsqueeze(0)
        gate_values = torch.sigmoid(gate_logits)
        gate_values = gate_values.unsqueeze(-1)
        H_ts = (V_prime * gate_values).sum(dim=1)
        return H_ts
class AdaptiveTemporalPooling(nn.Module):
    __doc__ = "自适应时序池化子模块：补充融合原始时序信息"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.attention = nn.Sequential(nn.Linear(config.d_model, config.d_model // 2), nn.Tanh(), nn.Linear(config.d_model // 2, 1))

    def forward(self, H_bar: torch.Tensor) -> torch.Tensor:
        """
        Args:
            H_bar: [B, total_patches, d_model] 5类PatchTST编码器输出的原始时序信息（拼接后）
        Returns:
            H_pool: [B, d_model] 时序池化表示
        """
        attn_scores = self.attention(H_bar)
        attn_weights = F.softmax(attn_scores, dim=1)
        H_pool = (H_bar * attn_weights).sum(dim=1)
        return H_pool
class LightweightDecoder(nn.Module):
    __doc__ = "轻量Transformer解码器"

    def __init__(self, config, num_layers=2):
        super().__init__()
        self.config = config
        decoder_layer = nn.TransformerDecoderLayer(d_model=(config.d_model),
          nhead=(config.n_heads),
          dim_feedforward=(config.d_ff),
          dropout=(config.dropout),
          activation="gelu",
          batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, H_final: torch.Tensor) -> torch.Tensor:
        """
        Args:
            H_final: [B, d_model] 最终融合特征
        Returns:
            H_decode: [B, d_model] 增强特征表示
        """
        H_final_seq = H_final.unsqueeze(1)
        H_decode = self.decoder(H_final_seq, H_final_seq)
        H_decode = H_decode.squeeze(1)
        H_decode = self.norm(H_decode)
        H_decode = self.dropout(H_decode)
        return H_decode


class RatioPredictionHead(nn.Module):
    __doc__ = "预测头（MLP），支持单步和多步预测"

    def __init__(self, config, output_dim=1):
        super().__init__()
        self.config = config
        self.output_dim = output_dim
        self.head = nn.Sequential(nn.Linear(config.d_model, 64), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(32, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, d_model]
        Returns:
            y_pred: [B, output_dim]
        """
        return self.head(x)


class DynamicAdjacencyMatrixStatic(nn.Module):
    """动态邻接矩阵：由节点表示 V 与静态特征（global + product）共同决定，X_static = concat(global_features, product_features)。"""

    def __init__(self, config, global_dim=None, product_dim=21, mlp_hidden=None):
        super().__init__()
        self.config = config
        global_dim = global_dim if global_dim is not None else config.global_dim
        static_dim = global_dim + product_dim  # 邻接矩阵同时用 global + product
        if mlp_hidden is None:
            if config.d_model <= 80:
                mlp_hidden = 40
            elif config.d_model <= 100:
                mlp_hidden = 50
            else:
                mlp_hidden = 60
        self.mlp_hidden = mlp_hidden
        input_dim = config.d_model + static_dim
        self.shared_mlp = nn.Sequential(
            nn.Linear(input_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(mlp_hidden, 5),
        )

    def forward(self, V: torch.Tensor, X_static: torch.Tensor) -> torch.Tensor:
        """
        Args:
            V: [B, 5, d_model] 图节点表示
            X_static: [B, global_dim + product_dim] 静态特征（global 与 product 拼接，建议先按维标准化）
        Returns:
            A: [B, 5, 5] batch-wise 动态邻接矩阵
        """
        B, num_nodes, d_model = V.shape
        X_static_expanded = X_static.unsqueeze(1).expand(-1, num_nodes, -1)
        z = torch.cat([V, X_static_expanded], dim=-1)
        A = self.shared_mlp(z)
        A = F.softmax(A, dim=-1)
        return A


class ActivePatchFilter(nn.Module):
    __doc__ = "主动Patch阈值过滤：划分事件Patch并筛选有效Patch"

    def __init__(self, window_size=5, min_events=4):
        super().__init__()
        self.window_size = window_size
        self.min_events = min_events

    def forward(self, event_data: torch.Tensor, seq_len: int) -> List[Tuple[int, int]]:
        B, event_dim, T = event_data.shape
        event_intensity = torch.norm(event_data, dim=1, p=2)
        valid_patches = []
        for start_idx in range(0, T, self.window_size):
            end_idx = min(start_idx + self.window_size, T)
            patch_intensity = event_intensity[:, start_idx:end_idx].sum(dim=1)
            avg_intensity = patch_intensity.mean().item()
            if avg_intensity >= self.min_events:
                valid_patches.append((start_idx, end_idx))
        if len(valid_patches) == 0:
            valid_patches.append((0, T))
        return valid_patches


class EventEmbedding(nn.Module):
    __doc__ = "事件嵌入模块：将有效Patch转化为统一维度的向量表示"

    def __init__(self, config, event_dim=12, embed_dim=80):
        super().__init__()
        self.config = config
        self.event_dim = event_dim
        self.embed_dim = embed_dim
        self.event_encoder = nn.Sequential(
            nn.Linear(event_dim, 32), nn.LayerNorm(32), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(32, embed_dim),
        )
        self.pos_embedding = nn.Parameter(torch.randn(100, embed_dim))

    def forward(self, event_patches: List[torch.Tensor], patch_indices: List[Tuple[int, int]], batch_size: Optional[int] = None) -> torch.Tensor:
        if len(event_patches) == 0:
            B = batch_size if batch_size is not None else 1
            return torch.zeros(B, 1, self.embed_dim, device=next(self.parameters()).device)
        B = event_patches[0].shape[0]
        K = len(event_patches)
        patch_embeddings = []
        for i, patch in enumerate(event_patches):
            patch_max = patch.max(dim=-1)[0]
            patch_emb = self.event_encoder(patch_max)
            pos_idx = min(i, self.pos_embedding.shape[0] - 1)
            patch_emb = patch_emb + self.pos_embedding[pos_idx]
            patch_embeddings.append(patch_emb)
        event_emb = torch.stack(patch_embeddings, dim=1)
        return event_emb


class OMVDMechanism(nn.Module):
    __doc__ = "OMVD机制（Old Maximum Value Decay）：动态遗忘长时间未更新的事件嵌入通道"

    def __init__(self, config, tau=5, lambda_init=5e-05):
        super().__init__()
        self.config = config
        self.tau = tau
        self.lambda_decay = nn.Parameter(torch.tensor(lambda_init))
        self.register_buffer("channel_counters", None)

    def forward(self, event_emb: torch.Tensor, is_training: bool = True) -> torch.Tensor:
        B, K, D = event_emb.shape
        if self.channel_counters is None or self.channel_counters.shape != (B, K, D):
            self.channel_counters = torch.zeros(B, K, D, device=event_emb.device)
        if is_training:
            self.channel_counters = self.channel_counters.detach() + 1
        max_values, _ = event_emb.max(dim=1, keepdim=True)
        update_mask = event_emb >= max_values - 1e-06
        self.channel_counters = self.channel_counters.detach()
        self.channel_counters[update_mask] = 0
        decay_mask = self.channel_counters > self.tau
        decay_factor = torch.exp(-self.lambda_decay)
        event_decay = torch.where(decay_mask, event_emb * decay_factor, event_emb)
        return event_decay


class SparseTemporalProcessing(nn.Module):
    __doc__ = "稀疏时序处理层：基于事件分布优化时序Patch划分"

    def __init__(self, config, key_patch_len=16, normal_patch_len=32):
        super().__init__()
        self.config = config
        self.key_patch_len = key_patch_len
        self.normal_patch_len = normal_patch_len
        self.key_weight = nn.Parameter(torch.tensor(2.0))
        self.normal_weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, temporal_data: torch.Tensor, event_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, feat_dim, seq_len = temporal_data.shape
        event_intensity = torch.norm(event_data, dim=1, p=2)
        event_threshold = event_intensity.mean() * 0.5
        has_event = event_intensity > event_threshold
        key_region = has_event.clone()
        for offset in (-2, -1, 1, 2):
            shifted = torch.roll(has_event, offset, dims=1)
            if offset < 0:
                shifted[:, -offset:] = False
            else:
                shifted[:, :offset] = False
            key_region = key_region | shifted
        sparse_temporal = temporal_data
        weights = torch.where(key_region.any(dim=0), self.key_weight, self.normal_weight).unsqueeze(0).expand(B, -1)
        keep_mask = weights.mean(dim=0) >= 0.5
        if keep_mask.sum() > 0:
            sparse_temporal = sparse_temporal[:, :, keep_mask]
            weights = weights[:, keep_mask]
        return sparse_temporal, weights


class EventTemporalCrossAttention(nn.Module):
    __doc__ = "事件-时序交叉注意力：融合事件嵌入与时序图节点特征"

    def __init__(self, config, num_heads=4):
        super().__init__()
        self.config = config
        self.num_heads = num_heads
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=config.d_model, num_heads=num_heads,
            dropout=config.attn_dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, V_fusion: torch.Tensor, E_decay: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.cross_attn(V_fusion, E_decay, E_decay)
        F_et = self.norm(V_fusion + attn_out)
        F_et = self.dropout(F_et)
        return F_et


class GatedFusion(nn.Module):
    __doc__ = "门控融合：自适应融合时序-事件特征与静态特征"

    def __init__(self, config):
        super().__init__()
        # 仅用于推理/可视化时导出门控信息，不参与计算图
        self.last_gate = None
        self.config = config
        self.global_encoder = nn.Sequential(
            nn.Linear(config.global_dim, config.d_model // 2),
            nn.LayerNorm(config.d_model // 2), nn.ReLU(), nn.Dropout(config.dropout * 0.5),
        )
        self.product_encoder = nn.Sequential(
            nn.Linear(21, config.d_model // 2),
            nn.LayerNorm(config.d_model // 2), nn.ReLU(), nn.Dropout(config.dropout * 0.5),
        )
        self.fusion_weight = nn.Parameter(torch.tensor([0.6, 0.4]))
        self.static_proj = nn.Linear(config.d_model, config.d_model)
        self.gate_mlp = nn.Sequential(
            nn.Linear(config.d_model * 2, config.d_model), nn.LayerNorm(config.d_model),
            nn.GELU(), nn.Linear(config.d_model, config.d_model), nn.Sigmoid(),
        )
        with torch.no_grad():
            for layer in self.gate_mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        layer.bias.data.fill_(0.5)

    def forward(self, F_et: torch.Tensor, global_features: torch.Tensor, product_features: torch.Tensor) -> torch.Tensor:
        B, num_nodes, d_model = F_et.shape
        eps = 1e-05
        global_mean = global_features.mean(dim=(-1), keepdim=True)
        global_std = global_features.std(dim=(-1), keepdim=True)
        global_norm = (global_features - global_mean) / (global_std + eps)
        product_mean = product_features.mean(dim=(-1), keepdim=True)
        product_std = product_features.std(dim=(-1), keepdim=True)
        product_norm = (product_features - product_mean) / (product_std + eps)
        global_encoded = self.global_encoder(global_norm)
        product_encoded = self.product_encoder(product_norm)
        weight = F.softmax(self.fusion_weight, dim=0)
        static_concat = torch.cat([weight[0] * global_encoded, weight[1] * product_encoded], dim=-1)
        S_ext = self.static_proj(static_concat)
        S_ext = S_ext.unsqueeze(1).expand(-1, num_nodes, -1)
        concat_features = torch.cat([F_et, S_ext], dim=-1)
        gate = self.gate_mlp(concat_features)
        # 仅缓存用于分析/可视化，训练时不会读取该属性参与梯度计算
        self.last_gate = gate.detach()
        F_gate = gate * F_et + (1 - gate) * S_ext
        return F_gate


class StaticTemporalCrossAttention(nn.Module):
    __doc__ = "静态-时序交叉注意力增强"

    def __init__(self, config, num_heads=4):
        super().__init__()
        self.config = config
        self.num_heads = num_heads
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=config.d_model, num_heads=num_heads,
            dropout=config.attn_dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, F_gate: torch.Tensor, S_ext: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.cross_attn(F_gate, S_ext, S_ext)
        F_final = self.norm(F_gate + attn_out)
        F_final = self.dropout(F_final)
        return F_final


class AdaptiveNodePooling(nn.Module):
    __doc__ = "自适应时序池化：将多节点特征聚合为全局特征向量"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.query = nn.Parameter(torch.randn(config.d_model))

    def forward(self, F_final: torch.Tensor) -> torch.Tensor:
        attn_scores = torch.matmul(F_final, self.query)
        attn_weights = F.softmax(attn_scores, dim=-1)
        G = (F_final * attn_weights.unsqueeze(-1)).sum(dim=1)
        return G


class LiveStreamGMVModelGraphOMVDV2(nn.Module):
    """
    直播间GMV预测模型（动态图注意力 + OMVD）V2。
    与 OMVD 的差异：邻接矩阵 A 由节点 V 与静态特征（global + product）共同决定，
    使用 DynamicAdjacencyMatrixStatic，static_dim = global_dim + product_dim。
    """

    def __init__(self, config, max_seq_len=180, output_dim=1, patch_filter_window=5, patch_filter_min_events=4, omvd_tau=5, omvd_lambda_init=5e-05):
        super().__init__()
        self.config = config
        self.max_seq_len = max_seq_len
        self.active_patch_filter = ActivePatchFilter(window_size=patch_filter_window, min_events=patch_filter_min_events)
        self.event_embedding = EventEmbedding(config=config, event_dim=12, embed_dim=config.d_model)
        self.omvd = OMVDMechanism(config=config, tau=omvd_tau, lambda_init=omvd_lambda_init)
        self.sparse_temporal = SparseTemporalProcessing(config)
        self.patch_encoder_user = PatchTSTEncoder(config, feat_dim=21, max_seq_len=max_seq_len)
        self.patch_encoder_product = PatchTSTEncoder(config, feat_dim=20, max_seq_len=max_seq_len)
        num_categories = max(getattr(config, "num_categories", 1), 1)
        self.num_categories = num_categories
        self.product_category_embedding = nn.Embedding(num_categories, config.d_model)
        self.product_merge = nn.Linear(2 * config.d_model, config.d_model)
        self.patch_encoder_livestream = PatchTSTEncoder(config, feat_dim=25, max_seq_len=max_seq_len)
        self.patch_encoder_event = PatchTSTEncoder(config, feat_dim=12, max_seq_len=max_seq_len)
        self.patch_encoder_spoken = PatchTSTEncoder(config, feat_dim=5, max_seq_len=max_seq_len)
        self.inner_attn_user = InnerSelfAttention(config)
        self.inner_attn_product = InnerSelfAttention(config)
        self.inner_attn_livestream = InnerSelfAttention(config)
        self.inner_attn_event = InnerSelfAttention(config)
        self.inner_attn_spoken = InnerSelfAttention(config)
        self.graph_pooling_user = GraphNodePooling(config)
        self.graph_pooling_product = GraphNodePooling(config)
        self.graph_pooling_livestream = GraphNodePooling(config)
        self.graph_pooling_event = GraphNodePooling(config)
        self.graph_pooling_spoken = GraphNodePooling(config)
        self.dynamic_adj = DynamicAdjacencyMatrixStatic(config, global_dim=config.global_dim, product_dim=21)
        self.graph_attn = GraphAttentionPropagation(config)
        self.event_temporal_cross_attn = EventTemporalCrossAttention(config, num_heads=4)
        self.gated_fusion = GatedFusion(config)
        self.static_temporal_cross_attn = StaticTemporalCrossAttention(config, num_heads=4)
        self.adaptive_pooling = AdaptiveNodePooling(config)
        self.decoder = LightweightDecoder(config, num_layers=2)
        self.predict_head = RatioPredictionHead(config, output_dim=output_dim)

    def _forward_internal(
        self,
        user_profile: torch.Tensor,
        product_selection: torch.Tensor,
        livestream_data: torch.Tensor,
        event_data: torch.Tensor,
        spoken_text: torch.Tensor,
        product_features: torch.Tensor,
        global_features: torch.Tensor,
        return_states: bool = False,
    ):
        B, seq_len = user_profile.shape[0], user_profile.shape[2]
        eps = 1e-05
        global_mean_adj = global_features.mean(dim=(-1), keepdim=True)
        global_std_adj = global_features.std(dim=(-1), keepdim=True)
        global_norm_adj = (global_features - global_mean_adj) / (global_std_adj + eps)
        product_mean_adj = product_features.mean(dim=(-1), keepdim=True)
        product_std_adj = product_features.std(dim=(-1), keepdim=True)
        product_norm_adj = (product_features - product_mean_adj) / (product_std_adj + eps)
        static_features_norm = torch.cat([global_norm_adj, product_norm_adj], dim=-1)

        valid_patches = self.active_patch_filter(event_data, seq_len)
        event_patches = []
        patch_indices = []
        for start_idx, end_idx in valid_patches:
            patch = event_data[:, :, start_idx:end_idx]
            event_patches.append(patch)
            patch_indices.append((start_idx, end_idx))
        E_emb = self.event_embedding(event_patches, patch_indices, batch_size=B)
        E_decay = self.omvd(E_emb, is_training=self.training)

        H_user = self.patch_encoder_user(user_profile)
        H_product_num = self.patch_encoder_product(product_selection[:, :20])
        _, patch_num, _ = H_product_num.shape
        cat_ids = product_selection[:, 20:].long().clamp(0, self.num_categories - 1)
        cat_emb = self.product_category_embedding(cat_ids).mean(dim=1)
        cat_pooled = F.adaptive_avg_pool1d(cat_emb.permute(0, 2, 1), patch_num).permute(0, 2, 1)
        H_product = self.product_merge(torch.cat([H_product_num, cat_pooled], dim=-1))
        H_livestream = self.patch_encoder_livestream(livestream_data)
        H_event = self.patch_encoder_event(event_data)
        H_spoken = self.patch_encoder_spoken(spoken_text)
        H_user_prime = self.inner_attn_user(H_user)
        H_product_prime = self.inner_attn_product(H_product)
        H_livestream_prime = self.inner_attn_livestream(H_livestream)
        H_event_prime = self.inner_attn_event(H_event)
        H_spoken_prime = self.inner_attn_spoken(H_spoken)
        v_user = self.graph_pooling_user(H_user_prime)
        v_product = self.graph_pooling_product(H_product_prime)
        v_livestream = self.graph_pooling_livestream(H_livestream_prime)
        v_event = self.graph_pooling_event(H_event_prime)
        v_spoken = self.graph_pooling_spoken(H_spoken_prime)
        V = torch.stack([v_user, v_product, v_livestream, v_event, v_spoken], dim=1)

        A = self.dynamic_adj(V, static_features_norm)
        V_fusion = self.graph_attn(V, A)

        if E_decay.shape[1] == 0:
            E_decay = torch.zeros(B, 1, self.config.d_model, device=E_decay.device)
        F_et = self.event_temporal_cross_attn(V_fusion, E_decay)
        F_gate = self.gated_fusion(F_et, global_features, product_features)

        global_mean_ext = global_features.mean(dim=(-1), keepdim=True)
        global_std_ext = global_features.std(dim=(-1), keepdim=True)
        global_norm_ext = (global_features - global_mean_ext) / (global_std_ext + eps)
        product_mean_ext = product_features.mean(dim=(-1), keepdim=True)
        product_std_ext = product_features.std(dim=(-1), keepdim=True)
        product_norm_ext = (product_features - product_mean_ext) / (product_std_ext + eps)
        global_enc = self.gated_fusion.global_encoder(global_norm_ext)
        product_enc = self.gated_fusion.product_encoder(product_norm_ext)
        weight = F.softmax(self.gated_fusion.fusion_weight, dim=0)
        static_concat = torch.cat([weight[0] * global_enc, weight[1] * product_enc], dim=-1)
        S_ext = self.gated_fusion.static_proj(static_concat)
        S_ext = S_ext.unsqueeze(1).expand(-1, 5, -1)
        F_final = self.static_temporal_cross_attn(F_gate, S_ext)
        G = self.adaptive_pooling(F_final)
        H_decode = self.decoder(G)
        y_pred = self.predict_head(H_decode)

        if not return_states:
            return y_pred

        # 汇总用于可视化/分析的中间状态（不参与反向传播）
        states = {
            "adjacency_matrix": A.detach().cpu(),            # [B, 5, 5]
            "event_embedding_decay": E_decay.detach().cpu(), # [B, K, D]
        }
        # 从 GatedFusion 中读取缓存的门控张量，作为 importance gate 的近似
        if getattr(self.gated_fusion, "last_gate", None) is not None:
            gate = self.gated_fusion.last_gate.cpu()  # [B, 5, d_model]
            # importance_gate: 对门控值在节点和特征维度上做平均，得到 [B]
            importance_gate_scalar = gate.mean(dim=(1, 2))  # [B]
            states["importance_gate_scalar"] = importance_gate_scalar
        # OMVD 衰减门：利用衰减前后范数比值作为一个 0-1 gate 近似
        with torch.no_grad():
            # 这里的 event_emb 原始值在 _forward_internal 内部已不再需要梯度
            # 为了避免额外改动，使用 E_decay 与其最大值归一化的比值作为衰减门近似
            if E_decay.numel() > 0:
                norm = torch.norm(E_decay, dim=-1)  # [B, K]
                max_norm = norm.max(dim=1, keepdim=True).values.clamp(min=1e-6)
                attenuation_gate_scalar = (norm / max_norm).mean(dim=1)  # [B]
                states["attenuation_gate_scalar"] = attenuation_gate_scalar.cpu()

        return y_pred, states

    def forward(
        self,
        user_profile: torch.Tensor,
        product_selection: torch.Tensor,
        livestream_data: torch.Tensor,
        event_data: torch.Tensor,
        spoken_text: torch.Tensor,
        product_features: torch.Tensor,
        global_features: torch.Tensor,
    ) -> torch.Tensor:
        # 训练与绝大部分推理入口：保持旧接口不变
        return self._forward_internal(
            user_profile,
            product_selection,
            livestream_data,
            event_data,
            spoken_text,
            product_features,
            global_features,
            return_states=False,
        )

    def forward_with_states(
        self,
        user_profile: torch.Tensor,
        product_selection: torch.Tensor,
        livestream_data: torch.Tensor,
        event_data: torch.Tensor,
        spoken_text: torch.Tensor,
        product_features: torch.Tensor,
        global_features: torch.Tensor,
    ):
        """
        推理/分析专用接口：返回 (y_pred, states)。
        - y_pred: 与 forward 相同的预测输出
        - states: 字典，包含邻接矩阵、OMVD 衰减后事件嵌入、门控标量等用于可视化的中间结果
        """
        return self._forward_internal(
            user_profile,
            product_selection,
            livestream_data,
            event_data,
            spoken_text,
            product_features,
            global_features,
            return_states=True,
        )


# ---------------------------------------------------------------------------
# 组合损失：Normalized（求对数再求差）+ Original（求差再求对数），仅改损失、不改模型结构
# ---------------------------------------------------------------------------
class CombinedNormalizedOriginalLoss(nn.Module):
    """
    L = L_norm + λ * L_orig
    - L_norm: weighted Smooth L1 在标准化空间（求对数再求差）
    - L_orig: 多步加权 Smooth L1 作用在 e_bh = log1p(|pred_orig - true_orig|) 上（方案 B），与 L_norm 同用 step weights。
    使用时需传入 target_mean_log、target_std_log（与 DataLoader 的 target_mean/target_std 一致）。
    若不传 target_mean/target_std，则退化为仅 L_norm。
    """

    def __init__(self, weights=None, lambda_orig=0.1, reduction="mean", beta=1.0):
        super().__init__()
        self.weights = torch.tensor(weights if weights is not None else [0.8, 0.6, 0.4, 0.3], dtype=torch.float32)
        self.lambda_orig = lambda_orig
        self.reduction = reduction
        self.beta = beta

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        target_mean_log: Optional[torch.Tensor] = None,
        target_std_log: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # L_norm: weighted Smooth L1（与 WeightedSmoothL1Loss 一致）
        diff = torch.abs(pred - target)
        if self.beta > 0:
            smooth_l1 = torch.where(diff < self.beta, 0.5 * (diff ** 2) / self.beta, diff - 0.5 * self.beta)
        else:
            smooth_l1 = diff
        w = self.weights.to(pred.device).view(1, -1).expand_as(smooth_l1)
        l_norm = (smooth_l1 * w).mean()

        if target_mean_log is None or target_std_log is None:
            return l_norm

        # L_orig: 反变换到原始尺度，作差再 log1p
        mean = target_mean_log.to(pred.device)
        std = target_std_log.to(pred.device)
        if mean.dim() == 1:
            mean = mean.unsqueeze(1)
        if std.dim() == 1:
            std = std.unsqueeze(1)
        if mean.shape[1] != pred.shape[1]:
            mean = mean.expand(-1, pred.shape[1])
        if std.shape[1] != pred.shape[1]:
            std = std.expand(-1, pred.shape[1])

        pred_log = pred * std + mean
        true_log = target * std + mean
        pred_log = torch.clamp(pred_log, -1.0, 50.0)
        true_log = torch.clamp(true_log, -1.0, 50.0)
        pred_orig = torch.expm1(pred_log)
        true_orig = torch.expm1(true_log)

        # L_orig: 方案 B — e_bh = log1p(|pred_orig - true_orig|)，再对 e_bh 做 weighted Smooth L1
        diff_orig = torch.abs(pred_orig - true_orig)
        e_bh = torch.log1p(diff_orig)
        if self.beta > 0:
            smooth_l1_orig = torch.where(e_bh < self.beta, 0.5 * (e_bh ** 2) / self.beta, e_bh - 0.5 * self.beta)
        else:
            smooth_l1_orig = e_bh
        w_orig = self.weights.to(pred.device).view(1, -1).expand_as(smooth_l1_orig)
        l_orig = (smooth_l1_orig * w_orig).mean()

        return l_norm + self.lambda_orig * l_orig


if __name__ == "__main__":
    config = ModelConfig()
    max_seq_len = 120
    model = LiveStreamGMVModelGraphOMVDV2(config, max_seq_len)
    B = 4
    seq_len = 60
    user_profile = torch.randn(B, 21, seq_len)
    product_selection = torch.randn(B, 25, seq_len)
    livestream_data = torch.randn(B, 25, seq_len)
    event_data = torch.randn(B, 12, seq_len)
    spoken_text = torch.randn(B, 5, seq_len)
    product_features = torch.randn(B, 21)
    global_features = torch.randn(B, 20)
    y_pred = model(user_profile, product_selection, livestream_data, event_data, spoken_text, product_features, global_features)
    print("LiveStreamGMVModelGraphOMVDV2")
    print(f"  Output shape: {y_pred.shape}")
