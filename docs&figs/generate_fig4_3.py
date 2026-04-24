#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Figure 4.3 GT-Pred 散点图 - 简化版"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
import glob
import os

# 尝试使用支持中文的字体
import matplotlib.font_manager as fm
# 查找系统中的中文字体
chinese_fonts = [f.name for f in fm.fontManager.ttflist if 'CJK' in f.name or 'Chinese' in f.name or 'Noto' in f.name or 'Source' in f.name or 'Sans' in f.name]
if chinese_fonts:
    plt.rcParams['font.sans-serif'] = [chinese_fonts[0], 'DejaVu Sans']
else:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = './output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_fig(fig, filename):
    png_path = os.path.join(OUTPUT_DIR, f'{filename}.png')
    pdf_path = os.path.join(OUTPUT_DIR, f'{filename}.pdf')
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    print(f'已保存: {png_path}')
    print(f'已保存: {pdf_path}')

def draw_figure_4_3_gt_pred_scatter():
    """生成GT-Pred散点图：删除左上角指标框，标题改为(a) (b)，删除下方R²/MAE文本"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(_root, 'results')
    pred_files = glob.glob(os.path.join(results_dir, 'test_predictions_best_model_graph_*.npz'))
    
    if len(pred_files) == 0:
        print(f'警告: 未找到预测数据文件')
        return None
    
    latest_pred_file = max(pred_files, key=os.path.getctime)
    print(f'加载预测数据: {latest_pred_file}')
    
    data = np.load(latest_pred_file)
    
    y_true_norm = data['targets_normalized'][:, 0]
    y_pred_norm = data['preds_normalized'][:, 0]
    y_true_orig = data['targets_original'][:, 0]
    y_pred_orig = data['preds_original'][:, 0]
    
    n_samples = len(y_true_norm)
    
    # (a) Normalized Space
    mae_norm = np.mean(np.abs(y_pred_norm - y_true_norm))
    r2_norm = 1 - np.sum((y_pred_norm - y_true_norm)**2) / np.sum((y_true_norm - np.mean(y_true_norm))**2)
    
    scatter1 = ax1.scatter(y_true_norm, y_pred_norm, alpha=0.35, s=15, c='#3498DB', edgecolors='none', label='Predictions')
    
    min_val, max_val = min(y_true_norm.min(), y_pred_norm.min()), max(y_true_norm.max(), y_pred_norm.max())
    padding = (max_val - min_val) * 0.05
    min_val -= padding
    max_val += padding
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction (y=x)', alpha=0.8)
    
    try:
        cov = np.cov(y_true_norm, y_pred_norm)
        lambda_, v = np.linalg.eig(cov)
        lambda_ = np.sqrt(lambda_)
        ell = Ellipse(xy=(np.mean(y_true_norm), np.mean(y_pred_norm)), width=lambda_[0]*2*2, height=lambda_[1]*2*2, angle=np.rad2deg(np.arccos(v[0, 0])), edgecolor='red', facecolor='none', linestyle='--', alpha=0.4, lw=1.5)
        ax1.add_patch(ell)
    except:
        pass
    
    ax1.set_xlabel('Actual GMV (Normalized, Log Space)', fontsize=12)
    ax1.set_ylabel('Predicted GMV (Normalized, Log Space)', fontsize=12)
    # 使用英文(a)作为标题
    ax1.set_title('(a)', fontsize=14, fontweight='bold')
    ax1.set_xlim(min_val, max_val)
    ax1.set_ylim(min_val, max_val)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='upper left', fontsize=9)
    
    # 删除左上角指标框
    # 删除下方R²/MAE文本
    
    # (b) Original Space
    mae_orig = np.mean(np.abs(y_pred_orig - y_true_orig))
    r2_orig = 1 - np.sum((y_pred_orig - y_true_orig)**2) / np.sum((y_true_orig - np.mean(y_true_orig))**2)
    
    scatter2 = ax2.scatter(y_true_orig, y_pred_orig, alpha=0.35, s=15, c='#E74C3C', edgecolors='none', label='Predictions')
    
    clip_min, clip_max = 100, 500000
    ax2.plot([clip_min, clip_max], [clip_min, clip_max], 'r--', lw=2, label='Perfect Prediction', alpha=0.8)
    
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(clip_min, clip_max)
    ax2.set_ylim(clip_min, clip_max)
    
    ax2.set_xlabel('Actual GMV (RMB, log scale)', fontsize=12)
    ax2.set_ylabel('Predicted GMV (RMB, log scale)', fontsize=12)
    # 使用英文(b)作为标题
    ax2.set_title('(b)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, which='both', linestyle='--')
    ax2.legend(loc='upper left', fontsize=9)
    
    # 删除左上角指标框
    # 删除下方R²/MAE文本
    
    # 总标题
    fig.suptitle('Figure 4.3: Ground Truth vs Prediction Scatter Plots (Numerical Stability Analysis with Real Test Data)', 
                 fontsize=13, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    return fig

if __name__ == '__main__':
    print('生成 Figure 4.3: GT-Pred 散点图（简化版）...')
    fig_4_3 = draw_figure_4_3_gt_pred_scatter()
    if fig_4_3:
        save_fig(fig_4_3, 'figure_4_3_gt_pred_scatter')
        plt.close()
        print('✓ Figure 4.3 生成完成！')
    else:
        print('✗ 生成失败')
