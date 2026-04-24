"""
数据分析和诊断脚本
1. 检查目标值分布
2. 验证特征与目标值的相关性
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)

from config import PROCESSED_DATA_PATH, DataConfig

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 设置绘图风格
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def load_data(data_path):
    """加载处理后的数据"""
    print(f"正在加载数据: {data_path}")
    with open(data_path, 'rb') as f:
        all_samples = pickle.load(f)
    print(f"✅ 加载完成，共 {len(all_samples)} 个样本")
    return all_samples


def load_stats(stats_path):
    """加载统计量（用于反标准化）"""
    if os.path.exists(stats_path):
        with open(stats_path, 'rb') as f:
            stats = pickle.load(f)
        print(f"✅ 加载统计量: {stats_path}")
        return stats
    else:
        print(f"⚠️  统计量文件不存在: {stats_path}")
        return None


def analyze_target_distribution(all_samples, stats=None):
    """分析目标值分布"""
    print("\n" + "="*80)
    print("【1. 目标值分布分析】")
    print("="*80)
    
    # 提取目标值
    y_values = []
    y_raw_values = []  # 原始值（如果数据中保存了）
    
    for sample in all_samples:
        y_values.append(sample['y_total'])
    
    y_values = np.array(y_values)
    
    # 基本统计信息
    print("\n【1.1 基本统计信息】")
    print(f"样本数量: {len(y_values)}")
    print(f"有效值数量: {np.sum(np.isfinite(y_values))}")
    print(f"NaN数量: {np.sum(np.isnan(y_values))}")
    print(f"Inf数量: {np.sum(np.isinf(y_values))}")
    
    # 过滤无效值
    valid_mask = np.isfinite(y_values)
    y_valid = y_values[valid_mask]
    
    if len(y_valid) == 0:
        print("❌ 没有有效的目标值！")
        return
    
    print(f"\n【1.2 描述性统计（标准化后的值）】")
    print(f"均值: {np.mean(y_valid):.6f}")
    print(f"标准差: {np.std(y_valid):.6f}")
    print(f"最小值: {np.min(y_valid):.6f}")
    print(f"最大值: {np.max(y_valid):.6f}")
    print(f"中位数: {np.median(y_valid):.6f}")
    print(f"25%分位数: {np.percentile(y_valid, 25):.6f}")
    print(f"75%分位数: {np.percentile(y_valid, 75):.6f}")
    
    # 偏度和峰度
    skewness = stats.skew(y_valid)
    kurtosis = stats.kurtosis(y_valid)
    print(f"偏度: {skewness:.4f} (偏度>0表示右偏，<0表示左偏)")
    print(f"峰度: {kurtosis:.4f} (峰度>0表示尖峰，<0表示平峰)")
    
    # 反标准化（如果有统计量）
    if stats is not None and 'y_mean' in stats and 'y_std' in stats:
        y_mean = stats['y_mean']
        y_std = stats['y_std']
        y_denorm = y_valid * y_std + y_mean  # 反标准化
        y_original = np.exp(y_denorm) - 1  # 反log变换 (log(1+x) -> x)
        
        print(f"\n【1.3 描述性统计（反标准化后的原始值）】")
        print(f"均值: {np.mean(y_original):.2f}")
        print(f"标准差: {np.std(y_original):.2f}")
        print(f"最小值: {np.min(y_original):.2f}")
        print(f"最大值: {np.max(y_original):.2f}")
        print(f"中位数: {np.median(y_original):.2f}")
        print(f"25%分位数: {np.percentile(y_original, 25):.2f}")
        print(f"75%分位数: {np.percentile(y_original, 75):.2f}")
        
        # 检查异常值
        Q1 = np.percentile(y_original, 25)
        Q3 = np.percentile(y_original, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = np.sum((y_original < lower_bound) | (y_original > upper_bound))
        print(f"\n【1.4 异常值检测（IQR方法）】")
        print(f"下界: {lower_bound:.2f}")
        print(f"上界: {upper_bound:.2f}")
        print(f"异常值数量: {outliers} ({outliers/len(y_original)*100:.2f}%)")
        
        # 绘制分布图（原始值）
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 直方图
        axes[0, 0].hist(y_original, bins=100, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('目标值分布（直方图）', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('目标值（原始GMV增量）')
        axes[0, 0].set_ylabel('频数')
        axes[0, 0].axvline(np.mean(y_original), color='r', linestyle='--', label=f'均值: {np.mean(y_original):.2f}')
        axes[0, 0].axvline(np.median(y_original), color='g', linestyle='--', label=f'中位数: {np.median(y_original):.2f}')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 对数尺度直方图
        y_positive = y_original[y_original > 0]
        if len(y_positive) > 0:
            axes[0, 1].hist(np.log1p(y_positive), bins=100, edgecolor='black', alpha=0.7, color='orange')
            axes[0, 1].set_title('目标值分布（对数尺度，仅正值）', fontsize=14, fontweight='bold')
            axes[0, 1].set_xlabel('log(1 + 目标值)')
            axes[0, 1].set_ylabel('频数')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 箱线图
        axes[1, 0].boxplot(y_original, vert=True)
        axes[1, 0].set_title('目标值分布（箱线图）', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylabel('目标值（原始GMV增量）')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Q-Q图（检验正态性）
        stats.probplot(y_original, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q图（正态性检验）', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(PROCESSED_DATA_PATH, 'target_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ 分布图已保存: {save_path}")
        plt.close()
    
    # 绘制标准化后的值
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 标准化值的直方图
    axes[0].hist(y_valid, bins=100, edgecolor='black', alpha=0.7)
    axes[0].set_title('目标值分布（标准化后）', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('目标值（标准化）')
    axes[0].set_ylabel('频数')
    axes[0].axvline(np.mean(y_valid), color='r', linestyle='--', label=f'均值: {np.mean(y_valid):.4f}')
    axes[0].axvline(np.median(y_valid), color='g', linestyle='--', label=f'中位数: {np.median(y_valid):.4f}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 标准化值的箱线图
    axes[1].boxplot(y_valid, vert=True)
    axes[1].set_title('目标值分布（标准化后，箱线图）', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('目标值（标准化）')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(PROCESSED_DATA_PATH, 'target_distribution_normalized.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 标准化分布图已保存: {save_path}")
    plt.close()


def extract_features_for_correlation(all_samples):
    """提取特征用于相关性分析"""
    print("\n正在提取特征...")
    
    # 历史序列特征（51维）- 需要聚合
    hist_features = []
    prod_features = []
    ctx_features = []
    y_values = []
    
    for sample in all_samples:
        X_hist = sample['X_hist']  # [51, seq_len]
        x_prod = sample['x_prod']  # [12]
        x_ctx = sample['x_ctx']  # [20]
        y = sample['y_total']
        
        # 对历史序列进行聚合（取均值、最大值、最小值、最后值）
        hist_mean = np.mean(X_hist, axis=1)  # [51]
        hist_max = np.max(X_hist, axis=1)  # [51]
        hist_min = np.min(X_hist, axis=1)  # [51]
        hist_last = X_hist[:, -1] if X_hist.shape[1] > 0 else np.zeros(51)  # [51]
        
        # 合并历史特征（51*4 = 204维）
        hist_agg = np.concatenate([hist_mean, hist_max, hist_min, hist_last])
        
        hist_features.append(hist_agg)
        prod_features.append(x_prod)
        ctx_features.append(x_ctx)
        y_values.append(y)
    
    hist_features = np.array(hist_features)  # [N, 204]
    prod_features = np.array(prod_features)  # [N, 12]
    ctx_features = np.array(ctx_features)  # [N, 20]
    y_values = np.array(y_values)  # [N]
    
    print(f"✅ 特征提取完成:")
    print(f"  - 历史序列特征（聚合后）: {hist_features.shape}")
    print(f"  - 商品特征: {prod_features.shape}")
    print(f"  - 上下文特征: {ctx_features.shape}")
    print(f"  - 目标值: {y_values.shape}")
    
    return hist_features, prod_features, ctx_features, y_values


def analyze_correlation(hist_features, prod_features, ctx_features, y_values):
    """分析特征与目标值的相关性"""
    print("\n" + "="*80)
    print("【2. 特征与目标值相关性分析】")
    print("="*80)
    
    # 过滤无效值
    valid_mask = np.isfinite(y_values)
    y_valid = y_values[valid_mask]
    hist_valid = hist_features[valid_mask]
    prod_valid = prod_features[valid_mask]
    ctx_valid = ctx_features[valid_mask]
    
    print(f"\n有效样本数: {len(y_valid)}")
    
    # 定义特征名称
    hist_feature_names = []
    for prefix in ['hist_mean', 'hist_max', 'hist_min', 'hist_last']:
        for i in range(51):
            hist_feature_names.append(f"{prefix}_dim{i}")
    
    prod_feature_names = [
        'prod_static_1', 'prod_static_2', 'prod_static_3',
        'prod_cross_1', 'prod_cross_2',
        'prod_accum_1', 'prod_accum_2',
        'prod_realtime_1', 'prod_realtime_2',
        'prod_minute_1', 'prod_minute_2',
        'prod_label'
    ]
    
    ctx_feature_names = [f'ctx_dim{i}' for i in range(20)]
    
    all_features = np.hstack([hist_valid, prod_valid, ctx_valid])
    all_feature_names = hist_feature_names + prod_feature_names + ctx_feature_names
    
    print(f"\n总特征数: {len(all_feature_names)}")
    print(f"  - 历史序列特征（聚合）: {len(hist_feature_names)}")
    print(f"  - 商品特征: {len(prod_feature_names)}")
    print(f"  - 上下文特征: {len(ctx_feature_names)}")
    
    # 计算Pearson相关系数
    print("\n【2.1 计算Pearson相关系数...】")
    correlations = []
    p_values = []
    
    for i in range(all_features.shape[1]):
        feature = all_features[:, i]
        # 过滤无效值
        valid_feat_mask = np.isfinite(feature)
        if np.sum(valid_feat_mask) < 10:  # 至少需要10个有效值
            correlations.append(0.0)
            p_values.append(1.0)
            continue
        
        y_feat = y_valid[valid_feat_mask]
        feat_valid = feature[valid_feat_mask]
        
        if np.std(feat_valid) < 1e-6:  # 特征方差为0
            correlations.append(0.0)
            p_values.append(1.0)
            continue
        
        corr, p_val = pearsonr(feat_valid, y_feat)
        correlations.append(corr)
        p_values.append(p_val)
    
    correlations = np.array(correlations)
    p_values = np.array(p_values)
    
    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'feature': all_feature_names,
        'correlation': correlations,
        'p_value': p_values,
        'abs_correlation': np.abs(correlations)
    })
    
    # 按绝对相关系数排序
    results_df = results_df.sort_values('abs_correlation', ascending=False)
    
    print("\n【2.2 相关性统计】")
    print(f"平均绝对相关系数: {np.mean(np.abs(correlations)):.4f}")
    print(f"最大绝对相关系数: {np.max(np.abs(correlations)):.4f}")
    print(f"最小绝对相关系数: {np.min(np.abs(correlations)):.4f}")
    print(f"显著相关的特征数 (p<0.05): {np.sum(p_values < 0.05)}")
    print(f"显著相关的特征数 (p<0.01): {np.sum(p_values < 0.01)}")
    
    # 保存完整结果
    results_path = os.path.join(PROCESSED_DATA_PATH, 'feature_correlation_results.csv')
    results_df.to_csv(results_path, index=False, encoding='utf-8-sig')
    print(f"\n✅ 完整相关性结果已保存: {results_path}")
    
    # 显示Top特征
    print("\n【2.3 Top 20 最相关的特征】")
    print(results_df.head(20).to_string(index=False))
    
    # 按特征类型分组分析
    print("\n【2.4 按特征类型分组分析】")
    
    # 历史序列特征
    hist_indices = list(range(len(hist_feature_names)))
    hist_corrs = correlations[hist_indices]
    print(f"\n历史序列特征（聚合后）:")
    print(f"  平均绝对相关系数: {np.mean(np.abs(hist_corrs)):.4f}")
    print(f"  最大绝对相关系数: {np.max(np.abs(hist_corrs)):.4f}")
    print(f"  显著相关特征数 (p<0.05): {np.sum(p_values[hist_indices] < 0.05)}")
    
    # 商品特征
    prod_start = len(hist_feature_names)
    prod_end = prod_start + len(prod_feature_names)
    prod_indices = list(range(prod_start, prod_end))
    prod_corrs = correlations[prod_indices]
    print(f"\n商品特征:")
    print(f"  平均绝对相关系数: {np.mean(np.abs(prod_corrs)):.4f}")
    print(f"  最大绝对相关系数: {np.max(np.abs(prod_corrs)):.4f}")
    print(f"  显著相关特征数 (p<0.05): {np.sum(p_values[prod_indices] < 0.05)}")
    
    # 上下文特征
    ctx_start = prod_end
    ctx_indices = list(range(ctx_start, ctx_start + len(ctx_feature_names)))
    ctx_corrs = correlations[ctx_indices]
    print(f"\n上下文特征:")
    print(f"  平均绝对相关系数: {np.mean(np.abs(ctx_corrs)):.4f}")
    print(f"  最大绝对相关系数: {np.max(np.abs(ctx_corrs)):.4f}")
    print(f"  显著相关特征数 (p<0.05): {np.sum(p_values[ctx_indices] < 0.05)}")
    
    # 绘制相关性热力图（Top特征）
    print("\n【2.5 绘制相关性可视化...】")
    
    # Top 30特征的相关性
    top_n = 30
    top_features = results_df.head(top_n)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 16))
    
    # 条形图：Top特征的相关性
    top_corrs = top_features['correlation'].values
    top_names = top_features['feature'].values
    
    axes[0].barh(range(len(top_corrs)), top_corrs, 
                 color=['red' if x < 0 else 'blue' for x in top_corrs])
    axes[0].set_yticks(range(len(top_names)))
    axes[0].set_yticklabels(top_names, fontsize=8)
    axes[0].set_xlabel('Pearson相关系数', fontsize=12)
    axes[0].set_title(f'Top {top_n} 特征与目标值的相关性', fontsize=14, fontweight='bold')
    axes[0].axvline(0, color='black', linestyle='-', linewidth=0.5)
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # 相关性分布直方图
    axes[1].hist(correlations, bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Pearson相关系数', fontsize=12)
    axes[1].set_ylabel('特征数量', fontsize=12)
    axes[1].set_title('所有特征的相关性分布', fontsize=14, fontweight='bold')
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2, label='零相关')
    axes[1].axvline(np.mean(correlations), color='green', linestyle='--', linewidth=2, 
                    label=f'均值: {np.mean(correlations):.4f}')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(PROCESSED_DATA_PATH, 'feature_correlation_analysis.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 相关性分析图已保存: {save_path}")
    plt.close()
    
    # 绘制特征类型对比
    fig, ax = plt.subplots(figsize=(10, 6))
    
    feature_types = ['历史序列特征', '商品特征', '上下文特征']
    avg_abs_corrs = [
        np.mean(np.abs(hist_corrs)),
        np.mean(np.abs(prod_corrs)),
        np.mean(np.abs(ctx_corrs))
    ]
    max_abs_corrs = [
        np.max(np.abs(hist_corrs)),
        np.max(np.abs(prod_corrs)),
        np.max(np.abs(ctx_corrs))
    ]
    
    x = np.arange(len(feature_types))
    width = 0.35
    
    ax.bar(x - width/2, avg_abs_corrs, width, label='平均绝对相关系数', alpha=0.8)
    ax.bar(x + width/2, max_abs_corrs, width, label='最大绝对相关系数', alpha=0.8)
    
    ax.set_xlabel('特征类型', fontsize=12)
    ax.set_ylabel('绝对相关系数', fontsize=12)
    ax.set_title('不同特征类型与目标值的相关性对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(feature_types)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_path = os.path.join(PROCESSED_DATA_PATH, 'feature_type_correlation_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 特征类型对比图已保存: {save_path}")
    plt.close()


def main():
    """主函数"""
    print("="*80)
    print("数据分析和诊断脚本")
    print("="*80)
    
    # 配置路径
    data_config = DataConfig()
    data_path = os.path.join(PROCESSED_DATA_PATH, 'processed_data.pkl')
    stats_path = data_config.stats_path
    
    # 检查文件是否存在
    if not os.path.exists(data_path):
        print(f"❌ 数据文件不存在: {data_path}")
        return
    
    # 加载数据
    all_samples = load_data(data_path)
    stats = load_stats(stats_path)
    
    # 1. 分析目标值分布
    analyze_target_distribution(all_samples, stats)
    
    # 2. 分析特征与目标值的相关性
    hist_features, prod_features, ctx_features, y_values = extract_features_for_correlation(all_samples)
    analyze_correlation(hist_features, prod_features, ctx_features, y_values)
    
    print("\n" + "="*80)
    print("✅ 分析完成！")
    print("="*80)
    print(f"\n生成的文件:")
    print(f"  - target_distribution.png: 目标值分布图（原始值）")
    print(f"  - target_distribution_normalized.png: 目标值分布图（标准化后）")
    print(f"  - feature_correlation_results.csv: 完整相关性结果")
    print(f"  - feature_correlation_analysis.png: 相关性分析可视化")
    print(f"  - feature_type_correlation_comparison.png: 特征类型对比图")
    print(f"\n所有文件保存在: {PROCESSED_DATA_PATH}")


if __name__ == '__main__':
    main()

