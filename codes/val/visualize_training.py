#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练损失可视化脚本
从训练日志文件中提取训练损失和验证损失，并绘制折线图
"""
import re
import argparse
import os
import sys

try:
    import matplotlib.pyplot as plt
    import matplotlib
    # 设置中文字体
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    matplotlib.rcParams['axes.unicode_minus'] = False
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("⚠️  警告：matplotlib未安装，无法绘制图表")
    print("   请运行: pip install matplotlib")


def parse_log_file(log_path):
    """
    解析训练日志文件，提取训练损失和验证损失
    
    Args:
        log_path: 日志文件路径
    
    Returns:
        epochs: epoch列表
        train_losses: 训练损失列表
        val_losses: 验证损失列表
    """
    epochs = []
    train_losses = []
    val_losses = []
    
    if not os.path.exists(log_path):
        print(f"❌ 错误：日志文件不存在: {log_path}")
        return epochs, train_losses, val_losses
    
    print(f"📖 正在读取日志文件: {log_path}")
    
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_epoch = None
    current_train_loss = None
    current_val_loss = None
    
    # 正则表达式匹配
    epoch_pattern = re.compile(r'Epoch (\d+)/\d+')
    train_loss_pattern = re.compile(r'Train Loss: ([\d.]+)')
    val_loss_pattern = re.compile(r'Val Loss: ([\d.]+)')
    
    for line in lines:
        # 匹配epoch
        epoch_match = epoch_pattern.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            current_train_loss = None
            current_val_loss = None
            continue
        
        # 匹配训练损失
        train_match = train_loss_pattern.search(line)
        if train_match:
            current_train_loss = float(train_match.group(1))
            continue
        
        # 匹配验证损失
        val_match = val_loss_pattern.search(line)
        if val_match:
            current_val_loss = float(val_match.group(1))
            
            # 如果同时有训练损失和验证损失，保存数据
            if current_epoch is not None and current_train_loss is not None and current_val_loss is not None:
                epochs.append(current_epoch)
                train_losses.append(current_train_loss)
                val_losses.append(current_val_loss)
    
    print(f"✅ 成功解析 {len(epochs)} 个epoch的数据")
    return epochs, train_losses, val_losses


def plot_losses(epochs, train_losses, val_losses, output_path=None, show_plot=True):
    """
    绘制训练损失和验证损失的折线图
    
    Args:
        epochs: epoch列表
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        output_path: 输出图片路径（可选）
        show_plot: 是否显示图片
    """
    if not MATPLOTLIB_AVAILABLE:
        print("❌ 错误：matplotlib未安装，无法绘制图表")
        print("   请运行: pip install matplotlib")
        return
    
    if len(epochs) == 0:
        print("❌ 错误：没有数据可绘制")
        return
    
    # 创建图表
    plt.figure(figsize=(12, 6))
    
    # 绘制折线图
    plt.plot(epochs, train_losses, label='Train Loss', marker='o', markersize=3, linewidth=1.5, color='#2E86AB', alpha=0.8)
    plt.plot(epochs, val_losses, label='Val Loss', marker='s', markersize=3, linewidth=1.5, color='#A23B72', alpha=0.8)
    
    # 标记最佳验证损失点
    best_val_idx = val_losses.index(min(val_losses))
    best_val_epoch = epochs[best_val_idx]
    best_val_loss = val_losses[best_val_idx]
    plt.scatter([best_val_epoch], [best_val_loss], s=200, color='red', marker='*', 
                zorder=5, label=f'Best Val Loss (Epoch {best_val_epoch})')
    plt.annotate(f'Best: {best_val_loss:.4f}\nEpoch: {best_val_epoch}',
                xy=(best_val_epoch, best_val_loss),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # 设置标题和标签
    plt.title('Training and Validation Loss', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # 设置x轴刻度
    if len(epochs) > 0:
        max_epoch = max(epochs)
        if max_epoch <= 20:
            plt.xticks(range(1, max_epoch + 1))
        else:
            # 如果epoch太多，只显示部分刻度
            step = max(1, max_epoch // 20)
            plt.xticks(range(1, max_epoch + 1, step))
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ 图片已保存到: {output_path}")
    
    # 显示图片
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    # 打印统计信息
    print(f"\n📊 训练统计:")
    print(f"   总epoch数: {len(epochs)}")
    print(f"   最终训练损失: {train_losses[-1]:.4f}")
    print(f"   最终验证损失: {val_losses[-1]:.4f}")
    print(f"   最佳验证损失: {best_val_loss:.4f} (Epoch {best_val_epoch})")
    print(f"   训练损失范围: [{min(train_losses):.4f}, {max(train_losses):.4f}]")
    print(f"   验证损失范围: [{min(val_losses):.4f}, {max(val_losses):.4f}]")


def main():
    # 获取项目根目录
    _codes_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _codes_dir not in sys.path:
        sys.path.insert(0, _codes_dir)
    from config import PROJECT_ROOT as _proj
    PROJECT_ROOT = _proj
    
    parser = argparse.ArgumentParser(description='可视化训练损失')
    # 默认日志路径（项目内相对路径）
    default_log = os.path.join(PROJECT_ROOT, 'log', 'train.log')
    parser.add_argument('--log_path', type=str, 
                       default=default_log,
                       help='训练日志文件路径')
    
    # 设置默认输出路径到 docs&figs 目录
    visualize_dir = os.path.join(PROJECT_ROOT, 'docs&figs')
    os.makedirs(visualize_dir, exist_ok=True)
    
    parser.add_argument('--output', type=str, 
                       default=os.path.join(visualize_dir, 'training_loss.png'),
                       help='输出图片路径')
    parser.add_argument('--no-show', action='store_true',
                       help='不显示图片（仅保存）')
    
    args = parser.parse_args()
    
    # 确保输出目录存在
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 解析日志文件
    epochs, train_losses, val_losses = parse_log_file(args.log_path)
    
    if len(epochs) == 0:
        print("❌ 没有找到有效数据，请检查日志文件格式")
        return
    
    # 绘制图表
    plot_losses(epochs, train_losses, val_losses, 
                output_path=args.output, 
                show_plot=not args.no_show)


if __name__ == '__main__':
    main()

