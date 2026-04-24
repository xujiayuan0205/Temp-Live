"""
绘制训练和验证损失曲线
从训练日志中提取损失值并生成可视化图表
"""
import re
import os
import sys
import matplotlib.pyplot as plt

_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
from config import PROJECT_ROOT

# 设置字体（优先使用中文字体，不可用则使用英文）
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    use_chinese = True
except:
    plt.rcParams['font.family'] = 'DejaVu Sans'
    use_chinese = False

def parse_training_log(log_path):
    """
    从训练日志中解析损失值
    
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
    
    current_epoch = None
    current_train_loss = None
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            # 匹配 Epoch X/100
            epoch_match = re.search(r'Epoch (\d+)/\d+', line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
            
            # 匹配 Train Loss: X.XXXX
            train_loss_match = re.search(r'Train Loss:\s+([\d.]+)', line)
            if train_loss_match:
                current_train_loss = float(train_loss_match.group(1))
            
            # 匹配 Val Loss: X.XXXX
            val_loss_match = re.search(r'Val Loss:\s+([\d.]+)', line)
            if val_loss_match:
                val_loss = float(val_loss_match.group(1))
                
                # 确保我们有完整的一组数据
                if current_epoch is not None and current_train_loss is not None:
                    epochs.append(current_epoch)
                    train_losses.append(current_train_loss)
                    val_losses.append(val_loss)
                    
                    # 重置临时变量
                    current_epoch = None
                    current_train_loss = None
    
    return epochs, train_losses, val_losses


def plot_losses(epochs, train_losses, val_losses, save_path, use_chinese=True):
    """
    绘制训练和验证损失曲线
    
    Args:
        epochs: epoch列表
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        save_path: 保存路径
        use_chinese: 是否使用中文标签
    """
    plt.figure(figsize=(12, 7))
    
    # 根据语言设置标签
    if use_chinese:
        train_label = '训练损失 (Train Loss)'
        val_label = '验证损失 (Val Loss)'
        best_label_prefix = '最佳验证损失'
        title = '训练和验证损失曲线\nOMVD模型 (动态图注意力架构 + OMVD事件处理)'
    else:
        train_label = 'Train Loss'
        val_label = 'Validation Loss'
        best_label_prefix = 'Best Val Loss'
        title = 'Training and Validation Loss\nOMVD Model (Dynamic Graph Attention + OMVD Mechanism)'
    
    # 绘制训练损失
    plt.plot(epochs, train_losses, 'b-', linewidth=2, label=train_label, alpha=0.8)
    
    # 绘制验证损失
    plt.plot(epochs, val_losses, 'r-', linewidth=2, label=val_label, alpha=0.8)
    
    # 标记最佳验证损失点
    if val_losses:
        min_val_loss = min(val_losses)
        min_epoch = epochs[val_losses.index(min_val_loss)]
        best_label = f'{best_label_prefix}: {min_val_loss:.4f} (Epoch {min_epoch})'
        plt.scatter([min_epoch], [min_val_loss], color='red', s=100, zorder=5, label=best_label)
        plt.annotate(f'Epoch {min_epoch}\n{min_val_loss:.4f}', 
                    xy=(min_epoch, min_val_loss),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # 设置标签和标题
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Loss', fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    
    # 添加网格
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # 添加图例
    plt.legend(loc='upper right', fontsize=11, framealpha=0.9)
    
    # 设置y轴从0开始（如果最小值不是太大）
    if min(min(train_losses), min(val_losses)) > 0:
        plt.ylim(bottom=0)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 图表已保存到: {save_path}")
    
    # 关闭图形，释放内存
    plt.close()


def print_statistics(epochs, train_losses, val_losses):
    """打印训练统计信息"""
    print("\n📊 训练统计:")
    print(f"   总Epoch数: {len(epochs)}")
    print(f"   训练损失: 初始={train_losses[0]:.4f}, 最终={train_losses[-1]:.4f}, 最小={min(train_losses):.4f}")
    print(f"   验证损失: 初始={val_losses[0]:.4f}, 最终={val_losses[-1]:.4f}, 最小={min(val_losses):.4f}")
    
    # 找到最佳验证损失的epoch
    min_val_loss = min(val_losses)
    min_epoch = epochs[val_losses.index(min_val_loss)]
    print(f"   最佳验证损失: {min_val_loss:.4f} (Epoch {min_epoch})")
    
    # 计算损失下降幅度
    train_reduction = (train_losses[0] - train_losses[-1]) / train_losses[0] * 100
    val_reduction = (val_losses[0] - val_losses[-1]) / val_losses[0] * 100
    print(f"   训练损失下降: {train_reduction:.2f}%")
    print(f"   验证损失下降: {val_reduction:.2f}%")


def main():
    # 文件路径（仓库根 PROJECT_ROOT 见 config）
    log_path = os.path.join(PROJECT_ROOT, 'log', 'train_omvd_nohup.log')
    output_dir = os.path.join(PROJECT_ROOT, 'docs&figs')
    output_path = os.path.join(output_dir, 'training_validation_loss.png')
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    print("🚀 开始解析训练日志...")
    print(f"   日志文件: {log_path}")
    
    # 解析日志
    epochs, train_losses, val_losses = parse_training_log(log_path)
    
    if not epochs:
        print("❌ 未能从日志中提取到损失数据")
        return
    
    print(f"✅ 成功提取 {len(epochs)} 个epoch的数据")
    
    # 打印统计信息
    print_statistics(epochs, train_losses, val_losses)
    
    # 绘制图表（英文版，避免中文字体问题）
    print("\n📈 正在生成图表...")
    plot_losses(epochs, train_losses, val_losses, output_path, use_chinese=False)
    
    print("\n✅ 完成！")


if __name__ == '__main__':
    main()
