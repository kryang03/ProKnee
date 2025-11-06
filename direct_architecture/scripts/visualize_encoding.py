"""
编码方式可视化对比脚本 (K-B参数架构)
运行此脚本可以直观地看到两种编码方式的差异
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# 添加项目根目录到sys.path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..'))
from positional_encoding import FeatureEngineer, PositionalEncoder

def visualize_encodings():
    """可视化两种编码方式对楼梯高度的编码效果"""
    
    # 创建编码器
    fe_encoder = FeatureEngineer(encoding_dim=5, max_value=10.0)
    pe_encoder = PositionalEncoder(encoding_dim=5, max_value=10.0)
    
    # 生成测试数据: 楼梯高度从 3cm 到 8cm
    heights = np.linspace(3, 8, 50)
    
    # 对所有高度进行编码
    fe_encodings = np.array([fe_encoder.encode(h) for h in heights])
    pe_encodings = np.array([pe_encoder.encode(h) for h in heights])
    
    # 创建图表
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle('编码方式对比: 特征工程 vs 位置编码', fontsize=16, fontweight='bold')
    
    # 特征工程编码
    feature_names = ['原始值', '平方项', '对数项', '正弦项', '归一化']
    for i in range(5):
        ax = axes[0, i]
        ax.plot(heights, fe_encodings[:, i], 'b-', linewidth=2, label='Feature Eng.')
        ax.set_title(f'特征工程 - {feature_names[i]}', fontsize=12, fontweight='bold')
        ax.set_xlabel('楼梯高度 (cm)')
        ax.set_ylabel('编码值')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # 位置编码
    pe_names = ['归一化', '高频sin', '高频cos', '中频sin', '中频cos']
    for i in range(5):
        ax = axes[1, i]
        ax.plot(heights, pe_encodings[:, i], 'r-', linewidth=2, label='Positional')
        ax.set_title(f'位置编码 - {pe_names[i]}', fontsize=12, fontweight='bold')
        ax.set_xlabel('楼梯高度 (cm)')
        ax.set_ylabel('编码值')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig('encoding_comparison.png', dpi=150, bbox_inches='tight')
    print("✅ 可视化图表已保存为 'encoding_comparison.png'")
    plt.show()


def compare_specific_values():
    """对比特定楼梯高度的编码值"""
    
    fe_encoder = FeatureEngineer(encoding_dim=5, max_value=10.0)
    pe_encoder = PositionalEncoder(encoding_dim=5, max_value=10.0)
    
    # 测试数据集中的典型值
    test_heights = [4.0, 5.5, 7.0]
    
    print("\n" + "="*80)
    print("特定楼梯高度的编码对比")
    print("="*80)
    
    for height in test_heights:
        print(f"\n楼梯高度: {height:.1f} cm")
        print("-" * 80)
        
        fe_encoded = fe_encoder.encode(height)
        pe_encoded = pe_encoder.encode(height)
        
        print("特征工程编码:")
        print(f"  [0] 原始值:   {fe_encoded[0]:>8.4f}")
        print(f"  [1] 平方项:   {fe_encoded[1]:>8.4f}")
        print(f"  [2] 对数项:   {fe_encoded[2]:>8.4f}")
        print(f"  [3] 正弦项:   {fe_encoded[3]:>8.4f}")
        print(f"  [4] 归一化:   {fe_encoded[4]:>8.4f}")
        
        print("\n位置编码:")
        print(f"  [0] 归一化:   {pe_encoded[0]:>8.4f}")
        print(f"  [1] 高频sin:  {pe_encoded[1]:>8.4f}")
        print(f"  [2] 高频cos:  {pe_encoded[2]:>8.4f}")
        print(f"  [3] 中频sin:  {pe_encoded[3]:>8.4f}")
        print(f"  [4] 中频cos:  {pe_encoded[4]:>8.4f}")
        
        # 计算欧氏距离(用于衡量编码的分散程度)
        print(f"\n编码向量范数:")
        print(f"  特征工程: {np.linalg.norm(fe_encoded):.4f}")
        print(f"  位置编码: {np.linalg.norm(pe_encoded):.4f}")


def analyze_sensitivity():
    """分析编码对输入变化的敏感度"""
    
    fe_encoder = FeatureEngineer(encoding_dim=5, max_value=10.0)
    pe_encoder = PositionalEncoder(encoding_dim=5, max_value=10.0)
    
    print("\n" + "="*80)
    print("编码敏感度分析: 楼梯高度变化 0.1cm 的编码差异")
    print("="*80)
    
    base_height = 5.5
    delta = 0.1
    
    fe_base = fe_encoder.encode(base_height)
    fe_delta = fe_encoder.encode(base_height + delta)
    fe_diff = np.abs(fe_delta - fe_base)
    
    pe_base = pe_encoder.encode(base_height)
    pe_delta = pe_encoder.encode(base_height + delta)
    pe_diff = np.abs(pe_delta - pe_base)
    
    print(f"\n基准高度: {base_height} cm → {base_height + delta} cm")
    print("-" * 80)
    print(f"{'维度':<12} {'特征工程差异':>15} {'位置编码差异':>15} {'比值(PE/FE)':>15}")
    print("-" * 80)
    
    dim_names = ['原始/归一化', '平方/高频sin', '对数/高频cos', '正弦/中频sin', '归一化/中频cos']
    
    for i, name in enumerate(dim_names):
        ratio = pe_diff[i] / fe_diff[i] if fe_diff[i] > 1e-10 else float('inf')
        print(f"{name:<12} {fe_diff[i]:>15.6f} {pe_diff[i]:>15.6f} {ratio:>15.2f}")
    
    print("-" * 80)
    print(f"{'总体(L2范数)':<12} {np.linalg.norm(fe_diff):>15.6f} {np.linalg.norm(pe_diff):>15.6f} "
          f"{np.linalg.norm(pe_diff)/np.linalg.norm(fe_diff):>15.2f}")
    
    print("\n💡 解读:")
    print("  - 比值 > 1: 位置编码对此维度的变化更敏感")
    print("  - 比值 < 1: 特征工程对此维度的变化更敏感")
    print("  - 高敏感度有助于捕获细微差异,但可能导致过拟合")


def distance_matrix_comparison():
    """比较两种编码方式下不同高度之间的距离矩阵"""
    
    fe_encoder = FeatureEngineer(encoding_dim=5, max_value=10.0)
    pe_encoder = PositionalEncoder(encoding_dim=5, max_value=10.0)
    
    heights = np.array([4.0, 5.0, 6.0, 7.0])
    n = len(heights)
    
    # 计算编码
    fe_encodings = np.array([fe_encoder.encode(h) for h in heights])
    pe_encodings = np.array([pe_encoder.encode(h) for h in heights])
    
    # 计算距离矩阵
    fe_dist = np.zeros((n, n))
    pe_dist = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            fe_dist[i, j] = np.linalg.norm(fe_encodings[i] - fe_encodings[j])
            pe_dist[i, j] = np.linalg.norm(pe_encodings[i] - pe_encodings[j])
    
    print("\n" + "="*80)
    print("编码距离矩阵对比")
    print("="*80)
    
    print("\n特征工程 - 欧氏距离矩阵:")
    print("        ", "  ".join([f"{h:>6.1f}" for h in heights]))
    for i, h in enumerate(heights):
        print(f"{h:>6.1f}cm", "  ".join([f"{fe_dist[i,j]:>6.3f}" for j in range(n)]))
    
    print("\n位置编码 - 欧氏距离矩阵:")
    print("        ", "  ".join([f"{h:>6.1f}" for h in heights]))
    for i, h in enumerate(heights):
        print(f"{h:>6.1f}cm", "  ".join([f"{pe_dist[i,j]:>6.3f}" for j in range(n)]))
    
    print("\n💡 解读:")
    print("  - 距离越大,编码差异越明显")
    print("  - 理想情况下,高度差越大,编码距离也应越大(单调性)")
    print("  - 距离分布均匀有助于模型学习")


if __name__ == "__main__":
    print("\n🎨 编码方式可视化对比工具")
    print("="*80)
    
    # 1. 对比特定值
    compare_specific_values()
    
    # 2. 敏感度分析
    analyze_sensitivity()
    
    # 3. 距离矩阵
    distance_matrix_comparison()
    
    # 4. 可视化(需要matplotlib)
    try:
        print("\n📊 生成可视化图表...")
        visualize_encodings()
    except Exception as e:
        print(f"⚠️  可视化失败: {e}")
        print("   (可能需要安装 matplotlib: conda install matplotlib)")
    
    print("\n" + "="*80)
    print("✅ 分析完成!")
    print("\n推荐:")
    print("  1. 查看 'encoding_comparison.png' 了解编码曲线特性")
    print("  2. 根据敏感度分析选择合适的编码方式")
    print("  3. 实际训练时对比两种方式的性能")
    print("="*80 + "\n")
