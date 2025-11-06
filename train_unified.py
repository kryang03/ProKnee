#!/usr/bin/env python3
"""
ProKnee-Parameterization 统一训练脚本

支持两种架构:
1. K-B参数架构 (architecture_kb): 预测刚度、阻尼参数，通过物理公式计算力矩
2. 直接预测架构 (architecture_direct): 端到端直接预测力矩

使用方法:
    # K-B参数架构
    python train_unified.py --architecture kb --batch_size 512 --num_epochs 20
    
    # 直接预测架构
    python train_unified.py --architecture direct --batch_size 512 --num_epochs 20
"""

import argparse
import sys
import os

def parse_args():
    parser = argparse.ArgumentParser(
        description='ProKnee-Parameterization 统一训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # 架构选择
    parser.add_argument('--architecture', type=str, required=True,
                        choices=['kb', 'direct'],
                        help='选择架构: kb (K-B参数) 或 direct (直接预测)')
    
    # 超参数（两种架构共享）
    parser.add_argument('--batch_size', type=int, default=512,
                        help='批量大小 (默认: 512)')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='基础学习率 (默认: 1e-4)')
    parser.add_argument('--max_lr', type=float, default=5e-4,
                        help='OneCycleLR峰值学习率 (默认: 5e-4)')
    parser.add_argument('--num_epochs', type=int, default=20,
                        help='训练轮次 (默认: 20)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数 (默认: 4)')
    
    # 编码配置
    parser.add_argument('--encoding_type', type=str, default='feature_engineering',
                        choices=['feature_engineering', 'positional'],
                        help='条件编码方式 (默认: feature_engineering)')
    parser.add_argument('--encoding_dim', type=int, default=5,
                        help='编码维度 (默认: 5)')
    
    # K-B架构专用参数
    parser.add_argument('--k_max', type=float, default=50.0,
                        help='[KB专用] 刚度上限 (默认: 50.0)')
    parser.add_argument('--b_max', type=float, default=20.0,
                        help='[KB专用] 阻尼上限 (默认: 20.0)')
    parser.add_argument('--lambda_negative', type=float, default=0.1,
                        help='[KB专用] 负值惩罚系数 (默认: 0.1)')
    parser.add_argument('--lambda_range', type=float, default=0.01,
                        help='[KB专用] 范围约束系数 (默认: 0.01)')
    
    # 平滑度约束（两种架构都支持）
    parser.add_argument('--lambda_smooth', type=float, default=0.0,
                        help='平滑度损失系数 (默认: KB=0, Direct=0.001)')
    
    # 输出配置
    parser.add_argument('--model_save_path', type=str, default=None,
                        help='模型保存路径 (默认: 根据架构自动生成)')
    parser.add_argument('--tensorboard_dir', type=str, default=None,
                        help='TensorBoard日志目录 (默认: 根据架构自动生成)')
    
    # Early Stopping
    parser.add_argument('--early_stopping', action='store_true', default=True,
                        help='启用Early Stopping (默认: True)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early Stopping耐心值 (默认: 5)')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 设置默认值
    if args.lambda_smooth == 0.0:
        if args.architecture == 'direct':
            args.lambda_smooth = 0.001
        else:
            args.lambda_smooth = 0.0
    
    if args.model_save_path is None:
        if args.architecture == 'kb':
            args.model_save_path = 'models/kb_stance_impedance.pth'
        else:
            args.model_save_path = 'models/direct_stance_moment.pth'
    
    if args.tensorboard_dir is None:
        if args.architecture == 'kb':
            args.tensorboard_dir = 'runs/kb_experiment'
        else:
            args.tensorboard_dir = 'runs/direct_experiment'
    
    # 打印配置
    print("="*80)
    print(f"ProKnee-Parameterization 训练")
    print("="*80)
    print(f"架构类型: {'K-B参数架构' if args.architecture == 'kb' else '直接预测架构'}")
    print(f"编码方式: {args.encoding_type} (维度: {args.encoding_dim})")
    print(f"批大小: {args.batch_size}, 学习率: {args.learning_rate}, 轮次: {args.num_epochs}")
    
    if args.architecture == 'kb':
        print(f"\nK-B架构专用参数:")
        print(f"  K_max: {args.k_max}, B_max: {args.b_max}")
        print(f"  lambda_negative: {args.lambda_negative}, lambda_range: {args.lambda_range}")
    
    print(f"\n平滑度约束: lambda_smooth={args.lambda_smooth}")
    print(f"模型保存路径: {args.model_save_path}")
    print(f"TensorBoard目录: {args.tensorboard_dir}")
    print("="*80 + "\n")
    
    # 导入并执行对应架构的训练函数
    if args.architecture == 'kb':
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'architecture_kb'))
        from train import train_stance_impedance
        
        result = train_stance_impedance(args)
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'architecture_direct'))
        from train import train_direct_moment
        
        result = train_direct_moment(args)
    
    # 打印训练结果
    if result:
        print("\n" + "="*80)
        print("训练完成 - 最终结果")
        print("="*80)
        print(f"架构: {args.architecture}")
        print(f"最终训练损失: {result['final_train_loss']:.6f}")
        print(f"最终验证损失: {result['final_test_loss']:.6f}")
        print(f"最佳验证损失: {result['best_test_loss']:.6f}")
        print(f"模型保存路径: {result['model_path']}")
        if result.get('best_model_path'):
            print(f"最佳模型路径: {result['best_model_path']}")
        print("="*80)

if __name__ == "__main__":
    main()
