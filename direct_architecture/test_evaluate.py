#!/usr/bin/env python3
"""
测试集评估脚本 - 评估所有测试集受试者的性能

该脚本用于训练后快速评估模型在测试集上的性能，只输出指标，不保存图片。
"""

import os
import sys
import glob
import argparse
import pandas as pd
import numpy as np
import torch

# 设置正确的导入路径
ARCH_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ARCH_DIR)
sys.path.insert(0, ARCH_DIR)  # 优先从当前架构目录导入
sys.path.append(PROJECT_ROOT)  # 添加父目录以导入positional_encoding

from test import load_model
from positional_encoding import get_encoder

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='测试集评估 - 只输出性能指标')
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型文件路径')
    parser.add_argument('--encoding_type', type=str, default='feature_engineering',
                        choices=['feature_engineering', 'positional'],
                        help='条件编码方式 (默认: feature_engineering)')
    parser.add_argument('--encoding_dim', type=int, default=5,
                        help='编码维度 (默认: 5)')
    parser.add_argument('--test_subjects', type=str, nargs='+', 
                        default=['AB10', 'AB15', 'AB16'],
                        help='测试集受试者列表 (默认: AB10 AB15 AB16)')
    
    return parser.parse_args()

def evaluate_trial(model, device, root_dir, subject, trial_filename, encoder):
    """
    评估单个试验，只计算性能指标
    
    Returns:
        dict: 包含性能指标，如果失败返回None
    """
    # 加载数据
    file_path = os.path.join(root_dir, 'STRIDES_processed', subject, trial_filename)
    if not os.path.exists(file_path):
        return None
    
    df = pd.read_csv(file_path)
    stance_df = df[df['phase'] == 'stance'].copy()
    
    if stance_df.empty:
        return None
    
    # 过滤缺失值
    stance_df = stance_df[stance_df['knee_angle_r_moment'].notna()].copy()
    if stance_df.empty:
        return None
    
    # 准备数据
    if 'knee_angular_velocity' not in stance_df.columns:
        return None
    
    stance_df['knee_angle_r_dot'] = stance_df['knee_angular_velocity']
    if stance_df['knee_angle_r_dot'].isna().any():
        stance_df['knee_angle_r_dot'] = stance_df['knee_angle_r_dot'].bfill().ffill()
    
    # 准备模型输入
    main_input = torch.tensor(
        stance_df[['normalized_time', 'knee_angle_r', 'knee_angle_r_dot']].values, 
        dtype=torch.float32
    ).to(device)
    
    stair_height = stance_df['stairHeight'].values
    condition_features = encoder.encode_batch(stair_height)
    condition_input = torch.tensor(condition_features, dtype=torch.float32).to(device)
    
    # 模型推理
    with torch.no_grad():
        predicted_moment = model(main_input, condition_input).cpu().numpy().flatten()
    
    # 计算指标
    true_moment = stance_df['knee_angle_r_moment'].values
    
    mse = np.mean((predicted_moment - true_moment) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predicted_moment - true_moment))
    
    ss_res = np.sum((true_moment - predicted_moment) ** 2)
    ss_tot = np.sum((true_moment - np.mean(true_moment)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    # 获取楼梯高度信息
    heights = sorted(stance_df['stairHeight'].unique())
    
    return {
        'subject': subject,
        'trial': os.path.splitext(trial_filename)[0],
        'heights': heights,
        'n_samples': len(true_moment),
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }

def main():
    args = parse_args()
    
    # 设置路径
    ARCH_DIR = os.path.dirname(os.path.abspath(__file__))
    DATASET_ROOT = os.path.join(os.path.dirname(ARCH_DIR), 'dataset_csv')
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("="*80)
    print("测试集评估 - 直接预测架构")
    print("="*80)
    print(f"模型路径: {args.model_path}")
    print(f"编码方式: {args.encoding_type} (维度: {args.encoding_dim})")
    print(f"测试受试者: {', '.join(args.test_subjects)}")
    print(f"设备: {DEVICE}")
    print("="*80 + "\n")
    
    # 加载模型
    print("加载模型...", end=" ")
    model = load_model(args.model_path, DEVICE, condition_dim=args.encoding_dim)
    print("✅\n")
    
    # 创建编码器
    encoder = get_encoder(
        encoding_type=args.encoding_type, 
        encoding_dim=args.encoding_dim, 
        max_value=10.0
    )
    
    # 评估所有受试者
    all_results = []
    
    for subject in args.test_subjects:
        subject_dir = os.path.join(DATASET_ROOT, 'STRIDES_processed', subject)
        if not os.path.exists(subject_dir):
            print(f"⚠️  跳过 {subject}: 目录不存在")
            continue
        
        trial_files = glob.glob(os.path.join(subject_dir, '*.csv'))
        if not trial_files:
            print(f"⚠️  跳过 {subject}: 没有试验文件")
            continue
        
        print(f"\n{'='*80}")
        print(f"受试者: {subject}")
        print(f"{'='*80}")
        
        subject_results = []
        for trial_file in trial_files:
            trial_filename = os.path.basename(trial_file)
            
            result = evaluate_trial(
                model, DEVICE, DATASET_ROOT, subject, trial_filename, encoder
            )
            
            if result:
                subject_results.append(result)
                all_results.append(result)
                
                print(f"\n{result['trial']:20s} | "
                      f"Heights: {result['heights']} cm | "
                      f"Samples: {result['n_samples']:5d}")
                print(f"{'':20s} | "
                      f"RMSE: {result['rmse']:6.4f} | "
                      f"MAE: {result['mae']:6.4f} | "
                      f"R²: {result['r2']:6.4f}")
            else:
                print(f"⚠️  {trial_filename}: 评估失败")
        
        # 打印受试者汇总
        if subject_results:
            rmse_vals = [r['rmse'] for r in subject_results]
            mae_vals = [r['mae'] for r in subject_results]
            r2_vals = [r['r2'] for r in subject_results]
            
            print(f"\n{'-'*80}")
            print(f"受试者 {subject} 汇总:")
            print(f"  RMSE: 平均={np.mean(rmse_vals):.4f}, 最小={np.min(rmse_vals):.4f}, 最大={np.max(rmse_vals):.4f}")
            print(f"  MAE:  平均={np.mean(mae_vals):.4f}, 最小={np.min(mae_vals):.4f}, 最大={np.max(mae_vals):.4f}")
            print(f"  R²:   平均={np.mean(r2_vals):.4f}, 最小={np.min(r2_vals):.4f}, 最大={np.max(r2_vals):.4f}")
    
    # 总体汇总
    if all_results:
        print("\n" + "="*80)
        print("总体汇总 (所有测试集)")
        print("="*80)
        
        rmse_all = [r['rmse'] for r in all_results]
        mae_all = [r['mae'] for r in all_results]
        r2_all = [r['r2'] for r in all_results]
        
        print(f"\n总试验数: {len(all_results)}")
        print(f"总样本数: {sum(r['n_samples'] for r in all_results)}")
        print(f"\nRMSE: 平均={np.mean(rmse_all):.4f}, 标准差={np.std(rmse_all):.4f}, "
              f"最小={np.min(rmse_all):.4f}, 最大={np.max(rmse_all):.4f}")
        print(f"MAE:  平均={np.mean(mae_all):.4f}, 标准差={np.std(mae_all):.4f}, "
              f"最小={np.min(mae_all):.4f}, 最大={np.max(mae_all):.4f}")
        print(f"R²:   平均={np.mean(r2_all):.4f}, 标准差={np.std(r2_all):.4f}, "
              f"最小={np.min(r2_all):.4f}, 最大={np.max(r2_all):.4f}")
        
        print("\n" + "="*80)
        print("✅ 测试集评估完成")
        print("="*80)
        
        return 0
    else:
        print("\n❌ 没有成功评估的试验")
        return 1

if __name__ == "__main__":
    sys.exit(main())
