"""
测试多个条件组合的脚本
按照以下规则生成6张图:
1. 前两个测试受试者在同任务(stairascent)同高度(5inch)的图 - 2张
2. 第一个测试受试者在同任务(stairdescent-walk)不同高度(4inch和7inch)的图 - 2张  
3. 第二个测试受试者在同高度(6inch)不同任务(walk-stairascent和stairdescent)的图 - 2张
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from test import load_model, plot_trial_results, get_log_dir_from_model
import torch

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='测试多个条件组合')
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型文件路径')
    parser.add_argument('--encoding_type', type=str, default='feature_engineering',
                        choices=['feature_engineering', 'positional'],
                        help='条件编码方式,必须与训练时一致')
    parser.add_argument('--encoding_dim', type=int, default=5,
                        help='编码维度,必须与训练时一致')
    
    return parser.parse_args()

def filter_data_by_height(csv_path, target_height_cm, tolerance=0.5):
    """
    读取CSV文件并筛选指定高度的数据
    
    Args:
        csv_path: CSV文件路径
        target_height_cm: 目标高度(cm)，上楼为正值，下楼为负值
        tolerance: 允许的误差范围(cm)
    
    Returns:
        筛选后的DataFrame，如果没有符合条件的数据返回None
    """
    df = pd.read_csv(csv_path)
    
    # 筛选高度在目标范围内的数据
    mask = np.abs(df['stairHeight'] - target_height_cm) <= tolerance
    filtered_df = df[mask].copy()
    
    if len(filtered_df) == 0:
        return None
    
    return filtered_df

def create_temp_csv(df, temp_path):
    """创建临时CSV文件"""
    df.to_csv(temp_path, index=False)

def main():
    args = parse_args()
    
    # 配置
    MODEL_PATH = args.model_path
    DATASET_ROOT = os.path.join(os.getcwd(), 'dataset_csv')
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ENCODING_TYPE = args.encoding_type
    ENCODING_DIM = args.encoding_dim
    
    # 确定图片保存目录
    save_dir = get_log_dir_from_model(MODEL_PATH)
    
    print("="*80)
    print("ProKnee-Parameterization 多条件测试")
    print("="*80)
    print(f"模型路径: {MODEL_PATH}")
    print(f"编码方式: {ENCODING_TYPE}")
    print(f"编码维度: {ENCODING_DIM}")
    print(f"设备: {DEVICE}")
    print(f"图片保存目录: {save_dir}")
    print("="*80)
    
    # 加载模型
    print("\n正在加载模型...")
    trained_model = load_model(MODEL_PATH, DEVICE, condition_dim=ENCODING_DIM)
    print("✅ 模型加载成功")
    
    # 定义测试条件
    # 注意: 
    # 1. 数据集只包含 stairascent 和 stairdescent 两种任务，不包含walk相关任务
    # 2. stairHeight字段: 上楼为正值(cm)，下楼为负值(cm)
    test_conditions = [
        # 1. 前两个测试受试者(AB10, AB15)在同任务(stairascent)同高度(5cm)
        {
            'subject': 'AB10',
            'trial': 'stairascent.csv',
            'height_cm': 5.0,
            'description': 'Subject AB10 - Stair Ascent - 5cm'
        },
        {
            'subject': 'AB15',
            'trial': 'stairascent.csv',
            'height_cm': 5.0,
            'description': 'Subject AB15 - Stair Ascent - 5cm'
        },
        
        # 2. 第一个测试受试者(AB10)在同任务(stairdescent)不同高度(4cm和7cm，下楼为负值)
        {
            'subject': 'AB10',
            'trial': 'stairdescent.csv',
            'height_cm': -4.0,
            'description': 'Subject AB10 - Stair Descent - 4cm'
        },
        {
            'subject': 'AB10',
            'trial': 'stairdescent.csv',
            'height_cm': -7.0,
            'description': 'Subject AB10 - Stair Descent - 7cm'
        },
        
        # 3. 第二个测试受试者(AB15)在同高度(6cm)不同任务(上楼和下楼)
        {
            'subject': 'AB15',
            'trial': 'stairascent.csv',
            'height_cm': 6.0,
            'description': 'Subject AB15 - Stair Ascent - 6cm'
        },
        {
            'subject': 'AB15',
            'trial': 'stairdescent.csv',
            'height_cm': -6.0,
            'description': 'Subject AB15 - Stair Descent - 6cm'
        },
    ]
    
    # 创建临时目录用于存储筛选后的数据
    temp_dir = os.path.join(DATASET_ROOT, 'STRIDES_processed', '_temp_filtered')
    os.makedirs(temp_dir, exist_ok=True)
    
    # 执行测试
    print("\n开始生成测试图...")
    results = []
    
    for i, condition in enumerate(test_conditions, 1):
        print(f"\n[{i}/6] 测试: {condition['description']}")
        print(f"  受试者: {condition['subject']}")
        print(f"  试验文件: {condition['trial']}")
        print(f"  筛选高度: {condition['height_cm']}cm")
        
        try:
            # 构建原始文件路径
            original_path = os.path.join(
                DATASET_ROOT, 
                'STRIDES_processed', 
                condition['subject'], 
                condition['trial']
            )
            
            # 筛选数据（使用cm作为单位，允许0.5cm的误差）
            filtered_df = filter_data_by_height(original_path, condition['height_cm'], tolerance=0.5)
            
            if filtered_df is None or len(filtered_df) == 0:
                print(f"  ⚠️ 没有找到高度为 {condition['height_cm']}cm 的数据")
                results.append({**condition, 'status': 'no_data'})
                continue
            
            print(f"  找到 {len(filtered_df)} 条样本")
            
            # 创建临时CSV文件
            temp_filename = f"{condition['subject']}_{condition['trial'].replace('.csv', '')}_{abs(condition['height_cm']):.0f}cm.csv"
            temp_path = os.path.join(temp_dir, temp_filename)
            create_temp_csv(filtered_df, temp_path)
            
            # 调用plot_trial_results，subject参数应该是相对于STRIDES_processed的路径
            result = plot_trial_results(
                model=trained_model,
                device=DEVICE,
                root_dir=DATASET_ROOT,
                subject='_temp_filtered',
                trial_filename=temp_filename,
                encoding_type=ENCODING_TYPE,
                encoding_dim=ENCODING_DIM,
                save_dir=save_dir
            )
            
            # 检查result是否为None
            if result is None:
                print(f"  ❌ 测试失败，未生成结果")
                results.append({**condition, 'status': 'error', 'error': 'plot_trial_results returned None'})
            else:
                results.append({**condition, **result, 'status': 'success'})
                print(f"  ✅ 完成 - RMSE: {result['rmse']:.4f}, MAE: {result['mae']:.4f}, R²: {result['r2']:.4f}")
            
            # 删除临时文件
            os.remove(temp_path)
            
        except FileNotFoundError as e:
            print(f"  ⚠️ 文件未找到: {e}")
            results.append({**condition, 'status': 'file_not_found', 'error': str(e)})
        except Exception as e:
            print(f"  ❌ 错误: {e}")
            import traceback
            traceback.print_exc()
            results.append({**condition, 'status': 'error', 'error': str(e)})
    
    # 清理临时目录
    try:
        os.rmdir(temp_dir)
    except:
        pass
    
    # 打印总结
    print("\n" + "="*80)
    print("测试总结")
    print("="*80)
    
    success_count = sum(1 for r in results if r['status'] == 'success')
    print(f"\n成功: {success_count}/6")
    print(f"失败: {6 - success_count}/6")
    
    if success_count > 0:
        print("\n成功的测试:")
        for i, r in enumerate(results, 1):
            if r['status'] == 'success':
                print(f"  [{i}] {r['description']}")
                print(f"      RMSE: {r['rmse']:.4f}, MAE: {r['mae']:.4f}, R²: {r['r2']:.4f}")
    
    if success_count < 6:
        print("\n失败的测试:")
        for i, r in enumerate(results, 1):
            if r['status'] != 'success':
                print(f"  [{i}] {r['description']}")
                print(f"      状态: {r['status']}")
                if 'error' in r:
                    print(f"      错误: {r['error']}")
    
    print("\n" + "="*80)
    print(f"所有图片已保存到: {save_dir}")
    print("="*80)

if __name__ == "__main__":
    main()

