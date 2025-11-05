#!/usr/bin/env python3
"""
批量测试所有任务类型的脚本
展示不同任务（上楼、下楼、过渡任务等）的预测结果
为每种任务生成四张图，对应四种地形高度
"""

import os
import glob
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from collections import defaultdict
from FiLM.film_network import FiLMNetwork
from positional_encoding import get_encoder
from datetime import datetime

# 配置中文字体支持
try:
    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans', 'Arial Unicode MS', 'SimHei', 'sans-serif']
    matplotlib.rcParams['axes.unicode_minus'] = False
except:
    pass

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='批量测试所有任务类型')
    
    parser.add_argument('--model_path', type=str, default='models/best.pth',
                        help='模型文件路径 (默认: models/best.pth)')
    parser.add_argument('--subject', type=str, default='AB10',
                        help='测试受试者 (默认: AB10)')
    parser.add_argument('--encoding_type', type=str, default='feature_engineering',
                        choices=['feature_engineering', 'positional'],
                        help='条件编码方式 (默认: feature_engineering)')
    parser.add_argument('--encoding_dim', type=int, default=5,
                        help='编码维度 (默认: 5)')
    parser.add_argument('--save_dir', type=str, default='logs/all_tasks_test',
                        help='图片保存目录 (默认: logs/all_tasks_test)')
    parser.add_argument('--dataset_root', type=str, default='dataset_csv',
                        help='数据集根目录 (默认: dataset_csv)')
    
    return parser.parse_args()

def load_model(model_path, device, condition_dim=5):
    """Load trained PyTorch model"""
    model = FiLMNetwork(
        input_dim=3,
        condition_dim=condition_dim,
        output_dim=3,
        film_feature_dims=[64, 128, 128, 64],
        dropout_rate=0.1
    ).to(device)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}. Please train first with train.py.")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Model loaded from {model_path}")
    return model

def get_all_trials(subject='AB10', dataset_root='dataset_csv'):
    """获取指定受试者的所有试验文件"""
    subject_path = os.path.join(dataset_root, 'STRIDES_processed', subject)
    
    if not os.path.exists(subject_path):
        print(f"❌ Error: Subject directory not found {subject_path}")
        return {}
    
    csv_files = glob.glob(os.path.join(subject_path, '*.csv'))
    
    # Task type classification - 只包含纯楼梯上下任务，不包含walk相关任务
    task_types = {
        'stairascent': 'Stair Ascent',
        'stairdescent': 'Stair Descent'
    }
    
    trials_by_type = defaultdict(list)
    
    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        base_name = filename.replace('.csv', '')
        
        # Match task type - 只匹配纯楼梯上下任务
        task_key = None
        if base_name == 'stairascent':
            task_key = 'stairascent'
        elif base_name == 'stairdescent':
            task_key = 'stairdescent'
        
        if task_key:
            trials_by_type[task_key].append(filename)
    
    return trials_by_type, task_types

def plot_task_by_height(model, device, encoder, subject, task_key, task_name, trial_file, 
                       dataset_root, save_dir, stair_height):
    """
    为特定任务和特定地形高度生成预测图
    
    Args:
        model: 训练好的模型
        device: 计算设备
        encoder: 条件编码器
        subject: 受试者ID
        task_key: 任务键（用于文件名）
        task_name: 任务名称（用于显示）
        trial_file: 试验文件名
        dataset_root: 数据集根目录
        save_dir: 保存目录
        stair_height: 地形高度值 (cm)，上楼为正值(4.0, 5.0, 6.0, 7.0)，下楼为负值(-4.0, -5.0, -6.0, -7.0)
    
    Returns:
        dict: 包含性能指标的字典，失败返回None
    """
    # Load data
    file_path = os.path.join(dataset_root, 'STRIDES_processed', subject, trial_file)
    if not os.path.exists(file_path):
        print(f"  File not found: {file_path}")
        return None
    
    df = pd.read_csv(file_path)
    stance_df = df[df['phase'] == 'stance'].copy()
    
    if stance_df.empty:
        print(f"  No 'stance' phase data found in file")
        return None
    
    # Only select data for specific height
    stance_df = stance_df[stance_df['stairHeight'] == stair_height].copy()
    
    if stance_df.empty:
        print(f"  No data for height {stair_height}cm")
        return None
    
    # Filter missing target values
    initial_count = len(stance_df)
    stance_df = stance_df[stance_df['knee_angle_r_moment'].notna()].copy()
    removed_count = initial_count - len(stance_df)
    
    if stance_df.empty:
        print(f"  No valid data after filtering missing values")
        return None
    
    # ✅ 使用数据集中预先计算好的角速度
    # 直接使用 process_data.py 中计算的 knee_angular_velocity（后向差分，因果性约束）
    if 'knee_angular_velocity' not in stance_df.columns:
        raise ValueError("数据集中缺少 'knee_angular_velocity' 列，请确保使用更新后的 process_data.py 重新处理数据")
    
    stance_df['knee_angle_r_dot'] = stance_df['knee_angular_velocity']
    
    # 检查并填充可能的 NaN 值
    if stance_df['knee_angle_r_dot'].isna().any():
        stance_df['knee_angle_r_dot'] = stance_df['knee_angle_r_dot'].bfill().ffill()
    
    # 准备模型输入
    main_input = torch.tensor(
        stance_df[['normalized_time', 'knee_angle_r', 'knee_angle_r_dot']].values, 
        dtype=torch.float32
    ).to(device)
    
    # 条件输入
    stair_height_arr = stance_df['stairHeight'].values
    condition_features = encoder.encode_batch(stair_height_arr)
    condition_input = torch.tensor(condition_features, dtype=torch.float32).to(device)
    
    # 模型推理
    with torch.no_grad():
        predicted_params = model(main_input, condition_input)
        
        K_pred = F.softplus(predicted_params[:, 0]).cpu().numpy()
        B_pred = F.softplus(predicted_params[:, 1]).cpu().numpy()
        T_eq_pred = predicted_params[:, 2].cpu().numpy()
        
        theta_eq_pred = np.where(K_pred > 1e-6, T_eq_pred / K_pred, 0.0)
        
        knee_angle = main_input[:, 1]
        knee_angle_dot = main_input[:, 2]
        predicted_moment = -(-K_pred * knee_angle.cpu().numpy() + T_eq_pred - B_pred * knee_angle_dot.cpu().numpy())
    
    # 计算性能指标
    time_steps = stance_df['normalized_time'].values
    true_moment = stance_df['knee_angle_r_moment'].values
    knee_angle_vals = stance_df['knee_angle_r'].values
    knee_velocity_vals = stance_df['knee_angle_r_dot'].values
    
    mse = np.mean((predicted_moment - true_moment) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predicted_moment - true_moment))
    
    ss_res = np.sum((true_moment - predicted_moment) ** 2)
    ss_tot = np.sum((true_moment - np.mean(true_moment)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    # Create figure - 8 subplots
    fig, axs = plt.subplots(8, 1, figsize=(14, 25), sharex=True)
    
    # 显示高度（取绝对值用于显示）
    height_cm_map = {4.0: '10cm', 5.0: '15cm', 6.0: '20cm', 7.0: '25cm'}
    abs_height = abs(stair_height)
    height_display = height_cm_map.get(abs_height, f'{abs_height:.1f}cm')
    
    title_text = f'Subject {subject} | Task: {task_name}\n' + \
                 f'Stair Height: {height_display} | Samples: {len(true_moment)} | ' + \
                 f'RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}'
    fig.suptitle(title_text, fontsize=14, fontweight='bold')
    
    cycles = stance_df['cycle'].unique()
    
    # Subplot 0: Knee Angle
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_angle = knee_angle_vals[cycle_indices]
        
        if i == 0:
            axs[0].plot(cycle_time, cycle_angle, label='Knee Angle', color='#1f77b4', linewidth=2)
        else:
            axs[0].plot(cycle_time, cycle_angle, color='#1f77b4', linewidth=2)
    
    axs[0].set_ylabel('Knee Angle (deg)', fontsize=10)
    axs[0].legend(loc='upper right', fontsize=9)
    axs[0].grid(True, alpha=0.3)
    axs[0].axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Subplot 1: Knee Velocity
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_velocity = knee_velocity_vals[cycle_indices]
        
        if i == 0:
            axs[1].plot(cycle_time, cycle_velocity, label='Knee Velocity', color='#ff7f0e', linewidth=2)
        else:
            axs[1].plot(cycle_time, cycle_velocity, color='#ff7f0e', linewidth=2)
    
    axs[1].set_ylabel('Knee Velocity (deg/s)', fontsize=10)
    axs[1].legend(loc='upper right', fontsize=9)
    axs[1].grid(True, alpha=0.3)
    axs[1].axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Subplot 2: Stiffness K
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_K = K_pred[cycle_indices]
        
        if i == 0:
            axs[2].plot(cycle_time, cycle_K, label='Predicted Stiffness (K)', color='#d62728', linewidth=2.5)
        else:
            axs[2].plot(cycle_time, cycle_K, color='#d62728', linewidth=2.5)
    
    axs[2].set_ylabel('Stiffness K (Nm/rad)', fontsize=10)
    axs[2].legend(loc='upper right', fontsize=9)
    axs[2].grid(True, alpha=0.3)
    
    # Subplot 3: Damping B
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_B = B_pred[cycle_indices]
        
        if i == 0:
            axs[3].plot(cycle_time, cycle_B, label='Predicted Damping (B)', color='#2ca02c', linewidth=2.5)
        else:
            axs[3].plot(cycle_time, cycle_B, color='#2ca02c', linewidth=2.5)
    
    axs[3].set_ylabel('Damping B (Nm*s/rad)', fontsize=10)
    axs[3].legend(loc='upper right', fontsize=9)
    axs[3].grid(True, alpha=0.3)
    
    # Subplot 4: Equilibrium Torque T_eq
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_T_eq = T_eq_pred[cycle_indices]
        
        if i == 0:
            axs[4].plot(cycle_time, cycle_T_eq, label='Predicted Equilibrium Torque (T_eq)', 
                       color='#9467bd', linewidth=2.5)
        else:
            axs[4].plot(cycle_time, cycle_T_eq, color='#9467bd', linewidth=2.5)
    
    axs[4].set_ylabel('Equilibrium Torque T_eq (Nm)', fontsize=10)
    axs[4].legend(loc='upper right', fontsize=9)
    axs[4].grid(True, alpha=0.3)
    axs[4].axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Subplot 5: Equilibrium Angle theta_eq
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_theta_eq = theta_eq_pred[cycle_indices]
        
        if i == 0:
            axs[5].plot(cycle_time, cycle_theta_eq, label='Equilibrium Angle (theta_eq = T_eq/K)', 
                       color='#8c564b', linewidth=2.5)
        else:
            axs[5].plot(cycle_time, cycle_theta_eq, color='#8c564b', linewidth=2.5)
    
    axs[5].set_ylabel('Equilibrium Angle (deg)', fontsize=10)
    axs[5].legend(loc='upper right', fontsize=9)
    axs[5].grid(True, alpha=0.3)
    axs[5].axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Subplot 6: Moment Comparison
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_true = true_moment[cycle_indices]
        cycle_pred = predicted_moment[cycle_indices]
        
        if i == 0:
            axs[6].plot(cycle_time, cycle_true, color='black', linestyle='--', 
                       linewidth=2.5, alpha=0.8, label='True Moment')
            axs[6].plot(cycle_time, cycle_pred, color='#e377c2', 
                       linewidth=2.5, alpha=0.9, label='Predicted Moment')
        else:
            axs[6].plot(cycle_time, cycle_true, color='black', linestyle='--', 
                       linewidth=2.5, alpha=0.8)
            axs[6].plot(cycle_time, cycle_pred, color='#e377c2', 
                       linewidth=2.5, alpha=0.9)
    
    axs[6].set_ylabel('Knee Moment (Nm)', fontsize=10)
    axs[6].legend(loc='upper right', fontsize=9)
    axs[6].grid(True, alpha=0.3)
    axs[6].axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Subplot 7: Residual Analysis
    residuals = predicted_moment - true_moment
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_residuals = residuals[cycle_indices]
        
        if i == 0:
            axs[7].plot(cycle_time, cycle_residuals, label='Residuals (Pred - True)', 
                       color='#bcbd22', linewidth=2)
            axs[7].fill_between(cycle_time, cycle_residuals, 0, alpha=0.3, color='#bcbd22')
        else:
            axs[7].plot(cycle_time, cycle_residuals, color='#bcbd22', linewidth=2)
            axs[7].fill_between(cycle_time, cycle_residuals, 0, alpha=0.3, color='#bcbd22')
    
    axs[7].axhline(y=0, color='black', linestyle='-', linewidth=1.5, alpha=0.4)
    axs[7].set_ylabel('Residuals (Nm)', fontsize=10)
    axs[7].set_xlabel('Stance Phase Progress (%)', fontsize=11, fontweight='bold')
    axs[7].legend(loc='upper right', fontsize=9)
    axs[7].grid(True, alpha=0.3)
    
    stats_text = f'Mean: {np.mean(residuals):.3f}\nStd: {np.std(residuals):.3f}\nMax: {np.max(np.abs(residuals)):.3f}'
    axs[7].text(0.02, 0.95, stats_text, transform=axs[7].transAxes,
                fontsize=8, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save figure
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fig_filename = f"{subject}_{task_key}_height{height_display}_{timestamp}.png"
    fig_path = os.path.join(save_dir, fig_filename)
    
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"    Figure saved: {fig_filename}")
    plt.close(fig)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'n_samples': len(true_moment),
        'stair_height': stair_height,
        'height_display': height_display
    }

def main():
    args = parse_args()
    
    print("="*80)
    print("Batch Testing All Task Types - Generate 4 Figures per Task")
    print("="*80)
    print(f"Subject: {args.subject}")
    print(f"Model: {args.model_path}")
    print(f"Encoding Type: {args.encoding_type}")
    print(f"Encoding Dimension: {args.encoding_dim}")
    print(f"Save Directory: {args.save_dir}")
    print("="*80)
    print()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load model
    try:
        model = load_model(args.model_path, device, condition_dim=args.encoding_dim)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return
    
    # Create encoder
    encoder = get_encoder(
        encoding_type=args.encoding_type, 
        encoding_dim=args.encoding_dim, 
        max_value=10.0
    )
    
    # Get all trials
    trials_by_type, task_types = get_all_trials(args.subject, args.dataset_root)
    
    if not trials_by_type:
        print("No trial files found")
        return
    
    # Display found task types
    print(f"\nFound {len(trials_by_type)} task types:")
    for task_key, task_name in task_types.items():
        if task_key in trials_by_type:
            count = len(trials_by_type[task_key])
            print(f"  - {task_name} ({task_key}): {count} trials")
    print()
    
    # Statistics
    total_tasks = 0
    success_count = 0
    all_results = []
    
    # Iterate through all task types
    for task_key in sorted(trials_by_type.keys()):
        task_name = task_types[task_key]
        trials = trials_by_type[task_key]
        
        print(f"\n{'='*80}")
        print(f"Task Type: {task_name} ({task_key})")
        print(f"{'='*80}")
        
        # Select first trial file
        trial_file = sorted(trials)[0]
        print(f"Using trial file: {trial_file}")
        print()
        
        # 根据任务类型确定高度值（上楼为正，下楼为负）
        if task_key == 'stairdescent':
            stair_heights = [-4.0, -5.0, -6.0, -7.0]  # 下楼为负值
        else:  # stairascent
            stair_heights = [4.0, 5.0, 6.0, 7.0]  # 上楼为正值
        
        height_cm_map = {4.0: '10cm', 5.0: '15cm', 6.0: '20cm', 7.0: '25cm'}
        
        # Generate figures for four stair heights
        task_results = []
        for height in stair_heights:
            total_tasks += 1
            abs_height = abs(height)
            height_display = height_cm_map[abs_height]
            
            print(f"  Generating figure for stair height {height_display}...")
            
            try:
                result = plot_task_by_height(
                    model=model,
                    device=device,
                    encoder=encoder,
                    subject=args.subject,
                    task_key=task_key,
                    task_name=task_name,
                    trial_file=trial_file,
                    dataset_root=args.dataset_root,
                    save_dir=args.save_dir,
                    stair_height=height
                )
                
                if result:
                    success_count += 1
                    task_results.append(result)
                    print(f"      RMSE: {result['rmse']:.4f}, MAE: {result['mae']:.4f}, R2: {result['r2']:.4f}")
                    
            except Exception as e:
                print(f"    Error: {e}")
                import traceback
                traceback.print_exc()
        
        # Display task summary
        if task_results:
            print(f"\n  Summary for {task_name} ({len(task_results)}/{len(stair_heights)} heights successful):")
            for res in task_results:
                print(f"      {res['height_display']}: RMSE={res['rmse']:.4f}, MAE={res['mae']:.4f}, R2={res['r2']:.4f}, N={res['n_samples']}")
            
            all_results.append({
                'task': task_name,
                'task_key': task_key,
                'results': task_results
            })
    
    # Output summary
    print(f"\n\n{'='*80}")
    print("Test Summary")
    print(f"{'='*80}")
    print(f"Total task types: {len(trials_by_type)}")
    print(f"Total figures: {total_tasks} (each task × 4 heights)")
    print(f"Successfully generated: {success_count} ({success_count/total_tasks*100:.1f}%)")
    print(f"Save location: {args.save_dir}")
    print()
    
    # Statistics by task type
    print("Results by Task Type:")
    for task_res in all_results:
        task_name = task_res['task']
        results = task_res['results']
        
        if results:
            avg_rmse = np.mean([r['rmse'] for r in results])
            avg_mae = np.mean([r['mae'] for r in results])
            avg_r2 = np.mean([r['r2'] for r in results])
            
            print(f"\n  {task_name}:")
            print(f"    - Successful heights: {len(results)}/4")
            print(f"    - Average RMSE: {avg_rmse:.4f}")
            print(f"    - Average MAE: {avg_mae:.4f}")
            print(f"    - Average R2: {avg_r2:.4f}")
    
    print(f"\n{'='*80}")
    print("Batch testing completed!")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
