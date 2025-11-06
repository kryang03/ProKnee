import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os
import sys
import glob
import argparse

# 首先设置当前目录为直接预测架构目录
ARCH_DIR = os.path.dirname(os.path.abspath(__file__))
# 然后添加父目录到sys.path以便导入positional_encoding
sys.path.insert(0, ARCH_DIR)  # 优先从当前架构目录导入
sys.path.append(os.path.dirname(ARCH_DIR))  # 添加父目录以导入positional_encoding

from FiLM.film_network import FiLMNetworkDirect
from positional_encoding import get_encoder

# 配置中文字体支持
try:
    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans', 'Arial Unicode MS', 'SimHei', 'sans-serif']
    matplotlib.rcParams['axes.unicode_minus'] = False
except:
    pass

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='ProKnee-Parameterization 直接预测测试脚本')
    
    parser.add_argument('--model_path', type=str, default='models/direct_stance_moment.pth',
                        help='模型文件路径 (默认: models/direct_stance_moment.pth)')
    parser.add_argument('--encoding_type', type=str, default='feature_engineering',
                        choices=['feature_engineering', 'positional'],
                        help='条件编码方式,必须与训练时一致 (默认: feature_engineering)')
    parser.add_argument('--encoding_dim', type=int, default=5,
                        help='编码维度,必须与训练时一致 (默认: 5)')
    parser.add_argument('--subject', type=str, default='AB16',
                        help='测试受试者 (默认: AB16)')
    parser.add_argument('--trial', type=str, default='stairascent.csv',
                        help='测试试验文件名 (默认: stairascent.csv)')
    parser.add_argument('--no_plot', action='store_true',
                        help='不显示绘图')
    parser.add_argument('--save_figures', action='store_true',
                        help='保存图片到logs目录而不是显示')
    
    return parser.parse_args()

def get_log_dir_from_model(model_path):
    """从模型路径推断对应的log目录 - 使用direct_architecture内的logs"""
    import re
    from pathlib import Path
    
    # 使用direct_architecture目录下的logs
    arch_dir = os.path.dirname(os.path.abspath(__file__))
    
    model_filename = os.path.basename(model_path)
    timestamp_match = re.search(r'(\d{8}_\d{6})', model_filename)
    
    if timestamp_match:
        timestamp = timestamp_match.group(1)
        logs_dir = os.path.join(arch_dir, 'logs')
        if os.path.exists(logs_dir):
            for exp_dir in sorted(os.listdir(logs_dir)):
                exp_path = os.path.join(logs_dir, exp_dir)
                if not os.path.isdir(exp_path):
                    continue
                config_path = os.path.join(exp_path, 'config.txt')
                if os.path.exists(config_path):
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config_content = f.read()
                        if timestamp in config_content:
                            return os.path.join(exp_path, 'test')
    
    # 默认保存到direct_architecture/logs/manual_test
    return os.path.join(arch_dir, 'logs', 'manual_test')

def load_model(model_path, device, condition_dim=5):
    """加载训练好的直接预测模型"""
    model = FiLMNetworkDirect(
        input_dim=3,
        condition_dim=condition_dim,
        output_dim=1,  # 直接输出力矩（1维）
        film_feature_dims=[64, 128, 128, 64],
        dropout_rate=0.1
    ).to(device)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件未找到: {model_path}。请先运行 train.py 进行训练。")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"模型已从 {model_path} 加载。")
    return model

def plot_trial_results(model, device, root_dir, subject='AB16', trial_filename='stairascent.csv',
                      encoding_type='feature_engineering', encoding_dim=5, save_dir=None):
    """
    加载一个完整的试验数据,进行预测并绘制结果曲线（直接预测版本）
    
    Args:
        encoding_type: 'feature_engineering' or 'positional'
        encoding_dim: 编码维度
        save_dir: 图片保存目录，如果为None则显示图片不保存
        
    Returns:
        dict: 包含性能指标
    """
    print(f"\n--- 绘制受试者 {subject} 的试验 {trial_filename} 结果（直接预测） ---")
    print(f"使用编码方式: {encoding_type}, 维度: {encoding_dim}")
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        print(f"图片将保存到: {save_dir}")
    
    # 创建编码器
    encoder = get_encoder(encoding_type=encoding_type, encoding_dim=encoding_dim, max_value=10.0)
    
    # --- 1. 加载并准备数据 ---
    file_path = os.path.join(root_dir, 'STRIDES_processed', subject, trial_filename)
    if not os.path.exists(file_path):
        print(f"警告: 找不到试验文件 {file_path}。将跳过绘图。")
        alt_files = glob.glob(os.path.join(root_dir, 'STRIDES_processed', subject, '*.csv'))
        if not alt_files:
            print(f"错误: 受试者 {subject} 没有任何处理过的CSV文件。")
            return None
        file_path = alt_files[0]
        trial_filename = os.path.basename(file_path)
        print(f"改为使用文件: {trial_filename}")

    df = pd.read_csv(file_path)
    stance_df = df[df['phase'] == 'stance'].copy()

    if stance_df.empty:
        print(f"文件中没有找到 'stance' 相的数据。")
        return None

    # 过滤缺失目标值
    initial_count = len(stance_df)
    stance_df = stance_df[stance_df['knee_angle_r_moment'].notna()].copy()
    removed_count = initial_count - len(stance_df)
    if removed_count > 0:
        print(f"⚠️  测试数据: 已过滤 {removed_count} 个缺失目标值的样本 ({removed_count/initial_count*100:.1f}%)")
    
    if stance_df.empty:
        print(f"错误: 过滤缺失值后没有可用的测试数据。")
        return None

    # 使用预先计算好的角速度
    if 'knee_angular_velocity' not in stance_df.columns:
        raise ValueError("数据集中缺少 'knee_angular_velocity' 列")
    
    stance_df['knee_angle_r_dot'] = stance_df['knee_angular_velocity']
    
    if stance_df['knee_angle_r_dot'].isna().any():
        print("⚠️  检测到角速度中的 NaN 值，进行填充...")
        stance_df['knee_angle_r_dot'] = stance_df['knee_angle_r_dot'].bfill().ffill()

    # 准备模型输入
    main_input = torch.tensor(
        stance_df[['normalized_time', 'knee_angle_r', 'knee_angle_r_dot']].values, 
        dtype=torch.float32
    ).to(device)
    
    # 使用编码器准备条件输入
    stair_height = stance_df['stairHeight'].values
    condition_features = encoder.encode_batch(stair_height)
    condition_input = torch.tensor(condition_features, dtype=torch.float32).to(device)
    
    # --- 2. 模型推理（直接预测力矩）---
    with torch.no_grad():
        predicted_moment = model(main_input, condition_input).cpu().numpy().flatten()

    # --- 3. 计算性能指标 ---
    time_steps = stance_df['normalized_time'].values
    true_moment = stance_df['knee_angle_r_moment'].values
    
    mse = np.mean((predicted_moment - true_moment) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predicted_moment - true_moment))
    
    ss_res = np.sum((true_moment - predicted_moment) ** 2)
    ss_tot = np.sum((true_moment - np.mean(true_moment)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    print(f"\n{'='*60}")
    print(f"📊 性能指标 - {subject} - {os.path.basename(file_path)}")
    print(f"{'='*60}")
    print(f"  均方误差 (MSE):        {mse:.6f}")
    print(f"  均方根误差 (RMSE):      {rmse:.6f}")
    print(f"  平均绝对误差 (MAE):    {mae:.6f}")
    print(f"  决定系数 (R²):          {r2:.6f}")
    print(f"  样本数:                 {len(true_moment)}")
    print(f"{'='*60}\n")

    # --- 4. 绘图（简化版：只显示输入和输出）---
    fig, axs = plt.subplots(4, 1, figsize=(14, 14), sharex=True)
    
    trial_name = os.path.splitext(trial_filename)[0]
    task_type_map = {
        'stairascent': 'Stair Ascent',
        'stairdescent': 'Stair Descent'
    }
    task_display = task_type_map.get(trial_name, trial_name)
    
    unique_heights = np.unique(stance_df['stairHeight'].values)
    height_info = f"Stair Height: {unique_heights[0]:.1f}cm" if len(unique_heights) == 1 else \
                  f"Stair Height: {unique_heights.min():.1f}-{unique_heights.max():.1f}cm"
    
    title_text = f'Subject {subject} | Task: {task_display} | Arch: Direct\n' + \
                 f'{height_info} | Samples: {len(true_moment)} | ' + \
                 f'RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}'
    fig.suptitle(title_text, fontsize=14, fontweight='bold')

    cycles = stance_df['cycle'].unique()
    knee_angle = stance_df['knee_angle_r'].values
    knee_velocity = stance_df['knee_angle_r_dot'].values
    
    # 子图0: 输入 - 膝关节角度
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_angle = knee_angle[cycle_indices]
        
        if i == 0:
            axs[0].plot(cycle_time, cycle_angle, label='Knee Angle (θ)', color='#1f77b4', linewidth=2)
        else:
            axs[0].plot(cycle_time, cycle_angle, color='#1f77b4', linewidth=2)
    
    axs[0].set_ylabel('Input: Knee Angle\nKnee Angle θ (°)', fontsize=10)
    axs[0].legend(loc='upper right', fontsize=9)
    axs[0].grid(True, alpha=0.3)
    axs[0].axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)

    # 子图1: 输入 - 膝关节角速度
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_velocity = knee_velocity[cycle_indices]
        
        if i == 0:
            axs[1].plot(cycle_time, cycle_velocity, label='Knee Velocity (θ̇)', color='#ff7f0e', linewidth=2)
        else:
            axs[1].plot(cycle_time, cycle_velocity, color='#ff7f0e', linewidth=2)
    
    axs[1].set_ylabel('Input: Knee Velocity\nKnee Velocity θ̇ (°/s)', fontsize=10)
    axs[1].legend(loc='upper right', fontsize=9)
    axs[1].grid(True, alpha=0.3)
    axs[1].axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)

    # 子图2: 力矩对比（真值 vs 预测）
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_true = true_moment[cycle_indices]
        cycle_pred = predicted_moment[cycle_indices]
        
        if i == 0:
            axs[2].plot(cycle_time, cycle_true, color='black', linestyle='--', 
                       linewidth=2.5, alpha=0.8, label='True Moment')
            axs[2].plot(cycle_time, cycle_pred, color='#e377c2', 
                       linewidth=2.5, alpha=0.9, label='Predicted Moment (Direct)')
        else:
            axs[2].plot(cycle_time, cycle_true, color='black', linestyle='--', 
                       linewidth=2.5, alpha=0.8)
            axs[2].plot(cycle_time, cycle_pred, color='#e377c2', 
                       linewidth=2.5, alpha=0.9)
    
    axs[2].set_ylabel('Knee Moment\nKnee Moment (Nm)', fontsize=10)
    axs[2].legend(loc='upper right', fontsize=9)
    axs[2].grid(True, alpha=0.3)
    axs[2].axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # 子图3: 残差分析
    residuals = predicted_moment - true_moment
    for i, cycle in enumerate(cycles):
        cycle_mask = stance_df['cycle'] == cycle
        cycle_indices = np.where(cycle_mask)[0]
        cycle_time = time_steps[cycle_indices]
        cycle_residuals = residuals[cycle_indices]
        
        if i == 0:
            axs[3].plot(cycle_time, cycle_residuals, label='Residuals (Pred - True)', 
                       color='#bcbd22', linewidth=2)
            axs[3].fill_between(cycle_time, cycle_residuals, 0, alpha=0.3, color='#bcbd22')
        else:
            axs[3].plot(cycle_time, cycle_residuals, color='#bcbd22', linewidth=2)
            axs[3].fill_between(cycle_time, cycle_residuals, 0, alpha=0.3, color='#bcbd22')
    
    axs[3].axhline(y=0, color='black', linestyle='-', linewidth=1.5, alpha=0.4)
    axs[3].set_ylabel('Residuals\nResiduals (Nm)', fontsize=10)
    axs[3].set_xlabel('Stance Phase Progress (%)', fontsize=11, fontweight='bold')
    axs[3].legend(loc='upper right', fontsize=9)
    axs[3].grid(True, alpha=0.3)
    
    stats_text = f'Mean: {np.mean(residuals):.3f}\nStd: {np.std(residuals):.3f}\nMax: {np.max(np.abs(residuals)):.3f}'
    axs[3].text(0.02, 0.95, stats_text, transform=axs[3].transAxes,
                fontsize=8, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_dir:
        from datetime import datetime
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        trial_name = os.path.splitext(trial_filename)[0]
        fig_filename = f"{subject}_{trial_name}_direct_{timestamp}.png"
        fig_path = os.path.join(save_dir, fig_filename)
        
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"✅ 图片已保存: {fig_path}")
        plt.close(fig)
    else:
        plt.show()
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'n_samples': len(true_moment),
        'subject': subject,
        'trial': trial_filename
    }

def interactive_test(model, device, encoding_type='feature_engineering', encoding_dim=5):
    """交互式单点测试（直接预测版本）"""
    print("\n--- 交互式单点测试（直接预测力矩）---")
    print(f"使用编码方式: {encoding_type}, 维度: {encoding_dim}")
    print("请输入楼梯高度和状态,或输入 'exit' 退出。")
    
    encoder = get_encoder(encoding_type=encoding_type, encoding_dim=encoding_dim, max_value=10.0)

    while True:
        try:
            stair_height_str = input("请输入楼梯高度 (cm), e.g., 10: ")
            if stair_height_str.lower() == 'exit': break
            
            phase_str = input("请输入当前相位 (0-100), e.g., 50: ")
            if phase_str.lower() == 'exit': break

            angle_str = input("请输入膝关节角度 (deg), e.g., -30: ")
            if angle_str.lower() == 'exit': break

            velocity_str = input("请输入膝关节角速度 (deg/s), e.g., -5: ")
            if velocity_str.lower() == 'exit': break

            stair_height = float(stair_height_str)
            phase = float(phase_str)
            angle = float(angle_str)
            velocity = float(velocity_str)

            main_input = torch.tensor([[phase, angle, velocity]], dtype=torch.float32).to(device)
            condition_features = encoder.encode(stair_height)
            condition_input = torch.tensor([condition_features], dtype=torch.float32).to(device)

            with torch.no_grad():
                predicted_moment = model(main_input, condition_input).item()
            
            print("\n*** 预测结果 ***")
            print(f"  - 预测的膝关节力矩: {predicted_moment:.4f} Nm")
            print("*" * 18 + "\n")

        except (ValueError, IndexError):
            print("\n无效输入，请输入数字。请重试。\n")
        except Exception as e:
            print(f"发生错误: {e}")
            break

if __name__ == "__main__":
    args = parse_args()
    
    MODEL_PATH = args.model_path
    DATASET_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset_csv')
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    ENCODING_TYPE = args.encoding_type
    ENCODING_DIM = args.encoding_dim
    
    print("="*80)
    print("ProKnee-Parameterization 测试（直接预测架构）")
    print("="*80)
    print(f"测试配置:")
    print(f"  - 架构类型: 直接预测力矩")
    print(f"  - 模型路径: {MODEL_PATH}")
    print(f"  - 编码方式: {ENCODING_TYPE}")
    print(f"  - 编码维度: {ENCODING_DIM}")
    print(f"  - 设备: {DEVICE}")
    print(f"  - 测试受试者: {args.subject}")
    print(f"  - 测试试验: {args.trial}")
    print(f"  - 保存图片: {'是' if args.save_figures else '否'}")
    print("="*80)
    
    save_dir = None
    if args.save_figures:
        save_dir = get_log_dir_from_model(MODEL_PATH)
        print(f"\n📁 图片保存目录: {save_dir}")

    try:
        trained_model = load_model(MODEL_PATH, DEVICE, condition_dim=ENCODING_DIM)

        if not args.no_plot:
            plot_trial_results(
                model=trained_model, 
                device=DEVICE, 
                root_dir=DATASET_ROOT, 
                subject=args.subject, 
                trial_filename=args.trial,
                encoding_type=ENCODING_TYPE,
                encoding_dim=ENCODING_DIM,
                save_dir=save_dir
            )
        else:
            print("跳过绘图 (--no_plot)")
        
        print("\n测试完成! ✅")

    except FileNotFoundError as e:
        print(f"错误: {e}")
        exit(1)
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
