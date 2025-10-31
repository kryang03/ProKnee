import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
from FiLM.film_network import FiLMNetwork

def load_model(model_path, device):
    """加载训练好的PyTorch模型"""
    # 定义模型结构，确保与训练时完全一致
    model = FiLMNetwork(
        input_dim=3,
        condition_dim=1,
        output_dim=3,
        film_feature_dims=[128, 256]
    ).to(device)
    
    # 加载模型的权重
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件未找到: {model_path}。请先运行 train.py 进行训练。")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval() # 设置为评估模式
    print(f"模型已从 {model_path} 加载。")
    return model

def plot_trial_results(model, device, root_dir, subject='AB10', trial_filename='stair_climb_01.csv'):
    """
    加载一个完整的试验数据，进行预测并绘制结果曲线。
    """
    print(f"\n--- 模式1: 绘制受试者 {subject} 的试验 {trial_filename} 结果 ---")
    
    # --- 1. 加载并准备数据 ---
    file_path = os.path.join(root_dir, 'STRIDES_processed', subject, trial_filename)
    if not os.path.exists(file_path):
        print(f"警告: 找不到试验文件 {file_path}。将跳过绘图。")
        # 尝试查找该受试者的任意一个csv文件作为备选
        alt_files = glob.glob(os.path.join(root_dir, 'STRIDES_processed', subject, '*.csv'))
        if not alt_files:
            print(f"错误: 受试者 {subject} 没有任何处理过的CSV文件。")
            return
        file_path = alt_files[0]
        print(f"改为使用文件: {os.path.basename(file_path)}")

    df = pd.read_csv(file_path)
    stance_df = df[df['phase'] == 'stance'].copy()

    if stance_df.empty:
        print(f"文件中没有找到 'stance' 相的数据。")
        return

    # 计算角速度
    stance_df['knee_angle_r_dot'] = np.gradient(stance_df['knee_angle_r'], stance_df['normalized_time'])
    stance_df.fillna(method='bfill', inplace=True) # 填充开头可能产生的NaN

    # 准备模型输入
    main_input = torch.tensor(stance_df[['normalized_time', 'knee_angle_r', 'knee_angle_r_dot']].values, dtype=torch.float32).to(device)
    condition_input = torch.tensor(stance_df[['stairHeight']].values, dtype=torch.float32).to(device)
    
    # --- 2. 模型推理 ---
    with torch.no_grad():
        predicted_params = model(main_input, condition_input)
        
        # 解码参数
        K_pred = F.softplus(predicted_params[:, 0]).cpu().numpy()
        B_pred = F.softplus(predicted_params[:, 1]).cpu().numpy()
        theta_eq_pred = predicted_params[:, 2].cpu().numpy()

        # 使用预测的参数计算预测力矩
        knee_angle = main_input[:, 1]
        knee_angle_dot = main_input[:, 2]
        predicted_moment = -K_pred * (knee_angle.cpu().numpy() - theta_eq_pred) - B_pred * knee_angle_dot.cpu().numpy()

    # --- 3. 绘图 ---
    time_steps = stance_df['normalized_time'].values
    true_moment = stance_df['knee_angle_r_moment'].values

    fig, axs = plt.subplots(4, 1, figsize=(12, 15), sharex=True)
    fig.suptitle(f'Impedance Parameter Prediction for {subject} - {os.path.basename(file_path)}', fontsize=16)

    # 绘制 K (刚度)
    axs[0].plot(time_steps, K_pred, label='Predicted K', color='r')
    axs[0].set_ylabel('Stiffness (K)')
    axs[0].legend()
    axs[0].grid(True)

    # 绘制 B (阻尼)
    axs[1].plot(time_steps, B_pred, label='Predicted B', color='g')
    axs[1].set_ylabel('Damping (B)')
    axs[1].legend()
    axs[1].grid(True)

    # 绘制 theta_eq (平衡角度)
    axs[2].plot(time_steps, theta_eq_pred, label='Predicted θ_eq', color='b')
    axs[2].set_ylabel('Equilibrium Angle (θ_eq)')
    axs[2].legend()
    axs[2].grid(True)

    # 绘制力矩对比
    axs[3].plot(time_steps, true_moment, label='True Moment', color='black', linestyle='--')
    axs[3].plot(time_steps, predicted_moment, label='Predicted Moment', color='purple')
    axs[3].set_ylabel('Knee Moment')
    axs[3].set_xlabel('Stance Phase (%)')
    axs[3].legend()
    axs[3].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def interactive_test(model, device):
    """
    提供一个交互式命令行，用于测试单个输入点的预测结果。
    """
    print("\n--- 模式2: 交互式单点测试 ---")
    print("请输入楼梯高度和状态，或输入 'exit' 退出。")

    while True:
        try:
            # 获取用户输入
            stair_height_str = input("请输入楼梯高度 (cm), e.g., 10: ")
            if stair_height_str.lower() == 'exit': break
            
            phase_str = input("请输入当前相位 (0-100), e.g., 50: ")
            if phase_str.lower() == 'exit': break

            angle_str = input("请输入膝关节角度 (deg), e.g., -30: ")
            if angle_str.lower() == 'exit': break

            velocity_str = input("请输入膝关节角速度 (deg/s), e.g., -5: ")
            if velocity_str.lower() == 'exit': break

            # 转换数据类型
            stair_height = float(stair_height_str)
            phase = float(phase_str)
            angle = float(angle_str)
            velocity = float(velocity_str)

            # 准备模型输入
            main_input = torch.tensor([[phase, angle, velocity]], dtype=torch.float32).to(device)
            condition_input = torch.tensor([[stair_height]], dtype=torch.float32).to(device)

            # 模型推理
            with torch.no_grad():
                estimated_params = model(main_input, condition_input)
                K_est = F.softplus(estimated_params[:, 0]).item()
                B_est = F.softplus(estimated_params[:, 1]).item()
                theta_eq_est = estimated_params[:, 2].item()
            
            # 打印结果
            print("\n*** 预测结果 ***")
            print(f"  - 预测的 K (刚度): {K_est:.4f}")
            print(f"  - 预测的 B (阻尼): {B_est:.4f}")
            print(f"  - 预测的 θ_eq (平衡角度): {theta_eq_est:.4f}")
            print("*" * 18 + "\n")

        except (ValueError, IndexError):
            print("\n无效输入，请输入数字。请重试。\n")
        except Exception as e:
            print(f"发生错误: {e}")
            break

if __name__ == "__main__":
    # --- 配置 ---
    MODEL_PATH = "film_stance_impedance.pth"
    DATASET_ROOT = os.path.join(os.getcwd(), 'dataset_csv')
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 主程序 ---
    try:
        # 1. 加载模型
        trained_model = load_model(MODEL_PATH, DEVICE)

        # 2. 运行模式1：绘制曲线
        # 您可以修改这里的 subject 和 trial_filename 来测试不同的数据
        plot_trial_results(
            model=trained_model, 
            device=DEVICE, 
            root_dir=DATASET_ROOT, 
            subject='AB10', 
            trial_filename='stair_climb_01.csv'
        )

        # 3. 运行模式2：交互式测试
        interactive_test(model=trained_model, device=DEVICE)

    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"程序运行出错: {e}")
