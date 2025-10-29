import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from FiLM.film_network import FiLMNetwork
from data_loader import get_data_loader
import os

def train_stance_impedance():
    """
    支撑相（Stance Phase）阻抗控制参数的训练主函数。
    
    训练原理:
    1. 模型目标: 训练一个FiLM网络，使其能够根据地形(stairHeight)和当前状态(相位、角度、角速度)
       来预测物理上合理的阻抗参数 (K, B, θ_eq)。
    2. 间接损失函数: 我们没有K, B, θ_eq的真值，因此不能直接计算损失。
       取而代之，我们利用物理公式 T = -K(θ - θ_eq) - B * θ_dot。
       - 模型预测出 K, B, θ_eq。
       - 将这三个参数与数据中的当前角度θ和角速度θ_dot代入公式，计算出“预测力矩 T_predicted”。
       - 将“预测力矩 T_predicted”与数据中的“真实力矩 T_actual”进行比较，计算MSE损失。
    3. 反向传播: 通过最小化预测力矩和真实力矩的误差，梯度会反向传播，更新网络权重，
       从而让网络学会生成能产生正确力矩的K, B, θ_eq。
    """
    # --- 1. 超参数与配置 (Hyperparameters and Configuration) ---
    # 数据集路径配置
    DATASET_ROOT = os.path.join(os.getcwd(), 'dataset_csv')
    if not os.path.isdir(DATASET_ROOT):
        raise FileNotFoundError(f"数据集根目录未找到: {DATASET_ROOT}")
        
    # 选择用于训练的受试者子集 (为了快速演示和训练)
    # 最终训练时可以使用所有受试者: ['AB06', 'AB07', ..., 'AB14']
    SUBJECTS_TO_USE = ['AB06', 'AB07', 'AB08', 'AB09', 'AB10'] 

    # 模型网络结构配置
    input_dim = 3          # 主网络输入维度: [归一化相位, 膝关节角度, 膝关节角速度]
    condition_dim = 1      # 条件网络输入维度: [楼梯高度]
    output_dim = 3         # 网络输出维度: [预测的K, 预测的B, 预测的θ_eq]
    film_feature_dims = [128, 256] # FiLM层作用的主网络中间层特征维度
    
    # 训练超参数
    learning_rate = 0.001  # 学习率
    num_epochs = 50        # 训练轮次
    batch_size = 128       # 每批次样本数量

    # 检查GPU是否可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # --- 2. 定义模型、损失函数与优化器 (Model, Loss, and Optimizer) ---
    # 实例化完整的FiLM网络模型
    model = FiLMNetwork(
        input_dim=input_dim,
        condition_dim=condition_dim,
        output_dim=output_dim,
        film_feature_dims=film_feature_dims
    ).to(device)

    # 损失函数: 均方误差(MSE)，用于比较预测力矩和真实力矩
    criterion = nn.MSELoss()

    # 优化器: Adam，一种常用的高效优化算法
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # --- 3. 数据加载 (Data Loading) ---
    try:
        # 获取专门用于“支撑相”的数据加载器
        data_loader = get_data_loader(
            root_dir=DATASET_ROOT, 
            subjects=SUBJECTS_TO_USE, 
            phase='stance', 
            batch_size=batch_size
        )
    except ValueError as e:
        print(e)
        return # 如果数据集为空则退出

    # --- 4. 训练循环 (Training Loop) ---
    print("开始训练 [支撑相] 的阻抗控制器...")
    for epoch in range(num_epochs):
        total_loss = 0
        # 从data_loader中批量获取数据
        for i, (main_input, condition_input, target_moment, loss_calc_data) in enumerate(data_loader):
            # 将所有数据移动到指定的计算设备 (CPU或GPU)
            main_input = main_input.to(device)
            condition_input = condition_input.to(device)
            target_moment = target_moment.to(device) # 这是力矩的“真值”
            loss_calc_data = loss_calc_data.to(device)

            # 清零上一轮的梯度
            optimizer.zero_grad()

            # --- 前向传播 ---
            # 模型根据主输入和条件输入，预测出阻抗参数 [K, B, theta_eq]
            predicted_params = model(main_input, condition_input)

            # --- 计算阻抗损失 ---
            # 解包网络预测出的参数
            # 使用 softplus 函数确保 K 和 B 为非负数，这符合物理约束
            K = F.softplus(predicted_params[:, 0])
            B = F.softplus(predicted_params[:, 1])
            theta_eq = predicted_params[:, 2]

            # 解包用于计算损失的额外数据
            knee_angle = loss_calc_data[:, 0]
            knee_angle_dot = loss_calc_data[:, 1]

            # 使用阻抗控制公式计算预测力矩
            # T = -K(θ - θ_eq) - B * θ_dot
            predicted_moment = -K * (knee_angle - theta_eq) - B * knee_angle_dot
            
            # 核心：计算“预测力矩”和“真实力矩”之间的MSE损失
            loss = criterion(predicted_moment.unsqueeze(1), target_moment)

            # --- 反向传播 ---
            # 根据损失计算梯度
            loss.backward()

            # --- 更新权重 ---
            # 优化器根据梯度更新模型的权重
            optimizer.step()

            total_loss += loss.item()
            
            # 每50个step打印一次训练信息
            if (i + 1) % 50 == 0:
                print(f"轮次 [{epoch+1}/{num_epochs}], 步骤 [{i+1}/{len(data_loader)}], 损失: {loss.item():.4f}")

        avg_loss = total_loss / len(data_loader)
        print(f"轮次 [{epoch+1}/{num_epochs}], 平均损失: {avg_loss:.4f}")

    print("训练完成。")

    # --- 5. 保存训练好的模型 ---
    model_save_path = "film_stance_impedance.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"模型已保存至: {model_save_path}")

    # --- 6. 推理示例 (Inference Example) ---
    print("\n--- 推理示例 ---")
    model.eval() # 将模型设置为评估模式
    with torch.no_grad(): # 推理时不需要计算梯度
        # 示例1: 一个新的楼梯高度 (例如 18 cm)
        new_stair_height = torch.tensor([[18.0]], device=device, dtype=torch.float32)

        # 示例2: 一个典型的支撑相中段状态
        # 输入: [相位%, 膝关节角度, 膝关节角速度]
        example_main_input = torch.tensor([[50.0, -30.0, -5.0]], device=device, dtype=torch.float32)

        # 获取模型预测的阻抗参数
        estimated_params = model(example_main_input, new_stair_height)
        
        # 再次使用softplus获取正值的K和B
        K_est = F.softplus(estimated_params[:, 0]).item()
        B_est = F.softplus(estimated_params[:, 1]).item()
        theta_eq_est = estimated_params[:, 2].item()
        
        print(f"对于楼梯高度为 {new_stair_height.item():.1f} cm, 在 50% 支撑相位时:")
        print(f"  - 预测的 K (刚度): {K_est:.4f}")
        print(f"  - 预测的 B (阻尼): {B_est:.4f}")
        print(f"  - 预测的 θ_eq (平衡角度): {theta_eq_est:.4f}")


if __name__ == "__main__":
    train_stance_impedance()
