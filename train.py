import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter # 引入TensorBoard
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
        
    # --- 数据集划分 (Train/Test Split) ---
    # 按受试者划分训练集和测试集，以评估模型的泛化能力
    TRAIN_SUBJECTS = ['AB06', 'AB07', 'AB08', 'AB09'] 
    TEST_SUBJECTS = ['AB10']
    print(f"训练集受试者: {TRAIN_SUBJECTS}")
    print(f"测试集受试者: {TEST_SUBJECTS}")

    # 模型网络结构配置
    input_dim = 3          # 主网络输入维度: [归一化相位, 膝关节角度, 膝关节角速度]
    condition_dim = 1      # 条件网络输入维度: [楼梯高度]
    output_dim = 3         # 网络输出维度: [预测的K, 预测的B, 预测的θ_eq]
    film_feature_dims = [128, 256] # FiLM层作用的主网络中间层特征维度
    
    # 训练超参数
    learning_rate = 0.001  # 学习率
    num_epochs = 10        # 训练轮次
    batch_size = 512       # 增大批量，提升GPU利用率
    num_workers = 4        # 增加数据加载进程数，提升CPU利用率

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
    
    # 初始化TensorBoard
    writer = SummaryWriter('runs/stance_impedance_experiment_1')

    # --- 3. 数据加载 (Data Loading) ---
    try:
        # 创建训练集数据加载器
        train_loader = get_data_loader(
            root_dir=DATASET_ROOT, 
            subjects=TRAIN_SUBJECTS, 
            phase='stance', 
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True if device.type == 'cuda' else False
        )
        # 创建测试集数据加载器
        test_loader = get_data_loader(
            root_dir=DATASET_ROOT, 
            subjects=TEST_SUBJECTS, 
            phase='stance', 
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True if device.type == 'cuda' else False
        )
    except ValueError as e:
        print(e)
        writer.close()
        return # 如果数据集为空则退出

    # --- 4. 训练与验证循环 (Training and Validation Loop) ---
    print("开始训练 [支撑相] 的阻抗控制器...")
    for epoch in range(num_epochs):
        # --- 训练阶段 ---
        model.train() # 将模型设置为训练模式
        total_train_loss = 0
        for i, (main_input, condition_input, target_moment, loss_calc_data) in enumerate(train_loader):
            # 将所有数据移动到指定的计算设备 (CPU或GPU)
            main_input, condition_input, target_moment, loss_calc_data = \
                main_input.to(device), condition_input.to(device), target_moment.to(device), loss_calc_data.to(device)

            optimizer.zero_grad()
            predicted_params = model(main_input, condition_input)

            K = F.softplus(predicted_params[:, 0])
            B = F.softplus(predicted_params[:, 1])
            theta_eq = predicted_params[:, 2]
            knee_angle = loss_calc_data[:, 0]
            knee_angle_dot = loss_calc_data[:, 1]

            predicted_moment = -K * (knee_angle - theta_eq) - B * knee_angle_dot
            loss = criterion(predicted_moment.unsqueeze(1), target_moment) #通过unsqueeze调整维度以匹配，unsqueeze在这里是为了将predicted_moment从形状(N,)变为(N,1)，以匹配target_moment的形状(N,1)。

            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # --- 验证阶段 ---
        model.eval() # 将模型设置为评估模式
        total_test_loss = 0
        with torch.no_grad(): # 在验证阶段，不计算梯度，节省计算资源
            for main_input, condition_input, target_moment, loss_calc_data in test_loader:
                main_input, condition_input, target_moment, loss_calc_data = \
                    main_input.to(device), condition_input.to(device), target_moment.to(device), loss_calc_data.to(device)

                predicted_params = model(main_input, condition_input)

                K = F.softplus(predicted_params[:, 0])
                B = F.softplus(predicted_params[:, 1])
                theta_eq = predicted_params[:, 2]
                knee_angle = loss_calc_data[:, 0]
                knee_angle_dot = loss_calc_data[:, 1]

                predicted_moment = -K * (knee_angle - theta_eq) - B * knee_angle_dot
                loss = criterion(predicted_moment.unsqueeze(1), target_moment)
                total_test_loss += loss.item()

        avg_test_loss = total_test_loss / len(test_loader)
        
        # 打印每个epoch的训练和验证损失
        print(f"轮次 [{epoch+1}/{num_epochs}], 训练损失: {avg_train_loss:.4f}, 测试损失: {avg_test_loss:.4f}")

        # --- 记录到TensorBoard ---
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Loss/test', avg_test_loss, epoch)

    print("训练完成。")
    writer.close() # 关闭TensorBoard writer

    # --- 5. 保存训练好的模型 ---
    model_save_path = "film_stance_impedance.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"模型已保存至: {model_save_path}")

    # --- 6. 推理示例 (Inference Example) ---
    print("\n--- 推理示例 ---")
    model.eval() 
    with torch.no_grad():
        new_stair_height = torch.tensor([[18.0]], device=device, dtype=torch.float32)
        example_main_input = torch.tensor([[50.0, -30.0, -5.0]], device=device, dtype=torch.float32)
        estimated_params = model(example_main_input, new_stair_height)
        
        K_est = F.softplus(estimated_params[:, 0]).item()
        B_est = F.softplus(estimated_params[:, 1]).item()
        theta_eq_est = estimated_params[:, 2].item()
        
        print(f"对于楼梯高度为 {new_stair_height.item():.1f} cm, 在 50% 支撑相位时:")
        print(f"  - 预测的 K (刚度): {K_est:.4f}")
        print(f"  - 预测的 B (阻尼): {B_est:.4f}")
        print(f"  - 预测的 θ_eq (平衡角度): {theta_eq_est:.4f}")


if __name__ == "__main__":
    train_stance_impedance()
