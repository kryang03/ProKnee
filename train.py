import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter # 引入TensorBoard
from FiLM.film_network import FiLMNetwork, MainNetworkWithResiduals
from data_loader import get_data_loader, reshape_batch_by_cycle
import os
import argparse

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='ProKnee-Parameterization 训练脚本')
    
    # 超参数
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
    
    # 物理约束
    parser.add_argument('--k_max', type=float, default=50.0,
                        help='刚度上限 (默认: 50.0)')
    parser.add_argument('--b_max', type=float, default=20.0,
                        help='阻尼上限 (默认: 20.0)')
    parser.add_argument('--lambda_negative', type=float, default=0.1,
                        help='负值惩罚系数 (默认: 0.1)')
    parser.add_argument('--lambda_range', type=float, default=0.01,
                        help='范围约束系数 (默认: 0.01)')
    parser.add_argument('--lambda_smooth', type=float, default=0,
                        help='平滑度损失系数 (默认: 0)')
    
    # 输出配置
    parser.add_argument('--model_save_path', type=str, default='film_stance_impedance.pth',
                        help='模型保存路径 (默认: film_stance_impedance.pth)')
    parser.add_argument('--tensorboard_dir', type=str, default='runs/stance_impedance_experiment',
                        help='TensorBoard日志目录 (默认: runs/stance_impedance_experiment)')
    
    # Early Stopping配置
    parser.add_argument('--early_stopping', action='store_true', default=True,
                        help='启用Early Stopping (默认: True)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early Stopping耐心值 (默认: 5)')
    
    return parser.parse_args()

def train_stance_impedance(args=None):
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
    
    Args:
        args: 命令行参数对象，如果为None则使用默认值
    """
    # 解析参数
    if args is None:
        args = parse_args()
    
    # --- 1. 超参数与配置 (Hyperparameters and Configuration) ---
    # 数据集路径配置
    DATASET_ROOT = os.path.join(os.getcwd(), 'dataset_csv')
    if not os.path.isdir(DATASET_ROOT):
        raise FileNotFoundError(f"数据集根目录未找到: {DATASET_ROOT}")
        
    # --- 数据集划分 (Train/Test Split) ---
    # 按受试者划分训练集和测试集,以评估模型的泛化能力
    # missing 22,26,29
    TRAIN_SUBJECTS = ['AB06', 'AB07', 'AB08', 'AB09', 'AB11', 'AB12', 'AB13', 'AB14', 'AB17', 'AB18', 'AB19', 'AB20', 'AB21', 'AB23', 'AB24','AB25','AB27','AB28','AB30'] 
    TEST_SUBJECTS = ['AB10','AB15','AB16']
    print(f"训练集受试者: {TRAIN_SUBJECTS}")
    print(f"测试集受试者: {TEST_SUBJECTS}")

    # ===== 从命令行参数读取配置 =====
    ENCODING_TYPE = args.encoding_type
    ENCODING_DIM = args.encoding_dim
    print(f"\n条件编码方式: {ENCODING_TYPE}")
    print(f"条件编码维度: {ENCODING_DIM}")
    # ========================

    # 模型网络结构配置
    input_dim = 3          # 主网络输入维度: [归一化相位, 膝关节角度, 膝关节角速度]
    condition_dim = ENCODING_DIM  # 条件网络输入维度: 使用编码后的维度
    output_dim = 3         # 网络输出维度: [预测的K, 预测的B, 预测的T_eq (平衡点力矩)]
    film_feature_dims = [64, 128, 128, 64] # FiLM层作用的主网络中间层特征维度
    
    # 从命令行参数读取超参数
    learning_rate = args.learning_rate
    max_lr = args.max_lr
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    num_workers = args.num_workers
    
    print(f"\n训练超参数:")
    print(f"  batch_size: {batch_size}")
    print(f"  learning_rate: {learning_rate}")
    print(f"  max_lr: {max_lr}")
    print(f"  num_epochs: {num_epochs}")
    print(f"  num_workers: {num_workers}")
    
    # 从命令行参数读取物理约束
    K_max = args.k_max
    B_max = args.b_max
    lambda_negative = args.lambda_negative
    lambda_range = args.lambda_range
    lambda_smooth = args.lambda_smooth
    
    print(f"\n物理约束参数:")
    print(f"  K_max: {K_max}")
    print(f"  B_max: {B_max}")
    print(f"  lambda_negative: {lambda_negative}")
    print(f"  lambda_range: {lambda_range}")
    print(f"  lambda_smooth: {lambda_smooth}")

    # 检查GPU是否可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # --- 2. 定义模型、损失函数与优化器 (Model, Loss, and Optimizer) ---
    # 实例化完整的FiLM网络模型
    model = FiLMNetwork(
        input_dim=input_dim,
        condition_dim=condition_dim,
        output_dim=output_dim,
        film_feature_dims=film_feature_dims,
        dropout_rate=0.1  # 添加 Dropout 防止过拟合
    ).to(device)

    # 损失函数: 均方误差(MSE)，用于比较预测力矩和真实力矩
    criterion = nn.MSELoss()

    # 优化器: AdamW with 正确的权重衰减 (Weight Decay)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    
    # 初始化TensorBoard
    writer = SummaryWriter(args.tensorboard_dir)

    # --- 3. 数据加载 (Data Loading) ---
    try:
        # ✅ 使用 CycleBatchSampler: 以完整 cycle 为单位进行批采样
        # shuffle=True 会打乱 cycle 顺序，但不影响每个 cycle 内部的时间连续性
        # 这样既能加速收敛，又能正确计算 K 和 B 的平滑度损失
        train_loader = get_data_loader(
            root_dir=DATASET_ROOT, 
            subjects=TRAIN_SUBJECTS, 
            phase='stance', 
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True if device.type == 'cuda' else False,
            encoding_type=ENCODING_TYPE,
            encoding_dim=ENCODING_DIM,
            shuffle=True,   # ✅ 打乱 cycle 顺序以加速收敛
            drop_last=True
        )
        # 测试集不需要 shuffle
        test_loader = get_data_loader(
            root_dir=DATASET_ROOT, 
            subjects=TEST_SUBJECTS, 
            phase='stance', 
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True if device.type == 'cuda' else False,
            encoding_type=ENCODING_TYPE,
            encoding_dim=ENCODING_DIM,
            shuffle=False,  # 测试集不打乱
            drop_last=True
        )
    except ValueError as e:
        print(e)
        writer.close()
        return # 如果数据集为空则退出

    # --- 学习率调度器 (Learning Rate Scheduler) ---
    from torch.optim.lr_scheduler import OneCycleLR
    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lr,                      # 峰值学习率 5e-4
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,                      # 30%时间用于预热
        anneal_strategy='cos',              # 余弦退火
        div_factor=25.0,                    # 初始lr = max_lr/25 = 2e-5
        final_div_factor=1000.0             # 最终lr = max_lr/1000 = 5e-7
    )
    print(f"学习率调度: 初始={max_lr/25:.2e}, 峰值={max_lr:.2e}, 最终={max_lr/1000:.2e}")

    # --- Early Stopping 设置 ---
    best_test_loss = float('inf')
    patience_counter = 0
    patience = args.patience if args.early_stopping else float('inf')
    best_model_path = args.model_save_path.replace('.pth', '_best.pth')
    
    print(f"Early Stopping: {'启用' if args.early_stopping else '禁用'}, 耐心值: {patience if args.early_stopping else 'N/A'}")

    # --- 4. 训练与验证循环 (Training and Validation Loop) ---
    print("开始训练 [支撑相] 的阻抗控制器...")
    for epoch in range(num_epochs):
        # --- 训练阶段 ---
        model.train() # 将模型设置为训练模式
        total_train_loss = 0
        total_main_loss = 0
        total_reg_loss = 0
        for i, (main_input, condition_input, target_moment, loss_calc_data) in enumerate(train_loader):
            # 将所有数据移动到指定的计算设备 (CPU或GPU)
            main_input, condition_input, target_moment, loss_calc_data = \
                main_input.to(device), condition_input.to(device), target_moment.to(device), loss_calc_data.to(device)

            optimizer.zero_grad()
            predicted_params = model(main_input, condition_input)

            # 提取原始参数
            K_raw = predicted_params[:, 0]
            B_raw = predicted_params[:, 1]
            T_eq_raw = predicted_params[:, 2]  # 平衡点力矩 (Equilibrium Torque)
            
            # 应用物理约束
            K = F.softplus(K_raw)  # K保持为正值（刚度系数）
            B = F.softplus(B_raw)  # B保持为正值（阻尼系数）
            T_eq = T_eq_raw  # T_eq 可以是任意实数，不需要约束为正
            knee_angle = loss_calc_data[:, 0]
            knee_angle_dot = loss_calc_data[:, 1]

            # 计算预测力矩: T = -(-K*θ + T_eq - B*θ̇)
            # 注意：数据处理中对theta取反（屈曲变为正值），但K保持为正
            # theta符号的改变会通过T_eq的调整自动补偿，保持力矩曲线一致
            predicted_moment = -(-K * knee_angle + T_eq - B * knee_angle_dot)
            
            # 主损失: 力矩预测误差
            main_loss = criterion(predicted_moment.unsqueeze(1), target_moment)
            
            # 正则化损失1: 惩罚负的原始输出 (只约束K和B为正)
            negative_penalty = (
                F.relu(-K_raw).mean() + F.relu(-B_raw).mean()
            )
            
            # 正则化损失2: 惩罚过大的参数值 (只约束K和B的范围)
            range_penalty = (
                F.relu(K - K_max).mean() + F.relu(B - B_max).mean()
            )
            
            # ✅ 正则化损失3: 平滑度损失 - 基于 cycle 结构计算
            # 使用 CycleBatchSampler 后，每个 batch 包含完整的 cycles
            # 可以直接重塑为 (num_cycles, 128) 并在时间维度上计算平滑度
            if lambda_smooth > 0 and batch_size % 128 == 0:
                # 重塑参数为 (num_cycles, 128) 格式
                K_by_cycle = reshape_batch_by_cycle(K, batch_size)       # (num_cycles, 128)
                B_by_cycle = reshape_batch_by_cycle(B, batch_size)       # (num_cycles, 128)
                T_eq_by_cycle = reshape_batch_by_cycle(T_eq, batch_size) # (num_cycles, 128)
                
                # 计算时间维度上的一阶差分（相邻时间点的变化）
                # torch.diff 沿 dim=1（时间维度）计算差分
                K_diff = torch.diff(K_by_cycle, dim=1)      # (num_cycles, 127)
                B_diff = torch.diff(B_by_cycle, dim=1)      # (num_cycles, 127)
                T_eq_diff = torch.diff(T_eq_by_cycle, dim=1) # (num_cycles, 127)
                
                # 平滑度损失：惩罚参数在时间上的剧烈变化
                # 使用 L2 范数（平方）鼓励参数平滑
                smoothness_penalty = (
                    K_diff.pow(2).mean() + 
                    B_diff.pow(2).mean() + 
                    T_eq_diff.pow(2).mean()
                )
            else:
                smoothness_penalty = torch.tensor(0.0, device=device)
            
            # 总损失
            loss = (main_loss + 
                    lambda_negative * negative_penalty + 
                    lambda_range * range_penalty + 
                    lambda_smooth * smoothness_penalty)

            loss.backward()
            
            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()  # 每个batch后更新学习率
            
            # 计算加权后的正则损失用于日志记录
            weighted_reg_loss = (
                lambda_negative * negative_penalty.item() + 
                lambda_range * range_penalty.item() + 
                lambda_smooth * smoothness_penalty.item()
            )
            
            total_train_loss += loss.item()
            total_main_loss += main_loss.item()
            total_reg_loss += weighted_reg_loss

        avg_train_loss = total_train_loss / len(train_loader)
        avg_main_loss = total_main_loss / len(train_loader)
        avg_reg_loss = total_reg_loss / len(train_loader)

        # --- 验证阶段 ---
        model.eval() # 将模型设置为评估模式
        total_test_loss = 0
        with torch.no_grad(): # 在验证阶段，不计算梯度，节省计算资源
            for main_input, condition_input, target_moment, loss_calc_data in test_loader:
                main_input, condition_input, target_moment, loss_calc_data = \
                    main_input.to(device), condition_input.to(device), target_moment.to(device), loss_calc_data.to(device)

                predicted_params = model(main_input, condition_input)

                # 验证阶段也应用相同的物理模型
                K_raw = predicted_params[:, 0]
                B_raw = predicted_params[:, 1]
                T_eq_raw = predicted_params[:, 2]
                
                K = F.softplus(K_raw)
                B = F.softplus(B_raw)
                T_eq = T_eq_raw
                knee_angle = loss_calc_data[:, 0]
                knee_angle_dot = loss_calc_data[:, 1]

                # 使用相同的物理公式: T = -(-K*θ + T_eq - B*θ̇)
                predicted_moment = -(-K * knee_angle + T_eq - B * knee_angle_dot)
                
                # 验证阶段使用主损失即可
                main_loss_test = criterion(predicted_moment.unsqueeze(1), target_moment)
                total_test_loss += main_loss_test.item()

        avg_test_loss = total_test_loss / len(test_loader)
        
        # 获取当前学习率
        current_lr = scheduler.get_last_lr()[0]
        
        # 打印详细的训练信息
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  训练 - 总损失: {avg_train_loss:.4f}, 主损失: {avg_main_loss:.4f}, 正则: {avg_reg_loss:.4f}")
        print(f"  验证 - 损失: {avg_test_loss:.4f}")
        print(f"  学习率: {current_lr:.2e}")

        # --- 记录到TensorBoard ---
        writer.add_scalar('Loss/train_total', avg_train_loss, epoch)
        writer.add_scalar('Loss/train_main', avg_main_loss, epoch)
        writer.add_scalar('Loss/train_regularization', avg_reg_loss, epoch)
        writer.add_scalar('Loss/test', avg_test_loss, epoch)
        writer.add_scalar('LearningRate', current_lr, epoch)
        
        # --- Early Stopping 检查 ---
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            patience_counter = 0
            # 保存最佳模型
            save_dir = os.path.dirname(best_model_path)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), best_model_path)
            print(f"  ✅ 新的最佳模型已保存 (验证损失: {best_test_loss:.4f})")
        else:
            patience_counter += 1
            if args.early_stopping:
                print(f"  ⚠️  验证损失未改善 ({patience_counter}/{patience})")
            
            if patience_counter >= patience:
                print(f"\n⏹️  Early Stopping触发！已连续{patience}轮验证损失未改善")
                print(f"  最佳验证损失: {best_test_loss:.4f} (第{epoch+1-patience}轮)")
                break

    print("训练完成。")
    writer.close() # 关闭TensorBoard writer

    # --- 5. 保存训练好的模型 ---
    model_save_path = args.model_save_path
    # 确保保存目录存在
    save_dir = os.path.dirname(model_save_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    
    # 如果使用Early Stopping且有最佳模型，复制为最终模型
    if args.early_stopping and os.path.exists(best_model_path):
        import shutil
        shutil.copy(best_model_path, model_save_path)
        print(f"最终模型(最佳)已保存至: {model_save_path}")
        print(f"最佳模型同时保存在: {best_model_path}")
    else:
        # 没有Early Stopping或训练完成，保存最后的模型
        torch.save(model.state_dict(), model_save_path)
        print(f"模型已保存至: {model_save_path}")
    
    # 返回训练信息
    return {
        'model_path': model_save_path,
        'best_model_path': best_model_path if args.early_stopping else None,
        'final_train_loss': avg_train_loss,
        'final_test_loss': avg_test_loss,
        'best_test_loss': best_test_loss,
        'encoding_type': ENCODING_TYPE,
        'encoding_dim': ENCODING_DIM
    }


if __name__ == "__main__":
    train_stance_impedance()
