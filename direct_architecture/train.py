import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from FiLM.film_network import FiLMNetworkDirect
from data_loader import get_data_loader
import os
import sys
import argparse

# 添加父目录到sys.path以便导入positional_encoding
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='ProKnee-Parameterization 直接预测力矩训练脚本')
    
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
    
    # 正则化
    parser.add_argument('--lambda_smooth', type=float, default=0.001,
                        help='平滑度损失系数 (默认: 0.001)')
    
    # 输出配置
    parser.add_argument('--model_save_path', type=str, default='models/direct_stance_moment.pth',
                        help='模型保存路径 (默认: models/direct_stance_moment.pth)')
    parser.add_argument('--tensorboard_dir', type=str, default='runs/direct_moment_experiment',
                        help='TensorBoard日志目录 (默认: runs/direct_moment_experiment)')
    
    # Early Stopping配置
    parser.add_argument('--early_stopping', action='store_true', default=True,
                        help='启用Early Stopping (默认: True)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early Stopping耐心值 (默认: 5)')
    
    return parser.parse_args()

def train_direct_moment(args=None):
    """
    直接预测力矩的训练主函数
    
    训练原理:
    1. 模型目标: 训练一个FiLM网络，使其能够根据地形(stairHeight)和当前状态(相位、角度、角速度)
       直接预测力矩值，无需中间的物理参数。
    2. 端到端学习: 网络直接学习从输入状态到力矩的映射关系。
       - 模型输入: [归一化相位, 膝关节角度, 膝关节角速度] + 地形编码
       - 模型输出: 力矩值 (1维)
       - 损失函数: MSE(预测力矩, 真实力矩)
    3. 优势: 
       - 简化训练流程，无需物理约束
       - 端到端优化更直接高效
       - 网络有更大的学习自由度
    
    Args:
        args: 命令行参数对象，如果为None则使用默认值
    """
    # 解析参数
    if args is None:
        args = parse_args()
    
    # --- 1. 超参数与配置 (Hyperparameters and Configuration) ---
    # 数据集路径配置
    DATASET_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset_csv')
    if not os.path.isdir(DATASET_ROOT):
        raise FileNotFoundError(f"数据集根目录未找到: {DATASET_ROOT}")
        
    # --- 数据集划分 (Train/Test Split) ---
    TRAIN_SUBJECTS = ['AB06', 'AB07', 'AB08', 'AB09', 'AB11', 'AB12', 'AB13', 'AB14', 
                      'AB17', 'AB18', 'AB19', 'AB20', 'AB21', 'AB23', 'AB24','AB25',
                      'AB27','AB28','AB30'] 
    TEST_SUBJECTS = ['AB10','AB15','AB16']
    print(f"训练集受试者: {TRAIN_SUBJECTS}")
    print(f"测试集受试者: {TEST_SUBJECTS}")

    # 编码配置
    ENCODING_TYPE = args.encoding_type
    ENCODING_DIM = args.encoding_dim
    print(f"\n条件编码方式: {ENCODING_TYPE}")
    print(f"条件编码维度: {ENCODING_DIM}")

    # 模型网络结构配置
    input_dim = 3          # 主网络输入维度: [归一化相位, 膝关节角度, 膝关节角速度]
    condition_dim = ENCODING_DIM  # 条件网络输入维度
    output_dim = 1         # 网络输出维度: 直接输出力矩 (1维)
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
    
    # 正则化参数
    lambda_smooth = args.lambda_smooth
    print(f"\n正则化参数:")
    print(f"  lambda_smooth: {lambda_smooth}")

    # 检查GPU是否可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # --- 2. 定义模型、损失函数与优化器 (Model, Loss, and Optimizer) ---
    # 实例化完整的FiLM网络模型 - 直接预测版本
    model = FiLMNetworkDirect(
        input_dim=input_dim,
        condition_dim=condition_dim,
        output_dim=output_dim,
        film_feature_dims=film_feature_dims,
        dropout_rate=0.1
    ).to(device)

    # 损失函数: 均方误差(MSE)，直接比较预测力矩和真实力矩
    criterion = nn.MSELoss()

    # 优化器: AdamW with 权重衰减
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    
    # 初始化TensorBoard
    writer = SummaryWriter(args.tensorboard_dir)

    # --- 3. 数据加载 (Data Loading) ---
    try:
        train_loader = get_data_loader(
            root_dir=DATASET_ROOT, 
            subjects=TRAIN_SUBJECTS, 
            phase='stance', 
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True if device.type == 'cuda' else False,
            encoding_type=ENCODING_TYPE,
            encoding_dim=ENCODING_DIM,
            shuffle=True,
            drop_last=True
        )
        test_loader = get_data_loader(
            root_dir=DATASET_ROOT, 
            subjects=TEST_SUBJECTS, 
            phase='stance', 
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True if device.type == 'cuda' else False,
            encoding_type=ENCODING_TYPE,
            encoding_dim=ENCODING_DIM,
            shuffle=False,
            drop_last=True
        )
    except ValueError as e:
        print(e)
        writer.close()
        return

    # --- 学习率调度器 (Learning Rate Scheduler) ---
    from torch.optim.lr_scheduler import OneCycleLR
    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1000.0
    )
    print(f"学习率调度: 初始={max_lr/25:.2e}, 峰值={max_lr:.2e}, 最终={max_lr/1000:.2e}")

    # --- Early Stopping 设置 ---
    best_test_loss = float('inf')
    patience_counter = 0
    patience = args.patience if args.early_stopping else float('inf')
    best_model_path = args.model_save_path.replace('.pth', '_best.pth')
    
    print(f"Early Stopping: {'启用' if args.early_stopping else '禁用'}, 耐心值: {patience if args.early_stopping else 'N/A'}")

    # --- 4. 训练与验证循环 (Training and Validation Loop) ---
    print("\n开始训练 [支撑相] 的直接力矩预测模型...")
    for epoch in range(num_epochs):
        # --- 训练阶段 ---
        model.train()
        total_train_loss = 0
        total_main_loss = 0
        total_smooth_loss = 0
        
        for i, (main_input, condition_input, target_moment, loss_calc_data) in enumerate(train_loader):
            # 将数据移动到设备
            main_input = main_input.to(device)
            condition_input = condition_input.to(device)
            target_moment = target_moment.to(device)

            optimizer.zero_grad()
            
            # 直接预测力矩
            predicted_moment = model(main_input, condition_input)
            
            # 主损失: 力矩预测误差
            main_loss = criterion(predicted_moment, target_moment)
            
            # 平滑度损失: 惩罚力矩在时间上的剧烈变化
            if lambda_smooth > 0 and batch_size % 128 == 0:
                from data_loader import reshape_batch_by_cycle
                # 重塑为 (num_cycles, 128, 1) 格式
                moment_by_cycle = reshape_batch_by_cycle(predicted_moment, batch_size)
                
                # 计算时间维度上的一阶差分
                moment_diff = torch.diff(moment_by_cycle, dim=1)  # (num_cycles, 127, 1)
                
                # 平滑度损失
                smoothness_penalty = moment_diff.pow(2).mean()
            else:
                smoothness_penalty = torch.tensor(0.0, device=device)
            
            # 总损失
            loss = main_loss + lambda_smooth * smoothness_penalty

            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
            total_main_loss += main_loss.item()
            total_smooth_loss += (lambda_smooth * smoothness_penalty.item())

        avg_train_loss = total_train_loss / len(train_loader)
        avg_main_loss = total_main_loss / len(train_loader)
        avg_smooth_loss = total_smooth_loss / len(train_loader)

        # --- 验证阶段 ---
        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for main_input, condition_input, target_moment, loss_calc_data in test_loader:
                main_input = main_input.to(device)
                condition_input = condition_input.to(device)
                target_moment = target_moment.to(device)

                # 直接预测力矩
                predicted_moment = model(main_input, condition_input)
                
                # 验证损失
                test_loss = criterion(predicted_moment, target_moment)
                total_test_loss += test_loss.item()

        avg_test_loss = total_test_loss / len(test_loader)
        
        # 获取当前学习率
        current_lr = scheduler.get_last_lr()[0]
        
        # 打印训练信息
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  训练 - 总损失: {avg_train_loss:.4f}, 主损失: {avg_main_loss:.4f}, 平滑: {avg_smooth_loss:.4f}")
        print(f"  验证 - 损失: {avg_test_loss:.4f}")
        print(f"  学习率: {current_lr:.2e}")

        # --- 记录到TensorBoard ---
        writer.add_scalar('Loss/train_total', avg_train_loss, epoch)
        writer.add_scalar('Loss/train_main', avg_main_loss, epoch)
        writer.add_scalar('Loss/train_smoothness', avg_smooth_loss, epoch)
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
    writer.close()

    # --- 5. 保存训练好的模型 ---
    model_save_path = args.model_save_path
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
    train_direct_moment()
