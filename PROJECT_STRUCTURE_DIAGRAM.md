# ProKnee-Parameterization 项目结构图

## 数据流向图

```
┌─────────────────────────────────────────────────────────────────────┐
│                         数据采集与预处理                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  STRIDES 原始数据 (dataset_csv/STRIDES_processed/)                   │
│  ├── AB06/ ──┐                                                       │
│  ├── AB07/   ├─→ 训练集 (4名受试者)                                  │
│  ├── AB08/   │                                                       │
│  ├── AB09/ ──┘                                                       │
│  └── AB10/ ────→ 测试集 (1名受试者)                                  │
│                                                                       │
│  每个受试者包含:                                                      │
│  • stairascent.csv          (上楼)                                   │
│  • stairdescent.csv         (下楼)                                   │
│  • stairascent-walk.csv     (上楼转平地)                             │
│  • stairdescent-walk.csv    (下楼转平地)                             │
│  • walk-stairascent.csv     (平地转上楼)                             │
│                                                                       │
└───────────────────────┬─────────────────────────────────────────────┘
                        │
                        ↓
┌─────────────────────────────────────────────────────────────────────┐
│                      data_loader.py                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ProsthesisPhaseDataset                                              │
│  ├── 读取 CSV 文件                                                   │
│  ├── 筛选 stance 相位                                                │
│  ├── 计算角速度: knee_angle_r_dot = ∇(knee_angle_r)                 │
│  └── 数据填充处理                                                    │
│                                                                       │
│  输出批次数据:                                                        │
│  ┌──────────────────────────────────────────┐                       │
│  │ main_input (3D):                         │                       │
│  │  • normalized_time   (0-100%)            │                       │
│  │  • knee_angle_r      (deg)               │                       │
│  │  • knee_angle_r_dot  (deg/s)             │                       │
│  ├──────────────────────────────────────────┤                       │
│  │ condition_input (1D):                    │                       │
│  │  • stairHeight       (cm)                │                       │
│  ├──────────────────────────────────────────┤                       │
│  │ target_moment (1D):                      │                       │
│  │  • knee_angle_r_moment (N·m)             │                       │
│  ├──────────────────────────────────────────┤                       │
│  │ loss_calculation_data (2D):              │                       │
│  │  • knee_angle_r      (deg)               │                       │
│  │  • knee_angle_r_dot  (deg/s)             │                       │
│  └──────────────────────────────────────────┘                       │
│                                                                       │
└───────────────────────┬─────────────────────────────────────────────┘
                        │
                        ↓
┌─────────────────────────────────────────────────────────────────────┐
│                      FiLM Network (FiLM/film_network.py)              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌────────────────────────────────────────────────────────────┐     │
│  │                   FiLMGenerator                             │     │
│  │  (条件网络 - 根据楼梯高度生成调制参数)                      │     │
│  │                                                             │     │
│  │  condition_input (stairHeight)                              │     │
│  │           ↓                                                 │     │
│  │  Linear(1 → 128) + ReLU                                     │     │
│  │           ↓                                                 │     │
│  │  Linear(128 → 256) + ReLU                                   │     │
│  │           ↓                                                 │     │
│  │  Linear(256 → 768)    # 768 = (128+256)×2                  │     │
│  │           ↓                                                 │     │
│  │  ┌──────────────────┬──────────────────┐                   │     │
│  │  │ gammas (调制缩放) │ betas (调制偏移) │                   │     │
│  │  │  [γ₁, γ₂]       │  [β₁, β₂]       │                   │     │
│  │  └──────────────────┴──────────────────┘                   │     │
│  └────────────────────┬───────────────────┬───────────────────┘     │
│                       │                   │                         │
│                       ↓                   ↓                         │
│  ┌────────────────────────────────────────────────────────────┐     │
│  │                   MainNetwork                               │     │
│  │  (主网络 - 提取特征并进行阻抗参数预测)                      │     │
│  │                                                             │     │
│  │  main_input [phase, angle, velocity]                        │     │
│  │           ↓                                                 │     │
│  │  Block1: Linear(3 → 128) + ReLU                             │     │
│  │           ↓                                                 │     │
│  │  FiLM Layer 1: x₁ = γ₁ ⊙ x + β₁  ← 楼梯高度调制             │     │
│  │           ↓                                                 │     │
│  │  Block2: Linear(128 → 256) + ReLU                           │     │
│  │           ↓                                                 │     │
│  │  FiLM Layer 2: x₂ = γ₂ ⊙ x₁ + β₂ ← 楼梯高度调制             │     │
│  │           ↓                                                 │     │
│  │  Output Head: Linear(256 → 3)                               │     │
│  │           ↓                                                 │     │
│  │  ┌──────────────────────────────────────────────┐           │     │
│  │  │ predicted_params (raw output):               │           │     │
│  │  │  • K_raw    (刚度 - 原始值)                  │           │     │
│  │  │  • B_raw    (阻尼 - 原始值)                  │           │     │
│  │  │  • θ_eq     (平衡角度)                       │           │     │
│  │  └──────────────────────────────────────────────┘           │     │
│  └────────────────────────────────────────────────────────────┘     │
│                                                                       │
└───────────────────────┬─────────────────────────────────────────────┘
                        │
                        ↓
┌─────────────────────────────────────────────────────────────────────┐
│                      train.py - 训练流程                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  1. 参数解码 (确保物理可行性):                                       │
│     K = Softplus(K_raw)      → K > 0  (正刚度)                       │
│     B = Softplus(B_raw)      → B > 0  (正阻尼)                       │
│     θ_eq = θ_eq              → 任意值 (平衡角度)                     │
│                                                                       │
│  2. 物理模型计算预测力矩:                                            │
│     T_pred = -K·(θ - θ_eq) - B·θ̇                                    │
│     ↑                                                                │
│     └─ 阻抗控制方程 (弹簧-阻尼系统)                                  │
│                                                                       │
│  3. 损失计算 (间接监督):                                             │
│     Loss = MSE(T_pred, T_actual)                                     │
│     └─ 最小化预测力矩与真实力矩的误差                                │
│                                                                       │
│  4. 反向传播:                                                        │
│     optimizer.zero_grad()                                            │
│     loss.backward()          ← 梯度反向传播                          │
│     optimizer.step()         ← 更新网络权重                          │
│                                                                       │
│  5. 监控与记录:                                                      │
│     TensorBoard.add_scalar('Loss/train', ...)                        │
│     TensorBoard.add_scalar('Loss/test', ...)                         │
│                                                                       │
└───────────────────────┬─────────────────────────────────────────────┘
                        │
                        ↓
┌─────────────────────────────────────────────────────────────────────┐
│                      输出结果                                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ✓ 训练好的模型:                                                     │
│    film_stance_impedance.pth                                         │
│                                                                       │
│  ✓ TensorBoard 日志:                                                 │
│    runs/stance_impedance_experiment_1/                               │
│    • 训练损失曲线                                                    │
│    • 验证损失曲线                                                    │
│                                                                       │
└───────────────────────┬─────────────────────────────────────────────┘
                        │
                        ↓
┌─────────────────────────────────────────────────────────────────────┐
│                      test.py - 测试与可视化                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  1. load_model():                                                    │
│     加载 film_stance_impedance.pth                                   │
│                                                                       │
│  2. plot_trial_results():                                            │
│     ┌──────────────────────────────────────┐                        │
│     │ 输入: 完整试验数据                   │                        │
│     │   ↓                                  │                        │
│     │ 模型推理: 预测整个步态周期的参数     │                        │
│     │   ↓                                  │                        │
│     │ 可视化 4 个子图:                     │                        │
│     │  • K(t)    - 刚度随时间变化         │                        │
│     │  • B(t)    - 阻尼随时间变化         │                        │
│     │  • θ_eq(t) - 平衡角度随时间变化     │                        │
│     │  • T(t)    - 力矩对比 (预测vs真实)  │                        │
│     └──────────────────────────────────────┘                        │
│                                                                       │
│  3. interactive_test():                                              │
│     交互式命令行测试                                                 │
│     • 输入: 楼梯高度、相位、角度、角速度                             │
│     • 输出: 实时预测的 K, B, θ_eq                                    │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘
```

## 关键数据流总结

| 阶段 | 输入 | 处理 | 输出 |
|------|------|------|------|
| **数据加载** | CSV 文件 | 读取、筛选、计算导数 | 批次张量 |
| **条件编码** | stairHeight | FiLMGenerator | γ, β 参数 |
| **特征提取** | phase, angle, velocity | MainNetwork + FiLM | K_raw, B_raw, θ_eq |
| **物理约束** | K_raw, B_raw | Softplus 激活 | K>0, B>0 |
| **力矩计算** | K, B, θ_eq, θ, θ̇ | 阻抗方程 | T_pred |
| **损失计算** | T_pred, T_actual | MSE | Loss |
| **模型优化** | Loss | 反向传播 | 更新权重 |

## 超参数配置快速参考

```python
# 数据划分
TRAIN_SUBJECTS = ['AB06', 'AB07', 'AB08', 'AB09']  # 4名训练
TEST_SUBJECTS = ['AB10']                            # 1名测试

# 网络架构
input_dim = 3              # [相位, 角度, 角速度]
condition_dim = 1          # [楼梯高度]
output_dim = 3             # [K, B, θ_eq]
film_feature_dims = [128, 256]

# 训练配置
learning_rate = 0.001
num_epochs = 10
batch_size = 512
num_workers = 4
optimizer = Adam
loss_function = MSE
```

---
1. 从信息论角度，1D → 128D 的映射无法学习到足够丰富的条件表示，128 维输出中的绝大部分维度都是高度冗余的线性组合
# 方案 A: 特征工程 - 增加输入维度
condition_input = [
    stairHeight,
    stairHeight**2,           # 非线性项
    log(stairHeight + 1),     # 对数变换
    sin(stairHeight / 10),    # 周期性特征
    stairHeight / max_height  # 归一化
]  # 5维

# 方案 B: 添加 Positional Encoding（类似 Transformer）
def positional_encoding(height, d_model=16):
    """为标量高度生成高维嵌入"""
    position = height.unsqueeze(-1)  # [B, 1]
    div_term = torch.exp(torch.arange(0, d_model, 2) * 
                         -(math.log(10000.0) / d_model))
    pe = torch.zeros(height.shape[0], d_model)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # [B, 16]

2. 使用 Softplus 确保 K, B > 0，但网络不会主动学习避免产生负值
# 方案 A: 添加正则化损失且初始化偏置为正
    # 在网络初始化时
with torch.no_grad():
    model.main_network.output_head.bias[0] = 2.0  # K_raw 初始偏置
    model.main_network.output_head.bias[1] = 2.0  # B_raw 初始偏置

def compute_loss_with_regularization(predicted_params, ...):
    K_raw = predicted_params[:, 0]
    B_raw = predicted_params[:, 1]
    
    # 主要损失
    K = F.softplus(K_raw)
    B = F.softplus(B_raw)
    theta_eq = predicted_params[:, 2]
    T_pred = -K * (theta - theta_eq) - B * theta_dot
    main_loss = F.mse_loss(T_pred, T_actual)
    
    # 添加正则化: 惩罚负的原始输出
    negative_penalty = (
        F.relu(-K_raw).mean() + F.relu(-B_raw).mean()
    )
    
    # 添加范围约束: 防止过大的值
    range_penalty = (
        F.relu(K - K_max).mean() + F.relu(B - B_max).mean()
    )
    
    total_loss = main_loss + 0.1 * negative_penalty + 0.01 * range_penalty
    return total_loss
# 方案 B：多任务损失
loss = (
    mse_loss(T_pred, T_actual) +           # 力矩误差
    0.1 * smooth_loss(K, B, theta_eq) +    # 平滑度正则
    0.01 * physical_constraint_loss(K, B)  # 物理合理性
)

3. lr = 1e-3 对于这个物理约束的问题可能太激进
# 方案 A: 学习率预热 + 衰减（推荐）
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingWarmRestarts

optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = OneCycleLR(
    optimizer, 
    max_lr=1e-3,      # 峰值学习率
    epochs=num_epochs,
    steps_per_epoch=len(train_loader),
    pct_start=0.3,    # 30% 时间用于预热
    anneal_strategy='cos'
)

    # 在训练循环中
for epoch in range(num_epochs):
    for batch in train_loader:
        loss.backward()
        optimizer.step()
        scheduler.step()  # 每个 batch 后更新

# 方案 B: 分层学习率
optimizer = optim.Adam([
    {'params': model.film_generator.parameters(), 'lr': 1e-4},
    {'params': model.main_network.parameters(), 'lr': 5e-4}
])

4. 没有 BatchNorm/LayerNorm/Dropout，网络容易过拟合或训练不稳定
思考这里需要BatchNorm还是LayerNorm...

5. 数据预处理不足,输入特征可能未标准化，数值范围差异大