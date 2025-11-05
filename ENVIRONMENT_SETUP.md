```bash

# 创建新环境
conda env create -f environment.yml

# 激活环境
conda activate proknee

# 使用 pip 安装 PyTorch（避免 conda 版本的兼容性问题）
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
```

## 验证安装

运行验证脚本检查所有依赖是否正确安装：

```bash
conda activate proknee
python verify_environment.py
```

预期输出：
```
测试导入依赖包...
--------------------------------------------------
✓ PyTorch 2.0.1+cu118
  CUDA 可用: True
  CUDA 版本: 11.8
✓ Pandas 2.1.4
✓ NumPy 1.26.4
✓ SciPy 1.11.4
✓ Matplotlib 3.8.4
✓ hdf5storage 已安装
✓ TensorBoard (通过 PyTorch)
--------------------------------------------------
所有依赖包导入成功！环境配置正确。
```


### 训练模型
```bash
conda activate proknee
python train.py
```

### 测试模型
```bash
conda activate proknee
python test.py
```

---

## 项目组织结构分析

### 1. 项目架构概览

```
ProKnee-Parameterization/
├── 核心训练模块
│   ├── train.py              # 主训练脚本
│   ├── test.py               # 模型测试与可视化
│   └── data_loader.py        # 数据加载与预处理
├── 模型定义
│   └── FiLM/
│       ├── film_network.py   # FiLM 网络架构
│       ├── film_layer.py     # FiLM 调制层
│       └── __init__.py
├── 数据集
│   └── dataset_csv/
│       └── STRIDES_processed/
│           ├── AB06/         # 训练集受试者
│           ├── AB07/         # 训练集受试者
│           ├── AB08/         # 训练集受试者
│           ├── AB09/         # 训练集受试者
│           ├── AB10/         # 测试集受试者
│           └── ...           # 其他受试者
└── 输出与日志
    ├── film_stance_impedance.pth  # 训练好的模型
    └── runs/                      # TensorBoard 日志
```

### 2. 数据流与处理流程

#### 2.1 数据集结构
- **数据来源**: STRIDES 数据集，包含假肢使用者在不同楼梯高度下的运动数据
- **受试者数量**: 9 名（AB06-AB14）
- **训练/测试划分**:
  - 训练集: AB06, AB07, AB08, AB09（4名）
  - 测试集: AB10（1名）
- **试验类型**: 
  - `stairascent.csv` - 上楼
  - `stairdescent.csv` - 下楼
  - `stairascent-walk.csv` - 上楼转平地
  - `stairdescent-walk.csv` - 下楼转平地
  - `walk-stairascent.csv` - 平地转上楼

#### 2.2 数据特征
每个 CSV 文件包含以下关键字段：
- **运动学数据**: 
  - `knee_angle_r` - 膝关节角度
  - `hip_flexion_r` - 髋关节屈曲角度
  - `ankle_angle_r` - 踝关节角度
- **动力学数据**:
  - `knee_angle_r_moment` - 膝关节力矩（目标变量）
- **传感器数据**:
  - `thigh_Accel_X/Y/Z` - 大腿加速度计
  - `thigh_Gyro_X/Y/Z` - 大腿陀螺仪
- **步态信息**:
  - `cycle` - 步态周期编号
  - `phase` - 步态相位（stance/swing）
  - `normalized_time` - 归一化时间（0-100%）
- **环境参数**:
  - `stairHeight` - 楼梯高度（条件输入）

### 3. 核心模块详解

#### 3.1 数据加载器 (`data_loader.py`)

**类结构**:
```python
ProsthesisPhaseDataset(Dataset)
├── __init__(root_dir, subjects, phase)
│   ├── 加载指定受试者的 CSV 文件
│   ├── 筛选指定相位（stance/swing）
│   ├── 计算角速度（gradient）
│   └── 数据填充（fillna）
└── __getitem__(idx)
    └── 返回:
        ├── main_input: [normalized_time, knee_angle_r, knee_angle_r_dot]
        ├── condition_input: [stairHeight]
        ├── target_moment: [knee_angle_r_moment]
        └── loss_calculation_data: [knee_angle_r, knee_angle_r_dot]
```

**函数**:
- `get_data_loader()` - 创建 PyTorch DataLoader
  - 支持多进程加载（num_workers）
  - GPU 内存固定（pin_memory）
  - 随机打乱（shuffle）

#### 3.2 FiLM 网络架构 (`FiLM/film_network.py`)

**网络组件**:

1. **FiLMGenerator** - 条件参数生成器
   ```
   输入: stairHeight (1D)
   ↓
   Linear(1 → 128) + ReLU
   ↓
   Linear(128 → 256) + ReLU
   ↓
   Linear(256 → 768)  # 768 = (128+256)*2
   ↓
   输出: gammas, betas (调制参数)
   ```

2. **MainNetwork** - 主特征提取网络
   ```
   输入: [normalized_time, knee_angle, knee_angle_dot] (3D)
   ↓
   Block1: Linear(3 → 128) + ReLU
   ↓
   FiLM1: gamma[0] * x + beta[0]  ← 楼梯高度调制
   ↓
   Block2: Linear(128 → 256) + ReLU
   ↓
   FiLM2: gamma[1] * x + beta[1]  ← 楼梯高度调制
   ↓
   Output: Linear(256 → 3)
   ↓
   输出: [K_raw, B_raw, θ_eq] (阻抗参数)
   ```

3. **FiLMLayer** (`FiLM/film_layer.py`)
   - 实现特征级别线性调制: `y = γ ⊙ x + β`
   - 允许条件输入动态调整特征表示

#### 3.3 训练流程 (`train.py`)

**超参数配置**:
```python
# 数据配置
DATASET_ROOT = './dataset_csv'
TRAIN_SUBJECTS = ['AB06', 'AB07', 'AB08', 'AB09']
TEST_SUBJECTS = ['AB10']

# 网络结构
input_dim = 3              # [相位, 角度, 角速度]
condition_dim = 1          # [楼梯高度]
output_dim = 3             # [K, B, θ_eq]
film_feature_dims = [128, 256]  # FiLM 层特征维度

# 训练参数
learning_rate = 0.001      # Adam 学习率
num_epochs = 10            # 训练轮次
batch_size = 512           # 批量大小
num_workers = 4            # 数据加载线程数
```

**训练循环**:
```python
for epoch in range(num_epochs):
    # 训练阶段
    for batch in train_loader:
        1. 前向传播: predicted_params = model(main_input, condition_input)
        2. 参数解码:
           K = softplus(predicted_params[:, 0])        # 刚度 > 0
           B = softplus(predicted_params[:, 1])        # 阻尼 > 0
           θ_eq = predicted_params[:, 2]               # 平衡角度
        3. 物理模型: T_pred = -K*(θ - θ_eq) - B*θ_dot
        4. 损失计算: loss = MSE(T_pred, T_actual)
        5. 反向传播与优化
    
    # 验证阶段
    for batch in test_loader:
        计算测试损失（不更新权重）
    
    # 记录到 TensorBoard
    writer.add_scalar('Loss/train', avg_train_loss, epoch)
    writer.add_scalar('Loss/test', avg_test_loss, epoch)
```

**损失函数设计**（间接监督）:
- **问题**: 无法直接获取阻抗参数 K, B, θ_eq 的真值
- **解决方案**: 通过物理模型间接监督
  ```
  阻抗控制方程: T = -K(θ - θ_eq) - B·θ̇
  
  训练目标: 最小化预测力矩与真实力矩的差异
  Loss = MSE(T_predicted, T_actual)
  
  其中: T_predicted = -K_pred·(θ - θ_eq_pred) - B_pred·θ̇
  ```

#### 3.4 测试与可视化 (`test.py`)

**功能模块**:

1. **load_model()** - 模型加载
   - 加载训练好的权重
   - 设置为评估模式

2. **plot_trial_results()** - 试验结果可视化
   ```python
   输入: 受试者数据（完整试验）
   ↓
   模型推理: 预测每个时间步的 K, B, θ_eq
   ↓
   绘制 4 个子图:
   ├── K(t) - 刚度随时间变化
   ├── B(t) - 阻尼随时间变化
   ├── θ_eq(t) - 平衡角度随时间变化
   └── T(t) - 力矩对比（预测 vs 真实）
   ```

3. **interactive_test()** - 交互式单点测试
   - 命令行输入单个状态
   - 实时预测阻抗参数
   - 适用于快速验证

### 4. 模块间函数调用关系

```
train.py (主入口)
├── import data_loader
│   └── get_data_loader()
│       └── ProsthesisPhaseDataset()
│           ├── 读取 CSV 文件
│           ├── 计算导数
│           └── 返回批次数据
├── import FiLM.film_network
│   └── FiLMNetwork()
│       ├── FiLMGenerator()
│       │   └── 生成 gammas, betas
│       └── MainNetwork()
│           └── FiLMLayer() × 2
└── 训练循环
    ├── model.forward()
    ├── 损失计算
    ├── optimizer.step()
    └── TensorBoard 记录

test.py (测试入口)
├── import FiLM.film_network
│   └── FiLMNetwork()
├── load_model()
│   └── 加载训练权重
├── plot_trial_results()
│   ├── 读取 CSV
│   ├── model.forward()
│   └── matplotlib 绘图
└── interactive_test()
    └── 交互式推理
```

### 5. 关键设计要点

#### 5.1 FiLM 调制机制
- **目的**: 使网络能够根据楼梯高度动态调整特征提取
- **实现**: 条件网络生成的 γ 和 β 对主网络特征进行逐通道仿射变换
- **优势**: 
  - 参数共享（不同楼梯高度共用主网络）
  - 泛化能力强（可适应训练时未见过的楼梯高度）

#### 5.2 物理约束
- **Softplus 激活**: 确保 K, B > 0（物理可行性）
- **阻抗方程**: T = -K(θ - θ_eq) - B·θ̇（弹簧-阻尼模型）

#### 5.3 数据预处理
- **归一化时间**: 0-100% 相位（对齐不同步速）
- **角速度计算**: 直接使用 `process_data.py` 中预计算的 `knee_angular_velocity` 列（后向差分，因果性约束）
- **数据完整性**: 自动检查并填充可能的 NaN 值

### 6. 输出文件

- **模型文件**: `film_stance_impedance.pth` - 训练后的网络权重
- **TensorBoard 日志**: `runs/stance_impedance_experiment_1/` - 训练曲线
  - 查看方法: `tensorboard --logdir=runs`

### 7. 扩展建议

1. **超参数调优**: 调整 learning_rate, batch_size, film_feature_dims
2. **数据增强**: 添加噪声、时间扭曲等
3. **架构改进**: 尝试 LSTM/GRU 处理时序依赖
4. **多任务学习**: 同时预测 swing 相位参数
5. **正则化**: L2 正则、Dropout 防止过拟合

---

**项目分析完成日期**: 2025年10月31日
