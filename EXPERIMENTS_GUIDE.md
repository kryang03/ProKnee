# 实验指南 (Experiments Guide)

## 📋 代码逻辑检查完成 ✅

### 1. **数据预处理** (`dataset_csv/process_data.py`)
- ✅ **128点均匀采样**: 使用 `scipy.interpolate.interp1d` 线性插值
- ✅ **角速度计算**: `np.gradient` 二阶精度中心差分 (平滑度最优)
- ✅ **角度符号**: 取反处理 (屈曲为正，伸直为0°)
- ✅ **输出列**: `normalized_time`, `knee_angle_r`, `knee_angular_velocity`, `knee_angle_r_moment`

### 2. **DataLoader 架构** (`data_loader.py`)
- ✅ **CycleBatchSampler**: 以128点cycle为单位批采样
- ✅ **Batch Size**: 必须是128的倍数 (推荐: 256, 512, 1024)
- ✅ **Shuffle机制**: `shuffle=True` 打乱cycle顺序，但保持cycle内时间连续性
- ✅ **数据返回**:
  - `main_input`: [normalized_time, knee_angle_r, knee_angular_velocity]
  - `condition_input`: 编码后的stairHeight
  - `target_moment`: 真实力矩
  - `loss_calc_data`: [knee_angle_r, knee_angular_velocity]

### 3. **训练流程** (`train.py`)

#### 模型结构
```
主网络输入: [相位, 角度, 角速度] (3维)
     ↓
  FiLM网络 ← 条件输入: 编码后的楼梯高度
     ↓
输出: [K_raw, B_raw, T_eq_raw] (3维)
```

#### 物理约束
```python
K = F.softplus(K_raw)      # 保证 K > 0 (刚度)
B = F.softplus(B_raw)      # 保证 B > 0 (阻尼)
T_eq = T_eq_raw            # 可为任意实数 (平衡点力矩)
```

#### 力矩计算公式
```python
predicted_moment = -(-K*θ + T_eq - B*θ̇)
```
**注意**: θ已取反(屈曲为正)，K为正，公式保持一致性

#### 损失函数组成
1. **主损失**: `MSE(predicted_moment, target_moment)`
2. **负值惩罚**: `λ_neg × (relu(-K_raw) + relu(-B_raw))`
3. **范围约束**: `λ_range × (relu(K-K_max) + relu(B-B_max))`
4. **平滑度损失**: `λ_smooth × (diff(K)² + diff(B)² + diff(T_eq)²)`

#### 平滑度损失计算
```python
# 重塑: (batch_size,) → (num_cycles, 128)
K_by_cycle = reshape_batch_by_cycle(K, batch_size)
B_by_cycle = reshape_batch_by_cycle(B, batch_size)

# 计算时间维度差分
K_diff = torch.diff(K_by_cycle, dim=1)  # (num_cycles, 127)
B_diff = torch.diff(B_by_cycle, dim=1)

# 平滑度惩罚
smoothness_penalty = K_diff.pow(2).mean() + B_diff.pow(2).mean()
```

### 4. **关键验证点** ✓
- [x] 角速度使用数据集列 `knee_angular_velocity` (不再运行时计算)
- [x] CycleBatchSampler保证每个batch包含完整cycles
- [x] `shuffle=True` 不影响cycle内时间顺序
- [x] 平滑度损失只在 `batch_size % 128 == 0` 时计算
- [x] 力矩公式与角度取反后保持一致

### 5. **潜在风险点** ⚠️
1. `batch_size` 必须是128的倍数，否则报错
2. 数据集中不完整的cycle会被跳过
3. `λ_smooth=0` 时平滑度损失不生效
4. 角度取反后，需确保力矩曲线不反向

---

## 🧪 实验配置说明

### 使用方法
```bash
# 运行单个实验
./scripts/experiments.sh 1

# 查看所有可用实验
./scripts/experiments.sh
```

### 实验列表

#### **实验1: 基线实验** (无平滑度损失)
- **目标**: 验证基础训练流程和数据质量
- **特点**: 使用默认物理约束，`λ_smooth=0`
- **参数**:
  - `BATCH_SIZE=512`, `MAX_LR=5e-4`, `NUM_EPOCHS=60`
  - `LAMBDA_SMOOTH=0.0` ⭐

#### **实验2: 弱平滑度约束**
- **目标**: 测试平滑度损失对K/B曲线的影响
- **特点**: 温和的平滑度约束
- **参数**:
  - `LAMBDA_SMOOTH=0.001` ⭐
  - 其他参数同实验1

#### **实验3: 中等平滑度约束**
- **目标**: 增强平滑度约束，观察K/B曲线是否更平滑
- **特点**: 中等强度平滑度约束
- **参数**:
  - `LAMBDA_SMOOTH=0.005` ⭐
  - 其他参数同实验1

#### **实验4: 强平滑度约束**
- **目标**: 验证强平滑度约束是否会过度约束导致欠拟合
- **特点**: 强平滑度约束
- **参数**:
  - `LAMBDA_SMOOTH=0.01` ⭐
  - 其他参数同实验1

#### **实验5: 大批量训练**
- **目标**: 测试更大batch_size对收敛速度和稳定性的影响
- **特点**: 8个cycles per batch
- **参数**:
  - `BATCH_SIZE=1024` ⭐ (8 cycles)
  - `NUM_WORKERS=6`
  - `LAMBDA_SMOOTH=0.001`

#### **实验6: 小批量训练**
- **目标**: 测试小batch_size是否能提供更好的泛化能力
- **特点**: 2个cycles per batch，更多epochs
- **参数**:
  - `BATCH_SIZE=256` ⭐ (2 cycles)
  - `NUM_EPOCHS=80`, `PATIENCE=30`
  - `LAMBDA_SMOOTH=0.005`

#### **实验7: 高学习率实验**
- **目标**: 测试更高学习率是否能加速收敛
- **特点**: 更高峰值学习率，更强正则化
- **参数**:
  - `MAX_LR=1e-3` ⭐ (2倍于基线)
  - `LAMBDA_NEGATIVE=0.3`, `LAMBDA_RANGE=0.03`
  - `NUM_EPOCHS=50`, `PATIENCE=20`

#### **实验8: 保守学习率实验**
- **目标**: 使用更小学习率获得更稳定的训练
- **特点**: 更低峰值学习率，长时间训练
- **参数**:
  - `MAX_LR=2.5e-4` ⭐ (0.5倍于基线)
  - `NUM_EPOCHS=80`, `PATIENCE=35`
  - `LAMBDA_SMOOTH=0.003`

#### **实验9: 扩大物理范围**
- **目标**: 测试更大的K/B上限是否能提升拟合能力
- **特点**: 更宽松的物理约束
- **参数**:
  - `K_MAX=100.0` ⭐ (2倍于基线)
  - `B_MAX=40.0` ⭐ (2倍于基线)
  - `LAMBDA_RANGE=0.01` (减弱范围约束)

#### **实验10: 最优组合实验**
- **目标**: 综合前9个实验的最优超参数
- **特点**: 根据前期实验结果调整的最优配置
- **参数**:
  - `K_MAX=60.0`, `B_MAX=25.0`
  - `LAMBDA_NEGATIVE=0.25`, `LAMBDA_SMOOTH=0.003`
  - `NUM_EPOCHS=70`, `PATIENCE=30`

---

## 📊 实验对比矩阵

| 实验 | Batch | Max LR | Epochs | λ_smooth | K_max | 目标 |
|------|-------|--------|--------|----------|-------|------|
| 1    | 512   | 5e-4   | 60     | **0.0**  | 50    | 基线 |
| 2    | 512   | 5e-4   | 60     | **0.001**| 50    | 弱平滑 |
| 3    | 512   | 5e-4   | 60     | **0.005**| 50    | 中平滑 |
| 4    | 512   | 5e-4   | 60     | **0.01** | 50    | 强平滑 |
| 5    | **1024** | 5e-4 | 60   | 0.001    | 50    | 大batch |
| 6    | **256** | 5e-4 | 80    | 0.005    | 50    | 小batch |
| 7    | 512   | **1e-3** | 50   | 0.002    | 50    | 高LR |
| 8    | 512   | **2.5e-4** | 80 | 0.003    | 50    | 低LR |
| 9    | 512   | 5e-4   | 60     | 0.002    | **100** | 大范围 |
| 10   | 512   | 5e-4   | 70     | 0.003    | 60    | 最优 |

---

## 🎯 实验建议顺序

### 第一轮: 平滑度探索 (实验1-4)
**目标**: 确定最佳平滑度系数
```bash
./scripts/experiments.sh 1  # 基线
./scripts/experiments.sh 2  # 弱平滑
./scripts/experiments.sh 3  # 中平滑
./scripts/experiments.sh 4  # 强平滑
```
**观察指标**:
- 训练损失 vs 验证损失
- K/B曲线平滑度
- 力矩拟合质量

### 第二轮: 批量大小优化 (实验5-6)
**目标**: 确定最佳batch size
```bash
./scripts/experiments.sh 5  # 大batch (1024)
./scripts/experiments.sh 6  # 小batch (256)
```
**观察指标**:
- 收敛速度
- 泛化能力
- 训练稳定性

### 第三轮: 学习率调优 (实验7-8)
**目标**: 确定最佳学习率策略
```bash
./scripts/experiments.sh 7  # 高学习率
./scripts/experiments.sh 8  # 保守学习率
```
**观察指标**:
- 收敛速度
- 最终性能
- 训练稳定性

### 第四轮: 物理范围探索 (实验9)
**目标**: 确定合理的K/B上限
```bash
./scripts/experiments.sh 9  # 扩大范围
```
**观察指标**:
- 参数分布
- 是否触及边界
- 拟合质量

### 第五轮: 最优组合 (实验10)
**目标**: 综合最优超参数
```bash
./scripts/experiments.sh 10  # 最优组合
```

---

## 📈 如何分析实验结果

### 1. TensorBoard可视化
```bash
# 查看训练曲线
tensorboard --logdir=logs/exp_XXX/tensorboard --port=6006
```

### 2. 测试日志分析
```bash
# 查看测试结果
cat logs/exp_XXX/test/test.log
```

### 3. 关键指标
- **训练损失**: 主损失 + 正则化损失
- **验证损失**: 纯力矩预测误差
- **K/B范围**: 参数是否在合理范围内
- **平滑度**: K/B曲线的连续性

### 4. 可视化建议
- 绘制K/B曲线 (每个stairHeight)
- 对比预测力矩 vs 真实力矩
- 检查角速度平滑度
- 分析不同cycle的参数一致性

---

## 🚀 快速开始

```bash
# 1. 检查数据质量
python3 dataset_csv/process_data.py

# 2. 运行第一个实验
./scripts/experiments.sh 1

# 3. 监控训练
tensorboard --logdir=logs --port=6006

# 4. 查看结果
cat logs/exp_029/config.txt
cat logs/exp_029/test/test.log
```

---

## 📝 实验日志

### 记录内容
- 每个实验的配置: `logs/exp_XXX/config.txt`
- 训练日志: `logs/exp_XXX/train/train.log`
- 测试日志: `logs/exp_XXX/test/test.log`
- TensorBoard: `logs/exp_XXX/tensorboard/`

### 最佳模型
- 最佳模型会自动保存为: `models/{experiment_name}_best.pth`
- 最终模型保存为: `models/{experiment_name}.pth`

---

## ⚠️ 注意事项

1. **Batch Size限制**: 必须是128的倍数
2. **内存考虑**: batch_size=1024 可能需要更多GPU内存
3. **训练时间**: 预计每个实验需要1-2小时 (GPU)
4. **Early Stopping**: 耐心值设为25-35，防止过拟合
5. **数据完整性**: 确保所有cycle都是128个点

---

**生成时间**: 2025-11-04  
**版本**: v1.0
