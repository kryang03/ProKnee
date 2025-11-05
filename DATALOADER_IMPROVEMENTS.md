# DataLoader 改进说明

## 修改日期
2025年11月4日

## 改进概述

### 1. 重新设计 DataLoader 架构

**问题**：原来的 DataLoader 使用随机 shuffle，打乱了所有数据点，无法在 batch 内计算 K 和 B 参数的时间平滑度损失。

**解决方案**：引入 `CycleBatchSampler`，以完整的 gait cycle（128个时间点）为基本单位进行批采样。

### 2. 核心改进点

#### 2.1 新增 `CycleBatchSampler` 类

```python
class CycleBatchSampler(Sampler):
    """
    自定义采样器：以完整的 cycle（128个时间点）为单位进行批采样
    """
```

**特点**：
- batch_size 必须是 128 的倍数（例如 128, 256, 512, 1024）
- 每个 batch 包含 `batch_size / 128` 个完整的 cycles
- shuffle=True 时，打乱 cycle 的顺序，但保持每个 cycle 内部的时间连续性

**关键优势**：
✅ **shuffle=True 不影响平滑度损失计算**
- shuffle 只是改变不同 cycle 在 batch 中的顺序
- 每个 cycle 内部的 128 个时间点仍然按时间顺序排列
- 既能加速收敛（通过随机化），又能正确计算时间维度的平滑度

#### 2.2 改进 `ProsthesisPhaseDataset`

**新增功能**：
- 自动检测和标记每个 cycle 的起始和结束索引
- 验证每个 cycle 是否有完整的 128 个数据点
- 添加 subject 和 file 信息以便更好地分组

**输出统计**：
```
Dataset loaded successfully.
  Total samples: 19456
  Valid cycles (128 points each): 152
  Expected batch sizes: multiples of 128 (e.g., 128, 256, 512, 1024)
```

#### 2.3 新增 `reshape_batch_by_cycle()` 辅助函数

```python
def reshape_batch_by_cycle(batch_data, batch_size):
    """
    将 batch 数据重塑为 (num_cycles, 128, ...) 的形状
    """
```

**用途**：
- 方便在训练循环中将参数重塑为 cycle 格式
- 支持在时间维度上计算梯度和平滑度

**示例**：
```python
# 原始形状: (512, )
K_pred = model_output[:, 0]

# 重塑为 (4, 128) - 4个cycles，每个128个时间点
K_by_cycle = reshape_batch_by_cycle(K_pred, 512)

# 计算时间维度的差分
K_diff = torch.diff(K_by_cycle, dim=1)  # shape: (4, 127)
```

### 3. 更新训练代码 (train.py)

#### 3.1 导入新函数

```python
from data_loader import get_data_loader, reshape_batch_by_cycle
```

#### 3.2 更新 DataLoader 创建

```python
train_loader = get_data_loader(
    root_dir=DATASET_ROOT, 
    subjects=TRAIN_SUBJECTS, 
    phase='stance', 
    batch_size=batch_size,
    num_workers=num_workers,
    pin_memory=True if device.type == 'cuda' else False,
    encoding_type=ENCODING_TYPE,
    encoding_dim=ENCODING_DIM,
    shuffle=True,   # ✅ 训练集打乱 cycle 顺序
    drop_last=True
)
```

#### 3.3 改进平滑度损失计算

**旧方法**（已弃用）：
- 在 batch 中按相位排序
- 计算排序后相邻点的差分
- 问题：当 batch 包含多个不连续的 cycles 时，计算不准确

**新方法**：
```python
# 重塑参数为 (num_cycles, 128) 格式
K_by_cycle = reshape_batch_by_cycle(K, batch_size)
B_by_cycle = reshape_batch_by_cycle(B, batch_size)
T_eq_by_cycle = reshape_batch_by_cycle(T_eq, batch_size)

# 计算时间维度上的一阶差分
K_diff = torch.diff(K_by_cycle, dim=1)
B_diff = torch.diff(B_by_cycle, dim=1)
T_eq_diff = torch.diff(T_eq_by_cycle, dim=1)

# 平滑度损失
smoothness_penalty = (
    K_diff.pow(2).mean() + 
    B_diff.pow(2).mean() + 
    T_eq_diff.pow(2).mean()
)
```

**优势**：
- 直接在时间维度上计算，更加直观和准确
- 利用 cycle 结构，确保计算的是真正的时间连续性
- 代码更简洁，性能更好

### 4. 数据流程图

```
原始数据
  ├─ Subject AB06
  │   ├─ stairdescent.csv (39 cycles × 128 points = 4992 samples)
  │   └─ stairascent.csv  (34 cycles × 128 points = 4352 samples)
  └─ Subject AB07
      ├─ stairdescent.csv (40 cycles × 128 points = 5120 samples)
      └─ stairascent.csv  (39 cycles × 128 points = 4992 samples)

          ↓

ProsthesisPhaseDataset (with cycle indices)
  - Total samples: 19456
  - Valid cycles: 152 (each with 128 points)
  - cycle_indices: [(0, 128), (128, 256), ..., (19328, 19456)]

          ↓

CycleBatchSampler (batch_size=512)
  - Cycles per batch: 4
  - Total batches: 38
  - Shuffle: True (打乱 cycle 顺序)

          ↓

Training Batch
  Shape: (512, 3) = 4 cycles × 128 points × 3 features
  
  Reshape to: (4, 128, 3)
  
  Calculate smoothness:
    K_diff: (4, 127)  ← 每个 cycle 内部的时间差分
    B_diff: (4, 127)
```

### 5. 关键技术点总结

#### ✅ shuffle=True 的正确性分析

**问题**：shuffle 会不会破坏时间连续性？

**答案**：不会！

**原因**：
1. `CycleBatchSampler` 在 `__iter__` 方法中：
   - 首先随机打乱 cycle 的索引顺序
   - 然后按顺序展开每个 cycle 的 128 个数据点
   
2. 示例说明：
   ```
   原始顺序: [Cycle0, Cycle1, Cycle2, Cycle3]
   
   shuffle后: [Cycle2, Cycle0, Cycle3, Cycle1]
   
   展开为数据点:
   [Cycle2的点0-127, Cycle0的点0-127, Cycle3的点0-127, Cycle1的点0-127]
   
   reshape后: 
   [[Cycle2的点0-127],   ← 时间顺序保持
    [Cycle0的点0-127],   ← 时间顺序保持
    [Cycle3的点0-127],   ← 时间顺序保持
    [Cycle1的点0-127]]   ← 时间顺序保持
   ```

3. **结论**：
   - ✅ shuffle 增加训练的随机性，加速收敛
   - ✅ 每个 cycle 内部仍然保持时间连续性
   - ✅ 平滑度损失计算完全正确

### 6. 性能优势

1. **训练速度**：
   - 使用 batch_sampler 避免重复的索引计算
   - 更高效的内存访问模式

2. **收敛速度**：
   - shuffle=True 增加样本多样性
   - 避免模型记忆数据顺序

3. **损失计算**：
   - 直接使用 torch.diff，无需排序
   - 更准确的平滑度约束

### 7. 使用示例

```python
# 创建 DataLoader
train_loader = get_data_loader(
    root_dir='dataset_csv',
    subjects=['AB06', 'AB07', 'AB08'],
    phase='stance',
    batch_size=512,  # 必须是 128 的倍数
    num_workers=4,
    encoding_type='feature_engineering',
    encoding_dim=5,
    shuffle=True,    # 训练集建议 True
    drop_last=True
)

# 训练循环
for main_input, condition_input, target_moment, loss_calc_data in train_loader:
    # 模型预测
    predicted_params = model(main_input, condition_input)
    K = F.softplus(predicted_params[:, 0])
    B = F.softplus(predicted_params[:, 1])
    
    # 计算平滑度损失
    K_by_cycle = reshape_batch_by_cycle(K, batch_size)
    B_by_cycle = reshape_batch_by_cycle(B, batch_size)
    
    K_smoothness = torch.diff(K_by_cycle, dim=1).pow(2).mean()
    B_smoothness = torch.diff(B_by_cycle, dim=1).pow(2).mean()
    
    smoothness_loss = K_smoothness + B_smoothness
    
    # 总损失
    total_loss = main_loss + lambda_smooth * smoothness_loss
```

### 8. 注意事项

1. **batch_size 限制**：必须是 128 的倍数
2. **推荐值**：512（4 cycles）或 1024（8 cycles）
3. **测试集**：建议 shuffle=False 以保持可重复性
4. **lambda_smooth**：建议从小值开始尝试（如 0.001, 0.01）

### 9. 文件修改清单

- ✅ `data_loader.py`: 新增 CycleBatchSampler 和 reshape_batch_by_cycle
- ✅ `train.py`: 更新 DataLoader 调用和平滑度损失计算
- ✅ 所有测试文件: 使用数据集中的 knee_angular_velocity

### 10. 验证结果

```
✅ 数据加载测试通过
✅ Batch 结构验证正确
✅ 平滑度损失计算成功
✅ shuffle=True 不影响时间连续性
✅ 训练流程完整可用
```

---

**总结**：这次改进实现了高效且正确的 K/B 平滑度损失计算，同时保持了 shuffle 带来的训练优势。
