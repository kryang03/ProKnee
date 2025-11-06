# Scripts 目录说明 - 直接预测架构

本目录包含直接预测架构的辅助脚本。

## 📁 文件列表

### 1. `run_training.sh` - 自动化训练脚本
完整的训练流程自动化脚本，针对直接力矩预测优化。

#### 与K-B架构的差异
- ❌ 无需物理约束参数 (K_MAX, B_MAX, etc.)
- ✅ 简化的正则化 (仅 LAMBDA_SMOOTH)
- ✅ 端到端直接优化
- ✅ 使用不同TensorBoard端口 (6007)

#### 使用方法

```bash
# 基础使用
cd architecture_direct
./scripts/run_training.sh

# 自定义参数
BATCH_SIZE=1024 NUM_EPOCHS=30 ./scripts/run_training.sh

# 调整平滑度
LAMBDA_SMOOTH=0.005 ./scripts/run_training.sh
```

#### 可配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BATCH_SIZE` | 512 | 批量大小 |
| `LEARNING_RATE` | 1e-4 | 基础学习率 |
| `MAX_LR` | 5e-4 | 峰值学习率 |
| `NUM_EPOCHS` | 60 | 训练轮次 |
| `ENCODING_TYPE` | feature_engineering | 编码方式 |
| `ENCODING_DIM` | 5 | 编码维度 |
| `LAMBDA_SMOOTH` | 0.001 | 平滑度系数 |
| `TENSORBOARD_PORT` | 6007 | TensorBoard端口 |

### 2. `visualize_encoding.py` - 编码可视化工具
与K-B架构共享的编码可视化工具。

```bash
cd architecture_direct
python scripts/visualize_encoding.py
```

## 📊 输出目录结构

运行训练脚本后会在 `architecture_direct/` 下生成:

```
architecture_direct/
├── logs/
│   └── exp_001/              # 实验目录
│       ├── config.txt        # 实验配置
│       ├── train/            # 训练日志
│       ├── test/             # 测试日志
│       └── tensorboard/      # TensorBoard日志
├── models/
│   └── direct_*.pth          # 训练的模型
└── runs/
    └── direct_moment_*       # TensorBoard事件文件
```

## 🎯 快速开始示例

### 场景1: 标准训练
```bash
cd architecture_direct
./scripts/run_training.sh
```

### 场景2: 快速测试
```bash
cd architecture_direct
BATCH_SIZE=256 NUM_EPOCHS=5 ./scripts/run_training.sh
```

### 场景3: 高平滑度训练
```bash
cd architecture_direct
LAMBDA_SMOOTH=0.01 NUM_EPOCHS=100 ./scripts/run_training.sh
```

## 🔄 与K-B架构对比

| 特性 | K-B架构 | 直接预测架构 |
|------|---------|-------------|
| 输出维度 | 3 (K, B, T_eq) | 1 (力矩) |
| 物理约束 | 多项 | 无 |
| 平滑度约束 | 可选 | 推荐使用 |
| 训练复杂度 | 高 | 低 |
| TensorBoard端口 | 6006 | 6007 |

## 📝 注意事项

1. **路径**: 所有输出都在 `architecture_direct/` 目录下
2. **端口**: TensorBoard使用端口 6007 (避免与KB架构冲突)
3. **环境**: 需要激活conda环境 `proknee`
4. **数据集**: 自动从项目根目录的 `dataset_csv/` 读取
5. **架构独立**: 与KB架构完全独立，可同时运行

## 💡 最佳实践

1. **平滑度设置**: 对于直接预测，建议 `LAMBDA_SMOOTH=0.001~0.01`
2. **批大小**: 必须是128的倍数 (128, 256, 512, 1024)
3. **学习率**: 建议保持默认，必要时微调
4. **Early Stopping**: 耐心值建议 20-30 轮
