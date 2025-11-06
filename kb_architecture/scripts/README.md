# Scripts 目录说明 - K-B参数架构

本目录包含K-B参数架构的辅助脚本。

## 📁 文件列表

### 1. `run_training.sh` - 自动化训练脚本
完整的训练流程自动化脚本，包括:
- ✅ 自动创建实验目录 (logs/exp_XXX)
- ✅ 启动TensorBoard监控
- ✅ 训练K-B参数模型
- ✅ 自动运行测试
- ✅ 保存完整配置信息

#### 使用方法

```bash
# 基础使用
cd architecture_kb
./scripts/run_training.sh

# 自定义参数
BATCH_SIZE=1024 NUM_EPOCHS=30 ENCODING_TYPE=positional ./scripts/run_training.sh

# 调整物理约束
K_MAX=60 B_MAX=25 LAMBDA_SMOOTH=0.01 ./scripts/run_training.sh
```

#### 可配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BATCH_SIZE` | 512 | 批量大小 |
| `LEARNING_RATE` | 1e-4 | 基础学习率 |
| `MAX_LR` | 5e-4 | 峰值学习率 |
| `NUM_EPOCHS` | 60 | 训练轮次 |
| `ENCODING_TYPE` | feature_engineering | 编码方式 |
| `ENCODING_DIM` | 16 | 编码维度 |
| `K_MAX` | 50.0 | 刚度上限 |
| `B_MAX` | 20.0 | 阻尼上限 |
| `LAMBDA_NEGATIVE` | 0.2 | 负值惩罚 |
| `LAMBDA_RANGE` | 0.02 | 范围约束 |
| `LAMBDA_SMOOTH` | 0.001 | 平滑度系数 |

### 2. `visualize_encoding.py` - 编码可视化工具
可视化特征工程和位置编码的差异。

```bash
cd architecture_kb
python scripts/visualize_encoding.py
```

### 3. `SCRIPT_SUMMARY.md` - 脚本使用总结
详细的脚本使用说明和最佳实践。

## 📊 输出目录结构

运行训练脚本后会在 `architecture_kb/` 下生成:

```
architecture_kb/
├── logs/
│   └── exp_001/              # 实验目录
│       ├── config.txt        # 实验配置
│       ├── train/            # 训练日志
│       ├── test/             # 测试日志
│       └── tensorboard/      # TensorBoard日志
├── models/
│   └── kb_*.pth              # 训练的模型
└── runs/
    └── stance_impedance_*    # TensorBoard事件文件
```

## 🎯 快速开始示例

### 场景1: 标准训练
```bash
cd architecture_kb
./scripts/run_training.sh
```

### 场景2: 快速测试
```bash
cd architecture_kb
BATCH_SIZE=256 NUM_EPOCHS=5 ./scripts/run_training.sh
```

### 场景3: 使用位置编码
```bash
cd architecture_kb
ENCODING_TYPE=positional ENCODING_DIM=16 ./scripts/run_training.sh
```

### 场景4: 高性能训练
```bash
cd architecture_kb
BATCH_SIZE=1024 NUM_EPOCHS=100 PATIENCE=30 ./scripts/run_training.sh
```

## 📝 注意事项

1. **路径**: 所有输出(logs/models/runs)都在 `architecture_kb/` 目录下
2. **端口**: TensorBoard默认使用端口 6006
3. **环境**: 需要激活conda环境 `proknee`
4. **数据集**: 自动从项目根目录的 `dataset_csv/` 读取
