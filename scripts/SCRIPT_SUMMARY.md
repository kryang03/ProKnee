# 🎉 训练脚本完成总结

## ✅ 已创建的文件

### 1️⃣ 训练脚本

| 文件 | 用途 | 默认编码 |
|------|------|---------|
| **run_training.sh** | 通用训练脚本（推荐） | Feature Engineering |
| **run_training_positional.sh** | 位置编码专用脚本 | Positional Encoding |

### 2️⃣ 工具脚本

| 文件 | 功能 |
|------|------|
| `estimate_resources.py` | 评估模型资源需求，推荐超参数 |
| `visualize_encoding.py` | 可视化对比两种编码方式 |
| `positional_encoding.py` | 位置编码实现和测试 |

### 3️⃣ 文档

| 文件 | 内容 |
|------|------|
| `TRAINING_GUIDE.md` | 详细训练指南（所有参数说明） |
| `SCRIPTS_COMPARISON.md` | 两个脚本的对比说明 |
| `ENCODING_GUIDE.md` | 编码方式详细说明 |
| `QUICKSTART.md` | 快速入门指南 |
| `QUICK_REFERENCE.sh` | 快速参考命令 |

## 🚀 快速开始

### Feature Engineering（特征工程）

```bash
./run_training.sh
```

### Positional Encoding（位置编码）

```bash
./run_training_positional.sh
```

## 📊 两种编码方式对比

### Feature Engineering（特征工程）

**特点**:
- ✅ 手工设计的5维特征
- ✅ 包含: 原始值、平方、对数、正弦、归一化
- ✅ 可解释性强
- ✅ 适合小数据集

**使用**:
```bash
./run_training.sh
```

### Positional Encoding（位置编码）

**特点**:
- ✨ 类似Transformer的编码方式
- ✨ 多频率正弦/余弦波
- ✨ 自动学习特征
- ✨ 表达能力强

**使用**:
```bash
./run_training_positional.sh
```

## ⚙️ 自定义超参数

两个脚本都支持相同的参数：

```bash
# Feature Engineering + 自定义
BATCH_SIZE=512 NUM_EPOCHS=30 LEARNING_RATE=1e-4 ./run_training.sh

# Positional Encoding + 自定义
BATCH_SIZE=512 NUM_EPOCHS=30 LEARNING_RATE=1e-4 ./run_training_positional.sh
```

## 📈 推荐配置（RTX 3060 12GB）

| 方案 | Batch | Epochs | 学习率 | 用时 | 命令 |
|------|-------|--------|--------|------|------|
| ⚡ 快速验证 | 1024 | 10 | 2e-4/8e-4 | ~5-10分钟 | `BATCH_SIZE=1024 NUM_EPOCHS=10 ./run_training.sh` |
| ⭐ 平衡推荐 | 512 | 20 | 1e-4/5e-4 | ~10-20分钟 | `./run_training.sh` |
| 🎯 高精度 | 256 | 30 | 5e-5/3e-4 | ~20-30分钟 | `BATCH_SIZE=256 NUM_EPOCHS=30 LEARNING_RATE=5e-5 MAX_LR=3e-4 ./run_training.sh` |

## 🔬 对比实验流程

### 方式1：顺序执行

```bash
# 步骤1: Feature Engineering
./run_training.sh

# 步骤2: Positional Encoding
./run_training_positional.sh

# 步骤3: 对比结果
tensorboard --logdir=runs --port=6006
# 浏览器访问: http://localhost:6006
```

### 方式2：并行执行

**终端1**:
```bash
TENSORBOARD_PORT=6006 ./run_training.sh
```

**终端2**:
```bash
TENSORBOARD_PORT=6007 ./run_training_positional.sh
```

对比:
- http://localhost:6006 (Feature Engineering)
- http://localhost:6007 (Positional Encoding)

## 🎯 使用建议

### 首次使用

1. **先跑默认配置**
   ```bash
   ./run_training.sh
   ```

2. **查看 TensorBoard**
   - 打开 http://localhost:6006
   - 观察训练曲线

3. **如果效果不理想，尝试 Positional**
   ```bash
   ./run_training_positional.sh
   ```

### 对比实验

1. **相同配置，不同编码**
   ```bash
   # Feature Engineering
   BATCH_SIZE=512 NUM_EPOCHS=20 ./run_training.sh
   
   # Positional Encoding
   BATCH_SIZE=512 NUM_EPOCHS=20 ./run_training_positional.sh
   ```

2. **在 TensorBoard 对比**
   - Loss/test (验证损失)
   - Loss/train_regularization (正则化损失)
   - 训练曲线稳定性

### 深度调优

选择效果更好的编码方式后：

```bash
# 假设 Positional 效果更好

# 实验A: baseline
./run_training_positional.sh

# 实验B: 大batch
BATCH_SIZE=1024 ./run_training_positional.sh

# 实验C: 小学习率
LEARNING_RATE=5e-5 MAX_LR=3e-4 ./run_training_positional.sh

# 实验D: 更多轮次
NUM_EPOCHS=30 ./run_training_positional.sh

# 实验E: 增加编码维度
ENCODING_DIM=8 ./run_training_positional.sh
```

## 📁 输出目录结构

```
ProKnee-Parameterization/
├── models/                                    # 训练好的模型
│   ├── feature_engineering_bs512_lr0.0001_20251031_143052.pth
│   └── positional_bs512_lr0.0001_20251031_145230.pth
├── logs/                                      # 日志文件
│   ├── train_20251031_143052.log
│   ├── test_20251031_143052.log
│   ├── train_20251031_145230.log
│   └── test_20251031_145230.log
└── runs/                                      # TensorBoard数据
    ├── feature_engineering_bs512_lr0.0001_20251031_143052/
    └── positional_bs512_lr0.0001_20251031_145230/
```

## 📊 TensorBoard 监控

### 自动启动

脚本会自动启动 TensorBoard，访问 http://localhost:6006

### 手动启动

```bash
tensorboard --logdir=runs --port=6006
```

### 关键指标

| 指标 | 说明 | 期望 |
|------|------|------|
| Loss/test | 验证损失 | 越低越好，主要评估指标 |
| Loss/train_total | 训练总损失 | 平稳下降 |
| Loss/train_main | 主损失（力矩误差） | 平稳下降 |
| Loss/train_regularization | 正则化损失 | 不要过大 |
| LearningRate | 学习率变化 | OneCycleLR曲线 |

## 🛠️ 常见问题

### Q1: 如何切换到 Positional Encoding？

**方式1（推荐）**: 使用专用脚本
```bash
./run_training_positional.sh
```

**方式2**: 使用通用脚本 + 参数
```bash
ENCODING_TYPE=positional ./run_training.sh
```

### Q2: TensorBoard 端口被占用

```bash
# 更改端口
TENSORBOARD_PORT=6007 ./run_training.sh

# 或手动关闭
pkill -f "tensorboard.*6006"
```

### Q3: 显存不足

```bash
# 减小 batch_size
BATCH_SIZE=256 ./run_training.sh
```

### Q4: 想要同时对比两种编码

```bash
# 终端1
TENSORBOARD_PORT=6006 ./run_training.sh

# 终端2  
TENSORBOARD_PORT=6007 ./run_training_positional.sh
```

### Q5: 训练太慢

```bash
# 增大 batch_size
BATCH_SIZE=1024 ./run_training.sh

# 增加数据线程
NUM_WORKERS=8 ./run_training.sh
```

## 📚 详细文档

- **TRAINING_GUIDE.md**: 完整训练指南
- **SCRIPTS_COMPARISON.md**: 脚本详细对比
- **ENCODING_GUIDE.md**: 编码方式说明
- **QUICKSTART.md**: 快速入门
- **QUICK_REFERENCE.sh**: 命令速查

## ✨ 特色功能

- ✅ 自动启动 TensorBoard
- ✅ 彩色终端输出
- ✅ 详细配置显示
- ✅ 训练完成后自动测试
- ✅ 错误处理和资源清理
- ✅ 生成带时间戳的唯一文件名
- ✅ 支持中断后恢复（Ctrl+C）
- ✅ 完整日志记录

## 🎉 总结

### 两个脚本的选择

| 场景 | 推荐脚本 |
|------|---------|
| 首次使用 | `run_training.sh` |
| 测试位置编码 | `run_training_positional.sh` |
| 对比实验 | 两个都运行 |
| 灵活切换 | `run_training.sh` + `ENCODING_TYPE` |

### 关键命令

```bash
# Feature Engineering
./run_training.sh

# Positional Encoding
./run_training_positional.sh

# 自定义参数
BATCH_SIZE=512 NUM_EPOCHS=30 ./run_training.sh

# 查看 TensorBoard
# http://localhost:6006
```

祝训练顺利！🚀

如有问题，请查看详细文档或运行工具脚本：
- `python estimate_resources.py` - 资源评估
- `python visualize_encoding.py` - 编码可视化
- `cat TRAINING_GUIDE.md` - 查看完整指南
