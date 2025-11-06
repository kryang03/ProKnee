# ProKnee-Parameterization 快速使用指南

## 🎯 一分钟快速上手

### 训练模型

#### 方法1: 使用统一脚本
```bash
# K-B参数架构（原有方法）
python train_unified.py --architecture kb --batch_size 512 --num_epochs 20

# 直接预测架构（新方法）
python train_unified.py --architecture direct --batch_size 512 --num_epochs 20
```

#### 方法2: 使用自动化脚本（推荐）
```bash
# K-B参数架构
cd architecture_kb
./scripts/run_training.sh

# 直接预测架构
cd architecture_direct
./scripts/run_training.sh
```

### 测试模型

```bash
# K-B参数架构
python test_unified.py --architecture kb \
    --model_path architecture_kb/models/kb_model_best.pth \
    --subject AB10 --save_figures

# 直接预测架构  
python test_unified.py --architecture direct \
    --model_path architecture_direct/models/direct_model_best.pth \
    --subject AB10 --save_figures
```

---

## 📚 详细文档

- **总体说明**: [README_ARCHITECTURES.md](README_ARCHITECTURES.md)
- **K-B架构**: [architecture_kb/README.md](architecture_kb/README.md)
- **直接预测**: [architecture_direct/README.md](architecture_direct/README.md)

---

## 🔍 两种架构的核心区别

### K-B参数架构 (architecture_kb/)
```python
# 网络输出 3 个参数
K, B, T_eq = model(state, condition)

# 通过物理公式计算力矩
T = -(-K*θ + T_eq - B*θ̇)
```

### 直接预测架构 (architecture_direct/)
```python
# 网络直接输出力矩
T = model(state, condition)
```

---

## 📂 项目文件组织

```
原文件的位置 → 新的位置

train.py         → architecture_kb/train.py
test.py          → architecture_kb/test.py  
FiLM/            → architecture_kb/FiLM/
data_loader.py   → architecture_kb/data_loader.py
scripts/         → architecture_kb/scripts/

新增：
architecture_kb/
  ├── logs/                   # K-B架构专用日志
  ├── models/                 # K-B架构专用模型
  ├── runs/                   # K-B架构TensorBoard
  └── scripts/                # K-B架构辅助脚本
      └── run_training.sh     # 自动化训练脚本

architecture_direct/
  ├── train.py                # 新的训练脚本
  ├── test.py                 # 新的测试脚本
  ├── FiLM/                   # 新的网络结构
  ├── logs/                   # Direct架构专用日志
  ├── models/                 # Direct架构专用模型
  ├── runs/                   # Direct架构TensorBoard
  └── scripts/                # Direct架构辅助脚本
      └── run_training.sh     # 自动化训练脚本

train_unified.py              # 统一训练入口
test_unified.py               # 统一测试入口
```

---

## ⚙️ 常用命令组合

### 完整训练+测试流程

#### 使用统一脚本
```bash
# K-B架构
python train_unified.py --architecture kb --num_epochs 20
python test_unified.py --architecture kb \
    --model_path architecture_kb/models/kb_*_best.pth \
    --subject AB10 --save_figures

# 直接预测架构
python train_unified.py --architecture direct --num_epochs 20  
python test_unified.py --architecture direct \
    --model_path architecture_direct/models/direct_*_best.pth \
    --subject AB10 --save_figures
```

#### 使用自动化脚本（推荐，包含TensorBoard）
```bash
# K-B架构 - 全自动流程
cd architecture_kb
./scripts/run_training.sh

# 直接预测架构 - 全自动流程
cd architecture_direct
./scripts/run_training.sh
```

### 使用自定义参数

#### 统一脚本方式
```bash
# K-B架构 - 调整物理约束
python train_unified.py --architecture kb \
    --batch_size 1024 \
    --num_epochs 30 \
    --k_max 60.0 \
    --b_max 25.0 \
    --lambda_smooth 0.01

# 直接预测 - 调整平滑度
python train_unified.py --architecture direct \
    --batch_size 1024 \
    --num_epochs 30 \
    --lambda_smooth 0.005
```

#### 自动化脚本方式（推荐）
```bash
# K-B架构
cd architecture_kb
BATCH_SIZE=1024 NUM_EPOCHS=30 K_MAX=60 B_MAX=25 \
    LAMBDA_SMOOTH=0.01 ./scripts/run_training.sh

# 直接预测
cd architecture_direct
BATCH_SIZE=1024 NUM_EPOCHS=30 LAMBDA_SMOOTH=0.005 \
    ./scripts/run_training.sh
```

---

## 🐛 故障排查

### 问题1: 找不到模型文件
```bash
# 检查模型是否存在
ls -lh models/

# 使用训练时生成的最佳模型
python test_unified.py --architecture kb \
    --model_path models/kb_stance_impedance_best.pth
```

### 问题2: 数据集路径错误
确保 `dataset_csv/STRIDES_processed/` 目录存在且包含处理后的数据。

### 问题3: 导入错误
```bash
# 确认在项目根目录运行
cd /path/to/ProKnee-Parameterization
python train_unified.py --architecture kb
```

---

## 📊 查看训练日志

### 使用TensorBoard
```bash
# K-B架构
tensorboard --logdir architecture_kb/runs/ --port 6006

# 直接预测架构
tensorboard --logdir architecture_direct/runs/ --port 6007

# 或查看所有实验（从项目根目录）
tensorboard --logdir runs/
```

### 查看脚本生成的日志
```bash
# K-B架构的实验日志
ls -la architecture_kb/logs/
cat architecture_kb/logs/exp_001/config.txt
tail -f architecture_kb/logs/exp_001/train/train.log

# 直接预测架构的实验日志
ls -la architecture_direct/logs/
cat architecture_direct/logs/exp_001/config.txt
tail -f architecture_direct/logs/exp_001/train/train.log
```

**注意**: 使用自动化脚本 `./scripts/run_training.sh` 会自动启动TensorBoard。

---

## 💡 选择建议

| 场景 | 推荐架构 | 原因 |
|-----|---------|------|
| 需要分析物理参数 | K-B | 输出K、B有明确含义 |
| 追求最高精度 | 直接预测 | 端到端优化更直接 |
| 训练时间有限 | 直接预测 | 损失函数更简单 |
| 需要可解释性 | K-B | 物理模型驱动 |
| 快速原型验证 | 直接预测 | 配置简单 |

---

## 🎓 进阶使用

### 批量测试多个受试者

```bash
# 创建测试脚本
for subject in AB10 AB15 AB16; do
    python test_unified.py --architecture direct \
        --model_path models/direct_stance_moment_best.pth \
        --subject $subject \
        --save_figures
done
```

### 对比两种架构

```bash
# 先训练两种架构
python train_unified.py --architecture kb --num_epochs 20
python train_unified.py --architecture direct --num_epochs 20

# 在相同数据上测试
python test_unified.py --architecture kb \
    --model_path models/kb_stance_impedance_best.pth \
    --subject AB10 --save_figures

python test_unified.py --architecture direct \
    --model_path models/direct_stance_moment_best.pth \
    --subject AB10 --save_figures

# 对比 logs/ 目录下生成的图片
```

---

**提示**: 所有原有的功能保持不变，新增的直接预测架构作为可选方案。两种架构可以共存使用。
