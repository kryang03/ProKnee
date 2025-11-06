# ProKnee-Parameterization - 双架构版本

## 📋 项目概述

本项目实现了基于FiLM网络的假肢膝关节阻抗控制参数预测，支持**两种不同的架构**：

### 🔧 架构1: K-B参数架构 (`architecture_kb/`)
- **原理**: 物理模型驱动，预测刚度(K)、阻尼(B)、平衡点力矩(T_eq)参数
- **计算**: 使用物理公式 `T = -(-K*θ + T_eq - B*θ̇)` 计算力矩
- **优势**: 可解释性强，参数具有明确物理意义
- **适用**: 需要物理参数调节和分析的场景

### 🎯 架构2: 直接预测架构 (`architecture_direct/`)
- **原理**: 数据驱动，端到端直接预测力矩值
- **计算**: 网络直接输出力矩，无需物理公式
- **优势**: 训练简单，优化直接，学习能力强
- **适用**: 追求预测精度和训练效率的场景

---

## 📁 项目结构

```
ProKnee-Parameterization/
├── architecture_kb/              # K-B参数架构
│   ├── train.py                 # 训练脚本（K-B参数）
│   ├── test.py                  # 测试脚本（K-B参数）
│   ├── data_loader.py           # 数据加载器
│   ├── FiLM/                    # FiLM网络模块
│   │   ├── film_layer.py
│   │   └── film_network.py
│   └── README.md                # K-B架构说明
│
├── architecture_direct/          # 直接预测架构
│   ├── train.py                 # 训练脚本（直接预测）
│   ├── test.py                  # 测试脚本（直接预测）
│   ├── data_loader.py           # 数据加载器
│   ├── FiLM/                    # FiLM网络模块（直接预测版本）
│   │   ├── film_layer.py
│   │   └── film_network.py
│   └── README.md                # 直接预测架构说明
│
├── train_unified.py              # 统一训练入口
├── test_unified.py               # 统一测试入口
├── positional_encoding.py        # 位置编码模块（共享）
├── dataset_csv/                  # 数据集目录
├── models/                       # 模型保存目录
├── logs/                         # 训练日志目录
└── README.md                     # 本文件

```

---

## 🚀 快速开始

### 1. 环境配置

```bash
# 安装依赖
conda env create -f environment.yml
conda activate proknee
```

### 2. 训练模型

#### 方法A: 使用统一训练脚本（推荐）

```bash
# 训练K-B参数架构
python train_unified.py --architecture kb --batch_size 512 --num_epochs 20

# 训练直接预测架构
python train_unified.py --architecture direct --batch_size 512 --num_epochs 20
```

#### 方法B: 使用自动化脚本（包含TensorBoard，推荐）

```bash
# K-B参数架构 - 全自动流程
cd architecture_kb
./scripts/run_training.sh

# 直接预测架构 - 全自动流程
cd architecture_direct
./scripts/run_training.sh
```

#### 方法C: 直接使用各架构的训练脚本

```bash
# K-B参数架构
cd architecture_kb
python train.py --batch_size 512 --num_epochs 20

# 直接预测架构
cd architecture_direct
python train.py --batch_size 512 --num_epochs 20
```

### 3. 测试模型

#### 使用统一测试脚本

```bash
# 测试K-B参数架构
python test_unified.py --architecture kb \
    --model_path models/kb_stance_impedance_best.pth \
    --subject AB10 --save_figures

# 测试直接预测架构
python test_unified.py --architecture direct \
    --model_path models/direct_stance_moment_best.pth \
    --subject AB10 --save_figures
```

---

## 📊 两种架构对比

| 特性 | K-B参数架构 | 直接预测架构 |
|------|-----------|------------|
| **输出** | K, B, T_eq (3维) | 力矩 (1维) |
| **物理约束** | 需要 (K>0, B>0) | 无 |
| **可解释性** | 高（物理参数明确） | 低（黑盒模型） |
| **训练复杂度** | 高（多个正则项） | 低（单一损失） |
| **优化方式** | 间接优化 | 直接优化 |
| **调试难度** | 容易（可分析参数） | 困难（难以解释） |
| **泛化能力** | 依赖物理约束 | 完全数据驱动 |

---

## 🔧 命令行参数详解

### 训练参数（train_unified.py）

```bash
python train_unified.py --help

必需参数:
  --architecture {kb,direct}    选择架构类型

通用参数:
  --batch_size INT             批大小 (默认: 512)
  --learning_rate FLOAT        基础学习率 (默认: 1e-4)
  --max_lr FLOAT              峰值学习率 (默认: 5e-4)
  --num_epochs INT            训练轮次 (默认: 20)
  --encoding_type STR         编码方式 (默认: feature_engineering)
  --lambda_smooth FLOAT       平滑度约束 (KB默认0, Direct默认0.001)

K-B架构专用:
  --k_max FLOAT               刚度上限 (默认: 50.0)
  --b_max FLOAT               阻尼上限 (默认: 20.0)
  --lambda_negative FLOAT     负值惩罚 (默认: 0.1)
  --lambda_range FLOAT        范围约束 (默认: 0.01)
```

### 测试参数（test_unified.py）

```bash
python test_unified.py --help

必需参数:
  --architecture {kb,direct}    选择架构类型
  --model_path PATH            模型文件路径

可选参数:
  --subject STR                测试受试者 (默认: AB10)
  --trial STR                  试验文件名 (默认: stairascent.csv)
  --save_figures              保存图片而非显示
  --no_plot                   不显示绘图
```

---

## 📈 训练监控

### 使用TensorBoard查看训练过程

```bash
# K-B架构（端口6006）
tensorboard --logdir architecture_kb/runs

# 直接预测架构（端口6007）
tensorboard --logdir architecture_direct/runs

# 或从项目根目录查看所有
tensorboard --logdir runs/
```

**注意**: 使用 `./scripts/run_training.sh` 会自动启动TensorBoard。

---

## 🎨 输出结果

### K-B参数架构输出
- 8个子图展示:
  1. 膝关节角度 (输入)
  2. 膝关节角速度 (输入)
  3. 预测的刚度 K
  4. 预测的阻尼 B
  5. 预测的平衡点力矩 T_eq
  6. 计算的平衡角度 θ_eq
  7. 力矩对比（真值 vs 预测）
  8. 残差分析

### 直接预测架构输出
- 4个子图展示:
  1. 膝关节角度 (输入)
  2. 膝关节角速度 (输入)
  3. 力矩对比（真值 vs 预测）
  4. 残差分析

---

## 💡 使用建议

### 选择K-B参数架构，如果你需要:
- ✅ 分析和调节物理参数（K、B）
- ✅ 理解模型的物理行为
- ✅ 在不同条件下外推预测
- ✅ 符合物理约束的解决方案

### 选择直接预测架构，如果你需要:
- ✅ 快速训练和部署
- ✅ 最大化预测精度
- ✅ 简化训练流程
- ✅ 端到端的学习方案

---

## 📝 开发历史

- **原始版本**: K-B参数架构（基于物理模型）
- **新增版本**: 直接预测架构（端到端学习）
- **统一接口**: 提供train_unified.py和test_unified.py便于切换

---

## 🤝 贡献指南

如需添加新架构或改进现有架构:

1. 在项目根目录创建新的 `architecture_xxx/` 文件夹
2. 实现 `train.py` 和 `test.py`
3. 更新 `train_unified.py` 和 `test_unified.py` 添加新架构支持
4. 编写对应的 `README.md` 说明文档

---

## 📧 联系方式

如有问题或建议，请提交Issue或Pull Request。

---

**注意**: 两种架构可以独立使用，互不影响。选择最适合你需求的架构进行训练和测试。
