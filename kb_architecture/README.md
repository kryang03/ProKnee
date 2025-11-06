# K-B参数架构 (Impedance Parameters Architecture)

## 架构说明

该架构采用物理模型驱动的方法，通过FiLM网络预测三个阻抗参数：
- **K (刚度系数)**: 关节刚度，保持为正值
- **B (阻尼系数)**: 关节阻尼，保持为正值  
- **T_eq (平衡点力矩)**: 平衡点处的力矩，可为任意实数

## 物理公式

使用预测的参数计算力矩:
```
T = -(-K*θ + T_eq - B*θ̇)
```

其中:
- θ: 膝关节角度
- θ̇: 膝关节角速度
- T: 输出力矩

## 文件结构

```
architecture_kb/
├── __init__.py           # 架构初始化
├── README.md            # 架构说明文档
├── train.py             # 训练脚本
├── test.py              # 测试脚本
├── data_loader.py       # 数据加载器
└── FiLM/                # FiLM网络模块
    ├── __init__.py
    ├── film_layer.py
    └── film_network.py
```

## 使用方法

### 训练模型
```bash
python architecture_kb/train.py --batch_size 512 --num_epochs 20
```

### 测试模型
```bash
python architecture_kb/test.py --model_path models/kb_model.pth --subject AB10
```

## 优势

1. **物理可解释性**: 参数具有明确的物理意义
2. **参数平滑性**: 可以添加平滑度约束确保参数连续
3. **可控性**: 可以单独分析和调整K、B参数

## 限制

1. 需要满足物理约束（K、B为正）
2. 间接优化可能不如直接预测力矩高效
3. 额外的正则化项增加了训练复杂度
