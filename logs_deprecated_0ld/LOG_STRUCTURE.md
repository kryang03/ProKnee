# 日志文件组织结构说明

## 📁 新的日志结构

从现在开始，每次训练运行都会在 `logs/` 目录下创建一个按顺序编号的实验文件夹：

```
logs/
├── exp_001/                    # 第一次实验
│   ├── config.txt              # 实验配置信息
│   ├── train/
│   │   └── train.log           # 训练日志
│   ├── test/
│   │   └── test.log            # 测试日志
│   └── tensorboard/
│       └── tensorboard.log     # TensorBoard 日志
│
├── exp_002/                    # 第二次实验
│   ├── config.txt
│   ├── train/
│   │   └── train.log
│   ├── test/
│   │   └── test.log
│   └── tensorboard/
│       └── tensorboard.log
│
└── exp_003/                    # 第三次实验
    ├── config.txt
    ├── train/
    │   └── train.log
    ├── test/
    │   └── test.log
    └── tensorboard/
        └── tensorboard.log
```

## 🎯 改进优势

### 1. **组织清晰**
- 每个实验独立文件夹
- 按数字顺序编号（exp_001, exp_002...）
- 一目了然地查看实验历史

### 2. **结构规整**
- 每个实验包含3个子目录：
  - `train/`: 训练相关日志
  - `test/`: 测试相关日志
  - `tensorboard/`: TensorBoard 后台运行日志

### 3. **配置记录**
- 每个实验自动生成 `config.txt`
- 记录所有超参数和配置信息
- 便于追溯实验设置

### 4. **易于管理**
- 删除某个实验：直接删除对应文件夹
- 对比实验：查看不同文件夹的 config.txt
- 归档实验：移动或压缩整个文件夹

## 📝 config.txt 示例

每个实验文件夹下的 `config.txt` 包含完整的配置信息：

```
实验编号: exp_001
实验名称: feature_engineering_bs512_lr1e-4_20251101_153045
时间戳: 20251101_153045

数据配置:
  训练集: AB06, AB07, AB08, AB09
  测试集: AB10

超参数:
  批量大小: 512
  基础学习率: 1e-4
  峰值学习率: 5e-4
  训练轮次: 20
  数据线程: 4

编码配置:
  编码方式: feature_engineering
  编码维度: 5

物理约束:
  刚度上限: 50.0
  阻尼上限: 20.0
  负值惩罚: 0.1
  范围约束: 0.01

输出路径:
  模型保存: /path/to/models/feature_engineering_bs512_lr1e-4_20251101_153045.pth
  日志目录: /path/to/logs/exp_001
```

## 🚀 使用方法

### 运行训练（自动创建编号）

```bash
# 使用默认参数
./run_training.sh

# 使用自定义参数
BATCH_SIZE=256 LAMBDA_NEGATIVE=0.5 ./run_training.sh

# 使用位置编码
./run_training_positional.sh
```

每次运行都会：
1. 自动检测已有的实验编号
2. 创建下一个编号的文件夹（如 exp_004）
3. 在该文件夹下创建 train、test、tensorboard 子目录
4. 保存配置信息到 config.txt

### 查看实验日志

```bash
# 查看最新实验
ls -lh logs/exp_*/ | tail -1

# 查看特定实验的训练日志
cat logs/exp_001/train/train.log

# 查看特定实验的配置
cat logs/exp_001/config.txt

# 对比两个实验的配置
diff logs/exp_001/config.txt logs/exp_002/config.txt
```

### 分析实验结果

```bash
# 提取所有实验的最佳验证损失
for exp in logs/exp_*/; do
    echo "$(basename $exp):"
    grep "Best" "$exp/train/train.log" | tail -1
done

# 查看实验趋势
python -c "
import re
import glob

exps = sorted(glob.glob('logs/exp_*/train/train.log'))
for exp in exps:
    with open(exp) as f:
        content = f.read()
        matches = re.findall(r'Epoch \d+/\d+ - Test Loss: ([\d.]+)', content)
        if matches:
            best = min(float(x) for x in matches)
            print(f'{exp.split(\"/\")[1]}: Best Test Loss = {best:.4f}')
"
```

### 管理实验

```bash
# 删除失败的实验
rm -rf logs/exp_003

# 归档旧实验
mkdir -p logs/archive
mv logs/exp_00{1..5} logs/archive/

# 压缩保存
tar -czf logs_backup_$(date +%Y%m%d).tar.gz logs/
```

## 📊 与旧日志的区别

### 旧结构（杂乱）
```
logs/
├── train_20251031_225734.log
├── test_20251031_225734.log
├── tensorboard_20251031_225734.log
├── train_20251031_231404.log
├── test_20251031_231404.log
├── tensorboard_20251031_231404.log
└── ...（所有文件混在一起）
```

**问题**：
- 文件混乱，难以对应
- 需要靠时间戳匹配 train/test/tensorboard
- 没有配置记录
- 难以管理和清理

### 新结构（清晰）
```
logs/
├── exp_001/
│   ├── config.txt
│   ├── train/train.log
│   ├── test/test.log
│   └── tensorboard/tensorboard.log
└── exp_002/
    ├── config.txt
    ├── train/train.log
    ├── test/test.log
    └── tensorboard/tensorboard.log
```

**优势**：
- 文件组织清晰
- 自动编号管理
- 配置完整记录
- 易于批量操作

## 🔧 兼容性

- ✅ 自动检测现有编号，从最大编号+1开始
- ✅ 支持删除中间编号，不会重复使用
- ✅ 两个训练脚本共享相同的编号系统
- ✅ 旧日志文件不受影响（保留在 logs/ 根目录）

## 💡 最佳实践

1. **实验前记录**：在运行前用注释记录实验目的
   ```bash
   # 测试增强正则化的效果
   LAMBDA_NEGATIVE=0.5 ./run_training.sh
   ```

2. **定期清理**：删除明显失败的实验
   ```bash
   # 删除训练损失>100的实验
   for exp in logs/exp_*/; do
       loss=$(grep "Test Loss" "$exp/train/train.log" | tail -1 | grep -oP '[\d.]+$')
       if (( $(echo "$loss > 100" | bc -l) )); then
           echo "Removing $exp (loss=$loss)"
           rm -rf "$exp"
       fi
   done
   ```

3. **导出最佳实验**：保存最好的实验结果
   ```bash
   # 找到最佳实验并复制
   best_exp=$(python find_best_exp.py)  # 自己编写的脚本
   cp -r "logs/$best_exp" "logs/best_experiment"
   ```

4. **版本控制**：在 git 中忽略日志文件
   ```bash
   # .gitignore
   logs/exp_*/
   models/*.pth
   runs/
   ```

## 🎉 总结

新的日志结构让实验管理更加**专业化**和**工程化**，便于：
- 🔍 快速定位和回顾实验
- 📊 批量分析和对比
- 🗂️ 归档和备份
- 🤝 团队协作和分享

祝实验顺利！🚀
