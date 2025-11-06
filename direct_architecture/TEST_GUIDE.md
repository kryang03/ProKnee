# 直接预测架构 - 测试指南

## 📋 测试方式

### 1. 单个试验测试

测试单个试验文件：

```bash
# 使用默认参数（AB16, stairascent.csv）
python test.py --model_path models/direct_stance_moment_best.pth --save_figures

# 指定试验文件
python test.py \
    --model_path models/direct_stance_moment_best.pth \
    --subject AB16 \
    --trial stairdescent.csv \
    --save_figures
```

### 2. 批量测试（推荐）

测试受试者的所有试验文件：

```bash
# 使用shell脚本（推荐）
./scripts/run_batch_test.sh --model_path models/direct_stance_moment_best.pth

# 或直接运行Python脚本
python test_batch.py \
    --model_path models/direct_stance_moment_best.pth \
    --subject AB16
```

批量测试会：
- ✅ 自动扫描受试者的所有试验文件
- ✅ 对每个试验生成结果图片
- ✅ 生成汇总报告（CSV格式）
- ✅ 统计各试验类型的平均性能指标

### 3. 自定义测试

```bash
# 测试不同受试者
./scripts/run_batch_test.sh \
    --model_path models/direct_stance_moment_best.pth \
    --subject AB10

# 使用不同编码方式
python test_batch.py \
    --model_path models/direct_model.pth \
    --encoding_type positional \
    --encoding_dim 10
```

## 📊 输出说明

### 单个试验测试输出

保存路径: `direct_architecture/logs/manual_test/`

生成文件:
- `{subject}_{trial}_direct_{timestamp}.png` - 测试结果图片

图片包含4个子图:
1. 膝关节角度输入
2. 膝关节角速度输入
3. 力矩对比（真值 vs 预测）
4. 残差分析

### 批量测试输出

保存路径: `direct_architecture/logs/batch_test_{timestamp}/`

生成文件:
- `{subject}_{trial}_direct_{timestamp}.png` - 每个试验的结果图片
- `test_report.csv` - 汇总报告

汇总报告包含:
- trial_name: 试验类型
- filename: 文件名
- heights: 楼梯高度列表
- n_samples: 样本数
- rmse, mae, r2, mse: 性能指标

## 🎯 测试AB16的完整流程

AB16有以下试验文件:
- `stairascent.csv` - 上楼梯
- `stairdescent.csv` - 下楼梯

### 快速测试所有任务

```bash
# 一键测试所有任务
cd direct_architecture
./scripts/run_batch_test.sh --model_path models/direct_stance_moment_best.pth
```

测试将自动：
1. 加载模型
2. 扫描AB16的所有CSV文件
3. 对每个文件进行测试
4. 保存所有结果图片
5. 生成性能汇总报告

### 查看结果

```bash
# 查看生成的图片
ls -lh logs/batch_test_*/

# 查看汇总报告
cat logs/batch_test_*/test_report.csv
```

## 🔧 常见问题

### Q: 模型文件在哪里？
A: 训练后的模型保存在 `direct_architecture/models/` 目录下：
- `direct_stance_moment_best.pth` - 最佳模型
- `direct_stance_moment.pth` - 最终模型

### Q: 找不到数据集？
A: 确保 `dataset_csv/STRIDES_processed/AB16/` 目录存在且包含CSV文件。

### Q: 保存路径在哪里？
A: 
- 单次测试: `direct_architecture/logs/manual_test/`
- 批量测试: `direct_architecture/logs/batch_test_{timestamp}/`

### Q: 如何对比不同高度的结果？
A: 使用批量测试，汇总报告会列出每个高度的性能指标。

## 📈 性能基准

预期性能指标（AB16测试集）:
- RMSE: < 5.0 Nm
- MAE: < 3.0 Nm
- R²: > 0.85

如果性能低于基准，可能需要：
1. 检查模型是否完全训练
2. 验证数据预处理是否正确
3. 尝试调整超参数重新训练
