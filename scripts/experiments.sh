#!/bin/bash
################################################################################
# ProKnee-Parameterization 实验配置文件
# 用途: 预定义多组实验参数，用于快速启动训练
# 使用方法: ./scripts/experiments.sh <experiment_number>
# 示例: ./scripts/experiments.sh 1
################################################################################

# 获取实验编号参数
EXPERIMENT_NUM=${1:-1}

# 颜色输出
GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${CYAN}================================================================================${NC}"
echo -e "${CYAN}ProKnee-Parameterization 实验启动器${NC}"
echo -e "${CYAN}================================================================================${NC}"

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ==================== 实验配置定义 ====================

case ${EXPERIMENT_NUM} in

    1)
        echo -e "${GREEN}🧪 实验1: 基线实验 (无平滑度损失)${NC}"
        echo "目标: 验证基础训练流程和数据质量"
        echo "特点: 使用默认物理约束，不加平滑度正则化"
        
        export BATCH_SIZE=512
        export LEARNING_RATE=1e-4
        export MAX_LR=5e-4
        export NUM_EPOCHS=60
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=50.0
        export B_MAX=20.0
        export LAMBDA_NEGATIVE=0.2
        export LAMBDA_RANGE=0.02
        export LAMBDA_SMOOTH=0.0      # 不使用平滑度损失
        export PATIENCE=25
        ;;

    2)
        echo -e "${GREEN}🧪 实验2: 启用弱平滑度约束${NC}"
        echo "目标: 测试平滑度损失对K/B曲线的影响"
        echo "特点: λ_smooth=0.001，温和的平滑度约束"
        
        export BATCH_SIZE=512
        export LEARNING_RATE=1e-4
        export MAX_LR=5e-4
        export NUM_EPOCHS=60
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=50.0
        export B_MAX=20.0
        export LAMBDA_NEGATIVE=0.2
        export LAMBDA_RANGE=0.02
        export LAMBDA_SMOOTH=0.001    # 弱平滑度约束
        export PATIENCE=25
        ;;

    3)
        echo -e "${GREEN}🧪 实验3: 中等平滑度约束${NC}"
        echo "目标: 增强平滑度约束，观察K/B曲线是否更平滑"
        echo "特点: λ_smooth=0.005，中等强度平滑度约束"
        
        export BATCH_SIZE=512
        export LEARNING_RATE=1e-4
        export MAX_LR=5e-4
        export NUM_EPOCHS=60
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=50.0
        export B_MAX=20.0
        export LAMBDA_NEGATIVE=0.2
        export LAMBDA_RANGE=0.02
        export LAMBDA_SMOOTH=0.005    # 中等平滑度约束
        export PATIENCE=25
        ;;

    4)
        echo -e "${GREEN}🧪 实验4: 强平滑度约束${NC}"
        echo "目标: 验证强平滑度约束是否会过度约束导致欠拟合"
        echo "特点: λ_smooth=0.01，强平滑度约束"
        
        export BATCH_SIZE=512
        export LEARNING_RATE=1e-4
        export MAX_LR=5e-4
        export NUM_EPOCHS=60
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=50.0
        export B_MAX=20.0
        export LAMBDA_NEGATIVE=0.2
        export LAMBDA_RANGE=0.02
        export LAMBDA_SMOOTH=0.01     # 强平滑度约束
        export PATIENCE=25
        ;;

    5)
        echo -e "${GREEN}🧪 实验5: 大批量训练${NC}"
        echo "目标: 测试更大batch_size对收敛速度和稳定性的影响"
        echo "特点: batch_size=1024 (8 cycles)，弱平滑度约束"
        
        export BATCH_SIZE=1024         # 8个cycles
        export LEARNING_RATE=1e-4
        export MAX_LR=5e-4
        export NUM_EPOCHS=60
        export NUM_WORKERS=6
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=50.0
        export B_MAX=20.0
        export LAMBDA_NEGATIVE=0.2
        export LAMBDA_RANGE=0.02
        export LAMBDA_SMOOTH=0.001
        export PATIENCE=25
        ;;

    6)
        echo -e "${GREEN}🧪 实验6: 小批量训练${NC}"
        echo "目标: 测试小batch_size是否能提供更好的泛化能力"
        echo "特点: batch_size=256 (2 cycles)，中等平滑度约束"
        
        export BATCH_SIZE=256          # 2个cycles
        export LEARNING_RATE=1e-4
        export MAX_LR=5e-4
        export NUM_EPOCHS=80           # 小batch需要更多epochs
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=50.0
        export B_MAX=20.0
        export LAMBDA_NEGATIVE=0.2
        export LAMBDA_RANGE=0.02
        export LAMBDA_SMOOTH=0.005
        export PATIENCE=30
        ;;

    7)
        echo -e "${GREEN}🧪 实验7: 高学习率实验${NC}"
        echo "目标: 测试更高学习率是否能加速收敛"
        echo "特点: max_lr=1e-3，可能需要更强正则化"
        
        export BATCH_SIZE=512
        export LEARNING_RATE=2e-4
        export MAX_LR=1e-3             # 更高的峰值学习率
        export NUM_EPOCHS=50
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=50.0
        export B_MAX=20.0
        export LAMBDA_NEGATIVE=0.3     # 增强负值惩罚
        export LAMBDA_RANGE=0.03       # 增强范围约束
        export LAMBDA_SMOOTH=0.002
        export PATIENCE=20
        ;;

    8)
        echo -e "${GREEN}🧪 实验8: 保守学习率实验${NC}"
        echo "目标: 使用更小学习率获得更稳定的训练"
        echo "特点: max_lr=2.5e-4，长时间训练"
        
        export BATCH_SIZE=512
        export LEARNING_RATE=5e-5
        export MAX_LR=2.5e-4           # 更低的峰值学习率
        export NUM_EPOCHS=80           # 更多epochs
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=50.0
        export B_MAX=20.0
        export LAMBDA_NEGATIVE=0.2
        export LAMBDA_RANGE=0.02
        export LAMBDA_SMOOTH=0.003
        export PATIENCE=35
        ;;

    9)
        echo -e "${GREEN}🧪 实验9: 扩大物理范围${NC}"
        echo "目标: 测试更大的K/B上限是否能提升拟合能力"
        echo "特点: K_max=100.0, B_max=40.0"
        
        export BATCH_SIZE=512
        export LEARNING_RATE=1e-4
        export MAX_LR=5e-4
        export NUM_EPOCHS=60
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=100.0             # 扩大刚度上限
        export B_MAX=40.0              # 扩大阻尼上限
        export LAMBDA_NEGATIVE=0.2
        export LAMBDA_RANGE=0.01       # 减弱范围约束
        export LAMBDA_SMOOTH=0.002
        export PATIENCE=25
        ;;

    10)
        echo -e "${GREEN}🧪 实验10: 最优组合实验${NC}"
        echo "目标: 综合前9个实验的最优超参数"
        echo "特点: 根据前期实验结果调整的最优配置"
        
        export BATCH_SIZE=512
        export LEARNING_RATE=1e-4
        export MAX_LR=5e-4
        export NUM_EPOCHS=70
        export NUM_WORKERS=4
        export ENCODING_TYPE="feature_engineering"
        export ENCODING_DIM=16
        export K_MAX=60.0              # 适中的上限
        export B_MAX=25.0
        export LAMBDA_NEGATIVE=0.25    # 平衡的正则化
        export LAMBDA_RANGE=0.02
        export LAMBDA_SMOOTH=0.003     # 适中的平滑度
        export PATIENCE=30
        ;;

    *)
        echo -e "${YELLOW}⚠️  未知的实验编号: ${EXPERIMENT_NUM}${NC}"
        echo ""
        echo "可用的实验编号:"
        echo "  1  - 基线实验 (无平滑度损失)"
        echo "  2  - 启用弱平滑度约束 (λ=0.001)"
        echo "  3  - 中等平滑度约束 (λ=0.005)"
        echo "  4  - 强平滑度约束 (λ=0.01)"
        echo "  5  - 大批量训练 (batch=1024)"
        echo "  6  - 小批量训练 (batch=256)"
        echo "  7  - 高学习率实验 (max_lr=1e-3)"
        echo "  8  - 保守学习率实验 (max_lr=2.5e-4)"
        echo "  9  - 扩大物理范围 (K_max=100, B_max=40)"
        echo "  10 - 最优组合实验"
        echo ""
        echo "使用方法: ./scripts/experiments.sh <实验编号>"
        exit 1
        ;;
esac

# ==================== 显示配置信息 ====================
echo ""
echo -e "${CYAN}实验参数配置:${NC}"
echo "  BATCH_SIZE        = ${BATCH_SIZE}"
echo "  LEARNING_RATE     = ${LEARNING_RATE}"
echo "  MAX_LR            = ${MAX_LR}"
echo "  NUM_EPOCHS        = ${NUM_EPOCHS}"
echo "  NUM_WORKERS       = ${NUM_WORKERS}"
echo "  ENCODING_TYPE     = ${ENCODING_TYPE}"
echo "  ENCODING_DIM      = ${ENCODING_DIM}"
echo "  K_MAX             = ${K_MAX}"
echo "  B_MAX             = ${B_MAX}"
echo "  LAMBDA_NEGATIVE   = ${LAMBDA_NEGATIVE}"
echo "  LAMBDA_RANGE      = ${LAMBDA_RANGE}"
echo "  LAMBDA_SMOOTH     = ${LAMBDA_SMOOTH}"
echo "  PATIENCE          = ${PATIENCE}"
echo ""

# ==================== 启动训练 ====================
echo -e "${GREEN}🚀 启动训练...${NC}"
echo ""

# 调用run_training.sh脚本
${SCRIPT_DIR}/run_training.sh