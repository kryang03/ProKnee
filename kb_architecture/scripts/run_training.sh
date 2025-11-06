#!/bin/bash
################################################################################
# ProKnee-Parameterization 训练脚本
# 用途: 启动训练、TensorBoard监控、自动测试
# 作者: Auto-generated
# 日期: 2025-10-31
################################################################################

# ==================== 配置区域 ====================

# 基础配置
CONDA_ENV="proknee"
# 修复: ARCH_DIR指向architecture_kb目录，PROJECT_DIR指向项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="$(cd "${ARCH_DIR}/.." && pwd)"

# 超参数配置
BATCH_SIZE=${BATCH_SIZE:-512}           # 批量大小 (推荐: 256/512/1024)
LEARNING_RATE=${LEARNING_RATE:-1e-4}    # 基础学习率
MAX_LR=${MAX_LR:-5e-4}                   # 峰值学习率
NUM_EPOCHS=${NUM_EPOCHS:-60}             # 训练轮次
NUM_WORKERS=${NUM_WORKERS:-4}            # 数据加载线程数

# 编码方式选择
ENCODING_TYPE=${ENCODING_TYPE:-"feature_engineering"}  # feature_engineering 或 positional
ENCODING_DIM=${ENCODING_DIM:-16}          # 编码维度

# 物理约束参数
K_MAX=${K_MAX:-50.0}                     # 刚度上限
B_MAX=${B_MAX:-20.0}                     # 阻尼上限
LAMBDA_NEGATIVE=${LAMBDA_NEGATIVE:-0.2}  # 负值惩罚系数 (已优化: 0.1→0.2)
LAMBDA_RANGE=${LAMBDA_RANGE:-0.02}       # 范围约束系数 (已优化: 0.01→0.02)
LAMBDA_SMOOTH=${LAMBDA_SMOOTH:-0.001}      # 平滑度损失系数 (默认: 0)

# Early Stopping配置
PATIENCE=${PATIENCE:-25}                  # Early Stopping耐心值 (默认: 25)

# TensorBoard配置
TENSORBOARD_PORT=${TENSORBOARD_PORT:-6006}
TENSORBOARD_LOGDIR="${ARCH_DIR}/runs"

# 输出配置
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
EXPERIMENT_NAME="kb_${ENCODING_TYPE}_bs${BATCH_SIZE}_lr${LEARNING_RATE}_${TIMESTAMP}"
LOG_BASE_DIR="${ARCH_DIR}/logs"
MODEL_SAVE_PATH="${ARCH_DIR}/models/${EXPERIMENT_NAME}.pth"

# ==================== 颜色输出 ====================
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# ==================== 辅助函数 ====================

print_header() {
    echo -e "${CYAN}================================================================================${NC}"
    echo -e "${CYAN}$1${NC}"
    echo -e "${CYAN}================================================================================${NC}"
}

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 获取下一个实验编号
get_next_experiment_number() {
    local log_base_dir="$1"
    local max_num=0
    
    # 查找已存在的实验文件夹 (exp_001, exp_002, ...)
    if [ -d "${log_base_dir}" ]; then
        for dir in "${log_base_dir}"/exp_*; do
            if [ -d "$dir" ]; then
                # 提取编号，忽略非数字后缀
                local dirname=$(basename "$dir")
                local num_str=$(echo "$dirname" | sed 's/exp_\([0-9]\+\).*/\1/')
                # 验证num_str是否为有效数字
                if [[ "$num_str" =~ ^[0-9]+$ ]]; then
                    # 去除前导零并转换为数字
                    num=$((10#$num_str))
                    if [ $num -gt $max_num ]; then
                        max_num=$num
                    fi
                fi
            fi
        done
    fi
    
    # 返回下一个编号 (格式化为3位数字)
    local next_num=$((max_num + 1))
    printf "%03d" $next_num
}

# 获取数据配置信息
get_data_config() {
    conda run -n ${CONDA_ENV} python -c "
import ast
import re
with open('${ARCH_DIR}/train.py', 'r', encoding='utf-8') as f:
    content = f.read()
# 提取TRAIN_SUBJECTS
train_match = re.search(r'TRAIN_SUBJECTS\s*=\s*(\[.*?\])', content, re.DOTALL)
if train_match:
    train_list = ast.literal_eval(train_match.group(1))
    print('TRAIN_SUBJECTS=\"' + ', '.join(train_list) + '\"')
# 提取TEST_SUBJECTS  
test_match = re.search(r'TEST_SUBJECTS\s*=\s*(\[.*?\])', content, re.DOTALL)
if test_match:
    test_list = ast.literal_eval(test_match.group(1))
    print('TEST_SUBJECTS=\"' + ', '.join(test_list) + '\"')
" 2>/dev/null
}

# 创建实验目录
create_experiment_directory() {
    local exp_num=$(get_next_experiment_number "${LOG_BASE_DIR}")
    EXP_DIR="${LOG_BASE_DIR}/exp_${exp_num}"
    
    print_info "创建实验目录: exp_${exp_num}"
    mkdir -p "${EXP_DIR}"
    
    # 创建子目录
    mkdir -p "${EXP_DIR}/train"
    mkdir -p "${EXP_DIR}/test"
    mkdir -p "${EXP_DIR}/tensorboard"
    
    # 设置日志路径
    TRAIN_LOG="${EXP_DIR}/train/train.log"
    TEST_LOG="${EXP_DIR}/test/test.log"
    TENSORBOARD_LOG="${EXP_DIR}/tensorboard/tensorboard.log"
    
    # 获取数据配置
    eval $(get_data_config)
    
    # 保存实验配置到文件
    cat > "${EXP_DIR}/config.txt" << EOF
BATCH_SIZE=${BATCH_SIZE} LEARNING_RATE=${LEARNING_RATE} MAX_LR=${MAX_LR} NUM_EPOCHS=${NUM_EPOCHS} NUM_WORKERS=${NUM_WORKERS} ENCODING_TYPE=${ENCODING_TYPE} ENCODING_DIM=${ENCODING_DIM} K_MAX=${K_MAX} B_MAX=${B_MAX} LAMBDA_NEGATIVE=${LAMBDA_NEGATIVE} LAMBDA_RANGE=${LAMBDA_RANGE} LAMBDA_SMOOTH=${LAMBDA_SMOOTH} PATIENCE=${PATIENCE} ./scripts/run_training.sh

实验编号: exp_${exp_num}
实验名称: ${EXPERIMENT_NAME}
时间戳: ${TIMESTAMP}

数据配置:
  训练集: ${TRAIN_SUBJECTS}
  测试集: ${TEST_SUBJECTS}

超参数:
  批量大小: ${BATCH_SIZE}
  基础学习率: ${LEARNING_RATE}
  峰值学习率: ${MAX_LR}
  训练轮次: ${NUM_EPOCHS}
  数据线程: ${NUM_WORKERS}

编码配置:
    编码方式: ${ENCODING_TYPE}
    编码维度: ${ENCODING_DIM}
$(if [ "${ENCODING_TYPE}" = "positional" ]; then echo "  ✨ Positional Encoding模式已启用 (正弦/余弦多频率特征)"; fi)

物理约束:
  刚度上限: ${K_MAX}
  阻尼上限: ${B_MAX}
  负值惩罚: ${LAMBDA_NEGATIVE}
  范围约束: ${LAMBDA_RANGE}
  平滑度系数: ${LAMBDA_SMOOTH}

Early Stopping:
  耐心值: ${PATIENCE}

输出路径:
  模型保存: ${MODEL_SAVE_PATH}
  日志目录: ${EXP_DIR}

测试指令:
  批量测试所有任务:
    python test_all_tasks.py \\
      --model_path "${MODEL_SAVE_PATH}" \\
      --subject AB10 \\
      --encoding_type ${ENCODING_TYPE} \\
      --encoding_dim ${ENCODING_DIM} \\
      --save_dir "${EXP_DIR}/test_results" \\
      --dataset_root "dataset_csv"
EOF
    
    print_success "实验目录创建完成: ${EXP_DIR}"
}

# 检查conda环境
check_conda_env() {
    print_info "检查conda环境: ${CONDA_ENV}"
    if ! conda env list | grep -q "^${CONDA_ENV} "; then
        print_error "Conda环境 '${CONDA_ENV}' 不存在!"
        print_info "请先运行: conda env create -f environment.yml"
        exit 1
    fi
    print_success "Conda环境检查通过"
}

# 创建必要目录
create_directories() {
    print_info "创建必要目录..."
    mkdir -p "${LOG_BASE_DIR}"
    mkdir -p "${PROJECT_DIR}/models"
    mkdir -p "${PROJECT_DIR}/runs"
    print_success "目录创建完成"
    
    # 创建实验专用目录
    create_experiment_directory
}

# 显示配置信息
show_config() {
    print_header "训练配置信息"
    echo -e "${MAGENTA}实验名称:${NC} ${EXPERIMENT_NAME}"
    echo ""
    
    # 动态获取数据配置信息
    echo -e "${MAGENTA}数据配置:${NC}"
    # 获取数据配置
    eval $(get_data_config)
    echo "  训练集: ${TRAIN_SUBJECTS}"
    echo "  测试集: ${TEST_SUBJECTS}"
    
    echo ""
    echo -e "${MAGENTA}超参数:${NC}"
    echo "  批量大小 (batch_size): ${BATCH_SIZE}"
    echo "  基础学习率 (learning_rate): ${LEARNING_RATE}"
    echo "  峰值学习率 (max_lr): ${MAX_LR}"
    echo "  训练轮次 (num_epochs): ${NUM_EPOCHS}"
    echo "  数据线程 (num_workers): ${NUM_WORKERS}"
    echo ""
    echo -e "${MAGENTA}编码配置:${NC}"
    echo "  编码方式: ${ENCODING_TYPE}"
    echo "  编码维度: ${ENCODING_DIM}"
    if [ "${ENCODING_TYPE}" = "positional" ]; then
        echo -e "${GREEN}🎯 编码模式: Positional Encoding (位置编码)${NC}"
        echo -e "${GREEN}   - 类似Transformer的正弦/余弦编码${NC}"
        echo -e "${GREEN}   - 多频率自动学习特征${NC}"
        echo -e "${GREEN}   - 适合捕获复杂模式${NC}"
    fi
    echo ""
    echo -e "${MAGENTA}物理约束:${NC}"
    echo "  刚度上限 (K_max): ${K_MAX}"
    echo "  阻尼上限 (B_max): ${B_MAX}"
    echo "  负值惩罚 (lambda_negative): ${LAMBDA_NEGATIVE}"
    echo "  范围约束 (lambda_range): ${LAMBDA_RANGE}"
    echo "  平滑度系数 (lambda_smooth): ${LAMBDA_SMOOTH}"
    echo ""
    echo -e "${MAGENTA}Early Stopping:${NC}"
    echo "  耐心值 (patience): ${PATIENCE}"
    echo ""
    echo -e "${MAGENTA}输出路径:${NC}"
    echo "  实验目录: ${EXP_DIR}"
    echo "  模型保存: ${MODEL_SAVE_PATH}"
    echo "  TensorBoard: http://localhost:${TENSORBOARD_PORT}"
    print_header ""
}

# 启动TensorBoard
start_tensorboard() {
    print_info "启动TensorBoard..."
    
    # 检查端口是否被占用
    if lsof -Pi :${TENSORBOARD_PORT} -sTCP:LISTEN -t >/dev/null 2>&1; then
        print_warning "端口 ${TENSORBOARD_PORT} 已被占用，尝试关闭旧进程..."
        pkill -f "tensorboard.*${TENSORBOARD_PORT}" 2>/dev/null
        sleep 2
    fi
    
    # 启动TensorBoard (后台运行)
    conda run -n ${CONDA_ENV} tensorboard --logdir="${TENSORBOARD_LOGDIR}" --port=${TENSORBOARD_PORT} \
        --bind_all > "${TENSORBOARD_LOG}" 2>&1 &
    TENSORBOARD_PID=$!
    
    # 等待TensorBoard启动
    sleep 3
    
    if kill -0 ${TENSORBOARD_PID} 2>/dev/null; then
        print_success "TensorBoard已启动 (PID: ${TENSORBOARD_PID})"
        print_info "访问地址: ${GREEN}http://localhost:${TENSORBOARD_PORT}${NC}"
    else
        print_warning "TensorBoard启动失败，但训练将继续"
        TENSORBOARD_PID=""
    fi
}

# 开始训练
start_training() {
    if [ "${ENCODING_TYPE}" = "positional" ]; then
        print_header "开始训练 - Positional Encoding"
        print_info "使用 ${GREEN}Positional Encoding${NC} 进行训练..."
    else
        print_header "开始训练"
    fi
    print_info "训练日志: ${TRAIN_LOG}"
    print_info "开始训练... (按 Ctrl+C 可中断)"
    echo ""
    
    # 运行训练脚本 - 切换到架构目录
    cd "${ARCH_DIR}" && conda run -n ${CONDA_ENV} python train.py \
        --batch_size ${BATCH_SIZE} \
        --learning_rate ${LEARNING_RATE} \
        --max_lr ${MAX_LR} \
        --num_epochs ${NUM_EPOCHS} \
        --num_workers ${NUM_WORKERS} \
        --encoding_type ${ENCODING_TYPE} \
        --encoding_dim ${ENCODING_DIM} \
        --k_max ${K_MAX} \
        --b_max ${B_MAX} \
        --lambda_negative ${LAMBDA_NEGATIVE} \
        --lambda_range ${LAMBDA_RANGE} \
        --lambda_smooth ${LAMBDA_SMOOTH} \
        --patience ${PATIENCE} \
        --model_save_path "${MODEL_SAVE_PATH}" \
        --tensorboard_dir "${TENSORBOARD_LOGDIR}" \
        2>&1 | tee "${TRAIN_LOG}"
    cd "${PROJECT_DIR}"
    
    TRAIN_EXIT_CODE=${PIPESTATUS[0]}
    
    if [ ${TRAIN_EXIT_CODE} -eq 0 ]; then
        print_success "训练完成!"
        return 0
    else
        print_error "训练失败 (退出码: ${TRAIN_EXIT_CODE})"
        return 1
    fi
}

# 运行测试
run_test() {
    print_header "运行测试"
    
    if [ ! -f "${MODEL_SAVE_PATH}" ]; then
        print_error "模型文件不存在: ${MODEL_SAVE_PATH}"
        return 1
    fi
    
    print_info "测试日志: ${TEST_LOG}"
    
    # 运行测试脚本并保存图片到logs目录
    print_info "运行测试脚本..."
    cd "${ARCH_DIR}" && conda run -n ${CONDA_ENV} python test.py \
        --model_path "${MODEL_SAVE_PATH}" \
        --encoding_type ${ENCODING_TYPE} \
        --encoding_dim ${ENCODING_DIM} \
        --subject AB10 \
        --trial stairascent.csv \
        --save_figures \
        2>&1 | tee "${TEST_LOG}"
    cd "${PROJECT_DIR}"
    
    TEST_EXIT_CODE=${PIPESTATUS[0]}
    
    if [ ${TEST_EXIT_CODE} -eq 0 ]; then
        print_success "测试完成!"
        return 0
    else
        print_error "测试失败 (退出码: ${TEST_EXIT_CODE})"
        return 1
    fi
}

# 清理函数
cleanup() {
    echo ""
    print_header "清理资源"
    
    # 关闭TensorBoard
    if [ ! -z "${TENSORBOARD_PID}" ] && kill -0 ${TENSORBOARD_PID} 2>/dev/null; then
        print_info "关闭TensorBoard (PID: ${TENSORBOARD_PID})..."
        kill ${TENSORBOARD_PID} 2>/dev/null
        sleep 1
    fi
    
    print_success "清理完成"
}

# ==================== 主程序 ====================

main() {
    # 设置错误处理
    trap cleanup EXIT INT TERM
    
    # 进入项目目录
    cd "${PROJECT_DIR}" || exit 1
    
    # 显示欢迎信息
    print_header "ProKnee-Parameterization 训练系统 - K-B参数架构"
    
    # 执行检查
    check_conda_env
    create_directories
    
    # 显示配置
    show_config
    
    # 确认开始
    echo -e "${YELLOW}按 Enter 键开始训练，或按 Ctrl+C 取消...${NC}"
    # 使用trap来处理中断信号
    interrupted=false
    trap 'interrupted=true' INT
    
    # 读取输入，但允许中断
    if read -t 0.1 -r; then
        # 如果有输入，直接继续
        :
    else
        # 等待用户输入或中断
        while ! $interrupted; do
            if read -t 0.1 -r; then
                break
            fi
        done
    fi
    
    # 恢复默认的中断处理
    trap - INT
    
    if $interrupted; then
        echo ""
        print_info "训练已取消"
        exit 0
    fi
    
    # 启动TensorBoard
    start_tensorboard
    
    # 开始训练
    if start_training; then
        echo ""
        # 训练成功后运行测试
        run_test
    else
        print_error "由于训练失败，跳过测试"
        exit 1
    fi
    
    # 显示总结
    echo ""
    print_header "训练总结"
    print_info "实验编号: $(basename ${EXP_DIR})"
    print_info "实验名称: ${EXPERIMENT_NAME}"
    print_info "实验目录: ${EXP_DIR}"
    print_info "模型文件: ${MODEL_SAVE_PATH}"
    print_info "训练日志: ${TRAIN_LOG}"
    print_info "测试日志: ${TEST_LOG}"
    print_info "配置文件: ${EXP_DIR}/config.txt"
    
    if [ ! -z "${TENSORBOARD_PID}" ]; then
        print_warning "TensorBoard仍在运行，请手动访问查看结果"
        print_info "访问地址: http://localhost:${TENSORBOARD_PORT}"
        print_info "关闭命令: pkill -f 'tensorboard.*${TENSORBOARD_PORT}'"
    fi
    
    print_success "全部完成! 🎉"
}

# 运行主程序
main "$@"
