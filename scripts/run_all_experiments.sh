#!/bin/bash
################################################################################
# ProKnee-Parameterization 批量实验运行脚本
# 用途: 一次性运行实验1-9
# 使用方法: ./scripts/run_all_experiments.sh
################################################################################

# 颜色输出
GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo -e "${CYAN}╔════════════════════════════════════════════════════════════════════════════╗${NC}"
echo -e "${CYAN}║              ProKnee-Parameterization 批量实验运行器                        ║${NC}"
echo -e "${CYAN}║                        实验 1-9 顺序执行                                    ║${NC}"
echo -e "${CYAN}╚════════════════════════════════════════════════════════════════════════════╝${NC}"
echo ""

# 记录开始时间
START_TIME=$(date +%s)
START_DATETIME=$(date '+%Y-%m-%d %H:%M:%S')

echo -e "${GREEN}🚀 批量实验开始时间: ${START_DATETIME}${NC}"
echo ""

# 实验列表
EXPERIMENTS=(1 2 3 4 5 6 7 8 9)

# 成功和失败计数
SUCCESS_COUNT=0
FAILED_COUNT=0
FAILED_EXPERIMENTS=()

# 循环运行每个实验
for EXP_NUM in "${EXPERIMENTS[@]}"; do
    echo ""
    echo -e "${CYAN}════════════════════════════════════════════════════════════════════════════${NC}"
    echo -e "${CYAN}开始运行实验 ${EXP_NUM}/9${NC}"
    echo -e "${CYAN}════════════════════════════════════════════════════════════════════════════${NC}"
    
    EXP_START_TIME=$(date +%s)
    
    # 运行实验
    ${SCRIPT_DIR}/experiments.sh ${EXP_NUM}
    EXIT_CODE=$?
    
    EXP_END_TIME=$(date +%s)
    EXP_DURATION=$((EXP_END_TIME - EXP_START_TIME))
    EXP_DURATION_MIN=$((EXP_DURATION / 60))
    EXP_DURATION_SEC=$((EXP_DURATION % 60))
    
    # 检查是否成功
    if [ $EXIT_CODE -eq 0 ]; then
        echo -e "${GREEN}✅ 实验 ${EXP_NUM} 完成成功！ (耗时: ${EXP_DURATION_MIN}分${EXP_DURATION_SEC}秒)${NC}"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    else
        echo -e "${RED}❌ 实验 ${EXP_NUM} 失败！ (退出码: ${EXIT_CODE})${NC}"
        FAILED_COUNT=$((FAILED_COUNT + 1))
        FAILED_EXPERIMENTS+=("${EXP_NUM}")
    fi
    
    echo -e "${CYAN}════════════════════════════════════════════════════════════════════════════${NC}"
    
    # 如果不是最后一个实验，等待一小段时间
    if [ ${EXP_NUM} -ne 9 ]; then
        echo ""
        echo -e "${YELLOW}⏸️  等待 5 秒后继续下一个实验...${NC}"
        sleep 5
    fi
done

# 记录结束时间
END_TIME=$(date +%s)
END_DATETIME=$(date '+%Y-%m-%d %H:%M:%S')
TOTAL_DURATION=$((END_TIME - START_TIME))
TOTAL_HOURS=$((TOTAL_DURATION / 3600))
TOTAL_MINUTES=$(((TOTAL_DURATION % 3600) / 60))
TOTAL_SECONDS=$((TOTAL_DURATION % 60))

# 输出最终总结
echo ""
echo ""
echo -e "${CYAN}╔════════════════════════════════════════════════════════════════════════════╗${NC}"
echo -e "${CYAN}║                           批量实验运行完成                                  ║${NC}"
echo -e "${CYAN}╚════════════════════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "${GREEN}📊 实验统计:${NC}"
echo -e "  总实验数: 9"
echo -e "  ${GREEN}✅ 成功: ${SUCCESS_COUNT}${NC}"
echo -e "  ${RED}❌ 失败: ${FAILED_COUNT}${NC}"
echo ""

if [ ${FAILED_COUNT} -gt 0 ]; then
    echo -e "${RED}失败的实验编号:${NC}"
    for FAILED_EXP in "${FAILED_EXPERIMENTS[@]}"; do
        echo -e "  - 实验 ${FAILED_EXP}"
    done
    echo ""
fi

echo -e "${CYAN}⏱️  时间统计:${NC}"
echo -e "  开始时间: ${START_DATETIME}"
echo -e "  结束时间: ${END_DATETIME}"
echo -e "  总耗时: ${TOTAL_HOURS}小时 ${TOTAL_MINUTES}分钟 ${TOTAL_SECONDS}秒"
echo ""

echo -e "${CYAN}📁 结果位置:${NC}"
echo -e "  实验日志: ${PROJECT_DIR}/logs/exp_*"
echo -e "  模型文件: ${PROJECT_DIR}/models/"
echo ""

echo -e "${YELLOW}💡 下一步建议:${NC}"
echo -e "  1. 查看 TensorBoard 对比所有实验:"
echo -e "     tensorboard --logdir=${PROJECT_DIR}/logs --port=6006"
echo ""
echo -e "  2. 查看实验配置:"
echo -e "     cat ${PROJECT_DIR}/logs/exp_*/config.txt"
echo ""
echo -e "  3. 对比测试结果:"
echo -e "     grep 'Test Loss' ${PROJECT_DIR}/logs/exp_*/test/test.log"
echo ""

if [ ${FAILED_COUNT} -eq 0 ]; then
    echo -e "${GREEN}🎉 所有实验全部成功完成！${NC}"
    exit 0
else
    echo -e "${RED}⚠️  有 ${FAILED_COUNT} 个实验失败，请检查日志${NC}"
    exit 1
fi
