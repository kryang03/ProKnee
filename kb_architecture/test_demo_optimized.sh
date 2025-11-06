#!/bin/bash
################################################################################
# Test 图片显示优化 - 快速演示脚本
# 展示不同任务类型的优化图片效果
################################################################################

echo "════════════════════════════════════════════════════════════════"
echo "  🎨 Test.py 图片显示优化演示"
echo "════════════════════════════════════════════════════════════════"
echo ""

# 检查模型是否存在
if [ ! -f "models/latest.pth" ]; then
    echo "❌ 错误: 找不到模型文件 models/latest.pth"
    echo "   请先训练模型或指定正确的模型路径"
    exit 1
fi

echo "📋 可用的测试选项："
echo ""
echo "  [1] 测试单个任务 (上楼梯)"
echo "  [2] 测试单个任务 (下楼梯)"  
echo "  [3] 测试过渡任务 (上楼→平地)"
echo "  [4] 批量测试所有任务类型"
echo "  [5] 批量测试并保存图片到logs"
echo "  [0] 退出"
echo ""
read -p "请选择 [0-5]: " choice

case $choice in
    1)
        echo ""
        echo "🎯 测试上楼梯任务..."
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        conda run -n proknee python test.py \
            --model_path models/latest.pth \
            --subject AB10 \
            --trial stairascent.csv
        ;;
    
    2)
        echo ""
        echo "🎯 测试下楼梯任务..."
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        conda run -n proknee python test.py \
            --model_path models/latest.pth \
            --subject AB10 \
            --trial stairdescent.csv
        ;;
    
    3)
        echo ""
        echo "🎯 测试过渡任务 (上楼→平地)..."
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        conda run -n proknee python test.py \
            --model_path models/latest.pth \
            --subject AB10 \
            --trial stairascent-walk.csv
        ;;
    
    4)
        echo ""
        echo "🎯 批量测试所有任务类型..."
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        python test_all_tasks.py \
            --model_path models/latest.pth \
            --subject AB10
        ;;
    
    5)
        echo ""
        echo "🎯 批量测试所有任务类型 (保存图片到logs)..."
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        python test_all_tasks.py \
            --model_path models/latest.pth \
            --subject AB10 \
            --save_figures
        echo ""
        echo "✅ 图片已保存到 logs/ 目录"
        echo "   可以使用以下命令查看:"
        echo "   find logs -name '*.png' -type f -mmin -10"
        ;;
    
    0)
        echo ""
        echo "👋 退出"
        exit 0
        ;;
    
    *)
        echo ""
        echo "❌ 无效选择"
        exit 1
        ;;
esac

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  ✅ 演示完成！"
echo "════════════════════════════════════════════════════════════════"
echo ""
echo "💡 提示："
echo "  - 新的图片显示包含7个子图（原来5个）"
echo "  - 新增: 输入信号显示（膝关节角度和角速度）"
echo "  - 新增: 自动识别任务类型（上楼、下楼、过渡任务等）"
echo "  - 新增: 残差统计信息（均值、标准差、最大值）"
echo "  - 查看完整说明: cat TEST_OPTIMIZATION_GUIDE.md"
echo ""
