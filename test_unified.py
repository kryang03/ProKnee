#!/usr/bin/env python3
"""
ProKnee-Parameterization 统一测试脚本

支持两种架构:
1. K-B参数架构 (architecture_kb): 测试刚度、阻尼参数预测
2. 直接预测架构 (architecture_direct): 测试力矩直接预测

使用方法:
    # K-B参数架构
    python test_unified.py --architecture kb --model_path models/kb_model.pth --subject AB10
    
    # 直接预测架构
    python test_unified.py --architecture direct --model_path models/direct_model.pth --subject AB10
"""

import argparse
import sys
import os

def parse_args():
    parser = argparse.ArgumentParser(
        description='ProKnee-Parameterization 统一测试脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # 架构选择
    parser.add_argument('--architecture', type=str, required=True,
                        choices=['kb', 'direct'],
                        help='选择架构: kb (K-B参数) 或 direct (直接预测)')
    
    # 模型和测试配置
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型文件路径')
    parser.add_argument('--encoding_type', type=str, default='feature_engineering',
                        choices=['feature_engineering', 'positional'],
                        help='条件编码方式,必须与训练时一致 (默认: feature_engineering)')
    parser.add_argument('--encoding_dim', type=int, default=5,
                        help='编码维度,必须与训练时一致 (默认: 5)')
    
    # 测试数据
    parser.add_argument('--subject', type=str, default='AB10',
                        help='测试受试者 (默认: AB10)')
    parser.add_argument('--trial', type=str, default='stairascent.csv',
                        help='测试试验文件名 (默认: stairascent.csv)')
    
    # 输出配置
    parser.add_argument('--no_plot', action='store_true',
                        help='不显示绘图')
    parser.add_argument('--save_figures', action='store_true',
                        help='保存图片到logs目录而不是显示')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 打印配置
    print("="*80)
    print(f"ProKnee-Parameterization 测试")
    print("="*80)
    print(f"架构类型: {'K-B参数架构' if args.architecture == 'kb' else '直接预测架构'}")
    print(f"模型路径: {args.model_path}")
    print(f"编码方式: {args.encoding_type} (维度: {args.encoding_dim})")
    print(f"测试受试者: {args.subject}")
    print(f"测试试验: {args.trial}")
    print(f"保存图片: {'是' if args.save_figures else '否'}")
    print("="*80 + "\n")
    
    # 导入并执行对应架构的测试
    if args.architecture == 'kb':
        # K-B参数架构测试
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'architecture_kb'))
        import test as kb_test
        
        # 设置参数
        sys.argv = [
            'test.py',
            '--model_path', args.model_path,
            '--encoding_type', args.encoding_type,
            '--encoding_dim', str(args.encoding_dim),
            '--subject', args.subject,
            '--trial', args.trial
        ]
        if args.no_plot:
            sys.argv.append('--no_plot')
        if args.save_figures:
            sys.argv.append('--save_figures')
        
        # 运行K-B测试脚本
        kb_test.main() if hasattr(kb_test, 'main') else exec(open(os.path.join('architecture_kb', 'test.py')).read())
    else:
        # 直接预测架构测试
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'architecture_direct'))
        import test as direct_test
        
        # 设置参数
        sys.argv = [
            'test.py',
            '--model_path', args.model_path,
            '--encoding_type', args.encoding_type,
            '--encoding_dim', str(args.encoding_dim),
            '--subject', args.subject,
            '--trial', args.trial
        ]
        if args.no_plot:
            sys.argv.append('--no_plot')
        if args.save_figures:
            sys.argv.append('--save_figures')
        
        # 运行直接预测测试脚本
        direct_test.main() if hasattr(direct_test, 'main') else exec(open(os.path.join('architecture_direct', 'test.py')).read())

if __name__ == "__main__":
    main()
