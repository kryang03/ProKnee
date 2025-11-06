"""
直接预测力矩架构 (Direct Moment Prediction Architecture)

该架构通过FiLM网络直接预测膝关节力矩，无需中间的物理参数。

网络输入:
- 主输入: [归一化相位, 膝关节角度, 膝关节角速度]
- 条件输入: 地形编码(楼梯高度)

网络输出:
- 膝关节力矩 (1维)

这是端到端的数据驱动方法。
"""

__version__ = "1.0.0"
__architecture__ = "direct_moment"
