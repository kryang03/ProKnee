"""
K-B参数架构 (Impedance Parameters Architecture)

该架构通过预测刚度(K)、阻尼(B)和平衡点力矩(T_eq)参数，
然后使用物理公式计算力矩: T = -(-K*θ + T_eq - B*θ̇)

这是原有的物理模型驱动的方法。
"""

__version__ = "1.0.0"
__architecture__ = "kb_parameters"
