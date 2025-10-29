# ProKnee-Parameterization

FiLM Structure for Prosthesis.
这个方法基于我们的膝关节假肢ProKnee，是一种根据地形参数（如楼梯高度）生成 位置控制和阻抗控制参数的方法。
该方法基于FiLM框架，把地形参数作为condition，基于开源数据集{camargo2021}进行训练。

## Dataset Path

path = dataset/STRIDES/{subjects}/{condition}.mat
subjects = {"AB06","AB07"..."AB14"}
condition = {stairascent-walk,stairascent,stairdescent-walk,stairdescent,walk-stairascent}
相当于STRIDES文件夹里有9个不同subjects的文件夹，每个subjects里面有5个不同运动方式的mat文件
