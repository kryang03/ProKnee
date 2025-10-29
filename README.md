# ProKnee-Parameterization

FiLM Structure for Prosthesis.
这个方法基于我们的膝关节假肢ProKnee，是一种根据地形参数（如楼梯高度）生成 位置控制和阻抗控制参数的方法。
该方法基于FiLM框架，把地形参数作为condition，基于开源数据集{camargo2021}进行训练。

## Dataset Path

**csv**
path = dataset/{type}/{subjects}/{condition}.csv
type = {STRIDES,STRIDES_processed}
subjects = {"AB06","AB07"..."AB14"}
condition = {stairascent-walk,stairascent,stairdescent-walk,stairdescent,walk-stairascent}
相当于 type 文件夹里有9个不同subjects的文件夹，每个subjects里面有5个不同运动方式的mat文件。

STRIDES 文件夹里的数据是每个步态周期归一化的，STRIDES_processed是针对stance和swing归一化的。

需要注意的是所有数据都是基于 右腿 进行的，包括步态周期的起点也是右腿heelstrike时刻。

Toeoff部分也是一个周期性从0增长到100的数据，其从99切换到0.几（不是整数，不会有正好的0或100）的时刻代表右腿toeoff时刻
