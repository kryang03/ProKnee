import torch
import torch.nn as nn
from .film_layer import FiLMLayer

class FiLMGenerator(nn.Module):
    """
    Generates FiLM parameters (gamma and beta) from a conditioning input.
    改进: 使用更深的网络结构处理增强后的条件输入（5维），添加 Dropout 和 SiLU 激活函数
    """
    def __init__(self, condition_dim, num_film_layers, feature_dims, dropout_rate=0.1):
        """
        Args:
            condition_dim (int): Dimensionality of the conditioning vector (现在是5维特征工程后的输入).
            num_film_layers (int): The number of FiLM layers in the main network.
            feature_dims (list of int): A list of channel dimensions for each FiLM layer.
            dropout_rate (float): Dropout rate for regularization.
        """
        super().__init__()
        self.num_film_layers = num_film_layers
        self.feature_dims = feature_dims
        
        # The total number of parameters to be generated. For each FiLM layer,
        # we need a gamma and a beta for each feature channel.
        total_params = sum(feature_dims) * 2
        
        # 改进的生成器架构: 逐步扩展以更好地利用5维输入，添加 Dropout 和 SiLU
        self.generator = nn.Sequential(
            nn.Linear(condition_dim, 32),      # 5 -> 32
            nn.LayerNorm(32),                  # 添加归一化提高稳定性
            nn.SiLU(),                         # 替换 ReLU 为 SiLU
            nn.Dropout(dropout_rate),          # 添加 Dropout
            nn.Linear(32, 64),                 # 32 -> 64
            nn.LayerNorm(64),
            nn.SiLU(),                         # 替换 ReLU 为 SiLU
            nn.Dropout(dropout_rate),          # 添加 Dropout
            nn.Linear(64, 128),                # 64 -> 128
            nn.LayerNorm(128),
            nn.SiLU(),                         # 替换 ReLU 为 SiLU
            nn.Dropout(dropout_rate),          # 添加 Dropout
            nn.Linear(128, total_params)       # 128 -> 768
        )

    def forward(self, condition):
        """
        Args:
            condition (torch.Tensor): The conditioning input. Shape (batch_size, condition_dim).

        Returns:
            list of tuples: A list of (gamma, beta) tensors for each FiLM layer.
        """
        params = self.generator(condition)
        
        gammas = []
        betas = []
        current_pos = 0
        for dim in self.feature_dims:
            # Extract gamma for the current layer
            gamma = params[:, current_pos : current_pos + dim]
            gammas.append(gamma)
            current_pos += dim
            
            # Extract beta for the current layer
            beta = params[:, current_pos : current_pos + dim]
            betas.append(beta)
            current_pos += dim
            
        return gammas, betas


class MainNetworkDirect(nn.Module):
    """
    直接预测力矩的主网络 (Direct Moment Prediction)
    
    与K-B参数架构的区别:
    - 输出维度为1 (直接输出力矩)，而非3个参数 (K, B, T_eq)
    - 不需要物理公式计算，网络直接学习状态到力矩的映射
    - 使用残差连接和SiLU激活函数提升表达能力
    """

    def __init__(self, input_dim, output_dim, film_feature_dims, dropout_rate=0.1):
        """
        Args:
            input_dim (int): 主网络输入维度 [相位, 角度, 角速度] = 3
            output_dim (int): 输出维度 = 1 (直接输出力矩)
            film_feature_dims (list): FiLM层的特征维度列表
            dropout_rate (float): Dropout比率
        """
        super().__init__()
        self.film_feature_dims = film_feature_dims
        
        # --- Block 1 (3 -> 64) ---
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, film_feature_dims[0]),
            nn.LayerNorm(film_feature_dims[0]),
            nn.SiLU(),
            nn.Dropout(dropout_rate)
        )
        self.film1 = FiLMLayer()
        # 快捷连接: 3 -> 64
        self.shortcut1 = nn.Linear(input_dim, film_feature_dims[0])

        # --- Block 2 (64 -> 128) ---
        self.block2 = nn.Sequential(
            nn.Linear(film_feature_dims[0], film_feature_dims[1]),
            nn.LayerNorm(film_feature_dims[1]),
            nn.SiLU(),
            nn.Dropout(dropout_rate)
        )
        self.film2 = FiLMLayer()
        # 快捷连接: 64 -> 128
        self.shortcut2 = nn.Linear(film_feature_dims[0], film_feature_dims[1])

        # --- Block 3 (128 -> 128) ---
        self.block3 = nn.Sequential(
            nn.Linear(film_feature_dims[1], film_feature_dims[2]),
            nn.LayerNorm(film_feature_dims[2]),
            nn.SiLU(),
            nn.Dropout(dropout_rate)
        )
        self.film3 = FiLMLayer()
        # 快捷连接: 128 -> 128
        self.shortcut3 = nn.Linear(film_feature_dims[1], film_feature_dims[2])

        # --- Block 4 (128 -> 64) ---
        self.block4 = nn.Sequential(
            nn.Linear(film_feature_dims[2], film_feature_dims[3]),
            nn.LayerNorm(film_feature_dims[3]),
            nn.SiLU(),
            nn.Dropout(dropout_rate)
        )
        self.film4 = FiLMLayer()
        # 快捷连接: 128 -> 64
        self.shortcut4 = nn.Linear(film_feature_dims[2], film_feature_dims[3])

        # Output head - 直接输出1维力矩
        self.output_head = nn.Linear(film_feature_dims[3], output_dim)
        
        # 初始化输出偏置为0，让网络从零附近开始学习
        self._init_output_bias()
        
    def _init_output_bias(self):
        """初始化输出层偏置"""
        with torch.no_grad():
            self.output_head.bias[0] = 0.0  # 力矩从0开始

    def forward(self, x, gammas, betas):
        """
        前向传播
        
        Args:
            x: 主网络输入 (batch_size, 3) - [相位, 角度, 角速度]
            gammas: FiLM缩放参数列表
            betas: FiLM平移参数列表
            
        Returns:
            output: 预测的力矩 (batch_size, 1)
        """
        # Block 1
        x_in = x
        x = self.block1(x_in)
        x = self.film1(x, gammas[0], betas[0])
        x = x + self.shortcut1(x_in)  # 添加残差

        # Block 2
        x_in = x
        x = self.block2(x_in)
        x = self.film2(x, gammas[1], betas[1])
        x = x + self.shortcut2(x_in)  # 添加残差
        
        # Block 3
        x_in = x
        x = self.block3(x_in)
        x = self.film3(x, gammas[2], betas[2])
        x = x + self.shortcut3(x_in)  # 添加残差
        
        # Block 4
        x_in = x
        x = self.block4(x_in)
        x = self.film4(x, gammas[3], betas[3])
        x = x + self.shortcut4(x_in)  # 添加残差
        
        # 输出力矩
        output = self.output_head(x)
        return output


class FiLMNetworkDirect(nn.Module):
    """
    直接预测力矩的完整FiLM网络
    
    架构特点:
    - 输入: [相位, 角度, 角速度] + 条件信息(楼梯高度编码)
    - 输出: 力矩值 (1维)
    - 端到端学习，无需物理公式
    """
    def __init__(self, input_dim, condition_dim, output_dim, film_feature_dims, dropout_rate=0.1):
        """
        Args:
            input_dim (int): 主网络输入维度 = 3
            condition_dim (int): 条件编码维度 = 5
            output_dim (int): 输出维度 = 1 (力矩)
            film_feature_dims (list): FiLM层特征维度 = [64, 128, 128, 64]
            dropout_rate (float): Dropout比率 = 0.1
        """
        super().__init__()
        self.film_generator = FiLMGenerator(
            condition_dim=condition_dim,
            num_film_layers=len(film_feature_dims),
            feature_dims=film_feature_dims,
            dropout_rate=dropout_rate
        )
        self.main_network = MainNetworkDirect(
            input_dim=input_dim,
            output_dim=output_dim,
            film_feature_dims=film_feature_dims,
            dropout_rate=dropout_rate
        )

    def forward(self, main_input, condition_input):
        """
        前向传播
        
        Args:
            main_input: (batch_size, 3) - [相位, 角度, 角速度]
            condition_input: (batch_size, 5) - 编码后的条件信息
            
        Returns:
            output: (batch_size, 1) - 预测的力矩
        """
        gammas, betas = self.film_generator(condition_input)
        output = self.main_network(main_input, gammas, betas)
        return output
