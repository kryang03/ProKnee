import torch
import torch.nn as nn
from .film_layer import FiLMLayer

class FiLMGenerator(nn.Module):
    """
    Generates FiLM parameters (gamma and beta) from a conditioning input.
    改进: 使用更深的网络结构处理增强后的条件输入（5维）
    """
    def __init__(self, condition_dim, num_film_layers, feature_dims):
        """
        Args:
            condition_dim (int): Dimensionality of the conditioning vector (现在是5维特征工程后的输入).
            num_film_layers (int): The number of FiLM layers in the main network.
            feature_dims (list of int): A list of channel dimensions for each FiLM layer.
        """
        super().__init__()
        self.num_film_layers = num_film_layers
        self.feature_dims = feature_dims
        
        # The total number of parameters to be generated. For each FiLM layer,
        # we need a gamma and a beta for each feature channel.
        total_params = sum(feature_dims) * 2
        
        # 改进的生成器架构: 逐步扩展以更好地利用5维输入
        self.generator = nn.Sequential(
            nn.Linear(condition_dim, 32),      # 5 -> 32
            nn.LayerNorm(32),                  # 添加归一化提高稳定性
            nn.ReLU(),
            nn.Linear(32, 64),                 # 32 -> 64
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 128),                # 64 -> 128
            nn.LayerNorm(128),
            nn.ReLU(),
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


class MainNetwork(nn.Module):
    """
    The main network that processes the primary input and gets modulated by FiLM.
    改进: 添加 LayerNorm 和轻度 Dropout 提高训练稳定性
    """
    def __init__(self, input_dim, output_dim, film_feature_dims):
        super().__init__()
        self.film_feature_dims = film_feature_dims
        
        # Define network blocks with normalization and regularization
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, film_feature_dims[0]),
            nn.LayerNorm(film_feature_dims[0]),  # 添加归一化
            nn.ReLU(),
            nn.Dropout(0.1)  # 轻度dropout防止过拟合
        )
        self.film1 = FiLMLayer()
        
        self.block2 = nn.Sequential(
            nn.Linear(film_feature_dims[0], film_feature_dims[1]),
            nn.LayerNorm(film_feature_dims[1]),  # 添加归一化
            nn.ReLU(),
            nn.Dropout(0.1)  # 轻度dropout
        )
        self.film2 = FiLMLayer()

        # Output head
        self.output_head = nn.Linear(film_feature_dims[1], output_dim)
        
        # 初始化输出层偏置，使K和B初始倾向于正值
        self._init_output_bias()
    
    def _init_output_bias(self):
        """初始化输出层偏置，使K_raw和B_raw初始为正"""
        with torch.no_grad():
            # K_raw 和 B_raw 的初始偏置设为1.5
            # 这样经过Softplus后约为 log(1+e^1.5) ≈ 2.0
            self.output_head.bias[0] = 1.5  # K_raw 初始偏置
            self.output_head.bias[1] = 1.5  # B_raw 初始偏置
            self.output_head.bias[2] = 0.0  # θ_eq 保持0

    def forward(self, x, gammas, betas):
        """
        Args:
            x (torch.Tensor): Primary input (e.g., prosthesis state).
            gammas (list of torch.Tensor): List of gamma parameters from FiLMGenerator.
            betas (list of torch.Tensor): List of beta parameters from FiLMGenerator.

        Returns:
            torch.Tensor: The final output (e.g., impedance parameters).
        """
        x = self.block1(x)
        x = self.film1(x, gammas[0], betas[0])
        
        x = self.block2(x)
        x = self.film2(x, gammas[1], betas[1])
        
        output = self.output_head(x)
        return output


class FiLMNetwork(nn.Module):
    """
    The complete FiLM-based model.
    """
    def __init__(self, input_dim, condition_dim, output_dim, film_feature_dims):
        super().__init__()
        self.film_generator = FiLMGenerator(
            condition_dim=condition_dim,
            num_film_layers=len(film_feature_dims),
            feature_dims=film_feature_dims
        )
        self.main_network = MainNetwork(
            input_dim=input_dim,
            output_dim=output_dim,
            film_feature_dims=film_feature_dims
        )

    def forward(self, main_input, condition_input):
        gammas, betas = self.film_generator(condition_input)
        output = self.main_network(main_input, gammas, betas)
        return output
