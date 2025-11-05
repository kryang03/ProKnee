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


class MainNetwork(nn.Module):
    """
    The main network that processes the primary input and gets modulated by FiLM.
    改进: 添加 Dropout 和使用 SiLU 激活函数
    """

    def __init__(self, input_dim, output_dim, film_feature_dims, dropout_rate=0.1):
        super().__init__()
        self.film_feature_dims = film_feature_dims

        # 4层block和FiLM
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, film_feature_dims[0]),
            nn.LayerNorm(film_feature_dims[0]),
            nn.SiLU(),  # 替换 ReLU 为 SiLU
            nn.Dropout(dropout_rate)  # 添加 Dropout
        )
        self.film1 = FiLMLayer()

        self.block2 = nn.Sequential(
            nn.Linear(film_feature_dims[0], film_feature_dims[1]),
            nn.LayerNorm(film_feature_dims[1]),
            nn.SiLU(),  # 替换 ReLU 为 SiLU
            nn.Dropout(dropout_rate)  # 添加 Dropout
        )
        self.film2 = FiLMLayer()

        self.block3 = nn.Sequential(
            nn.Linear(film_feature_dims[1], film_feature_dims[2]),
            nn.LayerNorm(film_feature_dims[2]),
            nn.SiLU(),  # 替换 ReLU 为 SiLU
            nn.Dropout(dropout_rate)  # 添加 Dropout
        )
        self.film3 = FiLMLayer()

        self.block4 = nn.Sequential(
            nn.Linear(film_feature_dims[2], film_feature_dims[3]),
            nn.LayerNorm(film_feature_dims[3]),
            nn.SiLU(),  # 替换 ReLU 为 SiLU
            nn.Dropout(dropout_rate)  # 添加 Dropout
        )
        self.film4 = FiLMLayer()

        # Output head
        self.output_head = nn.Linear(film_feature_dims[3], output_dim)

        self._init_output_bias()

    def _init_output_bias(self):
        with torch.no_grad():
            self.output_head.bias[0] = 1.5
            self.output_head.bias[1] = 1.5
            self.output_head.bias[2] = 0.0

    def forward(self, x, gammas, betas):
        x = self.block1(x)
        x = self.film1(x, gammas[0], betas[0])
        x = self.block2(x)
        x = self.film2(x, gammas[1], betas[1])
        x = self.block3(x)
        x = self.film3(x, gammas[2], betas[2])
        x = self.block4(x)
        x = self.film4(x, gammas[3], betas[3])
        output = self.output_head(x)
        return output


class MainNetworkWithResiduals(nn.Module):
    """
    结构性改进: 添加残差连接 (Skip Connections)，继续使用 SiLU 和 Dropout
    """
    def __init__(self, input_dim, output_dim, film_feature_dims, dropout_rate=0.1):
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

        # Output head
        self.output_head = nn.Linear(film_feature_dims[3], output_dim)
        self._init_output_bias()
        
    def _init_output_bias(self):
        with torch.no_grad():
            self.output_head.bias[0] = 0.15
            self.output_head.bias[1] = 1.5
            self.output_head.bias[2] = 0.0

    def forward(self, x, gammas, betas):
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
        
        output = self.output_head(x)
        return output


class FiLMNetwork(nn.Module):
    """
    The complete FiLM-based model.
    改进: 将 dropout_rate 传递给子模块，使用带残差连接的 MainNetwork
    """
    def __init__(self, input_dim, condition_dim, output_dim, film_feature_dims, dropout_rate=0.1):
        super().__init__()
        self.film_generator = FiLMGenerator(
            condition_dim=condition_dim,
            num_film_layers=len(film_feature_dims),
            feature_dims=film_feature_dims,
            dropout_rate=dropout_rate
        )
        self.main_network = MainNetworkWithResiduals(
            input_dim=input_dim,
            output_dim=output_dim,
            film_feature_dims=film_feature_dims,
            dropout_rate=dropout_rate
        )

    def forward(self, main_input, condition_input):
        gammas, betas = self.film_generator(condition_input)
        output = self.main_network(main_input, gammas, betas)
        return output
