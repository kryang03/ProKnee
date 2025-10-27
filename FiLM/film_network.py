import torch
import torch.nn as nn
from .film_layer import FiLMLayer

class FiLMGenerator(nn.Module):
    """
    Generates FiLM parameters (gamma and beta) from a conditioning input.
    """
    def __init__(self, condition_dim, num_film_layers, feature_dims):
        """
        Args:
            condition_dim (int): Dimensionality of the conditioning vector (e.g., 1 for stair height).
            num_film_layers (int): The number of FiLM layers in the main network.
            feature_dims (list of int): A list of channel dimensions for each FiLM layer.
        """
        super().__init__()
        self.num_film_layers = num_film_layers
        self.feature_dims = feature_dims
        
        # The total number of parameters to be generated. For each FiLM layer,
        # we need a gamma and a beta for each feature channel.
        total_params = sum(feature_dims) * 2
        
        self.generator = nn.Sequential(
            nn.Linear(condition_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, total_params)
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
    This is a simple example; you should replace it with your actual network architecture.
    """
    def __init__(self, input_dim, output_dim, film_feature_dims):
        super().__init__()
        self.film_feature_dims = film_feature_dims
        
        # Define network blocks. FiLM layers will be inserted between them.
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, film_feature_dims[0]),
            nn.ReLU()
        )
        self.film1 = FiLMLayer()
        
        self.block2 = nn.Sequential(
            nn.Linear(film_feature_dims[0], film_feature_dims[1]),
            nn.ReLU()
        )
        self.film2 = FiLMLayer()

        # Output head
        self.output_head = nn.Linear(film_feature_dims[1], output_dim)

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
