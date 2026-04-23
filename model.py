import torch
from torch import nn


class MLPRegressor(nn.Module):
    """Simple MLP for regression."""

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.1,
    ):
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one hidden layer size.")

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))  # Linear output layer for regression
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
