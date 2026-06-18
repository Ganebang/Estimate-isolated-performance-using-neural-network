import torch
import torch.nn as nn
from typing import List

class PerformancePredictor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout_rate: float = 0.2):
        super(PerformancePredictor, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Build hidden layers
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = h_dim
            
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)
