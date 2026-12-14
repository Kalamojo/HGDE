import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


# Architecture of the model (can change)
# This sets it up to have 1 hidden layer and the input and output dimensions are the dimensions of the embeddings
# part of PyTorch's standard protocol
class JohnNet(nn.Module):
    def __init__(self, dimensions: int, hidden_size: int = 2048, dropout: float = 0.1):
        super(JohnNet, self).__init__()
        self.dimensions = dimensions
        self.norm = nn.LayerNorm(dimensions)
        self.layer1 = nn.Linear(dimensions, hidden_size)
        self.dropout = nn.Dropout(p=dropout)
        self.layer2 = nn.Linear(hidden_size, dimensions)

        # Start close to the identity mapping while allowing the residual branch
        # to learn a useful embedding transformation.
        nn.init.normal_(self.layer2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.layer2.bias)

    def forward(self, x) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.layer1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        return F.normalize(residual + x, p=2, dim=-1)

# Architecture of the model (can change)
class JayNet(nn.Module):
    def __init__(self, dimensions: int, hidden_size: int = 256, scaling_factor: float = 0.1):
        super(JayNet, self).__init__()
        self.dimensions = dimensions
        self.layer1 = nn.Linear(dimensions, hidden_size)
        self.layer2 = nn.Linear(hidden_size, dimensions)
        self.scaling_factor = scaling_factor

        nn.init.zeros_(self.layer1.bias)
        nn.init.zeros_(self.layer2.bias)

    def forward(self, x) -> torch.Tensor:
        x_adj = self.layer1(x)
        x_adj = F.relu(x_adj)
        x_adj = self.layer2(x_adj)
        # Added a residual connection with a scaling factor (we can experiment with different scaling factors to see what works best) so that original input gets preserved
        out = x + self.scaling_factor * F.sigmoid(x_adj)
        return F.normalize(out, p=2, dim=1)

# SparseAutoencoder Adapater model. Reserves a key portion of intermediate encodings to be used to create embedding adapatations
class SparseAutoencoder(nn.Module):
    def __init__(self, dimensions: int, hidden_size: int = 5488, key_features_size: int = 16, xavier_norm_init=True):
        super().__init__()
        self.dimensions = dimensions
        self.hidden_size = hidden_size
        self.key_features_size = key_features_size
        self.xavier_norm_init = xavier_norm_init

        """
        Map the original dimensions to a higher dimensional layer of features.
        Apply relu non-linearity to the linear transformation.
        """
        self.encoder = nn.Sequential(
            nn.Linear(self.dimensions, self.hidden_size),
            nn.Sigmoid()
        )

        if self.xavier_norm_init:
            nn.init.xavier_uniform_(self.encoder[0].weight)
            nn.init.constant_(self.encoder[0].bias, 0)

        """
        Map back the features to the original input dimensions.
        Apply relu non-linearity to the linear transformation.
        """
        self.decoder = nn.Sequential(
            nn.Linear(self.hidden_size, self.dimensions),
            nn.Tanh()
        )

        if self.xavier_norm_init:
            nn.init.xavier_uniform_(self.decoder[0].weight)
            nn.init.constant_(self.decoder[0].bias, 0)
        
        """
        Purely for mapping encoding into the few key features
        """
        self.key_adapter = nn.Sequential(
            nn.Linear(self.key_features_size, self.dimensions),
            nn.Tanh()
        )

        if self.xavier_norm_init:
            nn.init.xavier_uniform_(self.key_adapter[0].weight)
            nn.init.constant_(self.key_adapter[0].bias, 0)

    """
    We pass the original signal through the encoder. Then we pass
    that transformation to the decoder and return both results.
    """
    def forward(self, x) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        key_features = encoded[:, :self.key_features_size]
        adaptation = self.key_adapter(key_features)
        return encoded, adaptation, decoded

'''
Architecture of the graph neural network model
'''
class GraphNeuralNet(torch.nn.Module):
    def __init__(self, dimensions: int, hidden_size: int = 128, scaling_factor: float = 0.2):
        super().__init__()
        # The GraphSAGE convolutional layers are used to aggregate information from neighboring nodes in the graph.
        self.conv1 = SAGEConv(dimensions, hidden_size)
        self.conv2 = SAGEConv(hidden_size, dimensions)
        self.scaling_factor = scaling_factor

    def forward(self, x, edge_index) -> torch.Tensor:
        update = self.conv1(x, edge_index).relu()
        update = self.conv2(update, edge_index)
        # The residual connection is added to the original input, scaled by a factor to control the influence of the update.
        return F.normalize(x + self.scaling_factor * update, dim=-1)
