# src/model/neurowall_gnn.py
import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv, global_mean_pool

class NeuroWallGNN(nn.Module):
    """
    GraphSAGE-based anomaly detector.
    Input:  a traffic graph (nodes=IPs, edges=flows with 10 features)
    Output: anomaly score per graph (0.0 = normal, 1.0 = attack)
    """
    def __init__(self, edge_feat_dim: int = 10, hidden_dim: int = 64):
        super().__init__()
        # Project edge features → node features first
        self.edge_proj = nn.Linear(edge_feat_dim, hidden_dim)

        # Two GraphSAGE layers
        self.conv1 = SAGEConv(hidden_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, data):
        edge_index = data.edge_index
        edge_attr  = data.edge_attr
        batch      = data.batch if hasattr(data, 'batch') and data.batch is not None \
                     else torch.zeros(data.num_nodes, dtype=torch.long)

        # Aggregate edge features into node features
        x = torch.zeros(data.num_nodes, edge_attr.shape[1])
        x = x.index_add(0, edge_index[1], edge_attr)
        x = self.edge_proj(x)

        # Message passing
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()

        # Pool all node embeddings → one graph-level vector
        x = global_mean_pool(x, batch)

        return self.classifier(x)