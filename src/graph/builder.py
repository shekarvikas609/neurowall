# src/graph/builder.py
from torch_geometric.data import Data
import torch
from src.capture.flow import Flow

def flows_to_graph(flows: list[Flow]) -> Data:
    # Assign an integer ID to every unique IP
    ip_set = set()
    for f in flows:
        ip_set.add(f.src_ip)
        ip_set.add(f.dst_ip)
    ip_index = {ip: i for i, ip in enumerate(sorted(ip_set))}

    # Build edge list and edge features
    edge_index = []   # shape [2, num_edges]
    edge_attr  = []   # shape [num_edges, num_features]

    for f in flows:
        src = ip_index[f.src_ip]
        dst = ip_index[f.dst_ip]
        edge_index.append([src, dst])
        edge_attr.append(f.to_feature_vector())

    return Data(
        num_nodes  = len(ip_index),
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        edge_attr  = torch.tensor(edge_attr,  dtype=torch.float),
    )