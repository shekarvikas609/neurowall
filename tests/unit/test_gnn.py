# tests/unit/test_gnn.py
import torch
from src.capture.flow import make_test_flow
from src.graph.builder import flows_to_graph
from src.model.neurowall_gnn import NeuroWallGNN

def test_model_output_shape():
    flows = [make_test_flow(), make_test_flow()]
    g = flows_to_graph(flows)
    model = NeuroWallGNN(edge_feat_dim=10)
    out = model(g)
    assert out.shape == (1, 1)          # one score per graph
    assert 0.0 <= out.item() <= 1.0     # sigmoid output in range

def test_model_is_trainable():
    flows = [make_test_flow(), make_test_flow()]
    g = flows_to_graph(flows)
    model = NeuroWallGNN(edge_feat_dim=10)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    out = model(g)
    loss = torch.nn.BCELoss()(out, torch.tensor([[0.0]]))
    loss.backward()
    optimizer.step()
    assert loss.item() > 0