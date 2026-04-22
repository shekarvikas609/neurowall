# tests/unit/test_graph_builder.py
from src.capture.flow import make_test_flow
from src.graph.builder import flows_to_graph

def test_graph_has_correct_shape():
    flows = [make_test_flow(), make_test_flow()]
    g = flows_to_graph(flows)
    assert g.edge_index.shape[0] == 2       # always 2 rows
    assert g.edge_attr.shape[0]  == 2       # one row per flow
    assert g.edge_attr.shape[1]  == 10      # 10 features per flow
    assert g.num_nodes           == 2       # src_ip + dst_ip

def test_graph_nodes_are_unique_ips():
    flows = [make_test_flow(), make_test_flow()]
    g = flows_to_graph(flows)
    assert g.num_nodes == 2  # "192.168.1.10" and "8.8.8.8"