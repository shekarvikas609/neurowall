# tests/unit/test_flow.py
#
# WHAT IS THIS FILE?
# Every file we write gets a test file.
# Tests prove your code works — and tell you IMMEDIATELY
# when you break something later.
# Run with: pytest tests/unit/test_flow.py -v

import pytest
from src.capture.flow import Flow, make_test_flow


# ----------------------------------------------------------------
# TEST 1 — can we even create a Flow object?
# ----------------------------------------------------------------
def test_flow_creation():
    flow = make_test_flow()
    assert flow.src_ip == "192.168.1.10"
    assert flow.dst_ip == "8.8.8.8"
    assert flow.protocol == "TCP"


# ----------------------------------------------------------------
# TEST 2 — normal traffic should NOT be suspicious
# ----------------------------------------------------------------
def test_normal_flow_not_suspicious():
    flow = make_test_flow(packet_count=10, duration_ms=250.0)
    assert flow.is_suspicious() is False


# ----------------------------------------------------------------
# TEST 3 — a packet flood should be flagged
# ----------------------------------------------------------------
def test_flood_is_suspicious():
    # 5000 packets in 1ms = 5,000,000 pps — clearly a DDoS
    flow = make_test_flow(packet_count=5000, duration_ms=1.0)
    assert flow.is_suspicious() is True


# ----------------------------------------------------------------
# TEST 4 — tiny packets = port scan behaviour
# ----------------------------------------------------------------
def test_port_scan_is_suspicious():
    # 100 packets, only 2000 bytes total = 20 bytes per packet
    # Real packets are 500-1500 bytes — this is a scan
    flow = make_test_flow(packet_count=100, byte_count=2000, duration_ms=500.0)
    assert flow.is_suspicious() is True


# ----------------------------------------------------------------
# TEST 5 — zero duration edge case (don't divide by zero!)
# ----------------------------------------------------------------
def test_zero_duration_safe():
    flow = make_test_flow(duration_ms=0)
    assert flow.is_suspicious() is False  # should not crash


# ----------------------------------------------------------------
# TEST 6 — to_dict returns all required keys
# ----------------------------------------------------------------
def test_to_dict_has_all_keys():
    flow = make_test_flow()
    d = flow.to_dict()
    required = {
        "src_ip", "dst_ip", "src_port", "dst_port",
        "protocol", "byte_count", "packet_count",
        "duration_ms", "timestamp", "label"
    }
    assert required == set(d.keys())


# ----------------------------------------------------------------
# TEST 7 — __str__ works and contains the IP addresses
# ----------------------------------------------------------------
def test_str_contains_ips():
    flow = make_test_flow()
    text = str(flow)
    assert "192.168.1.10" in text
    assert "8.8.8.8" in text