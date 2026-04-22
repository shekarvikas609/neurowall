# src/capture/flow.py
#
# WHAT IS THIS FILE?
# A "flow" is a network conversation between two computers.
# Example: your browser talking to google.com = one flow.
# This file defines what a flow LOOKS LIKE as a Python object.
# Every piece of NEUROWALL is built on top of this.

from dataclasses import dataclass, field
from typing import Optional
import time
import math


@dataclass
class Flow:
    """
    Represents one network conversation between two machines.

    Think of it like a phone call record:
    - who called (src_ip, src_port)
    - who they called (dst_ip, dst_port)
    - how long it lasted (duration_ms)
    - how much was said (byte_count, packet_count)
    """

    # --- WHO is talking ---
    src_ip: str          # source IP  e.g. "192.168.1.5"
    dst_ip: str          # destination IP  e.g. "8.8.8.8"
    src_port: int        # source port (0-65535)
    dst_port: int        # destination port e.g. 443 = HTTPS

    # --- HOW they are talking ---
    protocol: str        # "TCP", "UDP", or "ICMP"

    # --- HOW MUCH was said ---
    byte_count: int      # total bytes transferred
    packet_count: int    # number of packets sent

    # --- WHEN and HOW LONG ---
    duration_ms: float   # how long the flow lasted in milliseconds
    timestamp: float = field(default_factory=time.time)  # when it started

    # --- WHAT we think about it ---
    label: Optional[str] = None  # "normal", "attack", or None (unknown yet)

    # ----------------------------------------------------------------
    # METHODS — things a Flow can DO or TELL you
    # ----------------------------------------------------------------

    def packets_per_second(self) -> float:
        """
        How many packets were sent per second?
        A normal web request = ~10-50 pps
        A DDoS attack = 100,000+ pps
        """
        if self.duration_ms == 0:
            return 0.0
        return (self.packet_count / self.duration_ms) * 1000

    def bytes_per_packet(self) -> float:
        """
        Average size of each packet in bytes.
        Normal traffic = 500-1500 bytes per packet
        Port scans = tiny packets, often < 60 bytes
        """
        if self.packet_count == 0:
            return 0.0
        return self.byte_count / self.packet_count

    def is_suspicious(self) -> bool:
        """
        Simple rule-based check BEFORE the GNN even runs.
        Flags obvious anomalies instantly.

        Rules:
        - More than 1000 packets per second = likely flood
        - Average packet size under 40 bytes = likely port scan
        """
        if self.packets_per_second() > 1000:
            return True
        if self.packet_count > 0 and self.bytes_per_packet() < 40:
            return True
        return False

    def to_dict(self) -> dict:
        """
        Convert this Flow into a plain dictionary.
        Used when saving flows to JSON files or sending over the API.
        """
        return {
            "src_ip":       self.src_ip,
            "dst_ip":       self.dst_ip,
            "src_port":     self.src_port,
            "dst_port":     self.dst_port,
            "protocol":     self.protocol,
            "byte_count":   self.byte_count,
            "packet_count": self.packet_count,
            "duration_ms":  self.duration_ms,
            "timestamp":    self.timestamp,
            "label":        self.label,
        }

    def to_feature_vector(self) -> list[float]:
        """
        Turn this flow into a list of numbers (a feature vector).
        This is what the GNN actually trains on.
        """
        return [
            # ---- IP / PORT features ----
            # Normalize IPs? No, let the GNN learn IP patterns.
            # But ports MUST be normalized.
            self.src_port / 65535.0,
            self.dst_port / 65535.0,

            # ---- protocol as one-hot ----
            1.0 if self.protocol == "TCP" else 0.0,
            1.0 if self.protocol == "UDP" else 0.0,
            1.0 if self.protocol == "ICMP" else 0.0,

            # ---- byte/packet counts (log scale is better for ML) ----
            # 1 + log10() prevents log(0) crashes
            1.0 + math.log10(1 + self.packet_count),
            1.0 + math.log10(1 + self.byte_count),

            # ---- rates (already calculated) ----
            self.packets_per_second(),
            self.bytes_per_packet(),

            # ---- duration ----
            self.duration_ms,
        ]   

    def __str__(self) -> str:
        """
        Human-readable summary of a flow.
        Prints nicely when you do: print(flow)
        """
        status = "SUSPICIOUS" if self.is_suspicious() else "normal"
        return (
            f"[{status}] {self.src_ip}:{self.src_port} -> "
            f"{self.dst_ip}:{self.dst_port} "
            f"({self.protocol}) | "
            f"{self.packet_count} pkts | "
            f"{self.byte_count} bytes | "
            f"{self.duration_ms:.1f}ms"
        )


# ----------------------------------------------------------------
# HELPER FUNCTIONS — useful tools that work WITH flows
# ----------------------------------------------------------------

def make_test_flow(**overrides) -> Flow:
    """
    Creates a sample normal-looking flow.
    Used in tests and for quick experiments.
    Pass any field to override the default value.

    Example:
        make_test_flow(packet_count=9999, duration_ms=1.0)
    """
    defaults = dict(
        src_ip       = "192.168.1.10",
        dst_ip       = "8.8.8.8",
        src_port     = 54321,
        dst_port     = 443,
        protocol     = "TCP",
        byte_count   = 15000,
        packet_count = 10,
        duration_ms  = 250.0,
        timestamp    = time.time(),
        label        = "normal",
    )
    defaults.update(overrides)
    return Flow(**defaults)