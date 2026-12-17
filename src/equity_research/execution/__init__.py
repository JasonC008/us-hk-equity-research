"""Target holdings allocation and HKEX board-lot rounding."""

from equity_research.execution.allocator import (
    AllocationResult,
    allocate_target_holdings,
    export_rebalance_blotter,
)

__all__ = ["AllocationResult", "allocate_target_holdings", "export_rebalance_blotter"]
