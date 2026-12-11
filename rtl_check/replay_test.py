"""cocotb test: replay a golden-model stimulus trace cycle by cycle on the RTL.

Inputs are applied on the falling edge and outputs sampled on the falling edge
(i.e. after the preceding rising edge has settled), so every ``set`` of n cycles
is exactly n rising edges. The trace also states how many cycles the golden
model booked; the replay asserts both agree.
"""
import json
import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge


@cocotb.test()
async def replay(dut):
    with open(os.environ["TRACE_FILE"]) as f:
        trace = json.load(f)
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)

    cycles = checks = 0
    for idx, op in enumerate(trace["ops"]):
        if op[0] == "set":
            _, ui, uio, n = op
            dut.ui_in.value = ui
            dut.uio_in.value = uio
            for _ in range(n):
                await RisingEdge(dut.clk)
                await FallingEdge(dut.clk)
            cycles += n
        else:
            _, port, mask, val = op
            got = int(getattr(dut, port).value) & mask
            assert got == val, f"{trace['name']} op#{idx} ({trace['ops'][idx - 1]}): {port}&{mask:#x} = {got:#x}, expected {val:#x}"
            checks += 1
    assert cycles == trace["cycles"], f"cycle mismatch: replayed {cycles}, model booked {trace['cycles']}"
    dut._log.info(f"{trace['name']}: {checks} output checks, {cycles} cycles: PASS")
