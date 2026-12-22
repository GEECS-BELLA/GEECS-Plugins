"""Synthetic chicane and timestamp readbacks for the isolated screen simulator."""

import time
from caproto import ChannelType
from caproto.server import PVGroup, pvproperty, run


class Controller(PVGroup):
    """An R56 setpoint with its simulated readback."""

    r56 = pvproperty(name="SIM:Compression:r56", value=400.0, units="um", precision=0)
    sp = pvproperty(
        name="SIM:Compression:r56:SP",
        value=400.0,
        units="um",
        lower_ctrl_limit=0.0,
        upper_ctrl_limit=1200.0,
    )
    tol = pvproperty(name="SIM:Compression:r56:TOL", value=0.1)
    mismatch = pvproperty(name="SIM:Compression:outer_mismatch", value=0.03)

    @sp.putter
    async def sp(self, instance, value):
        """Reflect a simulated set on its readback."""
        await self.r56.write(value)
        return value


pvs = Controller(prefix="").pvdb


class Supply(PVGroup):
    """Power supply roles; dense-test channels report the source clock."""

    current = pvproperty(name="current", value=2.5, units="A", precision=3)
    voltage = pvproperty(name="voltage", value=1.6, units="V")
    fault = pvproperty(name="fault", value=0)
    output = pvproperty(name="enable_output", value=1)
    switch = pvproperty(name="enable_output:SP", value=1)

    @switch.putter
    async def switch(self, instance, value):
        """Reflect the output enable state."""
        await self.output.write(value)
        return value

    @current.scan(period=0.2)
    async def current(self, instance, async_lib):
        """Publish the IOC clock on a dense-test readout."""
        await instance.write(time.time() if self.prefix.startswith("SIM:D") else 2.5)


for name in ["InnerSupply", "OuterSupply"] + [f"D{i}" for i in range(29)]:
    pvs.update(Supply(prefix="SIM:" + name + ":").pvdb)


class Jaw(PVGroup):
    """Counted steps and Stop; the backend has no signed relative command."""

    units = pvproperty(name=".EGU", dtype=ChannelType.STRING, value="counted steps")
    rbv = pvproperty(name=".RBV", value=175.0, units="steps")
    stop = pvproperty(name=".STOP", value=0)


for axis in ["m1", "m2"]:
    pvs.update(Jaw(prefix="SIM:EnergySlit:" + axis).pvdb)
run(pvs, interfaces=["127.0.0.1"])
