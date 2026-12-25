"""NativeArchived — a native device's measurements no scan device reads, for the background telemetry.

The archiver keeps more of a native device than ``native_devices.yaml``
lists for scans, and devices only ``panel_devices.yaml`` names.  The rule
that says what is kept is :mod:`geecs_schemas.epics.archived`; this device
holds, as plain read-only signals, the measurements among them the
namespace's own noun does not already read.
"""

from __future__ import annotations

from collections.abc import Iterable

from ophyd_async.core import Device, SignalR

from geecs_bluesky.utils import safe_name


def number_signal_r(pv: str) -> SignalR[float]:
    """A read-only signal of any numeric CA record, integer ones included, read as a float.

    ``epics_signal_r(float, …)`` refuses a PV whose native type is an
    integer (a filter's position, an output word), and nothing here knows a
    record's type before it connects.  CA converts on the server's side, so
    every number is asked for as a double; a missing one can then read NaN.
    A string, enum or array PV is refused at connect.
    """
    from epicscorelibs.ca import dbr
    from ophyd_async.epics.core._aioca import CaConverter, CaSignalBackend

    class NumberBackend(CaSignalBackend):
        async def connect(self, timeout: float) -> None:
            self.datatype = None  # the native type, whatever it is
            try:
                await super().connect(timeout)
            finally:
                self.datatype = float
            if self.converter.datatype not in (int, float):
                raise TypeError(f"ca://{pv} is not a numeric scalar PV")
            self.converter = CaConverter(float, dbr.DBR_DOUBLE)

    return SignalR(NumberBackend(float, pv, pv))


class NativeArchived(Device):
    """One native device's further archived measurements, read in the background alone.

    Not a namespace member and never a run's own device: its signals are
    background candidates one by one, so a record the IOC does not serve
    costs its own column and nothing else.

    Parameters
    ----------
    device :
        The GEECS device name.
    prefix :
        The device's PV prefix.
    records :
        The records under the prefix, each a numeric PV of any width.
    """

    def __init__(self, device: str, prefix: str, records: Iterable[str]) -> None:
        self._geecs_device_name = device
        self._records: dict[str, SignalR[float]] = {}
        for record in records:
            signal = number_signal_r(prefix + record)
            # not a name of Device's own, whatever the record is called
            setattr(self, f"record_{safe_name(record)}", signal)
            self._records[record] = signal
        super().__init__(name=safe_name(device))

    def set_name(self, name: str, *, child_name_separator: str | None = None) -> None:
        """Name the signals ``<device>-<record>``, as a listed device's columns are."""
        super().set_name(name, child_name_separator=child_name_separator)
        for record, signal in self._records.items():
            signal.set_name(f"{name}-{safe_name(record)}" if name else "")

    @property
    def signals(self) -> tuple[SignalR[float], ...]:
        """The records' signals: one background candidate each."""
        return tuple(self._records.values())

    @property
    def _column_headers(self) -> dict[str, str]:
        """Every column → its ``Device record`` header."""
        return {
            signal.name: f"{self._geecs_device_name} {record}"
            for record, signal in self._records.items()
        }
