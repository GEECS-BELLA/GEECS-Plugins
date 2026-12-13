"""Rule 7: a host's worst-case scan writes, viewers and MJPEG fit its link.

For each host, in Mbit/s:

- scan writes: every camera's acquisition rate × its raw frame;
- viewers: every stream the caps allow × the camera's display cap × the
  largest form a stream can get × the declared compression ratio (1.0 until
  measured); with a host stream cap, only the largest that many streams;
- MJPEG: each camera's declared MJPEG load.

Their sum must not pass the recorded link speed less the margin. The check
is a pure function of the settings (and of the real link speed, when the
relay passes it at start).
"""

from __future__ import annotations

from dataclasses import dataclass

from geecs_frame_relay.settings import Settings


@dataclass(frozen=True)
class CameraLoad:
    """One camera's share of the host's link, Mbit/s."""

    name: str
    scan_mbps: float
    stream_mbps: float
    streams: int
    mjpeg_mbps: float


@dataclass(frozen=True)
class Budget:
    """The host's sum against its link."""

    cameras: tuple[CameraLoad, ...]
    scan_mbps: float
    viewer_mbps: float
    mjpeg_mbps: float
    link_mbps: float
    margin: float

    @property
    def total_mbps(self) -> float:
        """Scan writes, viewers and MJPEG together."""
        return self.scan_mbps + self.viewer_mbps + self.mjpeg_mbps

    @property
    def allowed_mbps(self) -> float:
        """The link less its margin."""
        return self.link_mbps * (1 - self.margin)

    @property
    def fits(self) -> bool:
        """Whether rule 7 holds."""
        return self.total_mbps <= self.allowed_mbps

    def render(self) -> str:
        """A plain-text table, one row per camera, then the sum."""
        rows = [
            f"{'camera':<28}{'scan':>9}{'per stream':>12}{'streams':>9}{'mjpeg':>8}"
        ]
        rows.extend(
            f"{c.name:<28}{c.scan_mbps:>9.1f}{c.stream_mbps:>12.1f}"
            f"{c.streams:>9d}{c.mjpeg_mbps:>8.1f}"
            for c in self.cameras
        )
        verdict = "fits" if self.fits else "DOES NOT FIT"
        rows += [
            "",
            f"scan writes {self.scan_mbps:.1f} + viewers {self.viewer_mbps:.1f}"
            f" + MJPEG {self.mjpeg_mbps:.1f} = {self.total_mbps:.1f} Mbit/s",
            f"link {self.link_mbps:.0f} less {self.margin:.0%} = "
            f"{self.allowed_mbps:.1f} Mbit/s: {verdict}",
        ]
        return "\n".join(rows)


def budget(settings: Settings, link_mbps: float | None = None) -> Budget:
    """Rule 7's sum for one host; ``link_mbps`` overrides the recorded speed.

    The relay passes the lower of the recorded and the real speed, so a link
    that negotiated down fails the check rather than passing on paper.
    """
    loads = []
    per_stream: list[float] = []
    for name, cam in settings.cameras.items():
        # Every stream at raw size: a measured ratio is telemetry, never admission.
        stream = cam.max_display_hz * cam.largest_form_bits()
        loads.append(
            CameraLoad(
                name=name,
                scan_mbps=cam.acquisition_hz * cam.raw_bits / 1e6,
                stream_mbps=stream / 1e6,
                streams=cam.stream_cap,
                mjpeg_mbps=cam.mjpeg_mbps,
            )
        )
        per_stream += [stream / 1e6] * cam.stream_cap
    host_cap = settings.relay.host_stream_cap
    if host_cap is not None:
        per_stream = sorted(per_stream, reverse=True)[:host_cap]
    link = settings.relay.link_mbps if link_mbps is None else link_mbps
    return Budget(
        cameras=tuple(loads),
        scan_mbps=sum(c.scan_mbps for c in loads),
        viewer_mbps=sum(per_stream),
        mjpeg_mbps=sum(c.mjpeg_mbps for c in loads),
        link_mbps=link,
        margin=settings.relay.margin,
    )
