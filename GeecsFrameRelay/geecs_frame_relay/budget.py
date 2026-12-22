"""Rule 7: a host's worst-case scan writes and readers fit its link.

For each host, in Mbit/s, every term by name:

- scan writes: every scan writer on the host, served or not, at its
  acquisition rate × its largest permitted frame (``max_width`` ×
  ``max_height`` × its storage bytes per pixel); a source nothing saves
  (``saved: false``) is listed at 0, and is in neither the burst nor its
  periods;
- viewers: every stream the caps allow × the camera's display cap × the
  largest form a stream can get, uncompressed (uint16 on the wire); with a
  host stream cap, only the largest that many streams;
- MJPEG: each writer's per-client load × its allowed client count (an
  allowance: the IOC does not enforce it);
- other readers: each named allowance outside the relay.

Nothing is counted compressed: a compression ratio is neither a byte
guarantee nor per-frame. The sum must not pass the link less the margin.

Only the sum is admission. The burst is reported for acceptance, not
admitted: at one trigger every writer's frame leaves together, and the
report gives the time those bits take on the link the sustained non-writer
terms leave free, Σ frame bits ÷ (link × (1 − margin) − viewers − MJPEG −
other readers), beside each writer's own trigger period.

The check is a pure function of the settings (and of the real link speed,
when the relay passes it at start).
"""

from __future__ import annotations

from dataclasses import dataclass

from geecs_frame_relay.settings import Settings, is_loopback, server_host


@dataclass(frozen=True)
class Term:
    """One named load on the host's link, Mbit/s."""

    kind: str  # writer, viewers, mjpeg, reader
    name: str
    mbps: float
    detail: str = ""


@dataclass(frozen=True)
class Budget:
    """The host's sum and burst against its link."""

    terms: tuple[Term, ...]
    burst_bits: int
    periods: tuple[tuple[str, float], ...]  # each writer's trigger period, s
    link_mbps: float
    margin: float
    sources: tuple[tuple[str, str, str, str], ...] = ()  # writer, pv, server, kind

    def _sum(self, kind: str) -> float:
        return sum(t.mbps for t in self.terms if t.kind == kind)

    @property
    def scan_mbps(self) -> float:
        """Every writer's scan writes."""
        return self._sum("writer")

    @property
    def viewer_mbps(self) -> float:
        """The relay's viewers at their caps."""
        return self._sum("viewers")

    @property
    def mjpeg_mbps(self) -> float:
        """Every writer's MJPEG clients."""
        return self._sum("mjpeg")

    @property
    def reader_mbps(self) -> float:
        """The readers outside the relay."""
        return self._sum("reader")

    @property
    def total_mbps(self) -> float:
        """Every term together."""
        return sum(t.mbps for t in self.terms)

    @property
    def allowed_mbps(self) -> float:
        """The link less its margin."""
        return self.link_mbps * (1 - self.margin)

    @property
    def burst_link_mbps(self) -> float:
        """The link a burst has: less the margin and the non-writer terms."""
        return self.allowed_mbps - (self.total_mbps - self.scan_mbps)

    @property
    def burst_s(self) -> float:
        """One trigger's frames from every saved writer on that link, seconds (reported).

        No saved writer is no burst: 0, whatever link is left (an infinity
        would make ``/status`` invalid JSON).
        """
        if self.burst_bits == 0:
            return 0.0
        if self.burst_link_mbps <= 0:
            return float("inf")
        return self.burst_bits / (self.burst_link_mbps * 1e6)

    @property
    def fits(self) -> bool:
        """Whether rule 7 holds: the sustained sum (the burst is not admission)."""
        return self.total_mbps <= self.allowed_mbps

    def as_dict(self) -> dict[str, object]:
        """The report for ``/status``."""
        return {
            "terms": [
                {"kind": t.kind, "name": t.name, "mbps": round(t.mbps, 3)}
                for t in self.terms
            ],
            "total_mbps": round(self.total_mbps, 3),
            "allowed_mbps": round(self.allowed_mbps, 3),
            "link_mbps": self.link_mbps,
            "fits": self.fits,
            "burst": {
                "mbit": round(self.burst_bits / 1e6, 3),
                "link_mbps": round(self.burst_link_mbps, 3),
                "s": round(self.burst_s, 6),
                "periods_s": {n: round(p, 6) for n, p in self.periods},
            },
        }

    def render(self) -> str:
        """A plain-text report: rule 2's sources, every term, the sum, the burst."""
        rows = [f"{'source (rule 2)':<28}{'server':>22}  pv"]
        rows += [
            f"{w:<28}{srv:>22}  {pv}  ({kind})" for w, pv, srv, kind in self.sources
        ]
        rows += ["", f"{'term (rule 7)':<40}{'Mbit/s':>10}"]
        rows += [
            f"{t.kind + ' ' + t.name:<40}{t.mbps:>10.1f}"
            + (f"  {t.detail}" if t.detail else "")
            for t in self.terms
        ]
        verdict = "fits" if self.fits else "DOES NOT FIT"
        rows += [
            f"{'total':<40}{self.total_mbps:>10.1f}",
            f"{'allowed':<40}{self.allowed_mbps:>10.1f}"
            f"  link {self.link_mbps:.0f} less {self.margin:.0%}: {verdict}",
            "",
            f"burst (reported for acceptance, not admitted): "
            f"{self.burst_bits / 1e6:.1f} Mbit per trigger = "
            f"{self.burst_s * 1e3:.1f} ms on the {self.burst_link_mbps:.1f} Mbit/s "
            "the other terms leave",
        ]
        rows += [f"  period of {n}: {p * 1e3:.1f} ms" for n, p in self.periods]
        return "\n".join(rows)


def budget(settings: Settings, link_mbps: float | None = None) -> Budget:
    """Rule 7's sum and burst for one host; ``link_mbps`` overrides the recorded speed.

    The relay passes the lower of the recorded and the real speed, so a link
    that negotiated down fails the check rather than passing on paper.
    """
    terms: list[Term] = []
    saved = {n: w for n, w in settings.writers.items() if w.saved}
    for name, w in settings.writers.items():
        shape = f"{w.max_width}x{w.max_height}x{w.channels}x{w.bytes_per_pixel} B"
        terms.append(
            Term(
                "writer",
                name,
                w.acquisition_hz * w.frame_bits / 1e6 if w.saved else 0.0,
                f"{shape} at {w.acquisition_hz:g} Hz"
                if w.saved
                else f"{shape}, not saved: no scan reservation",
            )
        )
    per_stream: list[float] = []
    for cam in settings.cameras.values():
        stream = cam.max_display_hz * cam.largest_form_bits() / 1e6
        per_stream += [stream] * cam.stream_cap
    host_cap = settings.relay.host_stream_cap
    if host_cap is not None:
        per_stream = sorted(per_stream, reverse=True)[:host_cap]
    terms.append(
        Term(
            "viewers",
            "relay",
            sum(per_stream),
            f"{len(per_stream)} streams at their caps, uncompressed",
        )
    )
    for name, w in settings.writers.items():
        if w.mjpeg_clients:
            terms.append(
                Term(
                    "mjpeg",
                    name,
                    w.mjpeg_mbps,
                    f"{w.mjpeg_clients} x {w.mjpeg_mbps_per_client:g}",
                )
            )
    terms += [
        Term("reader", r.name, r.mbps, r.note) for r in settings.relay.other_readers
    ]
    sources = tuple(
        (
            name,
            w.pv,
            w.pva_server,
            "loopback"
            if is_loopback(server_host(w.pva_server))
            else "an address serve checks is this host's",
        )
        for name, w in settings.writers.items()
    )
    return Budget(
        terms=tuple(terms),
        burst_bits=sum(w.frame_bits for w in saved.values()),
        periods=tuple((n, 1 / w.acquisition_hz) for n, w in saved.items()),
        link_mbps=settings.relay.link_mbps if link_mbps is None else link_mbps,
        margin=settings.relay.margin,
        sources=sources,
    )
