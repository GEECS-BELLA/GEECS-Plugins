"""Rule 7: a host's worst-case scan writes and readers fit its link.

For each host, in Mbit/s, every term by name:

- scan writes: every scan writer on the host, served or not, at its
  acquisition rate × its largest permitted frame (``max_width`` ×
  ``max_height`` × its storage bytes per pixel);
- viewers: every stream the caps allow × the camera's display cap × the
  largest form a stream can get, uncompressed (uint16 on the wire); with a
  host stream cap, only the largest that many streams;
- MJPEG: each writer's per-client load × its client count;
- other readers: each named allowance outside the relay.

Nothing is counted compressed: a compression ratio is neither a byte
guarantee nor per-frame. The sum must not pass the link less the margin.

The burst: at one trigger every writer's frame leaves together, so the
writers' frame bits ÷ the link must fit in the shortest trigger period
(1 / the fastest acquisition rate) less the margin.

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
    trigger_hz: float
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
    def burst_s(self) -> float:
        """One trigger's frames from every writer, seconds on the link."""
        return self.burst_bits / (self.link_mbps * 1e6)

    @property
    def burst_allowed_s(self) -> float:
        """The shortest trigger period less the margin."""
        return (1 - self.margin) / self.trigger_hz

    @property
    def sum_fits(self) -> bool:
        """Whether the sustained sum fits."""
        return self.total_mbps <= self.allowed_mbps

    @property
    def burst_fits(self) -> bool:
        """Whether one trigger's burst fits its period."""
        return self.burst_s <= self.burst_allowed_s

    @property
    def fits(self) -> bool:
        """Whether rule 7 holds: the sum and the burst."""
        return self.sum_fits and self.burst_fits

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
        verdict = "fits" if self.sum_fits else "DOES NOT FIT"
        burst = "fits" if self.burst_fits else "DOES NOT FIT"
        rows += [
            f"{'total':<40}{self.total_mbps:>10.1f}",
            f"{'allowed':<40}{self.allowed_mbps:>10.1f}"
            f"  link {self.link_mbps:.0f} less {self.margin:.0%}: {verdict}",
            "",
            f"burst: {self.burst_bits / 1e6:.1f} Mbit per trigger = "
            f"{self.burst_s * 1e3:.1f} ms on the link, against "
            f"{self.burst_allowed_s * 1e3:.1f} ms (1/{self.trigger_hz:g} Hz less "
            f"{self.margin:.0%}): {burst}",
        ]
        return "\n".join(rows)


def budget(settings: Settings, link_mbps: float | None = None) -> Budget:
    """Rule 7's sum and burst for one host; ``link_mbps`` overrides the recorded speed.

    The relay passes the lower of the recorded and the real speed, so a link
    that negotiated down fails the check rather than passing on paper.
    """
    terms: list[Term] = []
    for name, w in settings.writers.items():
        terms.append(
            Term(
                "writer",
                name,
                w.acquisition_hz * w.frame_bits / 1e6,
                f"{w.max_width}x{w.max_height}x{w.bytes_per_pixel} B "
                f"at {w.acquisition_hz:g} Hz",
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
        burst_bits=sum(w.frame_bits for w in settings.writers.values()),
        trigger_hz=max(w.acquisition_hz for w in settings.writers.values()),
        link_mbps=settings.relay.link_mbps if link_mbps is None else link_mbps,
        margin=settings.relay.margin,
        sources=sources,
    )
