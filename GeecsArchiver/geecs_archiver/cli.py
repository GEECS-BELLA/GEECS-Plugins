"""``geecs-archiver`` — the command line.

``onboard``   derive the experiment's archive set, diff it against the
              appliance, apply, then wait for the new PVs to connect
``list``      print the derived set (no appliance needed; ``--no-db``: the
              registry pass alone, from a configs-repo checkout, offline)
``status``    the appliance's metrics and this experiment's PV counts
``export-config``  the appliance's own configuration snapshot as JSON

Two passes derive the set: the DB pass (the gateway's PVs) and the registry
pass (the records native IOCs serve, from ``native_devices.yaml`` and
``panel_devices.yaml``); every PV is listed with its source.

Exit status: 0 ok · 1 drift (a wanted PV nothing serves, a request the
appliance refused, a device both the DB and the registry own, or a registry
device the pass cannot resolve) · 2 usage (no experiment / URL, or pauses
and aborts larger than the guard without ``--yes``) · 3 the appliance did not answer.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import get_args
from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import ValidationError

from geecs_archiver import config
from geecs_archiver.archive_set import (
    ArchiveCandidate,
    ArchiveSet,
    PolicyError,
    Sampling,
    Source,
    build_archive_set,
    sampling_for,
)
from geecs_archiver.mgmt_client import MgmtClient, MgmtError
from geecs_archiver.onboard import apply, plan_onboarding, stuck_requests, verify

EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_USAGE = 2
EXIT_UNREACHABLE = 3

#: More pauses and aborts than this in one run need ``--yes`` — a half-empty device
#: table (DB maintenance, flipped ``enabled`` flags) must not silently pause
#: the experiment.
PAUSE_GUARD = 10


class UsageError(Exception):
    """A missing input the caller must supply (exit 2)."""


def _prefix(experiment: str) -> str:
    from geecs_core.pv_naming import pv_name

    return pv_name(experiment) + ":"


def _resolve_experiment(args: argparse.Namespace) -> str:
    experiment = args.experiment or config.experiment_name()
    if not experiment:
        raise UsageError(
            "no experiment: pass --experiment or set config.ini [Experiment] expt"
        )
    return experiment


def _resolve_url(args: argparse.Namespace) -> str:
    url = args.url or config.archiver_url()
    if not url:
        raise UsageError(
            "no appliance URL: pass --url, set GEECS_ARCHIVER_URL, or config.ini [archiver] url"
        )
    return url


Desired = dict[str, tuple[ArchiveCandidate, Sampling]]

#: What serves each source's PVs, for the never-connected line.
SERVER = {"db": "the gateway", "registry": "its IOC", "include": "its IOC"}


def _desired(args: argparse.Namespace, experiment: str) -> tuple[Desired, ArchiveSet]:
    base = config.scanner_configs_base()
    if base is None or not (base / experiment).is_dir():
        # An unmounted share or a wrong path is not "no native devices": an
        # empty registry would have onboard pause every native PV's history.
        raise UsageError(
            f"the configs repository's {experiment!r} folder cannot be found "
            f"(configs base: {base}); the registry pass needs it — set "
            "[Paths] scanner_config_root_path, GEECS_PLUGINS_CONFIGS or "
            "GEECS_SCANNER_CONFIG_DIR"
        )
    policy_file = (
        Path(args.policy) if args.policy else config.policy_path(experiment, base)
    )
    derived_file = (
        Path(args.derived)
        if args.derived
        else config.derived_channels_path(experiment, base)
    )
    policy = config.load_policy(policy_file)
    derived = config.load_derived_channels(derived_file)
    archive_set = build_archive_set(
        experiment,
        policy=policy,
        derived=derived,
        registry=config.load_native_devices(
            config.native_devices_path(experiment, base)
        ),
        panels=config.load_panel_devices(config.panel_devices_path(experiment, base)),
        use_db=not getattr(args, "no_db", False),
    )
    desired = {c.pv: (c, sampling_for(c.pv, policy)) for c in archive_set.candidates}
    return desired, archive_set


def _report_sources(experiment: str, desired: Desired, archive_set: ArchiveSet) -> str:
    """One line of counts by source, and the registry pass's conflicts and skips on stderr."""
    counts = {"db": 0, "registry": 0, "include": 0}
    for candidate, _ in desired.values():
        counts[candidate.source] = counts.get(candidate.source, 0) + 1
    report = archive_set.registry
    for line in report.conflicts:
        print(f"  ! conflict: {line}", file=sys.stderr)
    for line in report.unresolved:
        print(f"  ! unresolved: {line}", file=sys.stderr)
    for line in report.skipped:
        print(f"  - not archived: {line}", file=sys.stderr)
    unchecked = (
        "" if report.db_checked else " (DB not read: not checked against its roster)"
    )
    return (
        f"{experiment}: {len(desired)} PVs wanted — db {counts['db']}, "
        f"registry {counts['registry']}"
        f"{f', native include {n}' if (n := counts['include']) else ''}{unchecked}"
    )


def _never_connected(pv: str, desired: Desired) -> str:
    entry = desired.get(pv)
    source = entry[0].source if entry is not None else "db"
    return (
        f"  ! never connected: {pv}  [{source}] "
        f"(the rule wants it; {SERVER.get(source, 'nothing')} does not serve it)"
    )


def cmd_list(args: argparse.Namespace) -> int:
    """Print the derived archive set, one PV per line (``--json`` for the full records)."""
    experiment = _resolve_experiment(args)
    desired, archive_set = _desired(args, experiment)
    if args.json:
        json.dump(
            [
                {
                    "pv": c.pv,
                    "device": c.device,
                    "variable": c.variable,
                    "kind": c.kind,
                    "dtype": c.dtype,
                    "source": c.source,
                    "samplingperiod": s.period,
                    "samplingmethod": s.method,
                }
                for c, s in desired.values()
            ],
            sys.stdout,
            indent=1,
        )
        print()
    else:
        # Grouped by source in Source's order (the DB's, the registry's, the
        # native includes'), so each set reads as one block and none is left out.
        for source in get_args(Source):
            for pv, (c, s) in desired.items():
                if c.source == source:
                    print(
                        f"{pv:60s} {c.source:8s} {c.kind:9s} {c.dtype:7s} "
                        f"{s.period:g}s {s.method}"
                    )
    print(f"# {_report_sources(experiment, desired, archive_set)}", file=sys.stderr)
    return EXIT_DRIFT if archive_set.registry.drift else EXIT_OK


def cmd_onboard(args: argparse.Namespace) -> int:  # noqa: C901, PLR0912
    """Reconcile the appliance with the derived set; exit 1 on drift, 2 on an unguarded mass pause."""
    experiment = _resolve_experiment(args)
    url = _resolve_url(args)
    desired, archive_set = _desired(args, experiment)
    prefix = _prefix(experiment)
    rc = EXIT_DRIFT if archive_set.registry.drift else EXIT_OK
    with MgmtClient(url) as client:
        archived = client.get_all_pvs()
        to_check = sorted(
            set(desired) | {pv for pv in archived if pv.lower().startswith(prefix)}
        )
        statuses = client.get_pv_status(to_check)
        plan = plan_onboarding(
            {pv: s for pv, (_, s) in desired.items()},
            statuses=statuses,
            archived_pvs=archived,
            prefix=prefix,
            never_connected=[
                str(r.get("pvName", "")) for r in client.never_connected()
            ],
            aliases=client.get_all_aliases(),
        )
        if args.no_pause:
            plan.to_pause.clear()
            plan.to_abort.clear()
        print(
            f"{_report_sources(experiment, desired, archive_set)}; plan: {plan.summary()}"
        )
        if args.verbose or args.dry_run:
            for req in plan.to_archive:
                source = desired[req["pv"]][0].source
                print(
                    f"  + {req['pv']}  [{source}] ({req['samplingperiod']} s {req['samplingmethod']})"
                )
            for pv in plan.to_resume:
                print(f"  > resume {pv}")
            for pv, s in plan.to_retune:
                print(f"  ~ retune {pv} -> {s.period:g} s {s.method}")
            for pv in plan.to_pause:
                print(f"  - pause  {pv}")
            for pv in plan.to_abort:
                print(f"  x abort  {pv}  (requested, never connected)")
        # The drift alarm, on EVERY run: wanted PVs stuck in the appliance's
        # archive-request workflow because they never answered on CA.
        stuck = stuck_requests(client, desired)
        for pv in stuck:
            print(_never_connected(pv, desired))
        if stuck:
            rc = EXIT_DRIFT
        dropped = len(plan.to_pause) + len(plan.to_abort)
        if dropped > PAUSE_GUARD and not args.yes:
            print(
                f"refusing to pause or abort {dropped} PVs (> {PAUSE_GUARD}) without --yes — "
                "is the database complete? (nothing was sent)",
                file=sys.stderr,
            )
            return EXIT_USAGE
        if args.dry_run or plan.is_noop:
            return rc
        # An unresolved registry device has no candidates, so the plan would
        # pause its existing history: change nothing until the config is fixed.
        if archive_set.registry.unresolved:
            print(
                f"refusing to change the appliance while {len(archive_set.registry.unresolved)} "
                "registry device(s) are unresolved — their history would be paused "
                "(nothing was sent; fix the registry or panel data, or use --dry-run)",
                file=sys.stderr,
            )
            return EXIT_DRIFT
        report = apply(client, plan)
        for rejected in report.rejected:
            print(f"  ! {rejected.get('pvName')}: {rejected.get('status')}")
            rc = EXIT_DRIFT
        new_pvs = [req["pv"] for req in plan.to_archive] + plan.to_resume
        if not new_pvs or args.wait <= 0:
            return rc
        print(
            f"waiting up to {args.wait:g} s for {len(new_pvs)} PV(s) to archive and connect …"
        )
        result = verify(client, new_pvs, wait_s=args.wait)
        print(
            f"  archived+connected {len(result.archived)}, never connected {len(result.never_connected)}, "
            f"pending {len(result.pending)}, other {len(result.other)}"
        )
        for pv in result.never_connected:
            print(_never_connected(pv, desired))
        for pv in result.pending:
            print(
                f"  ? still pending:   {pv}  (rerun later; it stays on the appliance's request list)"
            )
        for status in result.other:
            print(f"  ? {status.pv}: {status.status} connected={status.connected}")
        return rc if result.ok else EXIT_DRIFT


def cmd_status(args: argparse.Namespace) -> int:
    """The appliance's metrics, and this experiment's share of its PVs."""
    url = _resolve_url(args)
    experiment = args.experiment or config.experiment_name()
    with MgmtClient(url) as client:
        versions = client.versions()
        metrics = client.appliance_metrics()
        print(f"{url}: {versions.get('mgmt_version', '?')}")
        for key in (
            "pvCount",
            "connectedPVCount",
            "disconnectedPVCount",
            "eventRate",
            "dataRateGBPerDay",
            "dataRateGBPerYear",
            "status",
        ):
            if key in metrics:
                print(f"  {key:22s} {metrics[key]}")
        if experiment:
            prefix = _prefix(experiment)
            mine = [pv for pv in client.get_all_pvs() if pv.lower().startswith(prefix)]
            disconnected = [
                str(row.get("pvName"))
                for row in client.currently_disconnected()
                if str(row.get("pvName", "")).lower().startswith(prefix)
            ]
            stuck = [
                str(row.get("pvName"))
                for row in client.never_connected()
                if str(row.get("pvName", "")).lower().startswith(prefix)
            ]
            print(
                f"  {experiment}: {len(mine)} PVs under {prefix!r}, {len(disconnected)} disconnected, {len(stuck)} never connected"
            )
            for pv in sorted(disconnected)[:20]:
                print(f"    disconnected:    {pv}")
            for pv in sorted(stuck)[:20]:
                print(f"    never connected: {pv}")
    return EXIT_OK


def cmd_export_config(args: argparse.Namespace) -> int:
    """Write the appliance's ``exportConfig`` JSON (stdout or ``--out``)."""
    url = _resolve_url(args)
    with MgmtClient(url) as client:
        data = client.export_config()
    text = json.dumps(data, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(data)} PVs)", file=sys.stderr)
    else:
        print(text)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """The ``geecs-archiver`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="geecs-archiver",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, *, needs_url: bool) -> None:
        p.add_argument(
            "--experiment",
            help="GEECS experiment (default: config.ini [Experiment] expt)",
        )
        if needs_url:
            p.add_argument(
                "--url",
                help="appliance base URL, e.g. http://host:17665 (default: GEECS_ARCHIVER_URL or config.ini [archiver] url)",
            )

    def rule_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--policy",
            help="archive_policy.yaml (default: the experiment's file in the configs repo, if any)",
        )
        p.add_argument(
            "--derived",
            help="the gateway's derived_channels.yaml (default: the experiment's file, if any)",
        )

    p = sub.add_parser(
        "list", help="print the derived archive set (no appliance needed)"
    )
    common(p, needs_url=False)
    rule_args(p)
    p.add_argument("--json", action="store_true", help="full records as JSON")
    p.add_argument(
        "--no-db",
        action="store_true",
        help=(
            "read no database: the registry pass alone (native_devices.yaml + "
            "panel_devices.yaml), offline; GEECS_PLUGINS_CONFIGS names a checkout"
        ),
    )
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("onboard", help="reconcile the appliance with the derived set")
    common(p, needs_url=True)
    rule_args(p)
    p.add_argument(
        "--dry-run", action="store_true", help="print the plan; send nothing"
    )
    p.add_argument(
        "--no-pause",
        action="store_true",
        help="never pause or abort PVs the rule no longer wants",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help=f"allow pausing or aborting more than {PAUSE_GUARD} PVs in one run",
    )
    p.add_argument(
        "--wait",
        type=float,
        default=300.0,
        help="seconds to wait for new PVs to connect (0 = do not wait)",
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="list every planned change"
    )
    p.set_defaults(func=cmd_onboard)

    p = sub.add_parser(
        "status", help="appliance metrics and this experiment's PV counts"
    )
    common(p, needs_url=True)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser(
        "export-config",
        help="the appliance's configuration snapshot (importConfig restores it)",
    )
    common(p, needs_url=True)
    p.add_argument("--out", help="write here instead of stdout")
    p.set_defaults(func=cmd_export_config)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except UsageError as exc:
        print(f"geecs-archiver: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (ValidationError, PolicyError, FileNotFoundError, yaml.YAMLError) as exc:
        # A malformed or missing policy / derived-channels file: refuse to run,
        # as a usage error, never as a traceback with the drift exit code.
        print(
            f"geecs-archiver: cannot load a configuration document: {exc}",
            file=sys.stderr,
        )
        return EXIT_USAGE
    except MgmtError as exc:
        print(f"geecs-archiver: {exc}", file=sys.stderr)
        return EXIT_UNREACHABLE


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
