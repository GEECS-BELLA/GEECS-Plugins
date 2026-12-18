r"""Make a FROG transfer table from a scan two FROGs recorded together.

The file edge of :mod:`geecs_analysis.algorithms.frog_transfer`: read the
``-spectrum`` tables two ``frog_ptycho`` recipes wrote for one scan
(``analysis/ScanNNN/<output>-spectrum/``), pair them by shot number, and
write the table a recipe names as its ``transfer`` input — the static
difference ``wanted − measured``, e.g. the in-vacuum FROG's pulse minus a
leakage FROG's::

    python -m scan_analysis.tools.frog_transfer SCAN_FOLDER \\
        --wanted FROG-HPD-1-Temporal --measured FROG-LB-1-Temporal \\
        --out ~/configs/.../calibrations/PW/frog_lb_to_vacuum.tsv

The wanted FROG's recipe should remove its own optics (its
``window_material``) and, ideally, take its branch from a compressor
scan: the table inherits its time direction. Its ``-spectrum-corrected``
tables (that pulse) are read when the scan has them, else its
``-spectrum`` ones. The measured FROG's ``-spectrum`` tables are read:
the pulse as retrieved, which never carries a transfer table, so a
measured recipe already applying an older table still gives the whole
difference. The table is applied to the retrieved pulse after any window,
so the measured recipe should carry no window of its own (its optics are
what the table holds). An existing ``--out`` is refused unless
``--replace`` is given. The summary printed says which tables were read, how
many shots there were, how many needed the measured FROG's other branch,
and the shot-to-shot spread of the difference (rad, intensity-weighted).

The output goes only where you name it, into a folder that already
exists: nothing is ever written next to the data (root CLAUDE.md,
"Analysis code is a consumer of scan folders, never a producer").
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional, Sequence

from geecs_analysis.algorithms.frog_transfer import FLOOR, Spectrum, Transfer, transfer
from geecs_analysis.measures.frog_ptycho import CORRECTED_FOLDER, CORRECTED_SUFFIX

_SHOT = re.compile(r"_(\d+)\.txt$")


def read_spectra(folder: Path) -> dict[int, Spectrum]:
    """Every shot's ``-spectrum`` (or ``-spectrum-corrected``) table in one analysis folder, by shot number."""
    from geecs_data_utils.io.tables import read_table

    spectra = {}
    for path in sorted(folder.glob("*.txt")):
        match = _SHOT.search(path.name)
        if match is None:
            continue
        # columns by label (each headed "label [unit]"; a corrected table's
        # labels end in _corrected), never by position
        table = read_table(path)
        by_label = {
            name.split(" [")[0].removesuffix(CORRECTED_SUFFIX): name
            for name in table.columns
        }
        spectra[int(match.group(1))] = Spectrum(
            *(
                table.floats(by_label[label])
                for label in ("wavelength", "spectral_intensity", "spectral_phase")
            )
        )
    if not spectra:
        raise FileNotFoundError(f"no -spectrum tables in {folder}")
    return spectra


def wanted_folder(analysis: Path, wanted: str) -> Path:
    """The wanted FROG's tables: its corrected pulse's when written, else its retrieved pulse's.

    A run writes a shot's corrected table after its retrieved one, and a
    run without a correction writes none, so corrected tables older than
    the retrieved ones (or for other shots) are a correcting run's
    leftovers under a later one that did not correct: refused, not read.
    """
    plain = analysis / f"{wanted}-spectrum"
    corrected = analysis / f"{wanted}-spectrum{CORRECTED_FOLDER}"
    if not corrected.is_dir():
        return plain

    def by_shot(folder: Path) -> dict[int, float]:
        stamps = {}
        for path in folder.glob("*.txt"):
            match = _SHOT.search(path.name)
            if match is not None:
                stamps[int(match.group(1))] = path.stat().st_mtime
        return stamps

    fresh, kept = by_shot(plain), by_shot(corrected)
    if fresh and (set(fresh) != set(kept) or any(kept[s] < fresh[s] for s in fresh)):
        raise ValueError(
            f"{corrected.name} does not match {plain.name} (other shots, or older "
            f"files): a correcting run's leftovers under a later run without a "
            f"correction. Rerun {wanted} with its window, or move {corrected.name} aside."
        )
    return corrected


def transfer_for_scan(
    scan_folder: Path | str, wanted: str, measured: str, *, floor: float = FLOOR
) -> tuple[Transfer, Path, Path]:
    """The transfer table between two FROG outputs of one scan, and the two folders read.

    ``wanted`` and ``measured`` are the recipes' output names; the wanted
    FROG's tables are :func:`wanted_folder`'s, the measured FROG's its
    ``<name>-spectrum`` (as retrieved). ``scan_folder`` is
    ``.../scans/ScanNNN``.
    """
    from geecs_data_utils.scan_info import analysis_folder_for

    analysis = analysis_folder_for(Path(scan_folder))
    folders = (wanted_folder(analysis, wanted), analysis / f"{measured}-spectrum")
    a, b = (read_spectra(folder) for folder in folders)
    shots = sorted(set(a) & set(b))
    if not shots:
        raise ValueError(f"no shot has tables from both {wanted} and {measured}")
    return (
        transfer([a[s] for s in shots], [b[s] for s in shots], floor=floor),
        *folders,
    )


def write_table(result: Transfer, path: Path) -> None:
    """The table as the ``transfer`` input reads it (tab-separated, a header)."""
    with path.open("w") as out:
        out.write("wavelength_nm\tphase_rad\tamplitude_ratio\n")
        for row in result.rows():
            out.write("\t".join(f"{value:.6g}" for value in row) + "\n")


def _output(path: str, replace: bool) -> Path:
    """An output path whose folder already exists; never create one."""
    out = Path(path).expanduser()
    if not out.parent.is_dir():
        raise SystemExit(f"{out.parent} does not exist; this tool creates no folders")
    if out.exists() and not replace:
        raise SystemExit(f"{out} exists; pass --replace to overwrite it")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line: make the table, write it, print the summary as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scan_folder", help=".../scans/ScanNNN")
    parser.add_argument(
        "--wanted", required=True, help="output name of the wanted FROG"
    )
    parser.add_argument(
        "--measured", required=True, help="output name of the measured FROG"
    )
    parser.add_argument("--out", required=True, help="the table to write")
    parser.add_argument(
        "--floor", type=float, default=FLOOR, help="band floor (fraction of peak)"
    )
    parser.add_argument(
        "--replace", action="store_true", help="overwrite an existing --out"
    )
    args = parser.parse_args(argv)
    out = _output(args.out, args.replace)
    result, wanted_tables, measured_tables = transfer_for_scan(
        args.scan_folder, args.wanted, args.measured, floor=args.floor
    )
    write_table(result, out)
    json.dump(
        {
            "shots": result.shots,
            "flipped": result.flipped,
            "rms_rad": result.rms_rad,
            "band_nm": [
                float(result.wavelength_nm[0]),
                float(result.wavelength_nm[-1]),
            ],
            "wanted_tables": wanted_tables.name,
            "measured_tables": measured_tables.name,
            "table": str(out),
        },
        sys.stdout,
        indent=2,
    )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
