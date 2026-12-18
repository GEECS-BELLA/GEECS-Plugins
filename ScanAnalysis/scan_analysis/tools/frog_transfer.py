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

The wanted FROG's recipe should already remove its own optics (its
``window_material``) and, ideally, take its branch from a compressor
scan: the table inherits its time direction. The measured FROG's recipe
must run **without** a ``transfer`` input for that scan: its tables would
already carry the old table, and the new one would be only the residual.
An existing ``--out`` is refused unless ``--replace`` is given. The summary printed says how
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

_SHOT = re.compile(r"_(\d+)\.txt$")


def read_spectra(folder: Path) -> dict[int, Spectrum]:
    """Every shot's ``-spectrum`` table in one analysis folder, by shot number."""
    from geecs_data_utils.io.tables import read_table

    spectra = {}
    for path in sorted(folder.glob("*.txt")):
        match = _SHOT.search(path.name)
        if match is None:
            continue
        # columns by label (each headed "label [unit]"), never by position
        table = read_table(path)
        by_label = {name.split(" [")[0]: name for name in table.columns}
        spectra[int(match.group(1))] = Spectrum(
            *(
                table.floats(by_label[label])
                for label in ("wavelength", "spectral_intensity", "spectral_phase")
            )
        )
    if not spectra:
        raise FileNotFoundError(f"no -spectrum tables in {folder}")
    return spectra


def transfer_for_scan(
    scan_folder: Path | str, wanted: str, measured: str, *, floor: float = FLOOR
) -> Transfer:
    """The transfer table between two FROG outputs of one scan.

    ``wanted`` and ``measured`` are the recipes' output names (the folders
    ``<name>-spectrum`` under the scan's analysis folder); ``scan_folder``
    is ``.../scans/ScanNNN``.
    """
    from geecs_data_utils.scan_info import analysis_folder_for

    analysis = analysis_folder_for(Path(scan_folder))
    a = read_spectra(analysis / f"{wanted}-spectrum")
    b = read_spectra(analysis / f"{measured}-spectrum")
    shots = sorted(set(a) & set(b))
    if not shots:
        raise ValueError(f"no shot has tables from both {wanted} and {measured}")
    return transfer([a[s] for s in shots], [b[s] for s in shots], floor=floor)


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
        raise SystemExit(
            f"{out} exists; pass --replace to overwrite it (and check the measured "
            "recipe ran without that table, or the new one is only a residual)"
        )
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
    result = transfer_for_scan(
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
            "table": str(out),
        },
        sys.stdout,
        indent=2,
    )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
