r"""Standalone HASO WaveKit worker: pixels in, wavefront out, one shot per process.

Run by the 64-bit Windows Python the WaveKit SDK ships with (Python 3.8 +
numpy 1.19 — under Wine 6.0.3 a newer numpy crashes at import), natively
on Windows or under Wine on Linux. This file must therefore stay Python
3.8 syntax with numpy 1.19's API and import nothing from this repository.

Usage::

    python.exe _worker.py <workdir>
    python.exe _worker.py --serve      # many jobs, the SDK and its engine kept between them

``<workdir>`` holds ``params.json`` and ``input.himg`` (a real ``.himg``:
the SDK reads files, never memory); the worker writes ``output.npz`` and
``result.json`` there. A ``"reference"`` task instead saves the image's
raw slopes as an SDK ``.has`` file at ``save_slopes`` (and writes only
``result.json``); a later ``"shot"`` task naming that file as
``reference_slopes`` subtracts it from the shot's slopes before the mask
and the filters — the SDK's own ``apply_substractor``, the legacy order. A scan's analysis makes a fresh engine per shot,
because the SDK's spot tracker was seen to carry state from one
``compute_slopes`` to the next. Under ``--serve`` the engine is kept: 60
frames of two lights, with and without a background, a reference and a
mask, in turn, matched a fresh engine's exactly (2026-12-16).

``params.json``::

    {
        "sdk_path": "/mnt/.../WaveKit/wavekit_43",      # holds wavekit_py/ and dlls/x64/
        "sensor_config": "/mnt/.../configs/WFS_....dat", # the sensor's licence + calibration
        "lift": true,                                    # LIFT reconstruction at wavelength_nm
        "wavelength_nm": 800.0,
        "start_subpupil": [87, 64],
        "denoising_strength": 0.0,
        "zonal_prefs": [100, 500, 1e-6],
        "mask": [top, bottom, left, right] or null,      # numpy slice bounds on the slopes grid
        "filters": [tilt_x, tilt_y, curvature, astig_0, astig_45, others],
        "task": "shot",                                  # or "reference", or "identify" (serials only); absent = "shot"
        "reference_slopes": "/tmp/.../reference.has",    # shot task: slopes to subtract, or null
        "save_slopes": "/tmp/.../reference.has"          # reference task: where the .has goes
    }

``output.npz``: ``raw_phase``, ``processed_phase``, ``intensity``,
``slopes_x``, ``slopes_y`` (float32, the SDK's precision) and ``pupil``
(bool), all on the sub-aperture grid. ``result.json``: the image's and
the config's serial numbers and the step timings; on a serial mismatch
only ``result.json`` is written, with ``error``, and the exit code is 3.
"""

import json
import logging
import os
import sys
import time

logger = logging.getLogger("wavekit_worker")

EXIT_USAGE = 2
#: What ``wavekit_py`` writes to, wherever the process was started.
SDK_LOG = "log_dll_load.txt"
EXIT_SERIAL_MISMATCH = 3


def _windows_path(path):
    r"""A path the Windows Python and the SDK can open.

    Under Wine the host hands over Linux paths; Wine's ``Z:`` drive is the
    Unix root, so ``/mnt/share/x`` is ``Z:\mnt\share\x``. The DLLs accept
    a Unix path as it is (Wine's file API does), but Python's import system
    does not, hence the mapping for ``sys.path``; every path is mapped for
    uniformity. A Windows path, or a path on a real Windows host, is
    returned unchanged.
    """
    if sys.platform == "win32" and path.startswith("/"):
        return "Z:" + path.replace("/", "\\")
    return path


def _load_params(workdir):
    with open(os.path.join(workdir, "params.json"), "r") as f:
        return json.load(f)


def _write_result(workdir, payload):
    with open(os.path.join(workdir, "result.json"), "w") as f:
        json.dump(payload, f)


def _require_fit(mask, rows, cols, lift):
    """Stop on a mask meant for the other grid.

    With LIFT an oversized mask is clipped, as it always was; without it a
    mask past the grid is a LIFT one, whose clipped rest is the wrong region.
    """
    top, bottom, left, right = (int(v) for v in mask)
    clipped = bottom > rows or right > cols
    if top >= rows or left >= cols or (clipped and not lift):
        sys.exit(
            "the mask does not fit the %d x %d (rows x columns) slopes grid: its "
            "bounds are in sub-apertures, and lift changes their number (four "
            "times as many each way with it on a LIFT 680)" % (rows, cols)
        )


def _engine(wkpy, config, params, engines):
    """An engine for the job's settings: a new one, or the one ``engines`` keeps for them.

    What an engine is built from is its key, so a kept one never serves a job
    with other settings. ``engines`` is None for a process that does one job.
    """
    lift = bool(params.get("lift", True))
    wavelength = float(params["wavelength_nm"])
    x, y = (int(v) for v in params["start_subpupil"])
    denoising = float(params.get("denoising_strength", 0.0))
    key = (config, lift, wavelength, x, y, denoising)
    if engines is not None and key in engines:
        return engines[key]
    engine = wkpy.HasoEngine(config_file_path=config)
    if lift:
        engine.set_lift_enabled(True, wavelength)
        engine.set_lift_option(True, wavelength)
    engine.set_preferences(wkpy.uint2D(x, y), denoising, False)
    if engines is not None:
        engines.clear()  # one at a time: each holds hundreds of MB with LIFT
        engines[key] = engine
    return engine


def _trim_sdk_log(limit=1000000):
    """Empty the log the SDK keeps in the current folder once it is *limit* bytes.

    It adds about 4 kB a frame: at one a second, 350 MB a day.
    """
    try:
        if os.path.getsize(SDK_LOG) > limit:
            with open(SDK_LOG, "w"):
                pass
    except OSError:
        pass  # none yet, or held open just now: the next frame tries again


def serve():
    """Run jobs until standard input closes: one work directory a line, ``@@DONE <code>`` back.

    The SDK stays loaded, and the engine is kept while the settings stay (a
    start costs seconds). A job that fails drops the engine, so nothing it
    left behind reaches the next. A job's messages go to ``stderr.txt`` in
    its directory.
    """
    engines = {}
    print("@@READY", flush=True)
    for line in iter(sys.stdin.readline, ""):
        workdir = line.rstrip("\r\n")
        if not workdir:
            continue
        code = 0
        with open(os.path.join(workdir, "stderr.txt"), "w") as log:
            kept, sys.stderr = sys.stderr, log
            try:
                run_job(workdir, engines)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
                if not isinstance(exc.code, int):
                    print(exc.code, file=log)
            except Exception:
                code = 1
                handler = logging.StreamHandler(log)
                logger.addHandler(handler)
                logger.exception("the job failed")
                logger.removeHandler(handler)
            finally:
                sys.stderr = kept
        if code:
            engines.clear()
        _trim_sdk_log()
        print("@@DONE %d" % code, flush=True)


def main():
    """One job and exit, or ``--serve``."""
    if len(sys.argv) != 2:
        print("Usage: python.exe _worker.py <workdir> | --serve", file=sys.stderr)
        sys.exit(EXIT_USAGE)
    if sys.argv[1] == "--serve":
        serve()
    else:
        run_job(sys.argv[1])


def run_job(workdir, engines=None):  # noqa: PLR0915
    """Compute one shot's wavefront from the work directory's inputs."""
    params = _load_params(workdir)
    timings = {}
    started = time.time()

    def stamp(name):
        timings[name] = round(time.time() - started, 3)

    sdk = _windows_path(params["sdk_path"])
    if sdk not in sys.path:
        sys.path.insert(0, sdk)
    import numpy as np

    import wavekit_py as wkpy

    stamp("sdk_loaded")

    config = _windows_path(params["sensor_config"])
    image_path = _windows_path(os.path.join(workdir, "input.himg"))
    image = wkpy.Image(image_file_path=image_path)
    image_serial = image.get_haso_serial_number()
    config_serial = wkpy.HasoConfig.get_serial_number(config)
    stamp("image_loaded")
    if image_serial != config_serial:
        message = (
            "sensor mismatch: the image was taken by HASO serial %r but the "
            "configuration %s is for serial %r" % (image_serial, config, config_serial)
        )
        print(message, file=sys.stderr)
        _write_result(
            workdir,
            {
                "error": message,
                "image_serial": image_serial,
                "config_serial": config_serial,
                "timings": timings,
            },
        )
        sys.exit(EXIT_SERIAL_MISMATCH)

    if params.get("task") == "identify":
        _write_result(
            workdir,
            {
                "image_serial": image_serial,
                "config_serial": config_serial,
                "timings": timings,
            },
        )
        return

    engine = _engine(wkpy, config, params, engines)
    phase_set = wkpy.ComputePhaseSet(type_phase=wkpy.E_COMPUTEPHASESET.ZONAL)
    weak, most, residual = params["zonal_prefs"]
    phase_set.set_zonal_prefs(int(weak), int(most), float(residual))
    post = wkpy.SlopesPostProcessor()
    stamp("engine_ready")

    _, raw = engine.compute_slopes(image, False)
    stamp("slopes")

    if params.get("task", "shot") == "reference":
        raw.save_to_file(_windows_path(params["save_slopes"]), "", "")
        stamp("saved")
        _write_result(
            workdir,
            {
                "image_serial": image_serial,
                "config_serial": config_serial,
                "timings": timings,
            },
        )
        return

    def phase_of(slopes):
        data = wkpy.HasoData(hasoslopes=slopes)
        return np.array(wkpy.Compute.phase_zonal(phase_set, data).get_data()[0])

    intensity = np.array(wkpy.Intensity(hasoslopes=raw).get_data()[0])
    raw_phase = phase_of(raw)
    stamp("raw_phase")

    processed = raw
    if params.get("reference_slopes"):
        reference = wkpy.HasoSlopes(
            has_file_path=_windows_path(params["reference_slopes"])
        )
        processed = post.apply_substractor(processed, reference)
        stamp("reference_subtracted")
    mask = params.get("mask")
    if mask is not None:
        top, bottom, left, right = (int(v) for v in mask)
        pupil = wkpy.Pupil(hasoslopes=processed)
        buffer = np.asarray(pupil.get_data(), dtype=bool)
        buffer.fill(False)
        rows, cols = buffer.shape
        _require_fit(mask, rows, cols, params.get("lift", True))
        buffer[max(0, top) : min(rows, bottom), max(0, left) : min(cols, right)] = True
        pupil.set_data(datas=buffer)
        processed = post.apply_pupil(processed, pupil)
    flags = [bool(v) for v in params["filters"]]
    processed = post.apply_filter(processed, *flags)
    processed_phase = phase_of(processed)
    slopes_x, slopes_y = processed.get_slopes()
    pupil_buffer = np.asarray(processed.get_pupil_buffer(), dtype=bool)
    stamp("processed_phase")

    np.savez(
        os.path.join(workdir, "output.npz"),
        raw_phase=np.asarray(raw_phase, dtype=np.float32),
        processed_phase=np.asarray(processed_phase, dtype=np.float32),
        intensity=np.asarray(intensity, dtype=np.float32),
        slopes_x=np.asarray(slopes_x, dtype=np.float32),
        slopes_y=np.asarray(slopes_y, dtype=np.float32),
        pupil=pupil_buffer,
    )
    stamp("written")
    _write_result(
        workdir,
        {
            "image_serial": image_serial,
            "config_serial": config_serial,
            "shape": list(pupil_buffer.shape),
            "timings": timings,
        },
    )


if __name__ == "__main__":
    main()
