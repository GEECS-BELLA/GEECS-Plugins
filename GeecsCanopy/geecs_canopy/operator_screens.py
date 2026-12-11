"""Serve validated Screen IR and batched verdicts for the module's own experiment."""

from __future__ import annotations

import asyncio
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from geecs_schemas.home_layout import ScreenName
from geecs_schemas.screen_ir import screen_bindings
from geecs_schemas.screens import SCREENS_DIRNAME

from geecs_canopy.freshness import view
from geecs_canopy.gates import Refusal
from geecs_canopy.module import DevicesUnavailable, Module
from geecs_canopy.native import Resolved


@lru_cache(maxsize=64)
def _validated(raw: bytes) -> dict:
    document = json.loads(raw)
    bindings = sorted(screen_bindings(document))
    return {
        "screen": document,
        "reads": [a for a, write in bindings if not write],
        "targets": [a for a, write in bindings if write],
    }


def _load(root: Path, folder: Path, name: str) -> dict:
    path = folder / SCREENS_DIRNAME / f"{name}.screen.json"
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("screen is outside the configs root")
    return _validated(path.read_bytes())


def _check_experiment(module: Module, name: str) -> None:
    if name != module.settings.experiment:
        raise Refusal(409, "experiment_mismatch", "Experiment mismatch")


def screen_router(module: Module) -> APIRouter:
    """One screen document on open, one batch of device verdicts per viewer refresh."""
    router = APIRouter()
    cache: dict[str, tuple[float, Resolved, dict]] = {}

    @router.get("/v1/screens/{experiment}/state")
    async def state(experiment: str, device: list[str] = Query(default=[])) -> Any:
        _check_experiment(module, experiment)
        devices = await module.devices()
        now = time.monotonic()
        # Only real roster entries are cached. Prune devices removed by a reload.
        for missing in cache.keys() - devices.keys():
            del cache[missing]
        result = {}
        for name in dict.fromkeys(device):
            if (current := devices.get(name)) is None:
                continue
            hit = cache.get(name)
            if hit is None or hit[0] <= now or hit[1] is not current:
                data = view(
                    current,
                    module.tracker,
                    module.settings.stale_after_s,
                    bindings_only=True,
                )
                data["source"] = current.source
                hit = cache[name] = (now + 0.5, current, data)
            result[name] = hit[2]
        return {"experiment": experiment, "devices": result}

    @router.get("/v1/screens/{experiment}/documents/{name}")
    async def document(experiment: str, name: ScreenName) -> Any:
        _check_experiment(module, experiment)
        try:
            screen = await asyncio.to_thread(
                _load, module.settings.configs_root, module.settings.folder, name
            )
        except FileNotFoundError as exc:
            raise Refusal(404, "not_found", "Screen unavailable") from exc
        except (ValueError, OSError) as exc:
            raise Refusal(422, "invalid_screen", f"Screen unreadable: {exc}") from exc
        names = {
            address.split("/")[2]
            for address in screen["reads"] + screen["targets"]
            if address.startswith("geecs://")
        }
        if names:
            missing = names.difference(await module.devices())
            if missing:
                if module.sources.get("gateway", {}).get("error"):
                    raise DevicesUnavailable("Gateway roster unavailable")
                raise Refusal(
                    422,
                    "invalid_screen",
                    "Unknown screen devices: " + ", ".join(sorted(missing)),
                )
        return {"experiment": experiment, **screen}

    return router
