"""The setups page at /setups: every setup of the experiment, chosen from one list and applied by the module.

The list is the module's (``/api/actions``, :func:`screens.action_router`'s
pass-throughs): every file in the experiment's ``setups/``, so a setup committed
in the configurator appears here with no screen to edit. The page applies the
chosen one as a screen button does: the module runs it, every ``set`` through
its gates (grant, allow, hazard, run lock, bounds, journal), and the page asks
once, sends once and shows the run. Its links open the configurator on the
chosen setup and on the experiment's setups (where a new one starts); without
a configured editor they are left out.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from geecs_control_room.settings import Settings

#: The setup name's place in the edit link's template, filled by the page.
NAME_SLOT = "__SETUP__"


def router(settings: Settings) -> APIRouter:
    """The setups page."""
    r = APIRouter()

    @r.get("/setups", response_class=HTMLResponse)
    async def setups_page(request: Request) -> HTMLResponse:
        context = {
            "edit_template": settings.editor_url("setup", f"{NAME_SLOT}.yaml"),
            "library_url": settings.editor_url("setup", ""),
            "name_slot": NAME_SLOT,
        }
        return request.app.state.templates.TemplateResponse(
            request, "setups.html", context
        )

    return r
