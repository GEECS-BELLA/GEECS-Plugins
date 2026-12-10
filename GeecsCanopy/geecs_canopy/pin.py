"""The Canopy build this package runs in: the fleet pin, bumped only in a reviewed PR.

The one record of it. ``deploy/render_conf.sh`` reads ``CANOPY_IMAGE`` for
the derived image's base; a startup self-test compares ``CANOPY_COMMIT``
with the installed ``canopy`` distribution's version
(``0.0.2.devN+g<commit>…``). Never ``latest``: Canopy has no releases and
its tags are short SHAs of ``main``.
"""

CANOPY_COMMIT = "c23ec80"
CANOPY_IMAGE = "ghcr.io/slaclab/canopy@sha256:2d0d149d0eb0f2b438f32c64161346d4fc0bf32da1a464eb65d9bc6a9daf90f7"
