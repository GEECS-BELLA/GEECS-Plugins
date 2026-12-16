#!/usr/bin/env bash
# The wavefront image's smoke test, with no network and no WaveKit (which is
# never in an image): its Python loads what an instance loads, as a non-root
# user that may write where it must, and its Wine starts a Windows program.
#   GeecsLiveAnalysis/deploy/smoke_wavefront.sh <image> [<expected commit>]
set -euo pipefail

image=$1
commit=${2:-}

docker run --rm --platform linux/amd64 --network none --tmpfs /work:mode=1777 \
    --entrypoint bash -e EXPECTED="$commit" "$image" -euo pipefail -c '
    [ "$(id -u)" != 0 ] || { echo "::error::the image runs as root" >&2; exit 1; }
    touch /state/probe /work/probe
    geecs-live-wavefront --help >/dev/null
    python -c "import p4p.client.thread, softioc.builder, softioc.asyncio_dispatcher, geecs_live_analysis.wavefront.ioc"
    [ -z "$EXPECTED" ] || [ "$GEECS_BUILD_COMMIT" = "$EXPECTED" ] || { echo "::error::built from $GEECS_BUILD_COMMIT, not $EXPECTED" >&2; exit 1; }
    said=$(timeout 120 wine cmd /c "echo windows" | tr -d "\r")
    [ "$said" = windows ] || { echo "::error::Wine said: $said" >&2; exit 1; }
    echo "smoke: ok (uid $(id -u), $(wine --version))"'
