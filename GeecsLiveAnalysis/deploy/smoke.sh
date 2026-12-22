#!/usr/bin/env bash
# The image's smoke test: start it on a frame-only recipe, with no network,
# and wait for the IOC's start line. It proves what the unit tests cannot:
# the image's own Python, softioc's iocInit, p4p and OpenCV load, the
# entrypoint runs as a non-root user, and Core_RBV names the commit given.
#   GeecsLiveAnalysis/deploy/smoke.sh <image> [<expected commit>]
set -euo pipefail

image=$1
commit=${2:-}
name=live-analysis-smoke-$$
config=$(mktemp -d)
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$config"' EXIT

cat > "$config/Smoke.yaml" <<'YAML'
schema_version: 3
device: UC_Smoke
input: {kind: camera, format: device_hdf5}
steps:
  - {step: background_constant, level: 10}
measure: {kind: beam}
YAML
cat > "$config/instance.yaml" <<'YAML'
schema_version: 1
prefix: "smoke:smoke_com:"
stream: "smoke:uc_smoke:PVA:OUTPUT"
recipe: Smoke.yaml
sample: {elements: [x_CoM, y_CoM]}
YAML
# The image runs as uid 1000, not as the runner's user.
chmod 755 "$config"
chmod 644 "$config"/*.yaml

docker run -d --platform linux/amd64 --name "$name" --network none -v "$config:/config:ro" "$image" >/dev/null

started=""
for _ in $(seq 60); do
    log=$(docker logs "$name" 2>&1)
    if grep -q "smoke:smoke_com:: Smoke.yaml@" <<<"$log"; then
        started=$(grep "smoke:smoke_com:: Smoke.yaml@" <<<"$log")
        break
    fi
    if [ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]; then
        echo "$log"
        echo "::error::the image exited before the IOC started" >&2
        exit 1
    fi
    sleep 1
done
if [ -z "$started" ]; then
    docker logs "$name" 2>&1
    echo "::error::no start line within 60 s" >&2
    exit 1
fi
echo "$started"

uid=$(docker exec "$name" id -u)
if [ "$uid" = 0 ]; then
    echo "::error::the image runs as root" >&2
    exit 1
fi
if [ -n "$commit" ] && ! grep -q "geecs-analysis .* @${commit:0:12}" <<<"$started"; then
    echo "::error::the start line (Core_RBV's identity) does not name commit ${commit:0:12}" >&2
    exit 1
fi
echo "smoke: ok (uid $uid)"
