#!/usr/bin/env bash
# The image's smoke test: with no network, the image's own Python, aiohttp,
# p4p and numpy load, the entrypoint runs as a non-root user, `check` passes
# on the example settings, and `serve` answers /status over plain HTTP and,
# with a throwaway certificate, over HTTPS. What the unit tests cannot prove:
# the image as built.
#   GeecsFrameRelay/deploy/smoke.sh <image>
set -euo pipefail

image=$1
name=frame-relay-smoke-$$
work=$(mktemp -d)
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$work"' EXIT

here=$(cd "$(dirname "$0")" && pwd)
cp "$here/relay.example.yaml" "$work/plain.yaml"
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
    -keyout "$work/key.pem" -out "$work/cert.pem" -days 1 -subj /CN=smoke \
    -addext subjectAltName=IP:127.0.0.1 2>/dev/null
sed -e 's|^  tls_cert: null|  tls_cert: /config/cert.pem|' \
    -e 's|^  tls_key: null|  tls_key: /config/key.pem|' "$work/plain.yaml" > "$work/tls.yaml"
grep -q '^  tls_cert: /config/cert.pem' "$work/tls.yaml" || { echo "the example lost its tls keys" >&2; exit 1; }
# The image runs as a user that is not the runner's.
chmod 755 "$work"
chmod 644 "$work"/*

run() { docker run --rm --platform linux/amd64 --network none -v "$work:/config:ro" "$image" "$@"; }

uid=$(docker run --rm --platform linux/amd64 --network none --entrypoint id "$image" -u)
[ "$uid" != 0 ] || { echo "the image runs as root" >&2; exit 1; }
run check /config/plain.yaml >/dev/null
echo "check: ok (uid $uid)"

# serve, then ask /status from inside the container (no network to reach it).
serve_and_ask() {
    local settings=$1 scheme=$2
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker run -d --platform linux/amd64 --name "$name" --network none \
        -v "$work:/config:ro" "$image" serve --dev-assume-link "/config/$settings" >/dev/null
    for _ in $(seq 60); do
        if [ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" != true ]; then
            docker logs "$name" >&2
            echo "serve over $scheme: the relay exited" >&2
            return 1
        fi
        # -i: the script below is the probe's stdin; without it python runs nothing.
        if docker exec -i "$name" python - "$scheme" <<'PY' 2>/dev/null; then
import json, ssl, sys, urllib.request
scheme = sys.argv[1]
ctx = ssl.create_default_context(cafile="/config/cert.pem") if scheme == "https" else None
with urllib.request.urlopen(f"{scheme}://127.0.0.1:8890/status", context=ctx, timeout=2) as r:
    body = json.load(r)
assert body["contract"], body
PY
            echo "serve over $scheme: /status ok"
            return 0
        fi
        sleep 1
    done
    docker logs "$name" >&2
    echo "serve over $scheme: no /status in 60 s" >&2
    return 1
}
serve_and_ask plain.yaml http
serve_and_ask tls.yaml https
