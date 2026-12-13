#!/usr/bin/env bash
# Build and exercise the viewer on a dedicated local simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
CANOPY_IMAGE=$(sed -n 's/^CANOPY_IMAGE = "\(.*\)"/\1/p' ../GeecsCanopy/geecs_canopy/pin.py)
export CANOPY_IMAGE
compose=(docker compose -f sim/compose.yaml)
pnpm run build
cp sim/transport.overview.json sim/instrument.assembly.json dist/
python3 sim/fixtures.py sim/.state/configs
echo '{"base":"/canopy","experiment":"Sim","readKey":"m2-screen-fixture"}' > dist/config.json
"${compose[@]}" build
trap '"${compose[@]}" down --volumes' EXIT
"${compose[@]}" up -d --wait db cache ioc
"${compose[@]}" run --rm --no-deps api alembic upgrade head
"${compose[@]}" up -d api front
curl -fsS --retry 30 --retry-all-errors --retry-delay 1 --noproxy '*' http://127.0.0.1:18271/canopy/health
node sim/commands.mjs
if [[ ${1:-} != --commands-only ]]; then
  node sim/load.mjs
fi
