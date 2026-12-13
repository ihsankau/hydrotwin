#!/bin/bash
# Installs the Node tools used for validation and I3S conversion into ./node_tools
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p node_tools && cd node_tools
[ -f package.json ] || npm init -y > /dev/null
npm install --no-audit --no-fund 3d-tiles-validator @loaders.gl/tile-converter
echo "Installed. Validator: $(pwd)/node_modules/.bin/3d-tiles-validator"
