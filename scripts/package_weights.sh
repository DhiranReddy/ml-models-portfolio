#!/usr/bin/env bash
# Zip each trained model for upload as a GitHub release asset: dist/<name>.zip
set -euo pipefail
cd "$(dirname "$0")/.." && mkdir -p dist
for d in artifacts/*/; do n=$(basename "$d"); (cd "$d" && zip -qj "../../dist/$n.zip" ./*); echo "dist/$n.zip"; done
