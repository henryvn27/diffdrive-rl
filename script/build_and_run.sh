#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../macos/RouteLabPrototype"
mkdir -p .tmp-home .tmp-cache
HOME="$PWD/.tmp-home" XDG_CACHE_HOME="$PWD/.tmp-cache" swift run RouteLabPrototype
