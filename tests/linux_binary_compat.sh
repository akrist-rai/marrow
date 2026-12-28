#!/usr/bin/env bash
# Test the exact executable that will ship, without any libraries from the build host.
set -euo pipefail

runner="$(realpath "${1:?Pass the built Linux runner}")"
baseline=2.39
required="$(readelf --version-info "$runner" | grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' | cut -d_ -f2 | sort -V | tail -1)"
echo "Runner requires glibc $required. Ubuntu 24.04 provides $baseline."
if [[ "$(printf '%s\n' "$baseline" "$required" | sort -V | tail -1)" != "$baseline" ]]; then
    echo "Incompatible Linux binary. Build on Ubuntu 24.04 or an older supported system." >&2
    exit 1
fi

docker run --rm --network none --workdir /tmp \
    --mount "type=bind,source=$runner,target=/marrow_run,readonly" \
    ubuntu:24.04 bash -euo pipefail -c '
        getconf GNU_LIBC_VERSION
        /marrow_run --version
        /marrow_run train --device cpu --demo --steps 1 --json | tee /tmp/result.json
        grep -q "\"status\":\"ok\"" /tmp/result.json
        grep -q "\"step\":1," /tmp/result.json
    '
