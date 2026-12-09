#!/usr/bin/env bash
# Only the reviewed Linux x86-64 archive may run with registry credentials.
set -euo pipefail
version=v1.8.21
sha256=ca2e5b24e8fc2718be4bb58ab086b39b7d60c79840c24b2057bc3f36d6ab2a59
asset=mcp-publisher_linux_amd64.tar.gz
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || exit 1
mkdir -m 700 "$RUNNER_TEMP/registry"
cd "$RUNNER_TEMP/registry"
curl --fail --silent --show-error --location --proto '=https' --tlsv1.2 --retry 3 \
    "https://github.com/modelcontextprotocol/registry/releases/download/$version/$asset" -o "$asset"
printf '%s  %s\n' "$sha256" "$asset" > publisher.sha256
sha256sum -c publisher.sha256
tar -xzf "$asset" mcp-publisher
