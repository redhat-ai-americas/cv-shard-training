#!/bin/bash
# Build the classifier MCP image from this repo.
# The image build needs rareplanes_classes.py in mcp/, but that file is a
# copy of the module at the repo root. Do not commit the copy.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
namespace=${NAMESPACE:-cv-shard-training}

if ! oc get buildconfig rareplanes-mcp -n "$namespace" >/dev/null 2>&1; then
  oc new-build --name rareplanes-mcp --binary --strategy=docker -n "$namespace"
fi

cp rareplanes_classes.py mcp/rareplanes_classes.py
cleanup() { rm -f mcp/rareplanes_classes.py; }
trap cleanup EXIT

oc start-build rareplanes-mcp --from-dir=mcp -n "$namespace" --follow
# pullPolicy is Always, and a rollout restart does not replace this operator-owned pod.
oc delete pod -n "$namespace" -l mcp-server=rareplanes-mcp --wait=false
