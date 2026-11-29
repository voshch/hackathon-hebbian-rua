#!/usr/bin/env bash
set -euo pipefail
cd /workspace

uv run hk down || true
sleep 2
pkill -9 -f 'hebbian-robot-use-media' 2>/dev/null || true
pkill -9 -f 'rua serve' 2>/dev/null || true
pkill -9 -f 'hackathon up' 2>/dev/null || true
sleep 2

# Critical: a leftover hold file welds the fork into the arm on boot and trips effort.
rm -f /tmp/hk-1000/place_hold.json /tmp/hk-1000/place_teleport.json /tmp/hk-1000/pid

uv run hk up --scenario place_only
sleep 10
uv run hk status

echo "attach fork (weld, visible)"
uv run python -m hackathon.agents.fork_shiny.hold --kind fork --held weld --no-reset

sleep 1
uv run python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("/tmp/hk-1000/objects.json").read_text())
print("fork pos:", data.get("bodies", {}).get("fork", {}).get("pos"))
print("hold mode:", json.loads(Path("/tmp/hk-1000/place_hold.json").read_text()).get("mode"))
PY
echo DONE
