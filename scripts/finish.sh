#!/bin/sh
# Unattended finish: waits for training, then test -> freeze -> blind predict -> evaluate -> report -> post-verdict extras.
cd "$(dirname "$0")/.."
while pgrep -f "cowcam train" >/dev/null; do sleep 30; done
.venv/bin/python -m cowcam resume && .venv/bin/python -m cowcam extras
.venv/bin/python -m cowcam status
