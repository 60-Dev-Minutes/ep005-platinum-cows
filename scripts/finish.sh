#!/bin/sh
# Unattended finish: waits for training, then test -> freeze -> blind predict -> evaluate -> report -> post-verdict extras.
cd "$(dirname "$0")/.."
while pgrep -f "[p]ython.* -m cowcam train" >/dev/null; do sleep 30; done      # the process itself, not a shell that mentions it
.venv/bin/python -m cowcam resume && .venv/bin/python -m cowcam extras
.venv/bin/python -m cowcam status
