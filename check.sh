#!/bin/sh
# Run the offline tests: no internet, no API key and no model call needed.
cd "$(dirname "$0")" || exit 1  # work from the project folder, wherever this is started
.venv/bin/python -m pytest -q
