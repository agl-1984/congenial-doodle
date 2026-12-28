#!/bin/sh
set -eu

cd "$(dirname "$0")"
export UV_CACHE_DIR="$PWD/.tools/cache"
if [ ! -d .venv ]; then
    if [ -n "${PYTHON:-}" ] || command -v python3.11 >/dev/null; then
        "${PYTHON:-python3.11}" -m venv .venv
    else
        if [ ! -x .tools/bin/uv ]; then
            python3 -m pip install --target .tools uv
        fi
        UV_PYTHON_INSTALL_DIR="$PWD/.tools/python" \
            .tools/bin/uv venv --python 3.11 .venv
    fi
fi

set -- 'faster-whisper==1.2.1' 'piper-tts==1.8.0' PySide6-Essentials sounddevice soxr
if [ -x .tools/bin/uv ]; then
    .tools/bin/uv pip install --python .venv/bin/python "$@"
else
    .venv/bin/python -m pip install "$@"
fi
.venv/bin/python -c '
from faster_whisper import WhisperModel
from piper import PiperVoice
from algorithms import download_models

download_models()
'
echo 'Run source ./activate.sh from the playground directory.'
