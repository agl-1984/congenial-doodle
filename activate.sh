#!/usr/bin/env bash
if [[ -n ${ZSH_VERSION:-} ]]; then
    script=${(%):-%x}
    sourced=${ZSH_EVAL_CONTEXT##*:}
else
    script=${BASH_SOURCE[0]}
    [[ "$script" != "$0" ]] && sourced=file
fi

if [[ ${sourced:-} != file ]]; then
    echo 'Use source ./activate.sh to activate the environment in your current shell.' >&2
    exit 1
fi

if [[ ! -f "$(dirname "$script")/.venv/bin/activate" ]]; then
    echo 'Run setup.sh first.' >&2
    return 1
fi
source "$(dirname "$script")/.venv/bin/activate"
