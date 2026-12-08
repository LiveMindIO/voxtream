#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 [both|stable|nightly] [--device-id N] [--graphs auto|true|false] [--config PATH] [--runs N]"
    exit 0
fi
case "${1:-both}" in
    both) stacks=(stable nightly) ;;
    stable|nightly) stacks=("$1") ;;
    *) echo "Expected both, stable, or nightly. See --help." >&2; exit 2 ;;
esac
if (($#)); then shift; fi

moshi='moshi @ git+https://github.com/LiveMindIO/moshi.git@692d05957adc848e52c9e6977d7a983bc7fbe14c#subdirectory=moshi'
for stack in "${stacks[@]}"; do
    version=2.15.0+xpu
    indexes=(--index https://download.pytorch.org/whl/xpu)
    if [[ $stack == nightly ]]; then
        version=2.16.0.dev20261130+xpu
        indexes+=(--index https://download.pytorch.org/whl/nightly/xpu)
    fi
    venv="${ARC_BENCH_ENV_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/voxtream-arc}/$stack"
    if [[ ! -x $venv/bin/python ]]; then uv venv --python 3.12 "$venv"; fi
    uv pip install --python "$venv/bin/python" -e . "$moshi" \
        "torch==$version" 'torchaudio==2.11.0+xpu' 'torchcodec==0.17.0+cpu' \
        "${indexes[@]}" --index https://pypi.org/simple --index-strategy unsafe-best-match
    uv pip check --python "$venv/bin/python"
    NO_CUDA_GRAPH=0 TTS_XPU_MIMI_GRAPHS=0 "$venv/bin/python" scripts/benchmark-arc.py "$@"
done
