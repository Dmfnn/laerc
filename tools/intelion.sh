#!/usr/bin/env bash
# Finishes Gydra training on a rented GPU server: installs what is missing, downloads the
# artifacts from Kaggle, finishes pretraining, then runs SFT. Safe to start again after a failure.
#
# Kaggle access, one of: kaggle.json next to this script, or one of the two values below.
# Never commit this file with a secret in it.
KAGGLE_JSON=''       # contents of kaggle.json: {"username":"...","key":"..."}
KAGGLE_API_TOKEN=''  # or a token starting with KGAT_

set -Eeuo pipefail

readonly REPOSITORY='https://github.com/Dmfnn/laerc.git'
readonly BRANCH='master'
readonly CHECKPOINT_NOTEBOOK="${CHECKPOINT_NOTEBOOK:-artemfabik/gydra-part3}"
readonly PRETRAIN_DATASET="${PRETRAIN_DATASET:-artemfabik/gydra-pretrain}"
readonly SFT_NOTEBOOK="${SFT_NOTEBOOK:-artemfabik/gydra/versions/2}"
export GYDRA_HOME="${GYDRA_HOME:-$HOME/gydra}"
export PATH="/usr/local/cuda/bin:$PATH"
export PYTHONUNBUFFERED=1

readonly SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
readonly SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
readonly LOG_FILE="$GYDRA_HOME/train.log"
readonly PIPELINE='kaggle/gdn_v3_baseline'

step() { printf '\n=== %s | %s ===\n' "$(date '+%H:%M:%S')" "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

install_packages() {
    local missing=()
    command -v git >/dev/null || missing+=(git)
    command -v make >/dev/null || missing+=(make)
    command -v g++ >/dev/null || missing+=(g++)
    command -v tmux >/dev/null || missing+=(tmux)
    python3 -c 'import ensurepip, venv' 2>/dev/null || missing+=(python3-venv)
    if ((${#missing[@]})); then
        local sudo_cmd=()
        ((EUID == 0)) || sudo_cmd=(sudo)
        "${sudo_cmd[@]}" apt-get update
        "${sudo_cmd[@]}" apt-get install -y "${missing[@]}"
    fi
}

# Training must survive a dropped SSH connection, so the script restarts itself inside tmux.
enter_tmux() {
    [[ -n "${TMUX:-}" ]] && return
    if ! tmux has-session -t gydra 2>/dev/null; then
        tmux new-session -d -s gydra "bash $(printf '%q' "$SCRIPT_PATH"); exec bash"
    fi
    if [[ -t 1 ]]; then exec tmux attach -t gydra; fi
    echo "Training runs in tmux. Watch it with: tmux attach -t gydra"
    exit 0
}

check_gpu() {
    command -v nvidia-smi >/dev/null || fail 'no NVIDIA driver (nvidia-smi not found)'
    command -v nvcc >/dev/null || fail 'no CUDA toolkit (nvcc not found)'
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
}

configure_kaggle() {
    local target="$HOME/.kaggle/kaggle.json"
    mkdir -p "$HOME/.kaggle"
    if [[ -n "$KAGGLE_JSON" ]]; then
        (umask 077 && printf '%s\n' "$KAGGLE_JSON" >"$target")
    elif [[ -f "$SCRIPT_DIR/kaggle.json" ]]; then
        install -m 600 "$SCRIPT_DIR/kaggle.json" "$target"
    fi
    if [[ -n "$KAGGLE_API_TOKEN" ]]; then
        export KAGGLE_API_TOKEN
    elif [[ ! -f "$target" ]]; then
        fail 'no Kaggle access: put kaggle.json next to the script or fill KAGGLE_JSON'
    fi
}

# Uses the project the script belongs to, otherwise clones or updates it from GitHub.
prepare_project() {
    if [[ -f "$SCRIPT_DIR/../$PIPELINE/environment.py" ]]; then
        PROJECT_DIR="$(realpath "$SCRIPT_DIR/..")"
        return
    fi
    PROJECT_DIR="$GYDRA_HOME/project"
    if [[ -d "$PROJECT_DIR/.git" ]]; then
        git -C "$PROJECT_DIR" pull --ff-only
    else
        git clone --depth 1 -b "$BRANCH" "$REPOSITORY" "$PROJECT_DIR"
    fi
    [[ -f "$PROJECT_DIR/$PIPELINE/environment.py" ]] ||
        fail "the $BRANCH branch is outdated: push environment.py and the new run.py first"
}

prepare_python() {
    local venv="$GYDRA_HOME/venv"
    [[ -x "$venv/bin/python" ]] || python3 -m venv "$venv"
    # shellcheck disable=SC1091
    source "$venv/bin/activate"
    python -m pip install --quiet --upgrade kagglehub datasets
}

download_artifacts() {
    python - "$GYDRA_HOME/input" "$CHECKPOINT_NOTEBOOK" "$PRETRAIN_DATASET" "$SFT_NOTEBOOK" <<'PY'
import sys
from pathlib import Path

import kagglehub

root = Path(sys.argv[1])
checkpoint_notebook, pretrain_dataset, sft_notebook = sys.argv[2:]


def fetch(download, handle, path, folder):
    """Downloads one file; a marker keeps finished downloads from being repeated."""
    target = root / folder
    marker = target / '.gydra-downloaded'
    if marker.is_file() and marker.read_text() == handle:
        print(f'[download] {path}: already present')
        return
    print(f'[download] {path} from {handle}', flush=True)
    download(handle, path=path, output_dir=str(target), force_download=True)
    marker.write_text(handle)


fetch(kagglehub.notebook_output_download, checkpoint_notebook, 'ngrc/gydra_pretrain.bin.ckpt', 'checkpoint')
fetch(kagglehub.dataset_download, pretrain_dataset, 'ngrc/gydra_pretrain.tok', 'corpus')
try:
    fetch(kagglehub.notebook_output_download, sft_notebook, 'ngrc/gydra_sft_v2.tok', 'sft_corpus')
except Exception as error:  # optional: the sft stage can rebuild this corpus itself
    print(f'[download] no ready SFT corpus ({error}); it will be built before SFT')
PY
}

train() {
    local stage
    for stage in pretrain sft; do
        step "stage: $stage"
        python3 "$PROJECT_DIR/$PIPELINE/run.py" "$stage"
    done
}

main() {
    mkdir -p "$GYDRA_HOME"
    install_packages
    enter_tmux
    exec > >(tee -a "$LOG_FILE") 2>&1
    trap 'echo "FAILED at line $LINENO, log: $LOG_FILE"' ERR

    step 'checking the GPU';          check_gpu
    step 'configuring Kaggle access'; configure_kaggle
    step 'preparing the project';     prepare_project
    step 'preparing Python';          prepare_python
    step 'downloading artifacts';     download_artifacts
    train

    step 'DONE. Download these files, then stop the server'
    ls -lh "$GYDRA_HOME"/work/gydra_{sft_q4,sft,pretrain}.bin
}

main "$@"
