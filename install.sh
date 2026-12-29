#!/usr/bin/env bash
# Installs Agents' Memory Ledger on Linux (WSL too) and macOS, for the current user: no root, and no shell profile is edited.
#
#   curl -fsSL https://raw.githubusercontent.com/liwangcc/agents-memory-ledger/main/install.sh | bash
#   bash install.sh [options]        from a checkout
#
#   --check        say what would be installed here and what is missing; change nothing
#   --cli-only     the program alone, without models: recall by words only
#   --cpu-only     leave an NVIDIA GPU unused
#   --hf-mirror    download the models from hf-mirror.com (mainland China)
#   --no-agents    do not register the memory with the agents found on this machine
#   --source PATH  install this checkout or wheel instead of the one this script is in, or the main branch
#   --dir DIR      where the program and the models go (default: ~/.local/share/agents-memory-ledger-app)
#   --uninstall    remove the program and the models; the stored facts stay
#
# Exit codes: 0 done and verified, 1 failed, 2 wrong option, 3 something has to be installed first (it says what),
# 4 installed, but search by meaning does not answer yet. Run again after a failure: what is there is used again.
set -euo pipefail

REPO=https://github.com/liwangcc/agents-memory-ledger
INSTINCT_REVISION=37e8252adbae8b5c3cf41d8195a031f5d2da0398
MARK=.agents-memory-ledger-app  # in a directory this script made: nothing is put into another one, or removed from it

say() { printf '%s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$2" >&2; exit "$1"; }

usage() {
    cat <<'TEXT'
usage: install.sh [--check] [--cli-only] [--cpu-only] [--hf-mirror] [--no-agents] [--source PATH] [--dir DIR] [--uninstall]
  --check      say what would be installed here and what is missing; change nothing
  --cli-only   without models: recall by words only      --cpu-only   leave an NVIDIA GPU unused
  --hf-mirror  models from hf-mirror.com                 --no-agents  do not register with the agents found here
  --source     a checkout or a wheel to install          --dir        where the program and the models go
  --uninstall  remove the program and the models; the stored facts stay
TEXT
}

# A Python 3.11 or newer that can make environments, else uv, which brings one along. Sets PY or UV.
find_python() {
    PY="" UV=""
    local name path
    for name in ${PYTHON:-} python3.12 python3.13 python3.11 python3.14 python3 python; do
        path=$(command -v "$name" 2>/dev/null) || continue
        # macOS: this one is too old, and a stub that opens a window when the developer tools are not installed
        [ "$OS" = Darwin ] && [ "$path" = /usr/bin/python3 ] && continue
        if "$path" -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then PY=$path; return 0; fi
    done
    for path in "$(command -v uv 2>/dev/null || true)" "$HOME/.local/bin/uv"; do
        if [ -n "$path" ] && [ -x "$path" ]; then UV=$path; return 0; fi
    done
    return 1
}

python_help() {
    say "Python 3.11 or newer, with venv, was not found. One of these brings it; then run this again:"
    if [ "$OS" = Darwin ]; then
        say "  brew install python@3.12"
    elif command -v apt-get >/dev/null 2>&1; then
        say "  sudo apt install python3 python3-venv      (Ubuntu 24.04, Debian 12 or newer)"
    elif command -v dnf >/dev/null 2>&1; then
        say "  sudo dnf install python3.12"
    elif command -v pacman >/dev/null 2>&1; then
        say "  sudo pacman -S python"
    fi
    say "  curl -LsSf https://astral.sh/uv/install.sh | sh      (uv: no root, any system)"
}

make_env() {  # make_env DIR: a Python environment there; one that no longer works (the system's Python was replaced) is made anew
    [ -x "$1/bin/python" ] && "$1/bin/python" -c 'import pip' >/dev/null 2>&1 && return 0
    rm -rf "$1"
    if [ -n "$PY" ]; then "$PY" -m venv "$1"; else "$UV" venv --quiet --seed --python 3.12 "$1"; fi || die 1 "No Python environment could be made in $1."
}

# What this machine can run. Sets GPU (words for the person), CUDA and TIER: instinct, bge or words.
look_at_machine() {
    GPU="none that is used here" CUDA=0 MODERN=0 TIER=bge
    local smi="" path listed
    for path in "$(command -v nvidia-smi 2>/dev/null || true)" /usr/lib/wsl/lib/nvidia-smi; do
        if [ -z "$smi" ] && [ -n "$path" ] && [ -x "$path" ]; then smi=$path; fi
    done
    if [ "$CPU_ONLY" = 0 ] && [ -n "$smi" ] && listed=$("$smi" --query-gpu=compute_cap,memory.total,name --format=csv,noheader,nounits 2>/dev/null) && [ -n "$listed" ]; then
        CUDA=1 GPU=$(say "$listed" | awk -F', *' '{printf "%s%s (compute capability %s, %d MiB)", (NR > 1 ? "; " : ""), $3, $1, $2}')
        # Instinct 2B needs native BF16 and some 3.1 GiB on whichever GPU torch picks: every one has to do
        if say "$listed" | awk -F', *' '$1 + 0 < 8 {bad = 1} END {exit bad}'; then MODERN=1; fi
        if [ "$MODERN" = 1 ] && say "$listed" | awk -F', *' '$2 + 0 < 4000 {bad = 1} END {exit bad}'; then TIER=instinct; fi
    fi
    if [ "$OS" = Darwin ] && [ "$ARCH" = x86_64 ]; then TIER=words; fi  # PyTorch makes no more builds for Intel Macs
    if [ "$CLI_ONLY" = 1 ]; then TIER=words; fi
    case $TIER in
        instinct) RECALL="by meaning, on the GPU: BGE-M3 and the Instinct 2B reranker (about 3.1 GiB of its memory)"; NEEDS=$NEEDS_INSTINCT ;;
        bge) RECALL="by meaning: BGE-M3, without a reranker"; if [ "$CUDA" = 1 ]; then NEEDS=$NEEDS_CUDA; else NEEDS=$NEEDS_CPU; fi ;;
        words) RECALL="by words only: no models"; NEEDS=1 ;;
    esac
}

fetch_source() {  # sets SOURCE: the checkout this script is in, else the main branch, unpacked into $TMP
    local here=""
    if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); fi
    if [ -n "$here" ] && [ -f "$here/src/agents_memory_ledger/__init__.py" ]; then SOURCE=$here; return 0; fi
    SOURCE=$TMP/source; mkdir -p "$SOURCE"
    say "Downloading the program from $REPO (main branch)..."
    local url=${LEDGER_ARCHIVE:-$REPO/archive/refs/heads/main.tar.gz}
    if command -v curl >/dev/null 2>&1; then curl -fsSL --retry 3 -o "$TMP/source.tar.gz" "$url"; else wget -q -O "$TMP/source.tar.gz" "$url"; fi ||
        die 1 "The program could not be downloaded from $REPO."
    tar -xzf "$TMP/source.tar.gz" -C "$SOURCE" --strip-components=1 || die 1 "The download could not be unpacked."
}

install_program() {
    say "Installing the program into $APP..."
    local target
    UPGRADE=0; if [ -x "$CLI" ]; then UPGRADE=1; fi
    make_env "$APP/venv"
    if [ -d "$SOURCE" ]; then  # a copy: a build leaves its files behind, and would use those of an earlier one
        mkdir -p "$TMP/build/src"
        cp "$SOURCE/pyproject.toml" "$SOURCE/LICENSE" "$SOURCE/NOTICE" "$SOURCE/README.md" "$TMP/build/"
        cp -R "$SOURCE/src/agents_memory_ledger" "$TMP/build/src/"
        target=$TMP/build
    else
        target=$SOURCE
    fi
    "$APP/venv/bin/python" -m pip install $QUIET --upgrade --disable-pip-version-check "${target}[mcp]" || die 1 "pip could not install the program."
    if [ "$UPGRADE" = 1 ]; then "$CLI" service stop >/dev/null || say "The memory service still runs the old program. Run: agents-memory-ledger service stop"; fi
    mkdir -p "$BIN"
    if [ -e "$BIN/agents-memory-ledger" ] && [ ! -L "$BIN/agents-memory-ledger" ]; then
        say "$BIN/agents-memory-ledger is not this script's: left as it is. The command is $CLI"
    else
        ln -sf "$CLI" "$BIN/agents-memory-ledger"
    fi
}

BGE_FILES="config.json modules.json 1_Pooling/config.json tokenizer.json sentencepiece.bpe.model pytorch_model.bin"
INSTINCT_FILES="config.json tokenizer.json tokenizer_config.json model.safetensors.index.json model.safetensors-00001-of-00001.safetensors"

whole() {  # whole DIR FILES: all of them are there. Each is put there once it is complete
    local file
    for file in $2; do [ -s "$1/$file" ] || return 1; done
}

download() {  # download REPOSITORY DIR FILES [options]: goes on from what is there
    if whole "$2" "$3"; then say "$1 is there already: $2"; return 0; fi
    say "Downloading $1 into $2..."
    local repository=$1 dir=$2 files=$3; shift 3
    # hf says that it is done, and exits with 0, also where it could not connect and found some files there
    if ! "$APP/model-venv/bin/hf" download "$repository" --local-dir "$dir" "$@" >/dev/null || ! whole "$dir" "$files"; then
        die 1 "$repository could not be downloaded. Run this again to go on from here, with --hf-mirror where Hugging Face cannot be reached."
    fi
}

install_models() {
    local python=$APP/model-venv/bin/python
    make_env "$APP/model-venv"
    say "Installing PyTorch and the model packages: the largest download, minutes without a word unless this is a terminal..."
    set -- $QUIET --upgrade --disable-pip-version-check
    "$python" -m pip install "$@" pip || die 1 "pip could not be brought up to date."
    # cu128 is the build Instinct 2B was measured with; its wheels leave out the GPUs before Ampere, which keep cu124
    local build=cpu
    if [ "$MODERN" = 1 ]; then build=cu128; elif [ "$CUDA" = 1 ]; then
        build=cu124  # which has nothing for Python 3.14
        if "$python" -c 'import sys; sys.exit(sys.version_info < (3, 14))'; then build=cu126; fi
    fi
    if [ "$OS" = Darwin ]; then
        "$python" -m pip install "$@" torch
    else  # one of another build goes first: pip would keep it where its version is the higher one
        "$python" -c 'import importlib.metadata as m, sys; sys.exit(m.version("torch").partition("+")[2] != sys.argv[1])' "$build" 2>/dev/null ||
            "$python" -m pip uninstall --quiet --yes torch >/dev/null 2>&1 || true
        "$python" -m pip install "$@" torch --index-url "https://download.pytorch.org/whl/$build"
    fi || die 1 "PyTorch could not be installed."
    "$python" -m pip install "$@" transformers safetensors sentence-transformers huggingface_hub || die 1 "The model packages could not be installed."
    if [ "$HF_MIRROR" = 1 ]; then export HF_ENDPOINT=https://hf-mirror.com; fi
    download BAAI/bge-m3 "$APP/models/bge-m3" "$BGE_FILES" --exclude "onnx/*" --exclude "imgs/*"
    if [ "$TIER" = instinct ]; then
        download srpone/zoowork-instinct-reranker-2b "$APP/models/instinct-base" "$INSTINCT_FILES" --revision "$INSTINCT_REVISION"
        mkdir -p "$APP/models/instinct-2b"
        cp "$SOURCE/models/instinct-2b/adapter-24l-mlp-e2.safetensors" "$APP/models/instinct-2b/"
    fi
}

field() {  # field NAME: the value of semantic.NAME in the JSON on stdin
    "$APP/venv/bin/python" -c 'import json, sys; print(str((json.load(sys.stdin).get("semantic") or {}).get(sys.argv[1])).lower())' "$1"
}

in_program() {  # in_program CODE: run a line of Python beside the program
    "$APP/venv/bin/python" -c "from agents_memory_ledger import config; from agents_memory_ledger.adapters import install; $1"
}

run_setup() {
    set -- setup
    if [ "$NO_AGENTS" = 1 ]; then set -- "$@" --no-agents; fi
    if [ "$TIER" != words ]; then set -- "$@" --semantic-python "$APP/model-venv/bin/python" --embedding-model "$APP/models/bge-m3"; fi
    if [ "$TIER" = instinct ]; then
        set -- "$@" --reranker-profile instinct-2b-int8 --reranker-model "$APP/models/instinct-base" --reranker-adapter "$APP/models/instinct-2b/adapter-24l-mlp-e2.safetensors"
    fi
    say "Setting up the store, the models and the agents..."
    # settings of an earlier installation: setup turns the models on, never off
    if [ "$(in_program 'print((config.default_data_dir() / "memory.toml").is_file())')" = True ]; then
        if [ "$TIER" = bge ] || [ ! -d "$APP/model-venv" ]; then "$CLI" config --set models.reranker.enabled false >/dev/null || true; fi
        if [ ! -d "$APP/model-venv" ]; then "$CLI" config --set models.embedding.mode off >/dev/null || true; fi
        "$CLI" service stop >/dev/null || true
    fi
    local code=0
    "$CLI" "$@" || code=$?
    if [ "$code" != 0 ] && [ "$code" != 4 ]; then die 1 "setup failed (exit code $code). See: $CLI doctor"; fi
}

verify() {
    local status="" state="" tries=0
    "$CLI" service start >/dev/null || die 1 "The memory service does not start. See: $CLI logs"
    if [ "$TIER" = words ] && [ "$("$CLI" status | field enabled)" != true ]; then say "VERIFIED: the service runs. Recall is by words only."; return 0; fi
    while [ "$tries" -lt 60 ]; do  # loading from cold took up to 104 s
        status=$("$CLI" status) && state=$(say "$status" | field state) || state=unknown
        [ "$state" = starting ] || break
        tries=$((tries + 1)); sleep 3
    done
    local judge; judge=$(say "$status" | field judge_loaded) || judge=unknown
    if { [ "$state" = ready ] || [ "$state" = indexing ]; } && { [ "$TIER" != instinct ] || [ "$judge" = true ]; }; then
        say "VERIFIED: search by meaning answers (device=$(say "$status" | field device), state=$state, judge_loaded=$judge)."
    else
        die 4 "Installed, but search by meaning does not answer yet (state=$state, judge_loaded=$judge). See: $CLI doctor"
    fi
}

uninstall() {
    local agent agents
    [ -e "$APP/$MARK" ] || die 1 "This script installed nothing in $APP. Where --dir was given then, give it now too."
    if [ "$CHECK" = 1 ]; then say "Would remove the program and the models in $APP, and take the memory out of the agents' settings. The stored facts would stay. Nothing was changed."; return 0; fi
    if agents=$(in_program 'print(*install.installed(config.default_data_dir()))' 2>/dev/null); then
        for agent in $agents; do  # what it says is left to do by hand: some agents' settings this program does not write
            "$CLI" agents remove "$agent" | "$APP/venv/bin/python" -c 'import json, sys; print(f"{sys.argv[1]}: taken out.", json.load(sys.stdin).get("next", ""))' "$agent" ||
                say "$agent: not taken out. Take the memory out of its settings by hand."
        done
        "$CLI" service stop >/dev/null || true
    else
        say "The program no longer runs, so the agents it was registered with keep their entries: take them out of their settings by hand, or run this script without --uninstall first."
    fi
    rm -rf "$APP/venv" "$APP/model-venv" "$APP/models/bge-m3" "$APP/models/instinct-base" "$APP/models/instinct-2b" "${APP:?}/$MARK"
    if [ -d "$APP/models" ]; then rmdir "$APP/models" 2>/dev/null || true; fi
    rmdir "$APP" 2>/dev/null || say "$APP holds other files: left there."
    if [ -L "$BIN/agents-memory-ledger" ] && [ "$(readlink "$BIN/agents-memory-ledger")" = "$CLI" ]; then rm "$BIN/agents-memory-ledger"; fi
    say "The program and the models are gone. The stored facts were not touched."
}

main() {  # called in the last line: a download of this script that breaks off runs nothing
    CHECK=0 CLI_ONLY=0 CPU_ONLY=0 HF_MIRROR=0 NO_AGENTS=0 UNINSTALL=0 SOURCE=""
    if [ -t 1 ]; then QUIET=""; else QUIET=--quiet; fi
    NEEDS_INSTINCT=16 NEEDS_CUDA=11 NEEDS_CPU=5  # GB on the disk
    OS=$(uname -s) ARCH=$(uname -m)
    BIN=$HOME/.local/bin APP=${XDG_DATA_HOME:-$HOME/.local/share}/agents-memory-ledger-app
    while [ $# -gt 0 ]; do
        case $1 in
            --check) CHECK=1 ;;
            --cli-only) CLI_ONLY=1 ;;
            --cpu-only) CPU_ONLY=1 ;;
            --hf-mirror) HF_MIRROR=1 ;;
            --no-agents) NO_AGENTS=1 ;;
            --uninstall) UNINSTALL=1 ;;
            --source) SOURCE=${2:-}; [ -e "$SOURCE" ] || die 2 "--source: there is no '$SOURCE'."; SOURCE=$(cd "$(dirname "$SOURCE")" && pwd)/$(basename "$SOURCE"); shift ;;
            --dir) APP=${2:-}; case $APP in /*) ;; *) die 2 "--dir takes a full path." ;; esac; shift ;;
            -h | --help) usage; exit 0 ;;
            *) usage >&2; die 2 "unknown option: $1" ;;
        esac
        shift
    done
    CLI=$APP/venv/bin/agents-memory-ledger
    case $OS in Linux | Darwin) ;; *) die 3 "This script is for Linux and macOS. On Windows run installers/windows/install.ps1 -Full in PowerShell." ;; esac
    if [ "$UNINSTALL" = 1 ]; then uninstall; exit 0; fi

    if [ -d "$APP" ] && [ ! -e "$APP/$MARK" ] && [ -n "$(ls -A "$APP")" ]; then die 2 "$APP holds other files. Name a new or an empty directory with --dir."; fi
    look_at_machine
    local found=1 near free
    find_python || found=0
    near=$APP; while [ ! -d "$near" ]; do near=$(dirname "$near"); done
    free=$(df -Pk "$near" | awk 'NR == 2 {print int($4 / 1048576)}')
    say "system:  $OS $ARCH"
    say "python:  ${PY:-${UV:+brought by $UV}}$([ "$found" = 1 ] || say "none that can be used")"
    say "GPU:     $GPU"
    say "recall:  $RECALL"
    say "disk:    about $NEEDS GB needed in $APP, $free GB free"
    if [ "$OS" = Darwin ] && [ "$ARCH" = x86_64 ]; then say "note:    PyTorch has no current builds for Intel Macs, so there is no search by meaning here."; fi
    if [ "$found" = 0 ]; then python_help; exit 3; fi
    if [ "$free" -lt "$NEEDS" ] && [ ! -d "$APP/models" ]; then die 3 "Not enough room in $near. Free some, or name another place with --dir."; fi
    if [ "$CHECK" = 1 ]; then say "Nothing was changed. Run again without --check to install."; exit 0; fi

    mkdir -p "$APP"
    : > "$APP/$MARK"
    TMP=$(mktemp -d "${TMPDIR:-/tmp}/ledger-install.XXXXXX")
    trap 'rm -rf "$TMP"' EXIT
    trap 'exit 1' HUP INT TERM  # so that the line above runs then too
    [ -n "$SOURCE" ] || fetch_source
    if [ "$TIER" = instinct ] && [ ! -f "$SOURCE/models/instinct-2b/adapter-24l-mlp-e2.safetensors" ]; then
        say "note:    $SOURCE does not carry the reranker's adapter, as a checkout does: going on without the reranker."
        TIER=bge
    fi
    install_program
    if [ "$TIER" != words ]; then install_models; fi
    run_setup
    verify
    case ":$PATH:" in
        *":$BIN:"*) ;;
        *) say "$BIN is not on this shell's PATH. Until it is, use $BIN/agents-memory-ledger, or add this line to the shell's profile:"
           say "  export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
    esac
    say "NEXT: 'agents-memory-ledger doctor' says what is left to do for each agent (Codex: trust the hooks in /hooks). Then restart the agents."
}

main "$@"
