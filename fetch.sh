#!/usr/bin/env bash
# Downloads and verifies the pinned Muse-Glimmer-1.5-30B-NVFP4 checkpoint and its paired
# DFlash-2 assistant from Hugging Face.
#
# Usage:
#   ./fetch.sh [MODELS_DIR]
#
# Defaults:
#   MODELS_DIR  $HOME/models (creates Muse-Glimmer-1.5-30B-NVFP4 and Muse-Glimmer-1.5-30B-NVFP4-assistant)
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
manifest="$here/recipes/muse-glimmer-nvfp4/config/weights.sha256"

base_repo="meta-models/Muse-Glimmer-1.5-30B-NVFP4"
base_rev="10be8b0abc62ea899ac715f7d9ad29517b203604"
base_subdir="Muse-Glimmer-1.5-30B-NVFP4"

assistant_repo="meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
assistant_subdir="Muse-Glimmer-1.5-30B-NVFP4-assistant"

usage() {
  cat <<'EOF'
Usage: ./fetch.sh [MODELS_DIR]

Downloads and verifies:
  1. meta-models/Muse-Glimmer-1.5-30B-NVFP4 (rev 10be8b0abc62ea899ac715f7d9ad29517b203604)
     verified with SHA-256 against recipes/muse-glimmer-nvfp4/config/weights.sha256
  2. meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (paired DFlash-2 drafter)

Options:
  -h, --help    Show this message

Environment overrides:
  MODELS_DIR    Destination parent directory (default: $HOME/models)
  HF_TOKEN      Optional Hugging Face token for authenticated downloads
EOF
}

die() {
  echo "fetch.sh: $*" >&2
  exit 1
}

if [ $# -gt 1 ]; then
  usage >&2
  exit 2
fi
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

command -v sha256sum >/dev/null 2>&1 || die "needs sha256sum (Ubuntu: sudo apt install -y coreutils)"
[ -f "$manifest" ] || die "missing checksum manifest: $manifest"

find_hf_cli() {
  if command -v hf >/dev/null 2>&1; then
    printf 'hf\n'
  elif command -v huggingface-cli >/dev/null 2>&1; then
    printf 'huggingface-cli\n'
  else
    return 1
  fi
}

models_root="${1:-${MODELS_DIR:-$HOME/models}}"
mkdir -p "$models_root"
models_root=$(cd "$models_root" && pwd -P)

base_dir="$models_root/$base_subdir"
assistant_dir="$models_root/$assistant_subdir"
manifest_hash=$(sha256sum "$manifest" | awk '{print $1}')
base_stamp="$base_dir.verified"
want_base_stamp="$base_repo@$base_rev $manifest_hash"
assistant_stamp="$assistant_dir.verified"

all_base_files_present() {
  local sum file
  while read -r sum file; do
    [ -z "$sum" ] && continue
    [[ "$sum" == \#* ]] && continue
    [ -s "$base_dir/$file" ] || return 1
  done < "$manifest"
  return 0
}

assistant_present() {
  [ -f "$assistant_dir/config.json" ] && compgen -G "$assistant_dir/*.safetensors" >/dev/null
}

hf_download() {
  local hf_bin=$1 repo=$2 dest=$3 rev=${4:-}
  local args=(download "$repo" --local-dir "$dest")
  if [ -n "$rev" ]; then
    args+=(--revision "$rev")
  fi
  "$hf_bin" "${args[@]}"
}

# 1. Base model (pinned revision + full SHA-256 verification)
if [ "$(cat "$base_stamp" 2>/dev/null || true)" = "$want_base_stamp" ] && all_base_files_present; then
  echo "fetch.sh: $base_repo @ ${base_rev:0:12}: already verified in $base_dir"
elif all_base_files_present && (cd "$base_dir" && sha256sum -c --quiet "$manifest" 2>/dev/null); then
  printf '%s\n' "$want_base_stamp" > "$base_stamp"
  echo "fetch.sh: $base_repo @ ${base_rev:0:12}: verified existing weights in $base_dir"
else
  hf_bin=$(find_hf_cli || true)
  [ -n "$hf_bin" ] || die "needs 'hf' or 'huggingface-cli' (install: pip install -U 'huggingface_hub[cli]')"
  rm -f "$base_stamp"
  mkdir -p "$base_dir"
  echo "fetch.sh: downloading $base_repo @ ${base_rev:0:12} -> $base_dir"
  hf_download "$hf_bin" "$base_repo" "$base_dir" "$base_rev"
  echo "fetch.sh: verifying SHA-256 checksums against recipes/muse-glimmer-nvfp4/config/weights.sha256..."
  (cd "$base_dir" && sha256sum -c "$manifest") || die "SHA-256 verification failed in $base_dir"
  printf '%s\n' "$want_base_stamp" > "$base_stamp"
  echo "fetch.sh: $base_repo @ ${base_rev:0:12}: verified in $base_dir"
fi

# 2. Paired DFlash-2 assistant
if [ -f "$assistant_stamp" ] && assistant_present; then
  echo "fetch.sh: $assistant_repo: already present in $assistant_dir"
elif assistant_present; then
  printf '%s\n' "$assistant_repo" > "$assistant_stamp"
  echo "fetch.sh: $assistant_repo: found existing weights in $assistant_dir"
else
  hf_bin=$(find_hf_cli || true)
  [ -n "$hf_bin" ] || die "needs 'hf' or 'huggingface-cli' (install: pip install -U 'huggingface_hub[cli]')"
  rm -f "$assistant_stamp"
  mkdir -p "$assistant_dir"
  echo "fetch.sh: downloading $assistant_repo -> $assistant_dir"
  hf_download "$hf_bin" "$assistant_repo" "$assistant_dir"
  assistant_present || die "assistant download incomplete in $assistant_dir (expected config.json and *.safetensors)"
  printf '%s\n' "$assistant_repo" > "$assistant_stamp"
  echo "fetch.sh: $assistant_repo: ready in $assistant_dir"
fi

echo "fetch.sh: next: ./setup.sh (or ./run.sh start)"
