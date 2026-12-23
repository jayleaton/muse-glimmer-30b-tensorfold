#!/usr/bin/env bash
# Clones upstream TensorFold at the pinned commit, applies the 146 release-v1 patches,
# verifies the exact patched tree hash, and builds tensorfold-native (+ optional xgrammar
# libtfgrammar.so) for CUDA (DGX Spark / sm_121) or HIP (Radeon AI PRO R9700 / gfx1201).
#
# Usage:
#   ./setup.sh [--target auto|spark|r9700] [ENGINE_DIR]
#
# Environment overrides:
#   TARGET          auto | spark | r9700 (default: auto)
#   ENGINE_DIR      Destination checkout (default: $HOME/src/tensorfold-muse-glimmer)
#   ZIG             Explicit path to Zig binary matching .zig-version (0.17.0)
#   NVCC            CUDA compiler for spark target (default: /usr/local/cuda/bin/nvcc)
#   HIPCC           HIP compiler for r9700 target (default: /opt/rocm/bin/hipcc)
#   HIP_DEVICE_LIB  AMDGCN bitcode path (default: /opt/rocm/lib/llvm/amdgcn/bitcode)
#   GPU             Build target override (default: spark for CUDA, gfx1201 for HIP)
#   XGRAMMAR        Path to xgrammar v0.2.8 checkout, or 'none' to skip libtfgrammar.so
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
patch_dir="$here/recipes/muse-glimmer-nvfp4/patches"

tf_repo="https://github.com/ashhart/TensorFold.git"
tf_rev="c7c270d1652f30851310bdcef40ce1abda8afd3b"
patched_tree="0eea3aedaccf9455678222b5c932bb77f5c40354"
default_zig="0.17.0"

xgrammar_repo="https://github.com/mlc-ai/xgrammar"
xgrammar_tag="v0.2.8"
xgrammar_commit="97787376faee5ed8466cfad57c99855e4ce2f6aa"

target="${TARGET:-auto}"
engine_arg=""

usage() {
  cat <<'EOF'
Usage: ./setup.sh [--target auto|spark|r9700] [ENGINE_DIR]

Clones ashhart/TensorFold at c7c270d1652f, applies all 146 release-v1 patches,
verifies exact tree 0eea3aedaccf, and builds tensorfold-native (+ libtfgrammar.so).

Options:
  --target TARGET   auto (default), spark (CUDA), or r9700 (ROCm/HIP)
  -h, --help        Show this message

Environment overrides:
  ENGINE_DIR        Checkout/build directory (default: $HOME/src/tensorfold-muse-glimmer)
  ZIG               Explicit Zig binary matching .zig-version (0.17.0)
  NVCC              Path to nvcc for spark target (default: /usr/local/cuda/bin/nvcc)
  HIPCC             Path to hipcc for r9700 target (default: /opt/rocm/bin/hipcc)
  HIP_DEVICE_LIB    ROCm bitcode dir (default: /opt/rocm/lib/llvm/amdgcn/bitcode)
  GPU               -Dgpu (CUDA, default: spark) or -Dhip-arch (HIP, default: gfx1201)
  XGRAMMAR          Existing xgrammar v0.2.8 dir, or 'none' to skip libtfgrammar.so
EOF
}

die() {
  echo "setup.sh: $*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --target)
      [ $# -ge 2 ] || die "--target requires a value (auto, spark, or r9700)"
      target=$2
      shift 2
      ;;
    --target=*)
      target=${1#*=}
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      die "unknown option: $1"
      ;;
    *)
      [ -z "$engine_arg" ] || { usage >&2; exit 2; }
      engine_arg=$1
      shift
      ;;
  esac
done

[ "$(uname -s)" = "Linux" ] || die "expected Linux, got $(uname -s)"
command -v git >/dev/null 2>&1 || die "needs git"
[ -d "$patch_dir" ] || die "missing patch directory: $patch_dir"

find_nvcc() {
  local cand
  for cand in "${NVCC:-}" "/usr/local/cuda/bin/nvcc" "$(command -v nvcc 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] && { printf '%s\n' "$cand"; return 0; }
  done
  return 1
}

find_hipcc() {
  local cand
  for cand in "${HIPCC:-}" "/opt/rocm/bin/hipcc" "/opt/rocm/core/bin/hipcc" "$(command -v hipcc 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] && { printf '%s\n' "$cand"; return 0; }
  done
  return 1
}

detect_target() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    printf 'spark\n'
    return 0
  fi
  if command -v rocminfo >/dev/null 2>&1 && rocminfo 2>/dev/null | grep -qiE 'gfx[0-9a-f]+'; then
    printf 'r9700\n'
    return 0
  fi
  if find_nvcc >/dev/null 2>&1; then
    printf 'spark\n'
    return 0
  fi
  if find_hipcc >/dev/null 2>&1; then
    printf 'r9700\n'
    return 0
  fi
  return 1
}

case "$target" in
  auto)
    target=$(detect_target || true)
    [ -n "$target" ] || die "could not detect CUDA (nvidia-smi/nvcc) or ROCm/HIP (rocminfo/hipcc); pass --target spark or --target r9700"
    ;;
  spark|cuda|gb10x1)
    target="spark"
    ;;
  r9700|hip|r9700x1)
    target="r9700"
    ;;
  *)
    die "invalid --target '$target' (expected auto, spark, or r9700)"
    ;;
esac

echo "setup.sh: target=$target"

find_zig() {
  local want=$1 cand
  for cand in \
    "${ZIG:-}" \
    "$(command -v zig 2>/dev/null || true)" \
    "$HOME/opt/zig-$want/zig" \
    "$HOME/.local/bin/zig" \
    "/usr/local/bin/zig"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if [ "$("$cand" version 2>/dev/null || true)" = "$want" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

engine="${engine_arg:-${ENGINE_DIR:-$HOME/src/tensorfold-muse-glimmer}}"
mkdir -p "$(dirname "$engine")"

fresh=0
if [ ! -e "$engine/.git" ]; then
  echo "setup.sh: cloning $tf_repo -> $engine"
  git clone --filter=blob:none --no-checkout "$tf_repo" "$engine"
  fresh=1
fi
engine=$(cd "$engine" && pwd -P)
g=(git -C "$engine")

if [ "$fresh" != "1" ]; then
  if [ -n "$("${g[@]}" status --porcelain --untracked-files=no)" ]; then
    die "$engine has local changes: commit or discard them first"
  fi
fi

cur_tree=$("${g[@]}" rev-parse 'HEAD^{tree}' 2>/dev/null || true)
if [ "$cur_tree" != "$patched_tree" ]; then
  "${g[@]}" cat-file -e "$tf_rev^{commit}" 2>/dev/null || "${g[@]}" fetch --filter=blob:none "$tf_repo" "$tf_rev"
  "${g[@]}" -c advice.detachedHead=false checkout -q --detach "$tf_rev"
  "${g[@]}" am --abort >/dev/null 2>&1 || true
  patches=("$patch_dir"/*.patch)
  [ -f "${patches[0]}" ] || die "no .patch files found in $patch_dir"
  echo "setup.sh: applying ${#patches[@]} release-v1 patches..."
  for p in "${patches[@]}"; do
    "${g[@]}" -c user.name=recipe -c user.email=recipe@localhost am -q --committer-date-is-author-date "$p" ||
      die "$(basename "$p") failed to apply (run: git -C $engine am --abort)"
  done
  got_tree=$("${g[@]}" rev-parse 'HEAD^{tree}')
  [ "$got_tree" = "$patched_tree" ] ||
    die "patched tree $got_tree does not match verified release-v1 tree $patched_tree"
  echo "setup.sh: verified patched tree ${patched_tree:0:12} (${#patches[@]} patches)"
else
  echo "setup.sh: $engine already at verified patched tree ${patched_tree:0:12}"
fi

want_zig="$default_zig"
if [ -f "$engine/.zig-version" ]; then
  want_zig=$(tr -d '[:space:]' < "$engine/.zig-version")
fi

zig_bin=$(find_zig "$want_zig" || true)
if [ -z "$zig_bin" ]; then
  have_zig=$(command -v zig >/dev/null 2>&1 && zig version || echo "not found")
  arch=$(uname -m)
  cat >&2 <<EOF
setup.sh: needs zig $want_zig (found: $have_zig).
Install Zig $want_zig on Linux ($arch):
  mkdir -p "\$HOME/opt" && curl -fL "https://ziglang.org/download/$want_zig/zig-$arch-linux-$want_zig.tar.xz" | tar -xJ -C "\$HOME/opt"
  mv "\$HOME/opt/zig-$arch-linux-$want_zig" "\$HOME/opt/zig-$want_zig"
  export PATH="\$HOME/opt/zig-$want_zig:\$PATH"
EOF
  exit 1
fi

if [ "$target" = "spark" ]; then
  nvcc=$(find_nvcc || true)
  [ -n "$nvcc" ] || die "no CUDA compiler found (checked NVCC, /usr/local/cuda/bin/nvcc, PATH): install CUDA toolkit or set NVCC"
  gpu="${GPU:-spark}"
  echo "setup.sh: building CUDA engine (Zig $want_zig, -Dgpu=$gpu, -Dnvcc=$nvcc)..."
  (
    cd "$engine"
    "$zig_bin" build -Dgpu="$gpu" -Dnvcc="$nvcc" -Doptimize=ReleaseFast
  )
  bin="$engine/zig-out/native/bin/tensorfold-native"
else
  hipcc=$(find_hipcc || true)
  [ -n "$hipcc" ] || die "no HIP compiler found (checked HIPCC, /opt/rocm/bin/hipcc, /opt/rocm/core/bin/hipcc, PATH): install ROCm HIP SDK or set HIPCC"
  gpu="${GPU:-gfx1201}"
  hip_device_lib="${HIP_DEVICE_LIB:-/opt/rocm/lib/llvm/amdgcn/bitcode}"
  echo "setup.sh: building HIP engine (Zig $want_zig, -Dhip-arch=$gpu, -Dhipcc=$hipcc)..."
  (
    cd "$engine"
    "$zig_bin" build native-hip \
      -Dhip=true \
      -Doptimize=ReleaseFast \
      -Dhipcc="$hipcc" \
      -Dhip-arch="$gpu" \
      -Dhip-device-lib="$hip_device_lib"
  )
  bin="$engine/zig-out/native-hip/bin/tensorfold-native"
fi

[ -x "$bin" ] || die "build left no executable at $bin"

# Optional xgrammar v0.2.8 -> libtfgrammar.so for structured output & tool calls
xgrammar_choice="${XGRAMMAR:-}"
if [ "$xgrammar_choice" = "none" ]; then
  echo "setup.sh: skipping xgrammar build (XGRAMMAR=none)"
else
  if [ -n "$xgrammar_choice" ]; then
    xgrammar_dir=$(cd "$xgrammar_choice" && pwd -P)
  else
    xgrammar_dir="$engine/.xgrammar"
    if [ ! -d "$xgrammar_dir/.git" ]; then
      echo "setup.sh: cloning xgrammar $xgrammar_tag -> $xgrammar_dir"
      rm -rf "$xgrammar_dir.part"
      git clone -q --branch "$xgrammar_tag" --recurse-submodules "$xgrammar_repo" "$xgrammar_dir.part"
      mv "$xgrammar_dir.part" "$xgrammar_dir"
    fi
    exclude_file="$engine/.git/info/exclude"
    mkdir -p "$(dirname "$exclude_file")"
    if ! grep -qxF '/.xgrammar' "$exclude_file" 2>/dev/null; then
      printf '/.xgrammar\n' >> "$exclude_file"
    fi
  fi

  got_xg=$(git -C "$xgrammar_dir" rev-parse HEAD)
  [ "$got_xg" = "$xgrammar_commit" ] ||
    die "$xgrammar_dir is at $got_xg, expected xgrammar $xgrammar_tag ($xgrammar_commit)"

  echo "setup.sh: building libtfgrammar.so (xgrammar $xgrammar_tag)..."
  (
    cd "$engine"
    "$zig_bin" build grammar -Dxgrammar="$xgrammar_dir"
    if [ "$target" = "r9700" ]; then
      install -D -m 0755 zig-out/native/lib/libtfgrammar.so zig-out/native-hip/lib/libtfgrammar.so
    fi
  )
  if [ "$target" = "spark" ]; then
    grammar_lib="$engine/zig-out/native/lib/libtfgrammar.so"
  else
    grammar_lib="$engine/zig-out/native-hip/lib/libtfgrammar.so"
  fi
  [ -f "$grammar_lib" ] || die "grammar build left no $grammar_lib"
  echo "setup.sh: grammar ready -> $grammar_lib"
fi

echo "setup.sh: ready -> $bin"
echo "setup.sh: next: ./run.sh start --target $target"
