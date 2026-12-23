#!/usr/bin/env bash
# Single-command lifecycle CLI for Muse-Glimmer-1.5-30B-NVFP4 on TensorFold across:
#   - 1x NVIDIA DGX Spark (gb10x1, CUDA sm_121)
#   - 1x AMD Radeon AI PRO R9700 (r9700x1, HIP gfx1201)
#
# Usage:
#   ./run.sh start|stop|status|logs|check [--target auto|spark|r9700] [--foreground]
#
# Environment overrides (all optional):
#   TARGET=auto                             auto | spark | r9700
#   MODELS_DIR=$HOME/models                 Parent directory for fetched weights
#   MODEL_DIR=...                           Explicit base checkpoint directory
#   DRAFTER_DIR=...                         Explicit DFlash-2 assistant directory
#   ENGINE_DIR=$HOME/src/tensorfold-muse-glimmer  TensorFold checkout/build directory
#   SERVER_BIN=...                          Prebuilt tensorfold-native binary (skips setup.sh)
#   HOST=127.0.0.1                          HTTP bind address (default: 127.0.0.1)
#   PORT=8080                               HTTP listen port (default: 8080)
#   NAME=muse-glimmer                       Served OpenAI model name (default: muse-glimmer)
#   CONTEXT=460800                          Context length (default: 460800 = 450K)
#   PARALLEL=16                             Max concurrent slots (default: 16)
#   CACHE_DIR=./prompt-cache                NVMe prompt cache directory
#   PROMPT_CACHE_GIB=16                     RAM prompt cache budget in GiB (default: 16)
#   STATE_DIR=./.run                        PID and log directory (default: ./.run)
#   STARTUP_TIMEOUT=300                     Seconds to wait for /health or /v1/models
#   SKIP_FETCH=0                            Set to 1 to skip automatic fetch.sh
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)

TARGET="${TARGET:-auto}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
BASE_SUBDIR="Muse-Glimmer-1.5-30B-NVFP4"
ASSISTANT_SUBDIR="Muse-Glimmer-1.5-30B-NVFP4-assistant"
MODEL_DIR="${MODEL_DIR:-}"
DRAFTER_DIR="${DRAFTER_DIR:-}"
ENGINE_DIR="${ENGINE_DIR:-$HOME/src/tensorfold-muse-glimmer}"
SERVER_BIN="${SERVER_BIN:-}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
NAME="${NAME:-muse-glimmer}"
CONTEXT="${CONTEXT:-460800}"
PARALLEL="${PARALLEL:-16}"
CACHE_DIR="${CACHE_DIR:-$here/prompt-cache}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-16}"

# Target-specific defaults from recipes/muse-glimmer-nvfp4/recipe.toml
SPARK_SPILL_GIB="${SPARK_SPILL_GIB:-128}"
SPARK_LEARN_GIB="${SPARK_LEARN_GIB:-128}"
SPARK_LEARN_MIN_FREE_GIB="${SPARK_LEARN_MIN_FREE_GIB:-32}"
SPARK_LEARN_DAILY_GIB="${SPARK_LEARN_DAILY_GIB:-512}"
R9700_CHECKPOINT_SLOTS="${R9700_CHECKPOINT_SLOTS:-64}"
R9700_DECODE_SHARE="${R9700_DECODE_SHARE:-0.25}"
R9700_LEARN_DAILY_GIB="${R9700_LEARN_DAILY_GIB:-300}"

STATE_DIR="${STATE_DIR:-$here/.run}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
SKIP_FETCH="${SKIP_FETCH:-0}"

FOREGROUND=0
NO_VISION=0
NO_DRAFTER=0

PID_FILE="$STATE_DIR/server.pid"
ENV_FILE="$STATE_DIR/server.env"
LOG_FILE="$STATE_DIR/server.log"

usage() {
  cat <<'EOF'
Usage: ./run.sh <command> [options]

Commands:
  start      Fetch weights & build TensorFold if needed, then start the server
  stop       Cleanly stop the running server and release its port
  status     Show PID, target, endpoint health, and log path
  logs       Show server logs (-f / --follow to stream, -n LINES for count)
  check      Verify GPU, Zig, CUDA/ROCm compiler, hf CLI, weights, and binary
  help       Show this message

Options (start / check):
  --target TARGET     auto (default), spark (CUDA), or r9700 (ROCm/HIP)
  --host ADDR         Bind address (default: 127.0.0.1)
  --port PORT         Listen port (default: 8080)
  --name MODEL        Served OpenAI model name (default: muse-glimmer)
  --model-dir DIR     Explicit base weights directory
  --drafter-dir DIR   Explicit DFlash-2 assistant directory
  --engine-dir DIR    TensorFold build directory (default: $HOME/src/tensorfold-muse-glimmer)
  --cache-dir DIR     NVMe prompt cache directory (default: ./prompt-cache)
  --no-vision         Start without native vision tower
  --no-drafter        Start without DFlash-2 speculative drafter
  --foreground        Run server in the foreground instead of backgrounding

Examples:
  ./run.sh start
  ./run.sh start --target spark
  ./run.sh start --target r9700 --foreground
  ./run.sh check
  ./run.sh status
  ./run.sh logs -f
  ./run.sh stop
EOF
}

say()  { printf '[muse-glimmer] %s\n' "$*"; }
warn() { printf '[muse-glimmer] WARNING: %s\n' "$*" >&2; }
die()  { printf '[muse-glimmer] ERROR: %s\n' "$*" >&2; exit 1; }

probe_host_for() {
  case "$1" in
    0.0.0.0|::|"[::]"|"") printf '127.0.0.1' ;;
    *) printf '%s' "$1" ;;
  esac
}

pid_alive() {
  local p=$1
  [ -n "$p" ] && [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2>/dev/null
}

read_pid() {
  local f=$1
  [ -f "$f" ] && tr -d '[:space:]' < "$f" || true
}

port_in_use() {
  local h=$1 p=$2
  python3 - "$h" "$p" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect((sys.argv[1], int(sys.argv[2])))
    sys.exit(0)
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}

endpoint_healthy() {
  local h=$1 p=$2
  curl -fsS --max-time 2 "http://${h}:${p}/health" >/dev/null 2>&1 ||
    curl -fsS --max-time 2 "http://${h}:${p}/v1/models" >/dev/null 2>&1
}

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

resolve_target() {
  local raw=$1
  case "$raw" in
    spark|cuda|gb10x1) printf 'spark\n'; return 0 ;;
    r9700|hip|r9700x1) printf 'r9700\n'; return 0 ;;
    auto)
      if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        printf 'spark\n'; return 0
      fi
      if command -v rocminfo >/dev/null 2>&1 && rocminfo 2>/dev/null | grep -qiE 'gfx[0-9a-f]+'; then
        printf 'r9700\n'; return 0
      fi
      if find_nvcc >/dev/null 2>&1; then
        printf 'spark\n'; return 0
      fi
      if find_hipcc >/dev/null 2>&1; then
        printf 'r9700\n'; return 0
      fi
      return 1
      ;;
    *)
      die "invalid --target '$raw' (expected auto, spark, or r9700)"
      ;;
  esac
}

default_binary_for() {
  local tgt=$1
  if [ "$tgt" = "spark" ]; then
    printf '%s/zig-out/native/bin/tensorfold-native\n' "$ENGINE_DIR"
  else
    printf '%s/zig-out/native-hip/bin/tensorfold-native\n' "$ENGINE_DIR"
  fi
}

default_grammar_for() {
  local tgt=$1
  if [ "$tgt" = "spark" ]; then
    printf '%s/zig-out/native/lib/libtfgrammar.so\n' "$ENGINE_DIR"
  else
    printf '%s/zig-out/native-hip/lib/libtfgrammar.so\n' "$ENGINE_DIR"
  fi
}

weights_ready() {
  local mdir=$1 ddir=$2
  [ -f "$mdir/config.json" ] && [ -f "$mdir/model.safetensors.index.json" ] || return 1
  if [ "$NO_DRAFTER" = "0" ]; then
    [ -f "$ddir/config.json" ] && compgen -G "$ddir/*.safetensors" >/dev/null || return 1
  fi
  return 0
}

cmd_check() {
  local ok=1
  say "environment & readiness check ($(uname -s) $(uname -m))"

  local tgt
  tgt=$(resolve_target "$TARGET" || true)
  if [ -n "$tgt" ]; then
    say "target: $tgt (requested: $TARGET)"
  else
    warn "target: no NVIDIA CUDA or AMD ROCm/HIP GPU/compiler detected (pass --target spark|r9700)"
    ok=0
  fi

  if [ "$tgt" = "spark" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      local gname
      gname=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)
      say "GPU (CUDA): ${gname:-detected}"
    else
      warn "GPU (CUDA): nvidia-smi not found"
    fi
    local nvcc
    nvcc=$(find_nvcc || true)
    if [ -n "$nvcc" ]; then
      say "compiler: $nvcc"
    else
      warn "compiler: nvcc not found (needed to build; set NVCC or install CUDA toolkit)"
    fi
  elif [ "$tgt" = "r9700" ]; then
    if command -v rocminfo >/dev/null 2>&1; then
      local gfx
      gfx=$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]+' | sort -u | tr '\n' ' ' || true)
      say "GPU (HIP): ${gfx:-detected}"
    else
      warn "GPU (HIP): rocminfo not found"
    fi
    local hipcc
    hipcc=$(find_hipcc || true)
    if [ -n "$hipcc" ]; then
      say "compiler: $hipcc"
    else
      warn "compiler: hipcc not found (needed to build; set HIPCC or install ROCm HIP SDK)"
    fi
  fi

  local zig_ver=""
  if [ -n "${ZIG:-}" ] && [ -x "$ZIG" ]; then
    zig_ver=$("$ZIG" version 2>/dev/null || true)
  elif command -v zig >/dev/null 2>&1; then
    zig_ver=$(zig version 2>/dev/null || true)
  fi
  if [ -n "$zig_ver" ]; then
    say "zig: $zig_ver (release-v1 expects 0.17.0)"
  else
    warn "zig: not found (needed to build TensorFold; ./setup.sh prints install instructions)"
  fi

  if command -v hf >/dev/null 2>&1; then
    say "downloader: hf ($(command -v hf))"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    say "downloader: huggingface-cli ($(command -v huggingface-cli))"
  else
    warn "downloader: neither hf nor huggingface-cli found (install: pip install -U 'huggingface_hub[cli]')"
  fi

  local mdir="${MODEL_DIR:-$MODELS_DIR/$BASE_SUBDIR}"
  local ddir="${DRAFTER_DIR:-$MODELS_DIR/$ASSISTANT_SUBDIR}"
  if [ -f "$mdir.verified" ] && [ -f "$mdir/model.safetensors.index.json" ]; then
    say "base weights: verified in $mdir"
  elif [ -f "$mdir/model.safetensors.index.json" ]; then
    say "base weights: present (unverified stamp) in $mdir — run ./fetch.sh to verify SHA-256"
  else
    say "base weights: not downloaded yet ($mdir) — ./run.sh start will run ./fetch.sh"
  fi
  if [ -f "$ddir/config.json" ] && compgen -G "$ddir/*.safetensors" >/dev/null; then
    say "drafter weights: ready in $ddir"
  else
    say "drafter weights: not downloaded yet ($ddir) — ./run.sh start will run ./fetch.sh"
  fi

  if [ -n "$tgt" ]; then
    local bin="${SERVER_BIN:-$(default_binary_for "$tgt")}"
    local gram
    gram=$(default_grammar_for "$tgt")
    if [ -x "$bin" ]; then
      say "engine binary: ready ($bin)"
    else
      say "engine binary: not built yet ($bin) — ./run.sh start will run ./setup.sh"
    fi
    if [ -f "$gram" ]; then
      say "grammar addon: ready ($gram)"
    else
      say "grammar addon: not built yet ($gram)"
    fi
  fi

  [ "$ok" = "1" ] || return 1
}

cmd_start() {
  mkdir -p "$STATE_DIR" "$CACHE_DIR"

  local existing_pid
  existing_pid=$(read_pid "$PID_FILE")
  if pid_alive "$existing_pid"; then
    die "server already running (PID $existing_pid). Run ./run.sh status or ./run.sh stop first."
  fi

  local probe_host
  probe_host=$(probe_host_for "$HOST")
  if port_in_use "$probe_host" "$PORT"; then
    die "port ${probe_host}:${PORT} is already in use; stop the existing process or pass --port"
  fi

  local tgt
  tgt=$(resolve_target "$TARGET" || true)
  [ -n "$tgt" ] || die "could not detect GPU target; pass --target spark or --target r9700"
  say "selected target: $tgt"

  # 1. Ensure model + DFlash-2 assistant weights exist
  local mdir="${MODEL_DIR:-$MODELS_DIR/$BASE_SUBDIR}"
  local ddir="${DRAFTER_DIR:-$MODELS_DIR/$ASSISTANT_SUBDIR}"
  if ! weights_ready "$mdir" "$ddir"; then
    if [ "$SKIP_FETCH" = "1" ]; then
      die "weights not ready in $mdir / $ddir and SKIP_FETCH=1"
    fi
    if [ -n "$MODEL_DIR" ]; then
      die "MODEL_DIR ($MODEL_DIR) is missing weights; run ./fetch.sh or fix MODEL_DIR"
    fi
    say "weights not ready — running ./fetch.sh $MODELS_DIR..."
    "$here/fetch.sh" "$MODELS_DIR"
  fi
  [ -d "$mdir" ] || die "MODEL_DIR does not exist: $mdir"
  if [ "$NO_DRAFTER" = "0" ]; then
    [ -d "$ddir" ] || die "DRAFTER_DIR does not exist: $ddir"
  fi

  # 2. Ensure tensorfold-native binary is built
  local bin="${SERVER_BIN:-$(default_binary_for "$tgt")}"
  if [ ! -x "$bin" ]; then
    say "engine binary not built yet at $bin — running ./setup.sh --target $tgt $ENGINE_DIR..."
    "$here/setup.sh" --target "$tgt" "$ENGINE_DIR"
  fi
  [ -x "$bin" ] || die "missing executable tensorfold-native binary: $bin"

  # 3. Assemble verified recipe.toml `default` serve flags
  local server_cmd=(
    "$bin" serve "$mdir"
    --host "$HOST"
    --port "$PORT"
    --name "$NAME"
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --no-update-check
    --prompt-cache-disk "$CACHE_DIR"
    --prompt-cache-gib "$PROMPT_CACHE_GIB"
  )

  if [ "$NO_DRAFTER" = "0" ]; then
    server_cmd+=(--drafter "$ddir")
  fi
  if [ "$NO_VISION" = "0" ]; then
    server_cmd+=(--vision)
  fi

  if [ "$tgt" = "r9700" ]; then
    server_cmd+=(
      --checkpoint-slots "$R9700_CHECKPOINT_SLOTS"
      --decode-share "$R9700_DECODE_SHARE"
      --learn-daily-gib "$R9700_LEARN_DAILY_GIB"
    )
  else
    server_cmd+=(
      --spill-gib "$SPARK_SPILL_GIB"
      --learn-gib "$SPARK_LEARN_GIB"
      --learn-min-free-gib "$SPARK_LEARN_MIN_FREE_GIB"
      --learn-daily-gib "$SPARK_LEARN_DAILY_GIB"
    )
  fi

  if [ "$FOREGROUND" = "1" ]; then
    say "starting tensorfold-native ($tgt) in foreground on http://${probe_host}:${PORT}/v1 ..."
    exec "${server_cmd[@]}"
  fi

  say "starting tensorfold-native ($tgt) on http://${probe_host}:${PORT}/v1 (logs: $LOG_FILE)..."
  nohup "${server_cmd[@]}" >"$LOG_FILE" 2>&1 </dev/null &
  local spid=$!
  printf '%s\n' "$spid" > "$PID_FILE"
  cat > "$ENV_FILE" <<EOF
TARGET=$tgt
HOST=$HOST
PORT=$PORT
NAME=$NAME
MODEL_DIR=$mdir
DRAFTER_DIR=$ddir
SERVER_BIN=$bin
EOF

  local elapsed=0
  while [ "$elapsed" -lt "$STARTUP_TIMEOUT" ]; do
    if ! pid_alive "$spid"; then
      warn "server exited during startup; last 40 lines of $LOG_FILE:"
      tail -n 40 "$LOG_FILE" >&2 || true
      rm -f "$PID_FILE" "$ENV_FILE"
      die "tensorfold-native failed to start"
    fi
    if endpoint_healthy "$probe_host" "$PORT"; then
      say "READY (PID $spid, target $tgt) -> http://${probe_host}:${PORT}/v1 (model: $NAME)"
      cat <<EOF

Test with:
  curl -s http://${probe_host}:${PORT}/v1/chat/completions \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"${NAME}","messages":[{"role":"user","content":"What is 17 * 23?"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64,"temperature":0}'

Manage:
  ./run.sh status
  ./run.sh logs -f
  ./run.sh stop
EOF
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done

  warn "timed out waiting ${STARTUP_TIMEOUT}s for /health or /v1/models; check ./run.sh logs"
  exit 1
}

cmd_stop() {
  local spid
  spid=$(read_pid "$PID_FILE")
  if pid_alive "$spid"; then
    say "stopping tensorfold-native (PID $spid)..."
    kill "$spid" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      pid_alive "$spid" || break
      sleep 1
    done
    if pid_alive "$spid"; then
      warn "PID $spid did not exit cleanly; sending SIGKILL"
      kill -9 "$spid" 2>/dev/null || true
    fi
  else
    say "server not running"
  fi
  rm -f "$PID_FILE" "$ENV_FILE"
  say "stopped"
}

cmd_status() {
  local spid h p tgt
  spid=$(read_pid "$PID_FILE")
  h=$HOST
  p=$PORT
  tgt=$TARGET
  if [ -f "$ENV_FILE" ]; then
    # shellcheck source=/dev/null
    source "$ENV_FILE"
    h=$HOST
    p=$PORT
    tgt=$TARGET
  fi
  local probe_host
  probe_host=$(probe_host_for "$h")

  if pid_alive "$spid"; then
    say "server: running (PID $spid, target: $tgt)"
    if endpoint_healthy "$probe_host" "$p"; then
      say "endpoint: healthy at http://${probe_host}:${p}/v1/models (model: $NAME)"
    else
      say "endpoint: starting/unhealthy at http://${probe_host}:${p}/v1/models"
    fi
  else
    say "server: stopped"
  fi
  say "logs: $LOG_FILE"
}

cmd_logs() {
  local follow=0 lines=50
  while [ $# -gt 0 ]; do
    case "$1" in
      -f|--follow) follow=1; shift ;;
      -n)          [ $# -ge 2 ] || die "-n needs a line count"; lines=$2; shift 2 ;;
      -h|--help)   usage; return 0 ;;
      *)           die "logs: unknown option '$1'" ;;
    esac
  done
  [ -f "$LOG_FILE" ] || die "no log file yet: $LOG_FILE"
  if [ "$follow" = "1" ]; then
    tail -n "$lines" -f "$LOG_FILE"
  else
    tail -n "$lines" "$LOG_FILE"
  fi
}

parse_common_opts() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --target)       [ $# -ge 2 ] || die "--target needs a value"; TARGET=$2; shift 2 ;;
      --target=*)     TARGET=${1#*=}; shift ;;
      --host)         [ $# -ge 2 ] || die "--host needs a value"; HOST=$2; shift 2 ;;
      --port)         [ $# -ge 2 ] || die "--port needs a value"; PORT=$2; shift 2 ;;
      --name)         [ $# -ge 2 ] || die "--name needs a value"; NAME=$2; shift 2 ;;
      --model-dir)    [ $# -ge 2 ] || die "--model-dir needs a value"; MODEL_DIR=$2; shift 2 ;;
      --drafter-dir)  [ $# -ge 2 ] || die "--drafter-dir needs a value"; DRAFTER_DIR=$2; shift 2 ;;
      --engine-dir)   [ $# -ge 2 ] || die "--engine-dir needs a value"; ENGINE_DIR=$2; shift 2 ;;
      --cache-dir)    [ $# -ge 2 ] || die "--cache-dir needs a value"; CACHE_DIR=$2; shift 2 ;;
      --no-vision)    NO_VISION=1; shift ;;
      --no-drafter)   NO_DRAFTER=1; shift ;;
      --foreground)   FOREGROUND=1; shift ;;
      -h|--help)      usage; exit 0 ;;
      *)              die "unknown option '$1'" ;;
    esac
  done
}

main() {
  local sub=""
  local rest=()
  while [ $# -gt 0 ]; do
    if [ -z "$sub" ]; then
      case "$1" in
        start|stop|status|logs|check|help)
          sub=$1; shift ;;
        -h|--help)
          usage; return 0 ;;
        --target)
          [ $# -ge 2 ] || die "--target needs a value"; TARGET=$2; shift 2 ;;
        --target=*)
          TARGET=${1#*=}; shift ;;
        *)
          echo "[muse-glimmer] unknown command: $1" >&2
          usage >&2
          exit 2
          ;;
      esac
    else
      rest+=("$1")
      shift
    fi
  done

  [ -n "$sub" ] || sub="help"
  case "$sub" in
    start)  parse_common_opts "${rest[@]}"; cmd_start ;;
    check)  parse_common_opts "${rest[@]}"; cmd_check ;;
    stop)   cmd_stop ;;
    status) cmd_status ;;
    logs)   cmd_logs "${rest[@]}" ;;
    help)   usage ;;
  esac
}

main "$@"
