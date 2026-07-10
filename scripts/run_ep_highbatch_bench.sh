#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

TOKENS="${TOKENS:-16384}"
HIDDEN="${HIDDEN:-7168}"
TOPK="${TOPK:-8}"
EXPERTS="${EXPERTS:-256}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
MASTER_PORT="${MASTER_PORT:-29652}"
NUM_WARMUPS="${NUM_WARMUPS:-1}"
NUM_TESTS="${NUM_TESTS:-3}"
SEED="${SEED:-1}"
CHECK_TOL="${CHECK_TOL:-1e-5}"

if (( NUM_TESTS < 2 )); then
  echo "NUM_TESTS=${NUM_TESTS} is too small; using NUM_TESTS=2 because the benchmark drops the first timing sample." >&2
  NUM_TESTS=2
fi

BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build_ep_abi0}"
LOCAL_ABI0="${LOCAL_ABI0:-/output/local_abi0}"
LOCAL_PREFIX="${LOCAL_PREFIX:-/output/local}"

BENCH_SCRIPT="${BENCH_SCRIPT:-${REPO_ROOT}/mooncake-wheel/tests/bench_mooncake_ep_high_batch.py}"

if [[ ! -f "${BENCH_SCRIPT}" ]]; then
  echo "Benchmark script not found: ${BENCH_SCRIPT}" >&2
  exit 1
fi

if [[ ! -d "${BUILD_DIR}" ]]; then
  echo "Build directory not found: ${BUILD_DIR}" >&2
  echo "Set BUILD_DIR=/path/to/build_ep_abi0 if your build directory is different." >&2
  exit 1
fi

export PATH="${LOCAL_PREFIX}/usr/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6:${LOCAL_ABI0}/usr/lib/libglog.so.0"
export LD_LIBRARY_PATH="${LOCAL_ABI0}/usr/lib:${LOCAL_ABI0}/usr/lib/x86_64-linux-gnu:${LOCAL_PREFIX}/lib/x86_64-linux-gnu:${LOCAL_PREFIX}/usr/lib/x86_64-linux-gnu:${REPO_ROOT}/mooncake-wheel/mooncake:${BUILD_DIR}/mooncake-common:${BUILD_DIR}/mooncake-integration:/usr/local/lib/python3.10/site-packages/torch/lib:/usr/local/cuda/lib64"
export PYTHONPATH="${REPO_ROOT}/mooncake-wheel:${REPO_ROOT}/mooncake-wheel/tests"
export PYTHONNOUSERSITE=1
export MC_FORCE_TCP="${MC_FORCE_TCP:-1}"
export CUDA_VISIBLE_DEVICES
export MASTER_PORT

CHECK_ARGS=()
if [[ "${CHECK:-1}" != "0" ]]; then
  CHECK_ARGS+=(--check --check-dispatch)
fi

PHASE_ARGS=()
if [[ "${PHASE_TIMING:-1}" != "0" ]]; then
  PHASE_ARGS+=(--phase-timing)
fi

TRANSPORT="${TRANSPORT:-${MC_EP_TRANSPORT:-nvlink_only}}"
if [[ "${TRANSPORT}" == "default" || "${TRANSPORT}" == "unset" || "${TRANSPORT}" == "original" ]]; then
  unset MC_EP_TRANSPORT
else
  export MC_EP_TRANSPORT="${TRANSPORT}"
fi
export MC_EP_COMPACT_DISPATCH="${MC_EP_COMPACT_DISPATCH:-1}"
export MC_EP_TOKEN_RANK_UNIQUE="${MC_EP_TOKEN_RANK_UNIQUE:-1}"

COMPACT_ARGS=()
if [[ "${COMPACT:-1}" != "0" ]]; then
  COMPACT_ARGS+=(--compact)
fi

EXTRA_ARGS=()
if [[ "${DISPATCH_ONLY:-0}" != "0" ]]; then
  EXTRA_ARGS+=(--dispatch-only)
fi
if [[ "${COMPACT_DISPATCH_ONLY:-0}" != "0" ]]; then
  EXTRA_ARGS+=(--compact-dispatch-only)
fi
if [[ "${INIT_ONLY:-0}" != "0" ]]; then
  EXTRA_ARGS+=(--init-only)
fi

echo "MooncakeEP high-batch benchmark"
echo "  repo: ${REPO_ROOT}"
echo "  build: ${BUILD_DIR}"
echo "  devices: ${CUDA_VISIBLE_DEVICES}"
echo "  port: ${MASTER_PORT}"
echo "  tokens=${TOKENS}, hidden=${HIDDEN}, topk=${TOPK}, experts=${EXPERTS}, processes=${NUM_PROCESSES}"
echo "  warmups=${NUM_WARMUPS}, tests=${NUM_TESTS}, compact=${COMPACT:-1}, check=${CHECK:-1}, phase_timing=${PHASE_TIMING:-1}"
echo "  MC_EP_TRANSPORT=${MC_EP_TRANSPORT:-<unset>}, MC_EP_COMPACT_DISPATCH=${MC_EP_COMPACT_DISPATCH}, MC_EP_TOKEN_RANK_UNIQUE=${MC_EP_TOKEN_RANK_UNIQUE}"
echo

cd "${REPO_ROOT}"
exec python "${BENCH_SCRIPT}" \
  --num-processes "${NUM_PROCESSES}" \
  --num-tokens "${TOKENS}" \
  --hidden "${HIDDEN}" \
  --num-topk "${TOPK}" \
  --num-experts "${EXPERTS}" \
  --seed "${SEED}" \
  --check-tol "${CHECK_TOL}" \
  --num-warmups "${NUM_WARMUPS}" \
  --num-tests "${NUM_TESTS}" \
  "${CHECK_ARGS[@]}" \
  "${COMPACT_ARGS[@]}" \
  "${PHASE_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
