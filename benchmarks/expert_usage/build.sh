#!/usr/bin/env bash
# Build the expert-usage recorder against an existing llama.cpp build.
#   LLAMA_CPP_DIR=/path/to/llama.cpp benchmarks/expert_usage/build.sh
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to a llama.cpp checkout}"
CXX="${CXX:-clang++}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="$LLAMA_CPP_DIR/build"
OUT="$HERE/expert_record"

if [[ ! -x "$CXX" ]]; then
    CXX="$(command -v "$CXX" || command -v clang++ || command -v g++)"
fi
first_lib() {
    local pattern="$1"
    local found
    found=$(ls $pattern 2>/dev/null | head -n 1 || true)
    [[ -n "$found" ]] || { echo "missing llama.cpp library: $pattern" >&2; exit 1; }
    echo "$found"
}

LLAMA_SO=$(first_lib "$BUILD/bin/libllama.so.*.*")
LLAMA_COMMON_SO=$(first_lib "$BUILD/bin/libllama-common.so.*.*")
GGML_SO=$(first_lib "$BUILD/bin/libggml.so.*.*")
GGML_CPU_SO=$(first_lib "$BUILD/bin/libggml-cpu.so.*.*")
GGML_BASE_SO=$(first_lib "$BUILD/bin/libggml-base.so.*.*")
if ls "$BUILD"/bin/libggml-cuda.so.*.* >/dev/null 2>&1; then
    BACKEND_DEF="-DGGML_USE_CUDA"
    BACKEND_SO=$(first_lib "$BUILD/bin/libggml-cuda.so.*.*")
elif ls "$BUILD"/bin/libggml-hip.so.*.* >/dev/null 2>&1; then
    BACKEND_DEF="-DGGML_USE_HIP"
    BACKEND_SO=$(first_lib "$BUILD/bin/libggml-hip.so.*.*")
else
    echo "missing llama.cpp GPU backend library under $BUILD/bin" >&2
    exit 1
fi
COMMON_BASE="$BUILD/common/libllama-common-base.a"
EXTRA_LIBS=()
[[ -f "$COMMON_BASE" ]] && EXTRA_LIBS+=("$COMMON_BASE")

"$CXX" -std=c++17 -O3 -DNDEBUG \
    -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU "$BACKEND_DEF" -DLLAMA_SHARED \
    -I"$LLAMA_CPP_DIR/common" \
    -I"$LLAMA_CPP_DIR/vendor" \
    -I"$LLAMA_CPP_DIR/include" \
    -I"$LLAMA_CPP_DIR/ggml/include" \
    "$HERE/record.cpp" \
    -o "$OUT" \
    -Wl,-rpath,"$BUILD/bin" \
    "$LLAMA_COMMON_SO" \
    "$LLAMA_SO" \
    "$GGML_SO" \
    "$GGML_CPU_SO" \
    "$BACKEND_SO" \
    "$GGML_BASE_SO" \
    "${EXTRA_LIBS[@]}" \
    -lpthread -ldl
echo "built $OUT"
