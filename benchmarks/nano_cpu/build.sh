#!/usr/bin/env bash
# Build the CPU reference harness against an existing llama.cpp build.
#   LLAMA_CPP_DIR=/path/to/llama.cpp benchmarks/nano_cpu/build.sh
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to a llama.cpp checkout}"
CXX="${CXX:-clang++}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="$LLAMA_CPP_DIR/build"
OUT="$HERE/nano_ref"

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
GGML_SO=$(first_lib "$BUILD/bin/libggml.so.*.*")
GGML_CPU_SO=$(first_lib "$BUILD/bin/libggml-cpu.so.*.*")
GGML_BASE_SO=$(first_lib "$BUILD/bin/libggml-base.so.*.*")

# CPU reference only: no GPU backend is linked or selected by the harness.
# The existing libggml.so may carry its own GPU backend dependency; the
# harness still selects only the CPU device and n_gpu_layers = 0.
"$CXX" -std=c++17 -O3 -DNDEBUG \
    -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DLLAMA_SHARED \
    -I"$LLAMA_CPP_DIR/common" \
    -I"$LLAMA_CPP_DIR/vendor" \
    -I"$LLAMA_CPP_DIR/include" \
    -I"$LLAMA_CPP_DIR/ggml/include" \
    "$HERE/nano_ref.cpp" \
    -o "$OUT" \
    -Wl,-rpath,"$BUILD/bin" \
    "$LLAMA_SO" \
    "$GGML_SO" \
    "$GGML_CPU_SO" \
    "$GGML_BASE_SO" \
    -lpthread -ldl
echo "built $OUT"
