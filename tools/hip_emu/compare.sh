#!/bin/bash
# Runs the whole Nano engine of two revisions on the CPU and compares every
# logit and hidden value.  Usage: compare.sh OLD_REV NEW_REV [WORK_DIR]
# NEW_REV "." is the working tree.  Run from the repository.
set -e
here=$(dirname "$(readlink -f "$0")")
old=$1 new=$2 work=${3:-/tmp/hip_emu}
repo=$(git rev-parse --show-toplevel)
mkdir -p "$work/lib"
[ -f "$work/model.gguf" ] || python3 "$here/fake_model.py" "$work/model.gguf"
echo | clang++ -shared -fPIC -x c++ - -o "$work/lib/libamdhip64.so"

tree() { # name revision
    rm -rf "$work/$1.new" && mkdir "$work/$1.new"
    if [ "$2" = . ]; then
        (cd "$repo" && git ls-files -z --cached --others --exclude-standard | xargs -0 tar c) | tar x -C "$work/$1.new"
    else
        git -C "$repo" archive "$2" | tar x -C "$work/$1.new"
    fi
    rm -rf "$work/$1" && mv "$work/$1.new" "$work/$1"
    cp "$here/drive.rs" "$work/$1/src/bin/hip_emu_drive.rs"
    # Revisions before the FP8 KV cache have no format to set.
    grep -q "pub kv_format" "$work/$1/src/nano/config.rs" ||
        sed -i '/cpu.cfg.kv_format/d' "$work/$1/src/bin/hip_emu_drive.rs"
}
build() {
    (cd "$work/$1" && HIPCC="$here/hipcc" HIP_ARCHS=gfx1201 CARGO_TARGET_DIR="$work/target_$1" \
        RUSTFLAGS="-L$work/lib -Clink-arg=-Wl,--unresolved-symbols=ignore-all" \
        cargo build --release --features hip --bin hip_emu_drive ${2:+--bin $2} > "$work/build_$1.log" 2>&1) \
        || { grep -A12 "^error" "$work/build_$1.log" | head -40; exit 1; }
}
tree old "$old"
tree new "$new"
if [ ! -f "$work/old/hip/quant_gemv.hip" ]; then
    # quant_gemv.hip adds block products in another order, so its rows differ
    # from the old kernel by rounding.  Give the old tree the same matvec: then
    # any other difference between the revisions shows up as a changed bit.
    cp "$work"/new/hip/{quant_gemv.hip,quant_sb32.h,quant_tables.h} "$work/old/hip/"
    sed -i 's|"hip/quant_matmul.hip",|&\n        "hip/quant_gemv.hip",|' "$work/old/build.rs"
    sed -i 's|^    pub fn my_hip_matmul_quant_q8_1_batch_consistent_f32(|    #[link_name = "my_hip_quant_gemv_f32"]\n&|' "$work/old/src/gpu/ffi.rs"
fi
build old & a=$!
check=; [ -f "$work/new/src/bin/nano_kernel_check.rs" ] && check=nano_kernel_check
build new $check & b=$!
wait $a; wait $b

export LD_LIBRARY_PATH=$work/lib
pids=
for t in old new; do for mode in decode ram reach prompt graph overlap sparse verify; do
    "$work/target_$t/release/hip_emu_drive" "$work/model.gguf" "$work/$t.$mode.out" $mode > "$work/$t.$mode.txt" 2>&1 &
    pids="$pids $!"
done; done
for p in $pids; do wait $p; done
status=0
[ -z "$check" ] || "$work/target_new/release/$check" 0 > "$work/kernels.txt" 2>&1 || status=1
for mode in decode ram reach prompt graph overlap sparse verify; do
    paste "$work/old.$mode.txt" "$work/new.$mode.txt"
    if cmp "$work/old.$mode.out" "$work/new.$mode.out"; then echo "$mode: every bit equal"; else
        status=1
        python3 - "$work/old.$mode.out" "$work/new.$mode.out" <<'EOF'
import array, sys
a, b = (array.array("f", open(p, "rb").read()) for p in sys.argv[1:])
top = max(map(abs, a))
print("largest difference / largest value:", max(abs(x - y) for x, y in zip(a, b)) / top)
EOF
    fi
done
[ -z "$check" ] || tail -1 "$work/kernels.txt"
exit $status
